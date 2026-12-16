#!/bin/bash
# Submit the RAG evaluation: one setup job, then one GPU job array per dataset
# with ONE TASK PER METHOD (each task runs all of that method's configs), all
# depending on the setup job. Only submits and checks files: login-node safe.
#
#   ./run_me.sh                       # every dataset, 1000-query sample (default)
#   ./run_me.sh scifact nq            # just these datasets
#   ALL_QUERIES=1 ./run_me.sh         # every judged query (resumes from the sample)
#   DRY_RUN=1 ./run_me.sh             # print the sbatch commands, submit nothing
#   SKIP_SETUP=1 ./run_me.sh          # env/models already prepared
#   JUDGE_BACKEND=ollama ./run_me.sh  # fallback: llama3:70b on Ollama (old, slower)
#   FORCE=1 ./run_me.sh scifact       # redo Ragas for finished configs
#   METHODS=tree ./run_me.sh fever    # only these methods (comma-separated, e.g. tree,pacmann)
#   PARTITION=gpuq ./run_me.sh fever  # GPU partition (default contrib-gpuq; one only, the
#                                     # cluster rejects multi-partition submissions)
#
# Context precision / context recall (ragas_context.py) are part of the normal
# run: each RAG_<dataset> task scores every config of its method once its
# faithfulness is done (also configs finished earlier), on the same vLLM judge,
# and resubmits itself until everything is done. One command does it all:
#   ./run_me.sh msmarco fever
#   CTX_METRICS=0 ./run_me.sh ...               # old behaviour, faithfulness only
# Standalone context-only pass (run_ctx.slurm, job RAGCTX_<dataset>):
#   CTX=1 ./run_me.sh msmarco fever             # 1000-query sample
#   CTX=1 SMOKE=20 ./run_me.sh msmarco fever    # 20-query smoke test, 1 config/dataset
#   CTX=1 DRY_RUN=1 ./run_me.sh msmarco fever   # show what would be submitted
#   CTX=1 FORCE=1 ./run_me.sh msmarco           # redo finished ones
#
# Sample vs all: the 1000 queries are a fixed seeded random sample of the judged
# queries, identical for every config of a dataset. The all-queries run uses
# the same prediction/CSV files and only evaluates the queries that are still
# missing, so nothing is computed twice. Results go to metadata.json as
# faithfulness_q1000 / answer_relevancy_q1000 (sample) and faithfulness /
# answer_relevancy (all). scifact has only 300 test queries, so its "sample"
# already is the full set and ALL_QUERIES=1 skips it.
#
# Re-running is safe: finished configs are skipped, and a dataset that still
# has RAG_<dataset> jobs queued is not submitted again (two jobs writing the
# same CSV would corrupt it). A setup job still in the queue is reused.

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
# Nextcloud sync keeps dropping the executable bit; put it back on the scripts
# that are run directly (best effort, never fatal).
chmod +x run_me.sh rag_status.sh sync_all.sh 2>/dev/null || true
source "${ROOT_DIR}/common.sh"

ALL_QUERIES="${ALL_QUERIES:-0}"
if [[ "$ALL_QUERIES" == 1 ]]; then LIMIT=0; else LIMIT="${LIMIT:-1000}"; fi
export LIMIT

# --- wall time of ONE task (one method = 2-8 configs, run one after another) ----------
# Measured (Nov 2026, A100 80GB, old setup: qwen2.5-7b generator with 4 workers, AWQ
# Llama-3-70B judge) per 1000-query config: generation 17-35 min (msmarco < nq < fever),
# Ragas eval 41-52 min, plus ~3 min vLLM start per task. The current setup (16 generator
# workers, Qwen3-30B-A3B judge with ~3B active parameters) is expected to be several
# times faster, but is not measured yet. Default 2.5 h: short jobs start sooner via
# backfill, and a time-out loses at most one chunk (the task resubmits itself, with at
# least run_RAG.slurm's MIN_RESUBMIT_TIME, and resumes), so a method needing longer
# just takes a few links of the chain.
# msmarco-v2* are unmeasured: the first run scans the big corpus for the doc cache.
if [[ "$ALL_QUERIES" == 1 ]]; then
    DEFAULT_TIME=5-00:00:00            # gpuq maximum
    declare -A JOB_TIME_FOR=()
else
    DEFAULT_TIME=0-02:30:00
    declare -A JOB_TIME_FOR=( [msmarco-v2-25m]=1-00:00:00
                              [msmarco-v2-50m]=1-00:00:00 [msmarco-v2]=1-00:00:00 )
fi

FORCE="${FORCE:-0}"
METHODS="${METHODS:-}"
PARTITION="${PARTITION:-contrib-gpuq}"
REGENERATE="${REGENERATE:-0}"
AUTO_RESUBMIT="${AUTO_RESUBMIT:-1}"
MAX_RESUBMITS="${MAX_RESUBMITS:-20}"   # 2.5 h links: room for ~50 h per method
RAG_TAG="${RAG_TAG:-}"
DRY_RUN="${DRY_RUN:-0}"
CTX="${CTX:-0}"
SMOKE="${SMOKE:-0}"
# Default: the RAG_<ds> jobs also run context precision/recall (phase C of
# run_RAG.slurm) for every config once its faithfulness is done. 0 = off.
CTX_METRICS="${CTX_METRICS:-1}"
# The ctx pass needs no new env/models: skip the setup job unless asked.
if [[ "$CTX" == 1 ]]; then SKIP_SETUP="${SKIP_SETUP:-1}"; else SKIP_SETUP="${SKIP_SETUP:-0}"; fi
if [[ "$CTX" == 1 ]]; then
    JOB_PREFIX=RAGCTX; SLURM_SCRIPT=run_ctx.slurm
    # Measured cost (estimate mode): ~11 judge calls/query (10 precision + 1 recall),
    # ~13-16M prompt / ~0.9-1.2M output tokens per 1000-query config. Unmeasured
    # speed: assume ~1-2 h per config; a time-out resubmits and resumes.
    if (( SMOKE > 0 )); then DEFAULT_TIME=0-01:00:00
    elif [[ "$ALL_QUERIES" == 1 ]]; then DEFAULT_TIME=2-00:00:00
    else DEFAULT_TIME=0-06:00:00; fi
    JOB_TIME_FOR=()
else
    JOB_PREFIX=RAG; SLURM_SCRIPT=run_RAG.slurm
fi

if (( $# > 0 )); then
    DATASETS=("$@")
else
    mapfile -t DATASETS < <(grep -v '^#' configs.tsv | cut -f1 | awk '!seen[$0]++')
fi

submit() {   # prints the job id (or a fake one when DRY_RUN=1); fails like sbatch
    if [[ "$DRY_RUN" == 1 ]]; then
        echo "  [dry-run] sbatch $*" >&2
        echo "DRY$RANDOM"
    else
        sbatch --parsable "$@"
    fi
}

mkdir -p logs
echo "Mode: $( (( LIMIT > 0 )) && echo "${LIMIT}-query sample" || echo "ALL queries")   judge: ${JUDGE_LABEL}$( [[ "$CTX" == 1 ]] && echo "   CONTEXT PRECISION/RECALL$( (( SMOKE > 0 )) && echo " (smoke test, ${SMOKE} queries)")")"

# --- preflight ---------------------------------------------------------------------------
declare -A ARRAY_FOR
n_jobs=0
for ds in "${DATASETS[@]}"; do
    dataset_paths "$ds"
    for f in "$CORPUS_FILE" "$QUERIES_FILE" "$QRELS_FILE"; do
        [[ -s "$f" ]] || { echo "ERROR: [$ds] missing $f"; exit 1; }
    done

    echo; echo "=== $ds ==="
    if [[ -n "$(squeue -h -u "$USER" -n "${JOB_PREFIX}_${ds}" -o %i 2>/dev/null)" ]]; then
        echo "  ${JOB_PREFIX}_${ds} jobs are still queued/running; skipping (scancel them first to resubmit)."
        continue
    fi
    # RAG_<ds> jobs also do context P/R, so never run both kinds on one dataset.
    other=$( [[ "$CTX" == 1 ]] && echo RAG || echo RAGCTX )
    if [[ -n "$(squeue -h -u "$USER" -n "${other}_${ds}" -o %i 2>/dev/null)" ]]; then
        echo "  ${other}_${ds} jobs are still queued/running; skipping (both would write the same files)."
        continue
    fi

    mapfile -t methods < <(methods_for "$ds")
    idx=()
    for i in "${!methods[@]}"; do
        m=${methods[$i]}
        if [[ -n "$METHODS" && ",${METHODS}," != *",${m},"* ]]; then continue; fi
        n_total=0; n_done=0; n_skip=0
        while IFS=$'\t' read -r method dir; do
            [[ "$method" == "$m" ]] || continue
            n_total=$((n_total + 1))
            output_names "$dir" "$method" 10
            if [[ "$CTX" == 1 ]]; then
                # skip = faithfulness not finished yet (nothing to re-score)
                if ! config_done; then
                    n_skip=$((n_skip + 1))
                elif ctx_done && [[ "$FORCE" != 1 ]] && (( SMOKE == 0 )); then
                    n_done=$((n_done + 1))
                fi
            elif ! ranking_file "$dir" > /dev/null; then
                n_skip=$((n_skip + 1))
            elif config_done && [[ "$FORCE" != 1 && "$REGENERATE" != 1 ]] \
                    && { [[ "$CTX_METRICS" != 1 ]] || ctx_done; }; then
                n_done=$((n_done + 1))      # faithfulness (and context P/R) done
            fi
        done < <(configs_for "$ds")
        todo=$((n_total - n_done - n_skip))
        printf "  [%d] %-8s %d configs: %d done, %d %s, %d to run\n" \
            "$i" "$m" "$n_total" "$n_done" "$n_skip" \
            "$( [[ "$CTX" == 1 ]] && echo "faithfulness not done" || echo "no ranking file")" "$todo"
        (( todo > 0 )) && idx+=("$i")
    done
    # Smoke test: one task (the first method with work), which runs one config.
    (( SMOKE > 0 && ${#idx[@]} > 1 )) && idx=("${idx[0]}")

    if (( ${#idx[@]} == 0 )); then
        echo "  nothing to do"
        continue
    fi
    ARRAY_FOR[$ds]=$(IFS=,; echo "${idx[*]}")
    n_jobs=$((n_jobs + ${#idx[@]}))
done

if (( n_jobs == 0 )); then
    echo; echo "Nothing to submit."; exit 0
fi
echo; echo "${n_jobs} GPU jobs to submit (the gpu QOS allows ~40 queued per user)."

# --- submit --------------------------------------------------------------------------------
dep=()
if [[ "$SKIP_SETUP" != 1 ]]; then
    # Reuse a setup job that is still queued/running instead of starting a
    # second one that would write the same envs/models concurrently.
    setup_id="${SETUP_JOB:-$(squeue -h -u "$USER" -n RAG_setup -o %i 2>/dev/null | head -n 1 || true)}"
    if [[ -n "$setup_id" ]]; then
        echo "Setup job: ${setup_id} (already queued/running, reusing it)"
    else
        setup_id=$(submit run_setup.slurm)
        echo "Setup job: ${setup_id}"
    fi
    dep=(--dependency="afterok:${setup_id}" --kill-on-invalid-dep=yes)
fi

refused=()
for ds in "${DATASETS[@]}"; do
    [[ -n "${ARRAY_FOR[$ds]:-}" ]] || continue
    t="${JOB_TIME_FOR[$ds]:-$DEFAULT_TIME}"
    if jid=$(submit "${dep[@]}" \
            --job-name="${JOB_PREFIX}_${ds}" \
            --partition="$PARTITION" \
            --array="${ARRAY_FOR[$ds]}" \
            --time="$t" \
            --export="ALL,DATASET=${ds},LIMIT=${LIMIT},JUDGE_BACKEND=${JUDGE_BACKEND},JOB_TIME=${t},AUTO_RESUBMIT=${AUTO_RESUBMIT},MAX_RESUBMITS=${MAX_RESUBMITS},RESUBMIT_COUNT=0,FORCE=${FORCE},REGENERATE=${REGENERATE},SMOKE=${SMOKE},CTX_METRICS=${CTX_METRICS},RAG_TAG=${RAG_TAG}" \
            "$SLURM_SCRIPT"); then
        echo "${JOB_PREFIX}_${ds}: job ${jid}  methods=${ARRAY_FOR[$ds]}  time=${t}  partition=${PARTITION}"
    else
        refused+=("$ds")
    fi
done

if (( ${#refused[@]} > 0 )); then
    echo; echo "Refused by sbatch (see its error above; often the submit limit): ${refused[*]}"
    echo "Re-run $( [[ "$CTX" == 1 ]] && echo "CTX=1 ")./run_me.sh ${refused[*]} once some jobs have finished."
fi
echo
if [[ "$CTX" == 1 ]]; then
    echo "Logs: logs/RAGCTX_<dataset>_<job>_<method idx>.out; per-config detail in <run dir>/rag_ctx.out|err"
    echo "Progress: CTX=1 ./rag_status.sh"
else
    echo "Logs: logs/RAG_<dataset>_<job>_<method idx>.out; per-config detail in <run dir>/rag.out|err"
    echo "Progress: ./rag_status.sh"
fi
