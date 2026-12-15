#!/usr/bin/env bash
# Local (non-Slurm) counterpart of run_me.sh: runs run_RAG.slurm in the
# foreground on this machine, one method after another, instead of submitting
# it. Same phases (A generation, B faithfulness, C context P/R), same
# checkpoints and done markers, so it resumes like the cluster run.
#
#   ./local_run.sh fever                     # every method of fever, 1000-query sample
#   METHODS=tree ./local_run.sh fever        # only these methods (comma-separated)
#   LIMIT=20 METHODS=tree ./local_run.sh fever
#   CTX=1 ./local_run.sh fever               # context P/R only (run_ctx.slurm)
#   CTX_METRICS=0 ./local_run.sh fever       # faithfulness only
#   FORCE=1 / REGENERATE=1 / RAG_TAG=...     # as in run_me.sh
#
# Local defaults (common.sh, LOCAL=1), override from the environment:
#   LOCAL_ROOT=~/Nextcloud/10TB-STHDD/datasets  datasets + synced run folders
#                                               (/scratch/dblackle/... in configs.tsv -> $LOCAL_ROOT/...)
#   judge: qwen3:8b, thinking off, on the system Ollama service (OLLAMA_JUDGE_MODEL=...)
#   generator: llama3.1:8b (GENERATOR_MODEL=...); missing models are pulled
#   GEN_WORKERS=2 JUDGE_WORKERS=2 EVAL_CHUNK=20, conda env rag_eval (LOCAL_ENV=...)
#
# Logs: logs_local/<RAG|RAGCTX>_<dataset>_<method>.log; per-config detail in
# <run dir>/rag.out|err and rag_ctx.out|err.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export LOCAL=1
source "${ROOT_DIR}/common.sh"

(( $# > 0 )) || { echo "usage: [METHODS=a,b] $0 <dataset> [dataset ...]"; exit 1; }

ALL_QUERIES="${ALL_QUERIES:-0}"
if [[ "$ALL_QUERIES" == 1 ]]; then LIMIT=0; else LIMIT="${LIMIT:-1000}"; fi
METHODS="${METHODS:-}"
CTX="${CTX:-0}"
if [[ "$CTX" == 1 ]]; then JOB_PREFIX=RAGCTX; SCRIPT=run_ctx.slurm
else JOB_PREFIX=RAG; SCRIPT=run_RAG.slurm; fi

# Everything common.sh / the slurm scripts read; AUTO_RESUBMIT=0: no sbatch here.
export LOCAL LOCAL_ROOT DATASETS_ROOT RESULTS_ROOT CACHE_ROOT JUDGE_BACKEND \
       GEN_WORKERS JUDGE_WORKERS EVAL_CHUNK LIMIT \
       FORCE="${FORCE:-0}" REGENERATE="${REGENERATE:-0}" SMOKE="${SMOKE:-0}" \
       CTX_METRICS="${CTX_METRICS:-1}" RAG_TAG="${RAG_TAG:-}" \
       AUTO_RESUBMIT=0 RESUBMIT_COUNT=0 SLURM_SUBMIT_DIR="$ROOT_DIR"

echo "Mode: $( (( LIMIT > 0 )) && echo "${LIMIT}-query sample" || echo "ALL queries")   judge: ${JUDGE_LABEL}   generator: ${GENERATOR_MODEL}   (local, ${SCRIPT})"
mkdir -p logs logs_local

FAILED=()
for ds in "$@"; do
    dataset_paths "$ds" || exit 1
    for f in "$CORPUS_FILE" "$QUERIES_FILE" "$QRELS_FILE"; do
        [[ -s "$f" ]] || { echo "ERROR: [$ds] missing $f"; exit 1; }
    done
    mapfile -t methods < <(methods_for "$ds")
    for i in "${!methods[@]}"; do
        m=${methods[$i]}
        if [[ -n "$METHODS" && ",${METHODS}," != *",${m},"* ]]; then continue; fi
        log="logs_local/${JOB_PREFIX}_${ds}_${m}.log"
        echo; echo "=== $(date)  ${ds} / ${m}  (log: ${log})"
        jid="local$(date +%s)"
        DATASET="$ds" SLURM_ARRAY_TASK_ID="$i" SLURM_JOB_ID="$jid" SLURM_ARRAY_JOB_ID="$jid" \
            SLURM_JOB_NAME="${JOB_PREFIX}_${ds}" \
            bash "$SCRIPT" 2>&1 | tee -a "$log"
        (( PIPESTATUS[0] == 0 )) || FAILED+=("${ds}/${m}")
    done
done
echo; echo "=== $(date)  finished, ${#FAILED[@]} failed: ${FAILED[*]:-}"
(( ${#FAILED[@]} == 0 ))
