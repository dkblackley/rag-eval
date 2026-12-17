#!/bin/bash -l
#SBATCH --job-name=RAGCTX
#SBATCH --partition=contrib-gpuq       # one partition only: Hopper rejects multi-partition submits; run_me.sh passes --partition=$PARTITION
#SBATCH --requeue                    # contrib-gpuq jobs can be preempted; requeue and resume from checkpoints
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Ragas context precision / context recall (ragas_context.py) for ALL configs of
# ONE method of ONE dataset, re-scoring the rows RAG.py already wrote (no
# generation, no Ollama generator). Don't sbatch this directly; use
#   CTX=1 ./run_me.sh <dataset ...>
#
# Only configs whose faithfulness run is done (RAG.py done marker) are scored.
# Checkpointed chunk by chunk to rag_ctx_<method>_k10.csv; ~15 min before the
# time limit ragas_context.py exits 75 and this script resubmits itself.
#
# Env (set by run_me.sh):
#   DATASET, LIMIT (1000 = sample, 0 = all), JUDGE_BACKEND=vllm | ollama
#   JUDGE_WORKERS=32  concurrent Ragas jobs (same as run_RAG.slurm)
#   SMOKE=N           score only the first N queries of the first config, then stop
#   FORCE=1, RAG_TAG, AUTO_RESUBMIT, MAX_RESUBMITS, RESUBMIT_COUNT, JOB_TIME

set -euo pipefail
ROOT_DIR="$SLURM_SUBMIT_DIR"
cd "$ROOT_DIR"
# Many short requests: let vLLM batch more of them than the faithfulness run.
export VLLM_MAX_SEQS="${VLLM_MAX_SEQS:-32}"
source "${ROOT_DIR}/common.sh"
mkdir -p "${ROOT_DIR}/logs"

: "${DATASET:?DATASET must be set (use CTX=1 run_me.sh)}"
LIMIT="${LIMIT:-1000}"
if [[ "$JUDGE_BACKEND" == vllm ]]; then
    JUDGE_WORKERS="${JUDGE_WORKERS:-32}"; EVAL_CHUNK="${EVAL_CHUNK:-200}"
else
    JUDGE_WORKERS="${JUDGE_WORKERS:-4}";  EVAL_CHUNK="${EVAL_CHUNK:-50}"
fi
SMOKE="${SMOKE:-0}"
FORCE="${FORCE:-0}"
AUTO_RESUBMIT="${AUTO_RESUBMIT:-1}"
RESUBMIT_COUNT="${RESUBMIT_COUNT:-0}"
MAX_RESUBMITS="${MAX_RESUBMITS:-10}"
JOB_TIME="${JOB_TIME:-0-12:00:00}"
TIMEOUT="${TIMEOUT:-900}"
MIN_START_SECS="${MIN_START_SECS:-1800}"
K_VAL=10
export LIMIT

task_id=$SLURM_ARRAY_TASK_ID
mapfile -t METHODS < <(methods_for "$DATASET")
if (( task_id >= ${#METHODS[@]} )); then
    echo "ERROR: task ${task_id} out of range; ${DATASET} has methods: ${METHODS[*]}"
    exit 1
fi
METHOD="${METHODS[$task_id]}"
mapfile -t DIRS < <(configs_for "$DATASET" | awk -F'\t' -v m="$METHOD" '$1 == m { print $2 }')

dataset_paths "$DATASET"
REF_QRELS=$(ref_qrels_for "$DATASET")
for f in "$CORPUS_FILE" "$QUERIES_FILE" "$QRELS_FILE" "$REF_QRELS"; do
    [[ -s "$f" ]] || { echo "ERROR: missing $f"; exit 1; }
done
# Fail now, before any work, if the vLLM judge cannot start.
if [[ "$JUDGE_BACKEND" == vllm ]] && ! vllm_kernels_ok; then
    echo "ERROR: vLLM kernels do not load (see above); run run_setup.slurm (./run_me.sh without SKIP_SETUP=1)"
    exit 1
fi
REF_CACHE="${CACHE_ROOT}/rag_refs/${DATASET}_refdocs.jsonl"

echo "========================================"
echo "Context precision/recall: ${DATASET} / ${METHOD}  (task ${task_id}, resubmit #${RESUBMIT_COUNT})"
echo "Queries:        $( (( LIMIT > 0 )) && echo "seeded sample of ${LIMIT}" || echo "ALL judged queries")$( (( SMOKE > 0 )) && echo "  SMOKE TEST: first ${SMOKE} only")"
echo "Judge:          ${JUDGE_LABEL} (${JUDGE_WORKERS} parallel)"
echo "Recall ref:     qrels-relevant passages (${REF_QRELS})"
echo "Node:           ${HOSTNAME}   GPU: ${CUDA_VISIBLE_DEVICES:-?}"
echo "========================================"

TODO=()
for dir in "${DIRS[@]}"; do
    output_names "$dir" "$METHOD" "$K_VAL"
    if ! config_done; then
        echo "waiting (faithfulness not done yet): $dir"
    elif (( SMOKE == 0 )) && ctx_done && [[ "$FORCE" != 1 ]]; then
        echo "done: $dir"
    else
        TODO+=("$dir")
    fi
done
if (( SMOKE > 0 && ${#TODO[@]} > 0 )); then TODO=("${TODO[0]}"); fi
if (( ${#TODO[@]} == 0 )); then
    echo "Nothing to do for ${DATASET}/${METHOD}."
    exit 0
fi
echo "To do: ${#TODO[@]} config(s)"

activate_env
SITE_PACKAGES=$CONDA_PREFIX/lib/python3.10/site-packages
NCCL_LIB=$(find "$SITE_PACKAGES" -name "libnccl.so.2*" 2>/dev/null | head -n 1 || true)
if [[ -n "$NCCL_LIB" && -f "$NCCL_LIB" ]]; then
    export LD_PRELOAD=$NCCL_LIB
fi
export NVIDIA_DIR=$SITE_PACKAGES/nvidia
export LD_LIBRARY_PATH=$NVIDIA_DIR/nccl/lib:$NVIDIA_DIR/cublas/lib:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export OLLAMA_KEEP_ALIVE=-1

trap 'stop_vllm; stop_ollama' EXIT

END_TIME="${SLURM_JOB_END_TIME:-}"
if [[ -z "$END_TIME" ]]; then
    end_str=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null | head -n 1 || true)
    END_TIME=0
    if [[ "$end_str" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T ]]; then
        END_TIME=$(date -d "$end_str" +%s 2>/dev/null || echo 0)
    fi
fi
if (( END_TIME > 0 && END_TIME < $(date +%s) + 1800 )); then
    echo "WARNING: computed job end ${END_TIME} is <30 min away; ignoring it."
    END_TIME=0
fi
echo "Job ends at:    $( (( END_TIME > 0 )) && date -d "@$END_TIME" || echo unknown)"
# Resubmit with this job's actual limit, so a `scontrol update TimeLimit=...` on a
# pending job carries over to its resubmissions (JOB_TIME is fixed at submit time).
lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -n 1 || true)
if [[ "$lim" =~ ^([0-9]+-)?[0-9]{1,2}(:[0-9]{2}){1,2}$ ]]; then JOB_TIME="$lim"; fi
# Never resubmit for less than MIN_RESUBMIT_TIME (default 6 h), so chains started
# with a shorter limit move up to it on their next link.
slurm_secs() {   # [D-]HH:MM:SS | MM:SS -> seconds
    local t="$1" d=0 h=0 m=0 s=0
    [[ "$t" == *-* ]] && { d="${t%%-*}"; t="${t#*-}"; }
    IFS=: read -r -a p <<< "$t"
    if (( ${#p[@]} == 3 )); then h=${p[0]}; m=${p[1]}; s=${p[2]}; else m=${p[0]}; s=${p[1]:-0}; fi
    echo $(( 10#$d*86400 + 10#$h*3600 + 10#$m*60 + 10#$s ))
}
MIN_RESUBMIT_TIME="${MIN_RESUBMIT_TIME:-0-06:00:00}"
if (( $(slurm_secs "$JOB_TIME") < $(slurm_secs "$MIN_RESUBMIT_TIME") )); then JOB_TIME="$MIN_RESUBMIT_TIME"; fi
time_left() {
    if (( END_TIME > 0 )); then echo $(( END_TIME - $(date +%s) )); else echo 999999; fi
}

progress_sig() {
    local sig="" d
    for d in "${TODO[@]}"; do
        output_names "$d" "$METHOD" "$K_VAL"
        sig+="$(stat -c %s "$ctx_csv" 2>/dev/null || echo 0);"
    done
    echo "$sig"
}

SECONDS=0
if [[ "$JUDGE_BACKEND" == vllm ]]; then
    start_vllm "${ROOT_DIR}/logs/vllm_ctx_${DATASET}_${METHOD}_${SLURM_JOB_ID}.log"
    echo "vLLM ready after ${SECONDS}s"
    judge_flags=(--judge-backend openai --judge-base-url "$JUDGE_BASE_URL" --judge-model "$JUDGE_MODEL" --judge-stop-token-ids "$JUDGE_STOP_TOKEN_IDS")
else
    start_ollama "${ROOT_DIR}/logs/ollama_ctx_${DATASET}_${METHOD}_${SLURM_JOB_ID}.log"
    model_present "$JUDGE_MODEL" || { echo "ERROR: ${JUDGE_MODEL} missing; run run_setup.slurm"; exit 1; }
    judge_flags=(--judge-backend ollama --judge-model "$JUDGE_MODEL" --ollama-port "$OLLAMA_PORT")
fi

before=$(progress_sig)
INCOMPLETE=0
FAILED=()
for dir in "${TODO[@]}"; do
    if (( $(time_left) < MIN_START_SECS )); then INCOMPLETE=1; break; fi
    output_names "$dir" "$METHOD" "$K_VAL"
    flags=("${judge_flags[@]}")
    if (( SMOKE > 0 )); then flags+=(--smoke "$SMOKE")
    elif [[ "$FORCE" == 1 ]]; then flags+=(--restart); fi
    echo "===== $(date)  job ${SLURM_JOB_ID}  ctx  resubmit #${RESUBMIT_COUNT} =====" >> "${dir}/rag_ctx.out"
    SECONDS=0
    rc=0
    python3 "${ROOT_DIR}/ragas_context.py" \
        --eval-csv "$eval_csv" \
        --ctx-csv "$ctx_csv" \
        --corpus-file "$CORPUS_FILE" \
        --queries-path "$QUERIES_FILE" \
        --qrels "$QRELS_FILE" \
        --ref-qrels "$REF_QRELS" \
        --ref-cache "$REF_CACHE" \
        --metadata "$metadata" \
        --metadata-suffix "$metadata_suffix" \
        --done-marker "$ctx_done_marker" \
        --all-done-marker "$ctx_all_done_marker" \
        --limit "$LIMIT" \
        --timeout "$TIMEOUT" \
        --max-workers "$JUDGE_WORKERS" \
        --eval-chunk "$EVAL_CHUNK" \
        --deadline "$END_TIME" \
        "${flags[@]}" \
        >> "${dir}/rag_ctx.out" 2>> "${dir}/rag_ctx.err" || rc=$?
    echo "  [ctx] rc=${rc} ${SECONDS}s  $(basename "$dir")"
    if (( SMOKE > 0 )); then
        echo "--- smoke result (${dir}/rag_ctx.out) ---"
        grep -E "^(Estimate|  context_|  total|SMOKE|Per-query)" "${dir}/rag_ctx.out" | tail -8
    fi
    case $rc in
        0)  ;;
        75) INCOMPLETE=1; break ;;
        *)  FAILED+=("$dir") ;;
    esac
done
stop_vllm
stop_ollama
trap - EXIT
after=$(progress_sig)

if (( ${#FAILED[@]} > 0 )); then
    echo "FAILED configs (see their rag_ctx.err):"; printf '  %s\n' "${FAILED[@]}"
fi
if (( SMOKE > 0 )); then
    (( ${#FAILED[@]} == 0 )) || exit 1
    exit 0
fi

if (( INCOMPLETE )); then
    if [[ "$AUTO_RESUBMIT" != 1 ]]; then
        echo "Out of time; re-run CTX=1 ./run_me.sh to continue."
    elif [[ "$before" == "$after" ]]; then
        echo "ERROR: out of time without any progress; not resubmitting."
        exit 1
    elif (( RESUBMIT_COUNT >= MAX_RESUBMITS )); then
        echo "Reached MAX_RESUBMITS=${MAX_RESUBMITS}; re-run CTX=1 ./run_me.sh to continue."
    else
        if new_id=$(env -u LD_PRELOAD sbatch --parsable \
                --job-name="$SLURM_JOB_NAME" --array="$task_id" --time="$JOB_TIME" --partition="${SLURM_JOB_PARTITION:-${PARTITION:-contrib-gpuq}}" \
                --export="ALL,DATASET=${DATASET},LIMIT=${LIMIT},JUDGE_BACKEND=${JUDGE_BACKEND},JOB_TIME=${JOB_TIME},AUTO_RESUBMIT=1,MAX_RESUBMITS=${MAX_RESUBMITS},RESUBMIT_COUNT=$((RESUBMIT_COUNT + 1)),FORCE=0,SMOKE=0,RAG_TAG=${RAG_TAG:-}" \
                "${ROOT_DIR}/run_ctx.slurm"); then
            echo "Out of time; resubmitted as job ${new_id}."
        else
            echo "Out of time; resubmission refused (submit limit?). Re-run CTX=1 ./run_me.sh later; checkpoints are kept."
        fi
    fi
    exit 0
fi

(( ${#FAILED[@]} == 0 )) || exit 1
echo "All ${DATASET}/${METHOD} context precision/recall configs complete."
