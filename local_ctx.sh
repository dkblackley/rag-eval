#!/usr/bin/env bash
# Local (non-Slurm) context precision / recall pass, the same thing phase C of
# run_RAG.slurm does, for every config of one method of one dataset.
# Judge: qwen3:8b (thinking off) on the local Ollama service, entirely on the
# 16 GB GPU (JUDGE=llama3:70b for the old judge, split across GPU and RAM). Resumable: re-run the same command
# and it continues from the sidecar CSV.
#
#   ./local_ctx.sh fever coeus                 # 1000-query sample, all 3 configs
#   SMOKE=20 ./local_ctx.sh fever coeus        # 20 queries of the first config, no metadata
#
# Logs: logs_local/ctx_<dataset>_<method>.log (progress) and
#       logs_local/ctx_<dataset>_<method>_mem.log (RAM/swap/VRAM every 5 min).
set -uo pipefail

DS=${1:?dataset}; METHOD=${2:?method}
ROOT_DIR=$(cd "$(dirname "$0")" && pwd)
export DATASETS_ROOT=${DATASETS_ROOT:-/home/yelnat/Nextcloud/10TB-STHDD/datasets}
export CACHE_ROOT=${CACHE_ROOT:-$DATASETS_ROOT/.cache}
export JUDGE_BACKEND=ollama
LIMIT=${LIMIT:-1000}; SMOKE=${SMOKE:-0}
JUDGE=${JUDGE:-qwen3:8b}
PORT=11434
export LIMIT
export JUDGE_MODEL=$JUDGE
export JUDGE_LABEL="${JUDGE} (ollama, local RTX 5080)"
cd "$ROOT_DIR"
source common.sh            # dataset_paths, output_names, ctx_done, ...
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rag_eval
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1

mkdir -p logs_local "$CACHE_ROOT/rag_refs"
LOG=logs_local/ctx_${DS}_${METHOD}.log
MEMLOG=logs_local/ctx_${DS}_${METHOD}_mem.log
exec > >(tee -a "$LOG") 2>&1

systemctl is-active --quiet ollama || sudo systemctl start ollama
for _ in $(seq 1 30); do curl -sf http://127.0.0.1:$PORT/api/tags >/dev/null && break; sleep 1; done
ollama list | awk 'NR>1{print $1}' | grep -qx "$JUDGE" || ollama pull "$JUDGE" || exit 1

( while true; do
    echo "$(date '+%F %T')  $(free -m | awk '/Mem:/{printf "RAM used %d/%d MB", $3, $2} /Swap:/{printf "  swap %d MB", $3}')  VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    sleep 300
  done ) >> "$MEMLOG" &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

dataset_paths "$DS"
REF_QRELS=$(ref_qrels_for "$DS")
mapfile -t DIRS < <(configs_for "$DS" | awk -F'\t' -v m="$METHOD" '$1==m{print $2}' \
                    | sed "s#^/scratch/dblackle#${DATASETS_ROOT}#")
echo "=== $(date)  ${DS}/${METHOD}: ${#DIRS[@]} configs, judge ${JUDGE_LABEL}, limit ${LIMIT}, smoke ${SMOKE}"

FAILED=()
for dir in "${DIRS[@]}"; do
    output_names "$dir" "$METHOD" 10
    if ! config_done && [[ ! -s "$eval_csv" ]]; then echo "SKIP (no faithfulness CSV): $dir"; continue; fi
    if (( SMOKE == 0 )) && ctx_done; then echo "done: $dir"; continue; fi
    extra=(); (( SMOKE > 0 )) && extra=(--smoke "$SMOKE")
    echo "--- $(date)  $(basename "$dir")"
    SECONDS=0
    python3 ragas_context.py \
        --eval-csv "$eval_csv" --ctx-csv "$ctx_csv" \
        --corpus-file "$CORPUS_FILE" --queries-path "$QUERIES_FILE" \
        --qrels "$QRELS_FILE" --ref-qrels "$REF_QRELS" \
        --ref-cache "$CACHE_ROOT/rag_refs/${DS}_refdocs.jsonl" \
        --metadata "$metadata" --metadata-suffix "$metadata_suffix" \
        --done-marker "$ctx_done_marker" --all-done-marker "$ctx_all_done_marker" \
        --limit "$LIMIT" --timeout 3600 --max-workers ${JUDGE_WORKERS:-2} --eval-chunk 20 \
        --judge-backend ollama --judge-model "$JUDGE" --ollama-port $PORT \
        "${extra[@]}" || FAILED+=("$dir")
    echo "--- rc done in ${SECONDS}s  $(basename "$dir")"
    (( SMOKE > 0 )) && break
done
echo "=== $(date)  finished, ${#FAILED[@]} failed: ${FAILED[*]:-}"
