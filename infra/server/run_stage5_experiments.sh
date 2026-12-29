#!/usr/bin/env bash
set -euo pipefail

# Stage 5 Gold-1000 full experiment runner (resumable):
#   1. Verify/generate leak-free 70/15/15 splits (583 posts, 5,724 claims, 34 holdout)
#   2. Fine-tune PhoBERT with 3 seeds
#   3. Fine-tune alternative Transformer (default: uitnlp/visobert; override via ALT_MODEL=FacebookAI/xlm-roberta-base)
#   4. Train TF-IDF + SVM and TF-IDF + LogReg baselines
#   5. Train Baseline B2 (whole-post PhoBERT on post_{train,dev,test}.jsonl)
#   6. Aggregate comparison table (mean ± std across seeds) and pick best PhoBERT seed strictly on dev
#   7. Export ONNX CPU bundles + smoke test inference on test.jsonl / post_test.jsonl
#
# Resume behavior:
#   - Completed runs/exports are skipped automatically.
#   - Set FORCE_RETRAIN=1 to re-run and overwrite existing checkpoints/bundles.

GPU_ID="${GPU_ID:-1}"
SEEDS="${SEEDS:-42 100 2026}"
PHOBERT_MODEL="${PHOBERT_MODEL:-vinai/phobert-base-v2}"
ALT_MODEL="${ALT_MODEL:-uitnlp/visobert}"
ALT_SEGMENTATION="${ALT_SEGMENTATION:-identity}"
SEGMENTER_DIR="${SEGMENTER_DIR:-/mnt/hdd2/trung/projects/new_users/Nghia/cache/vncorenlp}"
MODELS_DIR="${MODELS_DIR:-/mnt/hdd2/trung/projects/new_users/Nghia/models}"
SPLIT_DIR="${SPLIT_DIR:-data/gold_1000/splits_70_15_15}"
CKPT_ROOT="${CKPT_ROOT:-ai/checkpoints/gold1000_stage5}"
BUNDLE_VERSION="${BUNDLE_VERSION:-v1.0.0}"
TIER_A_BUNDLE="${TIER_A_BUNDLE:-${MODELS_DIR}/phobert-tier-a-${BUNDLE_VERSION}}"
B2_BUNDLE="${B2_BUNDLE:-${MODELS_DIR}/post-phobert-b2-${BUNDLE_VERSION}}"
EPOCHS="${EPOCHS:-6}"
TARGET_RECALL="${TARGET_RECALL:-0.95}"
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"

export CUDA_VISIBLE_DEVICES="$GPU_ID"

# Auto-configure JAVA_HOME / JVM_PATH for py_vncorenlp if conda openjdk is present
if [[ -z "${JAVA_HOME:-}" && -n "${CONDA_PREFIX:-}" && -f "${CONDA_PREFIX}/lib/server/libjvm.so" ]]; then
  export JAVA_HOME="$CONDA_PREFIX"
  export JVM_PATH="${CONDA_PREFIX}/lib/server/libjvm.so"
elif [[ -z "${JVM_PATH:-}" && -n "${JAVA_HOME:-}" && -f "${JAVA_HOME}/lib/server/libjvm.so" ]]; then
  export JVM_PATH="${JAVA_HOME}/lib/server/libjvm.so"
fi

is_transformer_done() {
  local dir="$1"
  [[ "$FORCE_RETRAIN" != "1" && -f "${dir}/calibration_report.json" && -f "${dir}/best_model/config.json" ]]
}

is_tfidf_done() {
  local dir="$1"
  [[ "$FORCE_RETRAIN" != "1" && -f "${dir}/calibration_report.json" && -f "${dir}/model.joblib" ]]
}

is_onnx_done() {
  local dir="$1"
  [[ "$FORCE_RETRAIN" != "1" && -f "${dir}/tier_a_config.json" && -f "${dir}/model.onnx" ]]
}

echo "=== [1/7] Checking Gold-1000 splits in ${SPLIT_DIR} ==="
if [[ ! -f "${SPLIT_DIR}/train.jsonl" || ! -f "${SPLIT_DIR}/post_train.jsonl" ]]; then
  python dataset/scripts/split_claims_70_15_15.py \
    --input data/gold_1000/gold_labeled.csv \
    --out-dir "${SPLIT_DIR}" \
    --holdout-shared \
    --holdout-split-ids data/pilot_100/splits_70_15_15/split_ids.json \
    --posts-jsonl data/gold_1000/gold_1000.jsonl
else
  echo "[SKIP] Found existing splits in ${SPLIT_DIR}."
fi

echo "=== [2/7] Fine-tuning PhoBERT (${PHOBERT_MODEL}) across seeds: ${SEEDS} ==="
PHOBERT_DIRS=()
for seed in ${SEEDS}; do
  out_dir="${CKPT_ROOT}/phobert_seed${seed}"
  PHOBERT_DIRS+=("${out_dir}")
  if is_transformer_done "${out_dir}"; then
    echo "[SKIP] PhoBERT seed ${seed} already completed: ${out_dir}"
    continue
  fi
  python -m ai.stage5.train_tier_a \
    --train "${SPLIT_DIR}/train.jsonl" \
    --dev "${SPLIT_DIR}/dev.jsonl" \
    --test "${SPLIT_DIR}/test.jsonl" \
    --out-dir "${out_dir}" \
    --model-name "${PHOBERT_MODEL}" \
    --segmentation vncorenlp \
    --segmenter-dir "${SEGMENTER_DIR}" \
    --max-length 192 \
    --epochs "${EPOCHS}" \
    --batch-size 16 \
    --target-recall "${TARGET_RECALL}" \
    --seed "${seed}" \
    --fp16
done

echo "=== [3/7] Fine-tuning alternative Transformer (${ALT_MODEL}, seg=${ALT_SEGMENTATION}) ==="
ALT_SLUG="$(echo "${ALT_MODEL}" | tr '/:' '__')"
ALT_DIR="${CKPT_ROOT}/alt_${ALT_SLUG}_seed42"
if is_transformer_done "${ALT_DIR}"; then
  echo "[SKIP] Alternative model (${ALT_MODEL}) already completed: ${ALT_DIR}"
else
  python -m ai.stage5.train_tier_a \
    --train "${SPLIT_DIR}/train.jsonl" \
    --dev "${SPLIT_DIR}/dev.jsonl" \
    --test "${SPLIT_DIR}/test.jsonl" \
    --out-dir "${ALT_DIR}" \
    --model-name "${ALT_MODEL}" \
    --segmentation "${ALT_SEGMENTATION}" \
    --segmenter-dir "${SEGMENTER_DIR}" \
    --max-length 192 \
    --epochs "${EPOCHS}" \
    --batch-size 16 \
    --target-recall "${TARGET_RECALL}" \
    --seed 42 \
    --fp16
fi

echo "=== [4/7] Training TF-IDF + SVM & TF-IDF + LogReg baselines ==="
SVM_DIR="${CKPT_ROOT}/tfidf_svm"
LR_DIR="${CKPT_ROOT}/tfidf_logreg"
if is_tfidf_done "${SVM_DIR}"; then
  echo "[SKIP] TF-IDF + SVM already completed: ${SVM_DIR}"
else
  python -m ai.stage5.train_tfidf \
    --train "${SPLIT_DIR}/train.jsonl" \
    --dev "${SPLIT_DIR}/dev.jsonl" \
    --test "${SPLIT_DIR}/test.jsonl" \
    --out-dir "${SVM_DIR}" \
    --classifier svm \
    --target-recall "${TARGET_RECALL}" \
    --seed 42
fi

if is_tfidf_done "${LR_DIR}"; then
  echo "[SKIP] TF-IDF + LogReg already completed: ${LR_DIR}"
else
  python -m ai.stage5.train_tfidf \
    --train "${SPLIT_DIR}/train.jsonl" \
    --dev "${SPLIT_DIR}/dev.jsonl" \
    --test "${SPLIT_DIR}/test.jsonl" \
    --out-dir "${LR_DIR}" \
    --classifier logreg \
    --target-recall "${TARGET_RECALL}" \
    --seed 42
fi

echo "=== [5/7] Training Baseline B2 (whole-post PhoBERT) ==="
B2_DIR="${CKPT_ROOT}/post_phobert_b2_seed42"
if is_transformer_done "${B2_DIR}"; then
  echo "[SKIP] Baseline B2 (post_phobert) already completed: ${B2_DIR}"
else
  python -m ai.stage5.train_tier_a \
    --train "${SPLIT_DIR}/post_train.jsonl" \
    --dev "${SPLIT_DIR}/post_dev.jsonl" \
    --test "${SPLIT_DIR}/post_test.jsonl" \
    --out-dir "${B2_DIR}" \
    --model-name "${PHOBERT_MODEL}" \
    --segmentation vncorenlp \
    --segmenter-dir "${SEGMENTER_DIR}" \
    --max-length 256 \
    --epochs "${EPOCHS}" \
    --batch-size 8 \
    --grad-accum 2 \
    --target-recall "${TARGET_RECALL}" \
    --seed 42 \
    --fp16
fi

echo "=== [6/7] Building multi-model comparison report ==="
PHOBERT_CSV="$(IFS=,; echo "${PHOBERT_DIRS[*]}")"
BEST_PATH_FILE="${CKPT_ROOT}/best_phobert_dir.txt"
python -m ai.stage5.compare_tier_a \
  --group "phobert_3seed=${PHOBERT_CSV}" \
          "alt_${ALT_SLUG}=${ALT_DIR}" \
          "tfidf_svm=${SVM_DIR}" \
          "tfidf_logreg=${LR_DIR}" \
          "post_phobert_b2=${B2_DIR}" \
  --select-best-group phobert_3seed \
  --write-best-path "${BEST_PATH_FILE}" \
  --out-dir "${CKPT_ROOT}/comparison"

cat "${CKPT_ROOT}/comparison/tier_a_comparison.md"

BEST_PHOBERT_DIR="$(tr -d '\r\n' < "${BEST_PATH_FILE}")"
echo "Selected best PhoBERT checkpoint (on dev): ${BEST_PHOBERT_DIR}"

echo "=== [7/7] Exporting ONNX CPU bundles and running inference smoke tests ==="

if is_onnx_done "${TIER_A_BUNDLE}"; then
  echo "[SKIP] ONNX bundle already exported: ${TIER_A_BUNDLE}"
else
  python -m ai.stage5.export_onnx \
    --checkpoint-dir "${BEST_PHOBERT_DIR}" \
    --bundle-dir "${TIER_A_BUNDLE}" \
    --segmenter-dir "${SEGMENTER_DIR}" \
    --version "phobert-tier-a-${BUNDLE_VERSION}"
fi

python -m ai.stage5.inference \
  --bundle "${TIER_A_BUNDLE}" \
  --input-jsonl "${SPLIT_DIR}/test.jsonl"

if is_onnx_done "${B2_BUNDLE}"; then
  echo "[SKIP] ONNX bundle already exported: ${B2_BUNDLE}"
else
  python -m ai.stage5.export_onnx \
    --checkpoint-dir "${B2_DIR}" \
    --bundle-dir "${B2_BUNDLE}" \
    --segmenter-dir "${SEGMENTER_DIR}" \
    --version "post-phobert-b2-${BUNDLE_VERSION}"
fi

python -m ai.stage5.inference \
  --bundle "${B2_BUNDLE}" \
  --input-jsonl "${SPLIT_DIR}/post_test.jsonl"

echo "=== DONE ==="
echo "Comparison table: ${CKPT_ROOT}/comparison/tier_a_comparison.md"
echo "Tier-A bundle:    ${TIER_A_BUNDLE}"
echo "B2 bundle:        ${B2_BUNDLE}"
