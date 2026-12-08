#!/usr/bin/env bash
# Single-GPU / Dual-GPU A40 runner for FRMA-KD experiments.
# Usage:
#   bash run_a40.sh smoke 0          # Fast end-to-end validation on imdb_adg (~15-20 min)
#   bash run_a40.sh main 0           # Full 8-dataset matrix on GPU 0
#   bash run_a40.sh ablation 0       # Ablation study on imdb_adg & algo_mix
#   bash run_a40.sh benchmark 0      # Inference latency / throughput / VRAM benchmark
set -euo pipefail

cd "$(dirname "$0")"
PHASE="${1:-smoke}"
GPU="${2:-0}"
PYTHON="${PYTHON_BIN:-python3}"

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false

mkdir -p outputs/logs

run_cmd() {
  local name="$1"
  shift
  echo ">>> [$(date '+%H:%M:%S')] Running: $name"
  "$@" 2>&1 | tee "outputs/logs/${name}.log"
}

if [[ "$PHASE" == "smoke" ]]; then
  DS="imdb_adg"
  run_cmd "smoke_teacher_${DS}" "$PYTHON" -u scripts/train_teacher.py --dataset "$DS" --seed 42
  run_cmd "smoke_sft_${DS}"     "$PYTHON" -u scripts/train_student.py --dataset "$DS" --student-size 06b --mode sft --seed 42
  run_cmd "smoke_vkd_${DS}"     "$PYTHON" -u scripts/train_student.py --dataset "$DS" --student-size 06b --mode vanilla_kd --seed 42
  run_cmd "smoke_frma_${DS}"    "$PYTHON" -u scripts/train_student.py --dataset "$DS" --student-size 06b --mode frma_kd --seed 42
  "$PYTHON" scripts/make_figures.py

elif [[ "$PHASE" == "main" ]]; then
  DATASETS=(movie_ac news_ac twitter_ac imdb_ac imdb_hc5 imdb_adg corpus_mix algo_mix)
  for DS in "${DATASETS[@]}"; do
    run_cmd "fcn_${DS}"          "$PYTHON" -u scripts/train_baselines.py --method fcn --dataset "$DS" --seed 42
    run_cmd "zou_${DS}"          "$PYTHON" -u scripts/train_baselines.py --method zou --dataset "$DS" --seed 42
    run_cmd "teacher_${DS}"      "$PYTHON" -u scripts/train_teacher.py --dataset "$DS" --seed 42
    run_cmd "sft_06b_${DS}"      "$PYTHON" -u scripts/train_student.py --dataset "$DS" --student-size 06b --mode sft --seed 42
    run_cmd "vkd_06b_${DS}"      "$PYTHON" -u scripts/train_student.py --dataset "$DS" --student-size 06b --mode vanilla_kd --seed 42
    run_cmd "frma_06b_${DS}"     "$PYTHON" -u scripts/train_student.py --dataset "$DS" --student-size 06b --mode frma_kd --seed 42
    run_cmd "frma_17b_${DS}"     "$PYTHON" -u scripts/train_student.py --dataset "$DS" --student-size 17b --mode frma_kd --seed 42
  done
  "$PYTHON" scripts/make_figures.py

elif [[ "$PHASE" == "ablation" ]]; then
  for DS in imdb_adg algo_mix; do
    for MODE in ma_kd fa_kd ra_kd; do
      run_cmd "abl_${MODE}_${DS}" "$PYTHON" -u scripts/train_student.py --dataset "$DS" --student-size 06b --mode "$MODE" --seed 42
    done
    # Temperature sweep on imdb_adg
    if [[ "$DS" == "imdb_adg" ]]; then
      for T in 1.0 4.0 6.0; do
        run_cmd "abl_T${T}_${DS}" "$PYTHON" -u scripts/train_student.py --dataset "$DS" --student-size 06b --mode frma_kd --temperature "$T" --run-name "abl_T${T}_${DS}_s42" --seed 42
      done
    fi
  done
  "$PYTHON" scripts/make_figures.py

elif [[ "$PHASE" == "benchmark" ]]; then
  run_cmd "benchmark_speed" "$PYTHON" -u scripts/benchmark_speed.py --seq-len 64

else
  echo "Unknown phase: $PHASE (use smoke|main|ablation|benchmark)" >&2
  exit 2
fi
