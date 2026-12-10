#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

export EXP_RUN_ID="${EXP_RUN_ID:-llm-opd-switching-v1}"
export EXP_RUNS_DIR="${EXP_RUNS_DIR:-experiments/runs}"
export EXP_RUN_ROOT="$EXP_RUNS_DIR/$EXP_RUN_ID"
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export TOKENIZERS_PARALLELISM=false

CONDA_ENV_NAME="${LLM_OPD_ENV:-llm-opd}"
if [[ -n "${LLM_OPD_PYTHON:-}" ]]; then
    PY_BIN="$LLM_OPD_PYTHON"
elif [[ -x "$HOME/miniforge3/envs/$CONDA_ENV_NAME/bin/python" ]]; then
    PY_BIN="$HOME/miniforge3/envs/$CONDA_ENV_NAME/bin/python"
elif [[ -x "$HOME/miniconda3/envs/$CONDA_ENV_NAME/bin/python" ]]; then
    PY_BIN="$HOME/miniconda3/envs/$CONDA_ENV_NAME/bin/python"
else
    PY_BIN="$(command -v python3)"
fi

mkdir -p "$EXP_RUN_ROOT/logs"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

STAGE="${LLM_OPD_STAGE:-all}"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Starting LLM OPD Switching Run: $EXP_RUN_ID (stage=$STAGE)"
echo "Using Python: $PY_BIN"

if [[ "$STAGE" == "all" ]]; then
    # Run each GPU-owning stage in its own Python process so vLLM and CUDA
    # allocators are reclaimed cleanly by the OS between engines.
    for SUBSTAGE in warmstart_gen warmstart_sft warmstart_eval benchmark train plot; do
        echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] >>> Launching substage: $SUBSTAGE"
        "$PY_BIN" -m imitation.experiments.llm_opd.runner \
            --stage "$SUBSTAGE" \
            --run-id "$EXP_RUN_ID" \
            --runs-dir "$EXP_RUNS_DIR" \
            "$@"
    done
else
    "$PY_BIN" -m imitation.experiments.llm_opd.runner \
        --stage "$STAGE" \
        --run-id "$EXP_RUN_ID" \
        --runs-dir "$EXP_RUNS_DIR" \
        "$@"
fi

if [[ -d "$EXP_RUN_ROOT/plots" ]]; then
    "$PY_BIN" "$REPO_ROOT/experiments/publish_plot_view.py" \
        --source "$EXP_RUN_ROOT/plots" \
        --destination "$REPO_ROOT/experiments/.local/published-plots/$EXP_RUN_ID" \
        --refresh \
        --results-pdf
fi

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Finished LLM OPD Switching Run: $EXP_RUN_ID"
