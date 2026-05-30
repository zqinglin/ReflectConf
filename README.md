# Reflective Confidence

This repository contains the release version of our reflective-confidence reasoning pipeline and the patched `vLLM` runtime it depends on.

## Repository Layout

- `src/main.py`: main evaluation entrypoint
- `data/`: public benchmark files included with this release
- `scripts/`: install, server startup, smoke test, and benchmark helpers
- `third_party/vllm/`: vendored vLLM with our confidence-aware early-stop modifications

## Setup

```bash
cd /home/jusheng/zqinglin/Deepconf/github-code
bash scripts/install.sh
```

This code also depends on `dynasor`. Install the version used in your environment before running the evaluation.

If you have the local checkout at `../Dynasor`, the install script will use it automatically in editable mode. Otherwise it falls back to `pip install dynasor`.

## Start the Patched vLLM Servers

Start DeepConf serving on port `8000`:

```bash
bash scripts/start_deepconf_server.sh
```

Start Reflection serving on port `8002` in a second terminal:

```bash
bash scripts/start_reflection_server.sh
```

Override model paths if needed:

```bash
export DEEPCONF_MODEL_PATH=Qwen/Qwen3-8B
export REFLECTION_MODEL_PATH=Qwen/Qwen3-8B
```

## Run Evaluation

Smoke test:

```bash
bash scripts/run_smoke.sh
```

Full benchmark:

```bash
bash scripts/run_benchmark.sh
```

Common overrides:

```bash
export DATASET_FILE=/absolute/path/to/aime25.jsonl
export OUTPUT_DIR=/absolute/path/to/output_dir
export QUESTION_ID=0
export MAX_WORKERS=8
```

To point the install script at a specific local Dynasor checkout:

```bash
export DYNASOR_PATH=/absolute/path/to/Dynasor
```

## Patched vLLM Notes

The vendored `vLLM` under `third_party/vllm/` includes local modifications for confidence tracking and reflective stopping. At minimum, the following files differ from upstream:

- `vllm/v1/engine/logprobs.py`
- `vllm/v1/engine/output_processor.py`

To maximize reproducibility, use the vendored version in this repository instead of installing a separate upstream `vllm`.
