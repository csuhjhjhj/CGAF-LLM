# CGAF-LLM

This repository contains the core implementation of the CGAF-LLM recommendation pipeline.
It is intended as a clean code release for readers who want to inspect, run, or extend the implementation.

The repository focuses on executable code and deployment instructions. Large local artifacts such as processed datasets, saved model checkpoints, API logs, cached predictions, and generated result files are intentionally excluded.

## Repository Layout

```text
.
|-- data/                       # Dataset placement instructions
|-- models/                     # GNN encoders, candidate generators, LLM ranker
|-- utils/                      # Evaluation, cost tracking, and analysis utilities
|-- config.py                   # Dataset, model, candidate, and LLM settings
|-- run_experiments.py          # Main command-line entry point
|-- prepare_movielens.py        # MovieLens preprocessing helper
|-- data_preprocessing.py       # Shared preprocessing utilities
|-- data_filter_5core.py        # Amazon Beauty 5-core filtering helper
|-- refilter_lastfm.py          # Last.fm filtering helper
|-- evaluate_cached_predictions.py
|-- requirements.txt
`-- DEPLOYMENT.md
```

## Installation

Create a Python environment and install the required packages:

```bash
pip install -r requirements.txt
```

The code uses PyTorch and PyTorch Geometric. If your machine needs a CUDA-specific PyTorch build, install the matching PyTorch packages first, then run the command above.

## Data Setup

Processed datasets should be placed at:

```text
data/<dataset>/processed_data.pkl
```

Supported dataset keys:

```text
ml100k
ml1m
lastfm
beauty
```

Each pickle file is expected to contain:

```text
train, valid, test, item_texts, num_users, num_items
```

See `data/README.md` for the expected format and preprocessing helper scripts.

## Environment Variables

For live LLM inference, keep API keys outside the repository:

```bash
export DEEPSEEK_API_KEY="your_key_here"
```

Windows PowerShell:

```powershell
$env:DEEPSEEK_API_KEY="your_key_here"
```

Optional path and runtime settings can also be configured with environment variables:

```bash
export CGAFLLM_LLM_MODEL="deepseek-chat"
export CGAFLLM_CANDIDATE_METHOD="gat"
export CGAFLLM_EXTENDED_DATA_DIR="/path/to/raw_data"
```

## Quick Smoke Test

After placing `data/ml100k/processed_data.pkl`, run a short CPU check without live API calls:

```bash
python run_experiments.py --datasets ml100k --experiments full_pipeline --num_samples 3 --gnn_epochs 1 --force_cpu
```

This verifies the data loader, GNN training path, candidate generation path, and local ranking flow.

## Running With Live LLM Calls

After setting `DEEPSEEK_API_KEY`, run:

```bash
python run_experiments.py --datasets ml100k --experiments full_pipeline --real_llm --num_samples 100 --candidate_method gat --num_candidates 30
```

Generated outputs are written under `results/` and `saved_models/`. These paths are ignored by Git so local experiments do not pollute the code release.

## Common Commands

Train and evaluate the graph-side candidate generators:

```bash
python run_experiments.py --datasets ml100k --experiments gnn_comparison --gnn_epochs 20
```

Run the full pipeline on multiple datasets:

```bash
python run_experiments.py --datasets ml100k ml1m lastfm beauty --experiments full_pipeline --real_llm
```

Evaluate cached prediction JSON files:

```bash
python evaluate_cached_predictions.py results/predictions_ml100k_example.json
```

## Notes for Deployment

- Keep `processed_data.pkl` and trained embeddings on the target machine or mounted storage.
- Use environment variables for API keys and model selection.
- For production-like usage, pretrain and save graph embeddings first, then reuse the saved files for online candidate generation.
- Keep `num_candidates`, `history_length`, and `num_samples` conservative when testing paid API backends.

## Citation

If you use this codebase in academic work, please cite the corresponding publication.
