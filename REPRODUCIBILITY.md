# Reproducibility Notes

This repository contains the core CGAF-LLM implementation and compact manuscript tables.

## Environment

```bash
pip install -r requirements.txt
```

## Data Placement

Place processed dataset files at:

```text
data/<dataset>/processed_data.pkl
```

The expected keys are `ml100k`, `ml1m`, `lastfm`, and `beauty`.

## Smoke Test

```bash
python run_experiments.py --datasets ml100k --experiments full_pipeline --num_samples 3 --gnn_epochs 1 --force_cpu
```

## Live LLM Run

Set the API key outside the repository:

```bash
export DEEPSEEK_API_KEY="your_key_here"
```

Then run:

```bash
python run_experiments.py --datasets ml100k --experiments full_pipeline --real_llm --num_samples 940 --candidate_method hybrid --num_candidates 30
```

External LLM services may change over time, so live outputs can differ slightly from cached manuscript-reference tables.
