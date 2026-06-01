# Deployment Guide

This guide describes how to prepare and run the CGAF-LLM codebase in a clean environment.

## 1. Prepare Python

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Prepare Data

Place processed dataset files under:

```text
data/<dataset>/processed_data.pkl
```

Example:

```text
data/ml100k/processed_data.pkl
```

The pickle should contain `train`, `valid`, `test`, `item_texts`, `num_users`, and `num_items`.

## 3. Configure Secrets

Do not write API keys into source files. Set them in the shell:

```bash
export DEEPSEEK_API_KEY="your_key_here"
```

Windows PowerShell:

```powershell
$env:DEEPSEEK_API_KEY="your_key_here"
```

## 4. Run a Local Check

```bash
python run_experiments.py --datasets ml100k --experiments full_pipeline --num_samples 3 --gnn_epochs 1 --force_cpu
```

This command is suitable for checking that the environment and data format are correct.

## 5. Run With API Ranking

```bash
python run_experiments.py --datasets ml100k --experiments full_pipeline --real_llm --num_samples 100 --candidate_method gat --num_candidates 30
```

Generated files are written to `results/` and `saved_models/`. These directories are ignored by Git and can be safely kept local.
