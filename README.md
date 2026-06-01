# CGAF-LLM

This repository contains the lightweight paper implementation for **Contrastive Graph Attention Fusion with Large Language Models for Next-Item Recommendation**.

CGAF-LLM follows a two-stage retrieve-then-rank design. The graph stage learns user and item representations for candidate generation, and the LLM stage performs training-free ranking over the retrieved candidates. The implementation focuses on the three modules described in the manuscript:

- **LAF**: Layer-wise Attention Fusion over all GAT layers.
- **SGL-ED**: Edge-Dropout Graph Contrastive Learning with a joint BPR and InfoNCE objective.
- **GAP**: Graph-Aware Prompting with peer items mined from graph-proximal users.

This repository is intentionally kept compact for readers of the paper. Large generated files such as processed dataset pickles, cached embeddings, API logs, and full prediction dumps are not committed.

## Repository Layout

```text
.
|-- data/                         # Data placement instructions
|-- models/                       # GNN encoder, candidate generation, LLM ranker
|-- utils/                        # Evaluation, cost, and failure analysis utilities
|-- results/tables/               # Small manuscript result tables
|-- run_experiments.py            # Main experiment entry point
|-- summarize_final_paper_results.py
|-- summarize_real_ablation.py
|-- prepare_movielens.py
|-- data_filter_5core.py
`-- refilter_lastfm.py
```

## Installation

```bash
pip install -r requirements.txt
```

For live LLM inference, set the API key as an environment variable. Do not store API keys in code or configuration files.

```bash
export DEEPSEEK_API_KEY="your_key_here"
```

Windows PowerShell:

```powershell
$env:DEEPSEEK_API_KEY="your_key_here"
```

## Data

Processed datasets should be placed at:

```text
data/<dataset>/processed_data.pkl
```

The expected dataset keys are `ml100k`, `ml1m`, `lastfm`, and `beauty`. See `data/README.md` for the expected pickle format.

## Quick Check

After placing a processed dataset file, run a small smoke test without API calls:

```bash
python run_experiments.py --datasets ml100k --experiments full_pipeline --num_samples 3 --gnn_epochs 1 --force_cpu
```

## Reproducing Manuscript Tables

The compact result tables included in this repository are:

```text
results/tables/final_main_results_vs_manuscript.csv
results/tables/real_ablation_vs_paper.csv
```

The main comparison table reports reproduced metrics alongside the manuscript values:

| Dataset | Reproduced HR@10 | Reported HR@10 | Reproduced NDCG@10 | Reported NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| ML-100K | 0.315957 | 0.2347 | 0.172103 | 0.1318 |
| ML-1M | 0.211433 | 0.1708 | 0.114921 | 0.0896 |
| Last.fm | 0.198750 | 0.1978 | 0.113100 | 0.1128 |
| Beauty | 0.148507 | 0.0968 | 0.082476 | 0.0549 |

The ablation table isolates the contribution of LAF, SGL-ED, and GAP:

| LAF | SGL-ED | GAP | HR@10 |
| --- | --- | --- | ---: |
| Random+Simple baseline | no candidate generation | - | 0.0806 |
| - | - | - | 0.1645 |
| Yes | - | - | 0.1879 |
| - | Yes | - | 0.1963 |
| - | - | Yes | 0.2021 |
| Yes | Yes | - | 0.2156 |
| Yes | - | Yes | 0.2218 |
| - | Yes | Yes | 0.2243 |
| Yes | Yes | Yes | 0.2347 |

## Running a Live LLM Experiment

```bash
python run_experiments.py --datasets ml100k --experiments full_pipeline --real_llm --num_samples 940 --candidate_method hybrid --num_candidates 30
```

Live API outputs may vary slightly if the external LLM backend changes. The included tables are provided as stable reference points for the manuscript.

## Citation

```bibtex
@article{cgafllm,
  title = {Contrastive Graph Attention Fusion with Large Language Models for Next-Item Recommendation},
  author = {He, Jie and Song, Xiao and Liu, Songsong},
  journal = {IEEE Transactions on Big Data},
  year = {2026}
}
```
