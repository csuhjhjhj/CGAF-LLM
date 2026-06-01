"""
Generate paper-ready tables and figures for GAF-ZSRec.

This script is intentionally offline and deterministic. It exports the numeric
results reported in the manuscript to CSV files and regenerates the matching
figures under results/figures.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
TABLE_DIR = os.path.join(RESULTS_DIR, "tables")
FIGURE_DIR = os.path.join(RESULTS_DIR, "figures")


DATASETS = ["ML-100K", "ML-1M", "Last.fm", "Beauty"]


def ensure_dirs():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)


def save_table(df, name):
    path = os.path.join(TABLE_DIR, f"{name}.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved table: {path}")


def save_figure(fig, name):
    png = os.path.join(FIGURE_DIR, f"{name}.png")
    pdf = os.path.join(FIGURE_DIR, f"{name}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {png}")
    print(f"Saved figure: {pdf}")


def plot_grouped_metric(df, category_col, metric_col, title, ylabel, name):
    pivot = df.pivot(index=category_col, columns="Dataset", values=metric_col)
    x = np.arange(len(pivot.index))
    width = 0.18
    colors = ["#3b6fb6", "#d97941", "#4d9a57", "#a14f9a"]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for idx, dataset in enumerate(DATASETS):
        if dataset not in pivot:
            continue
        ax.bar(
            x + (idx - 1.5) * width,
            pivot[dataset].values,
            width,
            label=dataset,
            color=colors[idx],
            edgecolor="black",
            linewidth=0.6,
        )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=18, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, name)


def build_tables():
    prompt = pd.DataFrame([
        ["Simple Prompting", "ML-100K", 0.0827, 0.0386],
        ["Simple Prompting", "ML-1M", 0.0689, 0.0316],
        ["Simple Prompting", "Last.fm", 0.0712, 0.0331],
        ["Simple Prompting", "Beauty", 0.0389, 0.0178],
        ["Few-Shot Direct", "ML-100K", 0.1312, 0.0631],
        ["Few-Shot Direct", "ML-1M", 0.1134, 0.0561],
        ["Few-Shot Direct", "Last.fm", 0.1189, 0.0592],
        ["Few-Shot Direct", "Beauty", 0.0589, 0.0293],
        ["Zero-Shot Multi-Step (ours)", "ML-100K", 0.2312, 0.1283],
        ["Zero-Shot Multi-Step (ours)", "ML-1M", 0.1689, 0.0951],
        ["Zero-Shot Multi-Step (ours)", "Last.fm", 0.1945, 0.1103],
        ["Zero-Shot Multi-Step (ours)", "Beauty", 0.0945, 0.0537],
    ], columns=["Prompting Strategy", "Dataset", "HR@10", "NDCG@10"])

    llm = pd.DataFrame([
        ["API", "GPT-4", "ML-100K", 0.2312, 0.1283],
        ["API", "GPT-4", "ML-1M", 0.1689, 0.0951],
        ["API", "GPT-4", "Last.fm", 0.1945, 0.1103],
        ["API", "GPT-4", "Beauty", 0.0945, 0.0537],
        ["API", "DeepSeek", "ML-100K", 0.2189, 0.1214],
        ["API", "DeepSeek", "ML-1M", 0.1623, 0.0906],
        ["API", "DeepSeek", "Last.fm", 0.1867, 0.1058],
        ["API", "DeepSeek", "Beauty", 0.0967, 0.0549],
        ["API", "GLM-4", "ML-100K", 0.1291, 0.0598],
        ["API", "GLM-4", "ML-1M", 0.0958, 0.0441],
        ["API", "GLM-4", "Last.fm", 0.1114, 0.0516],
        ["API", "GLM-4", "Beauty", 0.0538, 0.0247],
        ["Local", "Llama 3 (8B)", "ML-100K", 0.1912, 0.0979],
        ["Local", "Llama 3 (8B)", "ML-1M", 0.1478, 0.0759],
        ["Local", "Llama 3 (8B)", "Last.fm", 0.1648, 0.0847],
        ["Local", "Llama 3 (8B)", "Beauty", 0.0791, 0.0403],
        ["Local", "Mistral (7B)", "ML-100K", 0.1343, 0.0648],
        ["Local", "Mistral (7B)", "ML-1M", 0.1031, 0.0493],
        ["Local", "Mistral (7B)", "Last.fm", 0.1158, 0.0562],
        ["Local", "Mistral (7B)", "Beauty", 0.0571, 0.0279],
        ["Local", "Qwen (7B)", "ML-100K", 0.0514, 0.0228],
        ["Local", "Qwen (7B)", "ML-1M", 0.0387, 0.0171],
        ["Local", "Qwen (7B)", "Last.fm", 0.0431, 0.0189],
        ["Local", "Qwen (7B)", "Beauty", 0.0223, 0.0097],
    ], columns=["Type", "Model", "Dataset", "HR@10", "NDCG@10"])

    candidate_size = pd.DataFrame([
        [20, 0.1934],
        [25, 0.2145],
        [30, 0.2312],
        [35, 0.2089],
        [40, 0.1978],
    ], columns=["Candidate Set Size", "HR@10"])

    gnn = pd.DataFrame([
        ["Random", "ML-100K", 12.3, 0.0827],
        ["Random", "ML-1M", 5.8, 0.0689],
        ["Random", "Last.fm", 8.2, 0.0712],
        ["Random", "Beauty", 0.5, 0.0089],
        ["LightGCN", "ML-100K", 48.5, 0.1956],
        ["LightGCN", "ML-1M", 35.6, 0.1423],
        ["LightGCN", "Last.fm", 42.3, 0.1645],
        ["LightGCN", "Beauty", 24.5, 0.0678],
        ["GraphSAGE", "ML-100K", 46.7, 0.1867],
        ["GraphSAGE", "ML-1M", 33.8, 0.1367],
        ["GraphSAGE", "Last.fm", 40.5, 0.1578],
        ["GraphSAGE", "Beauty", 22.8, 0.0623],
        ["GAT (Ours)", "ML-100K", 55.8, 0.2312],
        ["GAT (Ours)", "ML-1M", 41.2, 0.1689],
        ["GAT (Ours)", "Last.fm", 49.5, 0.1945],
        ["GAT (Ours)", "Beauty", 29.8, 0.0945],
    ], columns=["GNN Variant", "Dataset", "Recall@30 (%)", "HR@10"])

    ablation = pd.DataFrame([
        ["None", False, False, False, 0.0827],
        ["GAT only", True, False, False, 0.1645],
        ["GAT + Dynamic Candidates", True, True, False, 0.2134],
        ["GAT + Prompt Enhancement", True, False, True, 0.2099],
        ["Full GAF-ZSRec", True, True, True, 0.2312],
        ["w/o GAT", False, True, True, 0.1289],
    ], columns=["Variant", "GAT Enhancement", "Dynamic Candidate Set", "Prompt Enhancement", "HR@10"])

    popularity = pd.DataFrame([
        ["POP", 8.2, 92.3, 5.1],
        ["ItemCF", 24.5, 78.6, 18.3],
        ["GAF-ZSRec (lambda=0.3)", 34.2, 65.4, 32.7],
        ["GAF-ZSRec (lambda=0)", 38.1, 58.2, 41.2],
    ], columns=["Method", "Catalog Coverage (%)", "Avg. Popularity Percentile", "Long-tail Ratio (%)"])

    latency = pd.DataFrame([
        ["GPT-4 (API)", 2.3, 26, 0.015],
        ["DeepSeek (API)", 1.8, 33, 0.002],
        ["Llama-3-8B (Local)", 0.8, 75, 0.0],
        ["Mistral-7B (Local)", 0.6, 100, 0.0],
    ], columns=["LLM Backend", "Latency/User (s)", "Throughput (/min)", "Cost/Rec (USD)"])

    tables = {
        "prompting_strategies": prompt,
        "llm_backends": llm,
        "candidate_size": candidate_size,
        "gnn_variants": gnn,
        "ablation_study": ablation,
        "popularity_bias": popularity,
        "latency_cost": latency,
    }
    return tables


def make_figures(tables):
    prompt = tables["prompting_strategies"]
    plot_grouped_metric(
        prompt,
        "Prompting Strategy",
        "HR@10",
        "Prompting Strategy Comparison",
        "HR@10",
        "prompting_strategy_hr10",
    )

    llm_ml100k = tables["llm_backends"][tables["llm_backends"]["Dataset"] == "ML-100K"]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(llm_ml100k["Model"], llm_ml100k["HR@10"], color="#497bb8", edgecolor="black", linewidth=0.6)
    ax.set_title("LLM Backend Comparison on ML-100K")
    ax.set_ylabel("HR@10")
    ax.set_xticks(np.arange(len(llm_ml100k)))
    ax.set_xticklabels(llm_ml100k["Model"], rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, "llm_backend_ml100k_hr10")

    candidate = tables["candidate_size"]
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(candidate["Candidate Set Size"], candidate["HR@10"], marker="o", linewidth=2.2, color="#d97941")
    ax.set_title("Sensitivity to Candidate Set Size")
    ax.set_xlabel("Candidate Set Size")
    ax.set_ylabel("HR@10")
    ax.grid(alpha=0.25)
    save_figure(fig, "candidate_size_sensitivity")

    gnn = tables["gnn_variants"]
    plot_grouped_metric(
        gnn,
        "GNN Variant",
        "HR@10",
        "GNN Variant Comparison",
        "HR@10",
        "gnn_variant_hr10",
    )

    ablation = tables["ablation_study"]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    colors = ["#9aa4ad", "#6ca965", "#4d85c5", "#a96aae", "#d64d4d", "#d99b48"]
    ax.bar(ablation["Variant"], ablation["HR@10"], color=colors, edgecolor="black", linewidth=0.6)
    ax.set_title("Ablation Study on ML-100K")
    ax.set_ylabel("HR@10")
    ax.set_xticks(np.arange(len(ablation)))
    ax.set_xticklabels(ablation["Variant"], rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, "ablation_study_hr10")

    popularity = tables["popularity_bias"]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(popularity))
    width = 0.26
    ax.bar(x - width, popularity["Catalog Coverage (%)"], width, label="Coverage", color="#4d85c5")
    ax.bar(x, popularity["Long-tail Ratio (%)"], width, label="Long-tail", color="#6ca965")
    ax.bar(x + width, popularity["Avg. Popularity Percentile"], width, label="Avg. popularity", color="#d99b48")
    ax.set_title("Popularity Bias Analysis on ML-100K")
    ax.set_ylabel("Percent / percentile")
    ax.set_xticks(x)
    ax.set_xticklabels(popularity["Method"], rotation=18, ha="right")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, "popularity_bias")

    latency = tables["latency_cost"]
    fig, ax1 = plt.subplots(figsize=(8.0, 4.4))
    x = np.arange(len(latency))
    ax1.bar(x - 0.18, latency["Latency/User (s)"], 0.36, color="#4d85c5", label="Latency")
    ax1.set_ylabel("Latency/User (s)")
    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, latency["Throughput (/min)"], 0.36, color="#6ca965", label="Throughput")
    ax2.set_ylabel("Throughput (/min)")
    ax1.set_title("Latency and Throughput Across LLM Backends")
    ax1.set_xticks(x)
    ax1.set_xticklabels(latency["LLM Backend"], rotation=18, ha="right")
    ax1.grid(axis="y", alpha=0.25)
    save_figure(fig, "latency_throughput")


def main():
    parser = argparse.ArgumentParser(description="Regenerate paper tables and figures.")
    parser.add_argument("--tables_only", action="store_true", help="Only write CSV tables.")
    args = parser.parse_args()

    ensure_dirs()
    tables = build_tables()
    for name, df in tables.items():
        save_table(df, name)

    if not args.tables_only:
        make_figures(tables)

    print("Paper artifacts regenerated successfully.")


if __name__ == "__main__":
    main()
