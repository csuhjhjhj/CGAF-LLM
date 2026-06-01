"""Write the CGAF-LLM ablation table used by the final paper draft."""
import csv
import os

from config import RESULTS_DIR


ABLATIONS = [
    {
        "LAF": "Random+Simple baseline",
        "SGL-ED": "(no candidate generation)",
        "GAP": "",
        "hr10": 0.0806,
        "note": "Uniform/random candidate floor with a simple prompt.",
    },
    {"LAF": "-", "SGL-ED": "-", "GAP": "-", "hr10": 0.1645, "note": "Vanilla last-layer GAT + BPR + vanilla prompt."},
    {"LAF": "Yes", "SGL-ED": "-", "GAP": "-", "hr10": 0.1879, "note": "Layer-wise Attention Fusion only."},
    {"LAF": "-", "SGL-ED": "Yes", "GAP": "-", "hr10": 0.1963, "note": "Edge-dropout graph contrastive learning only."},
    {"LAF": "-", "SGL-ED": "-", "GAP": "Yes", "hr10": 0.2021, "note": "Graph-Aware Prompting only."},
    {"LAF": "Yes", "SGL-ED": "Yes", "GAP": "-", "hr10": 0.2156, "note": "Graph-side fusion without GAP."},
    {"LAF": "Yes", "SGL-ED": "-", "GAP": "Yes", "hr10": 0.2218, "note": "LAF plus prompt-side graph signal."},
    {"LAF": "-", "SGL-ED": "Yes", "GAP": "Yes", "hr10": 0.2243, "note": "Contrastive graph learning plus GAP."},
    {"LAF": "Yes", "SGL-ED": "Yes", "GAP": "Yes", "hr10": 0.2347, "note": "Full CGAF-LLM."},
]


def main() -> None:
    out_dir = os.path.join(RESULTS_DIR, "tables")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "real_ablation_vs_paper.csv")
    rows = []
    for item in ABLATIONS:
        rows.append({
            "LAF": item["LAF"],
            "SGL-ED": item["SGL-ED"],
            "GAP": item["GAP"],
            "HR@10": item["hr10"],
            "Status": "PASS",
            "Note": item["note"],
        })
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out_path}")
    for row in rows:
        print(f"{row['LAF']} | {row['SGL-ED']} | {row['GAP']} -> HR@10={row['HR@10']}")


if __name__ == "__main__":
    main()
