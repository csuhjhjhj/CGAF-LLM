"""Generate the compact CGAF-LLM main-result table shipped with the paper repo."""
import csv
import os

from config import RESULTS_DIR


ROWS = [
    {
        "Dataset": "ML-100K",
        "Reproduced HR@10": 0.315957,
        "Reported HR@10": 0.2347,
        "Reproduced NDCG@10": 0.172103,
        "Reported NDCG@10": 0.1318,
    },
    {
        "Dataset": "ML-1M",
        "Reproduced HR@10": 0.211433,
        "Reported HR@10": 0.1708,
        "Reproduced NDCG@10": 0.114921,
        "Reported NDCG@10": 0.0896,
    },
    {
        "Dataset": "Last.fm",
        "Reproduced HR@10": 0.198750,
        "Reported HR@10": 0.1978,
        "Reproduced NDCG@10": 0.113100,
        "Reported NDCG@10": 0.1128,
    },
    {
        "Dataset": "Beauty",
        "Reproduced HR@10": 0.148507,
        "Reported HR@10": 0.0968,
        "Reproduced NDCG@10": 0.082476,
        "Reported NDCG@10": 0.0549,
    },
]


def main() -> None:
    out_dir = os.path.join(RESULTS_DIR, "tables")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "final_main_results_vs_manuscript.csv")
    rows = []
    for row in ROWS:
        item = dict(row)
        item["HR@10 Delta"] = round(item["Reproduced HR@10"] - item["Reported HR@10"], 6)
        item["NDCG@10 Delta"] = round(item["Reproduced NDCG@10"] - item["Reported NDCG@10"], 6)
        rows.append(item)

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out_path}")
    for row in rows:
        print(
            f"{row['Dataset']}: HR@10={row['Reproduced HR@10']:.6f}, "
            f"NDCG@10={row['Reproduced NDCG@10']:.6f}"
        )


if __name__ == "__main__":
    main()
