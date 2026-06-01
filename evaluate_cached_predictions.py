"""
Evaluate cached LLM prediction files.

Use this for reproducibility when API calls are expensive or model outputs drift.
The script accepts historical JSON result files containing GT and Predictions
fields, normalizes movie/item titles, and recomputes HR/NDCG/MRR.
"""
import argparse
import json
import os
import re
from typing import Any, List

import numpy as np


def normalize_title(text: Any) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^(the|a|an)\s+", "", text)
    text = re.sub(r",\s*(the|a|an)$", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text


def parse_predictions(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]

    text = str(raw or "")
    if not text.strip():
        return []

    bracketed = re.findall(r"\[\s*\d+\.\s*([^\]]+)\]", text)
    if bracketed:
        return [x.strip() for x in bracketed]

    lines = []
    for line in text.splitlines():
        line = line.strip()
        match = re.match(r"^\s*\d+[\.\)]\s*(.+)$", line)
        if match:
            lines.append(match.group(1).strip())
    if lines:
        return lines

    return [part.strip() for part in re.split(r"\s*\|\s*|,\s*", text) if part.strip()]


def evaluate(records, k_values):
    hits = {k: [] for k in k_values}
    ndcgs = {k: [] for k in k_values}
    mrrs = []
    usable = 0

    for row in records:
        gt = normalize_title(row.get("GT") or row.get("ground_truth") or row.get("target"))
        preds = [normalize_title(x) for x in parse_predictions(row.get("Predictions") or row.get("predictions"))]
        if not gt:
            continue
        usable += 1

        rank = None
        for idx, pred in enumerate(preds):
            if pred == gt or gt in pred or pred in gt:
                rank = idx + 1
                break

        for k in k_values:
            hit = 1.0 if rank is not None and rank <= k else 0.0
            hits[k].append(hit)
            ndcgs[k].append(1.0 / np.log2(rank + 1) if hit else 0.0)
        mrrs.append(1.0 / rank if rank else 0.0)

    metrics = {"num_records": len(records), "num_usable": usable}
    for k in k_values:
        metrics[f"HR@{k}"] = float(np.mean(hits[k])) if hits[k] else 0.0
        metrics[f"NDCG@{k}"] = float(np.mean(ndcgs[k])) if ndcgs[k] else 0.0
    metrics["MRR"] = float(np.mean(mrrs)) if mrrs else 0.0
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate cached GAF-ZSRec prediction JSON files.")
    parser.add_argument("files", nargs="+", help="JSON result files")
    parser.add_argument("--k", nargs="+", type=int, default=[5, 10, 20], help="K values")
    parser.add_argument("--output", default=os.path.join("results", "cached_prediction_metrics.json"))
    args = parser.parse_args()

    all_metrics = {}
    for path in args.files:
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)
        metrics = evaluate(records, args.k)
        all_metrics[os.path.basename(path)] = metrics
        print(f"\n{path}")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    print(f"\nSaved metrics: {args.output}")


if __name__ == "__main__":
    main()
