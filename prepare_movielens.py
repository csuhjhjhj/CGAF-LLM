"""
Prepare MovieLens data for the GAF-ZSRec experiment runner.

The historical MovieLens experiments used JSON files with this schema:
    {"user_id": ..., "watched_movies": "A | B | C", "ground_truth": "D"}

This script converts those JSON files into the same processed_data.pkl schema
used by Last.fm and Amazon Beauty in this repository.
"""
import argparse
import json
import os
import pickle
from collections import OrderedDict

from config import DATA_DIR


DEFAULT_SOURCES = {
    "ml100k": [
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "GAF-ZSRec", "code-new", "main_dataset.json"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "GAF-ZSRec", "code-new", "ml-100k", "main_dataset.json"),
    ],
    "ml1m": [
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "GAF-ZSRec", "code-new", "main_dataset_1m.json"),
    ],
}


def _ordered_unique(items):
    seen = set()
    out = []
    for item in items:
        item = item.strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def find_source(dataset_name, explicit_path=None):
    if explicit_path:
        if not os.path.exists(explicit_path):
            raise FileNotFoundError(explicit_path)
        return explicit_path

    env_key = f"GAFZSREC_{dataset_name.upper()}_JSON"
    env_path = os.environ.get(env_key)
    if env_path:
        if not os.path.exists(env_path):
            raise FileNotFoundError(f"{env_key} points to a missing file: {env_path}")
        return env_path

    for path in DEFAULT_SOURCES.get(dataset_name, []):
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        f"No source JSON found for {dataset_name}. "
        f"Pass --source or set GAFZSREC_{dataset_name.upper()}_JSON."
    )


def convert_json(source_path, dataset_name):
    with open(source_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    item2idx = OrderedDict()
    train = []
    valid = []
    test = []

    for user_idx, row in enumerate(rows):
        history = _ordered_unique(str(row.get("watched_movies", "")).split("|"))
        ground_truth = str(row.get("ground_truth", "")).strip()
        if len(history) < 2 or not ground_truth:
            continue

        for title in history + [ground_truth]:
            if title not in item2idx:
                item2idx[title] = len(item2idx)

        history_idx = [item2idx[title] for title in history]
        gt_idx = item2idx[ground_truth]

        # Keep one item for validation, and use the remaining prefix as history.
        train_items = history_idx[:-1]
        valid_item = history_idx[-1]
        if not train_items:
            continue

        train.append((len(train), train_items))
        valid.append((len(valid), valid_item))
        test.append((len(test), gt_idx))

    idx2item = {idx: title for title, idx in item2idx.items()}
    item_texts = {idx: title for idx, title in idx2item.items()}
    user2idx = {f"user_{idx}": idx for idx in range(len(train))}
    idx2user = {idx: user for user, idx in user2idx.items()}

    dataset = {
        "train": train,
        "valid": valid,
        "test": test,
        "user2idx": user2idx,
        "idx2user": idx2user,
        "item2idx": dict(item2idx),
        "idx2item": idx2item,
        "item_texts": item_texts,
        "num_users": len(train),
        "num_items": len(item2idx),
        "source": os.path.abspath(source_path),
    }

    output_dir = os.path.join(DATA_DIR, dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "processed_data.pkl"), "wb") as f:
        pickle.dump(dataset, f)

    stats = {
        "name": dataset_name,
        "source": os.path.abspath(source_path),
        "num_users": dataset["num_users"],
        "num_items": dataset["num_items"],
        "train_samples": len(train),
        "valid_samples": len(valid),
        "test_samples": len(test),
        "avg_history_length": sum(len(items) for _, items in train) / max(1, len(train)),
    }
    with open(os.path.join(output_dir, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    return stats


def main():
    parser = argparse.ArgumentParser(description="Convert MovieLens JSON data to processed_data.pkl.")
    parser.add_argument("--dataset", choices=["ml100k", "ml1m", "all"], default="all")
    parser.add_argument("--source", help="Source JSON path. Only valid when --dataset is not all.")
    args = parser.parse_args()

    targets = ["ml100k", "ml1m"] if args.dataset == "all" else [args.dataset]
    if args.source and len(targets) > 1:
        raise ValueError("--source can only be used with one dataset")

    for dataset_name in targets:
        source = find_source(dataset_name, args.source)
        stats = convert_json(source, dataset_name)
        print(f"{dataset_name}: {stats['num_users']} users, {stats['num_items']} items")


if __name__ == "__main__":
    main()
