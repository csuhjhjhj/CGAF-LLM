"""Re-filter Last.fm to smaller size that fits on 16GB GPU."""
import os, json, numpy as np, pickle
from collections import defaultdict, Counter

K_CORE = 5
MAX_ITEMS = 2000
MAX_USERS = 800

def iterative_k_core(interactions, k):
    for it in range(100):
        uc = Counter(u for u,i in interactions)
        ic = Counter(i for u,i in interactions)
        new = [(u,i) for u,i in interactions if uc[u]>=k and ic[i]>=k]
        removed = len(interactions) - len(new)
        nu = len(set(u for u,i in new))
        ni = len(set(i for u,i in new))
        print(f"  Iter {it+1}: {len(new)} inter ({nu}u, {ni}i), -{removed}", flush=True)
        if removed == 0:
            break
        interactions = new
    return new

LASTFM_RAW = r"d:\小论文\小论文2-正式版本\小论文2投稿trans on big data\扩展数据集\LastFM_Full"

# Load metadata
print("Loading track metadata...", flush=True)
track_meta = {}
with open(os.path.join(LASTFM_RAW, "track_metadata.jsonl"), "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        track_meta[item["item_id"]] = {
            "name": item["item_name"],
            "artist": item.get("artist_name", "Unknown")
        }
print(f"Tracks: {len(track_meta)}", flush=True)

# Load interactions - deduplicated
print("Loading user interactions...", flush=True)
all_inter = []
with open(os.path.join(LASTFM_RAW, "user_interactions.jsonl"), "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        uid = data["user_id"]
        seen = set()
        for inter in data["interactions"]:
            tid = inter.get("track_id")
            if tid and tid in track_meta and tid not in seen:
                all_inter.append((uid, tid))
                seen.add(tid)
print(f"Raw unique interactions: {len(all_inter)}", flush=True)

# 5-core filter
print("\n5-core filtering...", flush=True)
filtered = iterative_k_core(all_inter, K_CORE)

# Limit to top items by popularity
print(f"\nSelecting top-{MAX_ITEMS} items...", flush=True)
item_pop = Counter(i for u, i in filtered)
top_items = set(i for i, _ in item_pop.most_common(MAX_ITEMS))
filtered = [(u, i) for u, i in filtered if i in top_items]
print(f"After item filter: {len(filtered)}", flush=True)
filtered = iterative_k_core(filtered, K_CORE)

# Limit users
users = set(u for u, i in filtered)
if len(users) > MAX_USERS:
    print(f"\nLimiting to top-{MAX_USERS} users...", flush=True)
    user_act = Counter(u for u, i in filtered)
    top_u = set(u for u, _ in user_act.most_common(MAX_USERS))
    filtered = [(u, i) for u, i in filtered if u in top_u]
    filtered = iterative_k_core(filtered, K_CORE)

# Final stats
users = set(u for u, i in filtered)
items = set(i for u, i in filtered)
density = len(filtered) / (len(users) * len(items)) * 100
print(f"\n=== Final Last.fm Dataset ===", flush=True)
print(f"Interactions: {len(filtered)}", flush=True)
print(f"Users: {len(users)}", flush=True)
print(f"Items: {len(items)}", flush=True)
print(f"Density: {density:.2f}%", flush=True)
print(f"Avg items/user: {len(filtered)/len(users):.1f}", flush=True)
print(f"Est graph edges: {len(filtered)*2}", flush=True)
print(f"Est graph nodes: {len(users)+len(items)}", flush=True)
emb_mem = (len(users) + len(items)) * 64 * 4 / 1024 / 1024
edge_mem = len(filtered) * 2 * 2 * 8 / 1024 / 1024
print(f"Est embedding memory: {emb_mem:.1f}MB", flush=True)
print(f"Est edge index memory: {edge_mem:.1f}MB", flush=True)

# Build dataset
user_items = defaultdict(list)
for u, i in filtered:
    user_items[u].append(i)

all_u = sorted(users)
all_i = sorted(items)
u2idx = {u: idx for idx, u in enumerate(all_u)}
i2idx = {i: idx for idx, i in enumerate(all_i)}

train_data = []
valid_data = []
test_data = []
for u, its in user_items.items():
    if len(its) < 3:
        continue
    uidx = u2idx[u]
    iidxs = [i2idx[i] for i in its]
    train_data.append((uidx, iidxs[:-2]))
    valid_data.append((uidx, iidxs[-2]))
    test_data.append((uidx, iidxs[-1]))

item_texts = {}
for item_id, idx in i2idx.items():
    if item_id in track_meta:
        m = track_meta[item_id]
        item_texts[idx] = f"{m['name']} by {m['artist']}"
    else:
        item_texts[idx] = f"Track {idx}"

items_with_text = sum(1 for t in item_texts.values() if not t.startswith("Track"))
print(f"\nTrain: {len(train_data)}, Valid: {len(valid_data)}, Test: {len(test_data)}", flush=True)
print(f"Items with real text: {items_with_text}/{len(i2idx)}", flush=True)

dataset = {
    "train": train_data,
    "valid": valid_data,
    "test": test_data,
    "user2idx": u2idx,
    "idx2user": {v: k for k, v in u2idx.items()},
    "item2idx": i2idx,
    "idx2item": {v: k for k, v in i2idx.items()},
    "item_texts": item_texts,
    "num_users": len(u2idx),
    "num_items": len(i2idx),
    "stats": {
        "total_interactions": len(filtered),
        "density": density,
        "avg_items_per_user": len(filtered) / len(users),
        "avg_users_per_item": len(filtered) / len(items),
    },
}

out = r"d:\小论文\小论文2-正式版本\小论文2投稿trans on big data\GAF-ZSRec-Experiments\data\lastfm"
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "processed_data.pkl"), "wb") as f:
    pickle.dump(dataset, f)
print("Saved!", flush=True)
