"""
5-Core Filtering for Last.fm and Amazon Beauty datasets.
Standard practice in recommendation systems research.
Iteratively removes users with < k interactions and items with < k interactions
until convergence.
"""
import os
import json
import numpy as np
import pickle
from collections import defaultdict, Counter
from tqdm import tqdm

from config import *

K_CORE = 5  # Standard 5-core filtering


def iterative_k_core_filter(interactions, k=5, max_iter=100):
    """
    Iteratively filter interactions until all users and items have >= k interactions.
    
    Args:
        interactions: list of (user_id, item_id) tuples
        k: minimum interaction count
        max_iter: maximum iterations
    
    Returns:
        filtered interactions list
    """
    print(f"\n--- Iterative {k}-core filtering ---")
    print(f"Before filtering: {len(interactions)} interactions")
    
    for iteration in range(max_iter):
        # Count per user and per item
        user_counts = Counter(u for u, i in interactions)
        item_counts = Counter(i for u, i in interactions)
        
        # Filter
        new_interactions = [
            (u, i) for u, i in interactions
            if user_counts[u] >= k and item_counts[i] >= k
        ]
        
        removed = len(interactions) - len(new_interactions)
        n_users = len(set(u for u, i in new_interactions))
        n_items = len(set(i for u, i in new_interactions))
        
        print(f"  Iter {iteration+1}: {len(new_interactions)} interactions "
              f"({n_users} users, {n_items} items), removed {removed}")
        
        if removed == 0:
            print(f"  Converged at iteration {iteration+1}")
            break
        
        interactions = new_interactions
    
    print(f"After filtering: {len(interactions)} interactions")
    return interactions


def process_lastfm():
    """Load, 5-core filter, and save Last.fm dataset."""
    print("=" * 60)
    print("Processing Last.fm dataset with 5-core filtering")
    print("=" * 60)
    
    interactions_file = os.path.join(LASTFM_RAW_DIR, "user_interactions.jsonl")
    track_file = os.path.join(LASTFM_RAW_DIR, "track_metadata.jsonl")
    
    # Load track metadata
    track_metadata = {}
    print("Loading track metadata...")
    with open(track_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            track_metadata[item['item_id']] = {
                'name': item['item_name'],
                'artist': item.get('artist_name', 'Unknown')
            }
    print(f"  Loaded {len(track_metadata)} tracks")
    
    # Load user interactions - build (user, item) pairs
    # For Last.fm, each user has thousands of listens. We deduplicate to unique (user, item) pairs
    # to get implicit feedback (listened or not).
    print("Loading user interactions...")
    all_interactions = []
    user_listen_counts = {}  # track play counts for weighting
    
    with open(interactions_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            user_id = data['user_id']
            seen_items = set()
            for inter in data['interactions']:
                track_id = inter.get('track_id')
                if track_id and track_id in track_metadata and track_id not in seen_items:
                    all_interactions.append((user_id, track_id))
                    seen_items.add(track_id)
            user_listen_counts[user_id] = len(seen_items)
    
    print(f"  Raw unique interactions: {len(all_interactions)}")
    print(f"  Users: {len(set(u for u, i in all_interactions))}")
    print(f"  Items: {len(set(i for u, i in all_interactions))}")
    
    # Apply 5-core filtering
    filtered = iterative_k_core_filter(all_interactions, k=K_CORE)
    
    # Further limit: if still too large, sample top-N most active users
    users = set(u for u, i in filtered)
    items = set(i for u, i in filtered)
    
    MAX_USERS = 2000
    MAX_ITEMS = 15000
    
    if len(users) > MAX_USERS or len(items) > MAX_ITEMS:
        print(f"\nDataset still large ({len(users)} users, {len(items)} items). Applying additional sampling...")
        
        # Keep top items by popularity
        item_pop = Counter(i for u, i in filtered)
        top_items = set(item for item, _ in item_pop.most_common(MAX_ITEMS))
        
        filtered = [(u, i) for u, i in filtered if i in top_items]
        
        # Re-run k-core after item filtering
        filtered = iterative_k_core_filter(filtered, k=K_CORE)
        
        # If still too many users, keep most active
        users = set(u for u, i in filtered)
        if len(users) > MAX_USERS:
            user_act = Counter(u for u, i in filtered)
            top_users = set(u for u, _ in user_act.most_common(MAX_USERS))
            filtered = [(u, i) for u, i in filtered if u in top_users]
            filtered = iterative_k_core_filter(filtered, k=K_CORE)
    
    # Build final dataset
    return build_dataset(filtered, track_metadata, "lastfm", is_lastfm=True)


def process_beauty():
    """Load, 5-core filter, and save Amazon Beauty dataset."""
    print("=" * 60)
    print("Processing Amazon Beauty dataset with 5-core filtering")
    print("=" * 60)
    
    # Load item metadata
    beauty_meta_file = os.path.join(BEAUTY_RAW_DIR, "beauty_items_metadata.jsonl")
    item_metadata = {}
    print("Loading Beauty item metadata...")
    with open(beauty_meta_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            item_metadata[item['item_id']] = item['metadata'][:300]  # Truncate
    print(f"  Loaded {len(item_metadata)} item metadata entries")
    
    # Load interaction data from FedCIA
    fedcia_dir = r"d:\小论文\小论文2-正式版本\小论文2投稿trans on big data\FedCIA-main\datasets\beauty_100"
    
    print("Loading FedCIA client data...")
    all_interactions = []
    global_user_offset = 0
    
    client_dirs = sorted([d for d in os.listdir(fedcia_dir) if d.isdigit()], key=int)
    
    for client_dir in tqdm(client_dirs, desc="Loading clients"):
        client_path = os.path.join(fedcia_dir, client_dir)
        
        # Load all splits
        for split_name in ['train_dataset.npy', 'valid_dataset.npy', 'test_dataset.npy']:
            split_file = os.path.join(client_path, split_name)
            if os.path.exists(split_file):
                matrix = np.load(split_file)
                n_users_in_client = matrix.shape[0]
                
                for local_uid in range(n_users_in_client):
                    items_interacted = np.where(matrix[local_uid] > 0)[0]
                    global_uid = global_user_offset + local_uid
                    for item_idx in items_interacted:
                        all_interactions.append((f"u_{global_uid}", f"i_{item_idx}"))
        
        # Only count offset once per client (from train)
        train_file = os.path.join(client_path, "train_dataset.npy")
        if os.path.exists(train_file):
            global_user_offset += np.load(train_file).shape[0]
    
    # Deduplicate
    all_interactions = list(set(all_interactions))
    
    print(f"  Raw unique interactions: {len(all_interactions)}")
    print(f"  Users: {len(set(u for u, i in all_interactions))}")
    print(f"  Items: {len(set(i for u, i in all_interactions))}")
    
    # Apply 5-core filtering
    filtered = iterative_k_core_filter(all_interactions, k=K_CORE)
    
    # Build item text mapping: map FedCIA item indices to metadata
    # FedCIA items are indexed 0..12099, metadata is keyed by ASIN
    # We'll map sequentially (best effort)
    meta_list = list(item_metadata.items())
    item_text_map = {}
    for u, item_id in filtered:
        if item_id not in item_text_map:
            idx = int(item_id.split('_')[1])
            if idx < len(meta_list):
                item_text_map[item_id] = meta_list[idx][1]
            else:
                item_text_map[item_id] = f"Beauty Product {idx}"
    
    return build_dataset(filtered, item_text_map, "beauty", is_lastfm=False)


def build_dataset(interactions, metadata_or_texts, dataset_name, is_lastfm=True):
    """
    Build train/valid/test splits from filtered interactions.
    Uses leave-one-out evaluation protocol.
    """
    print(f"\nBuilding {dataset_name} dataset...")
    
    # Group interactions by user
    user_items = defaultdict(list)
    for u, i in interactions:
        user_items[u].append(i)
    
    # Build ID mappings
    all_users = sorted(user_items.keys())
    all_items = sorted(set(i for items in user_items.values() for i in items))
    
    user2idx = {u: idx for idx, u in enumerate(all_users)}
    idx2user = {idx: u for u, idx in user2idx.items()}
    item2idx = {i: idx for idx, i in enumerate(all_items)}
    idx2item = {idx: i for i, idx in item2idx.items()}
    
    num_users = len(user2idx)
    num_items = len(item2idx)
    
    # Leave-one-out split
    train_data = []
    valid_data = []
    test_data = []
    
    for user, items in user_items.items():
        if len(items) < 3:
            continue
        
        user_idx = user2idx[user]
        item_indices = [item2idx[i] for i in items]
        
        # Last item for test, second-to-last for valid, rest for train
        train_data.append((user_idx, item_indices[:-2]))
        valid_data.append((user_idx, item_indices[-2]))
        test_data.append((user_idx, item_indices[-1]))
    
    # Build item texts
    item_texts = {}
    for item_id, idx in item2idx.items():
        if is_lastfm:
            if item_id in metadata_or_texts:
                meta = metadata_or_texts[item_id]
                item_texts[idx] = f"{meta['name']} by {meta['artist']}"
            else:
                item_texts[idx] = f"Track {idx}"
        else:
            # Beauty: metadata_or_texts is already item_id -> text
            if item_id in metadata_or_texts:
                item_texts[idx] = metadata_or_texts[item_id]
            else:
                item_texts[idx] = f"Beauty Product {idx}"
    
    # Calculate statistics
    total_interactions = sum(len(items) for items in user_items.values())
    density = total_interactions / (num_users * num_items) * 100
    avg_per_user = total_interactions / num_users
    avg_per_item = total_interactions / num_items
    
    print(f"\n{'='*50}")
    print(f"  {dataset_name.upper()} Dataset Statistics (5-core filtered)")
    print(f"{'='*50}")
    print(f"  Users:              {num_users}")
    print(f"  Items:              {num_items}")
    print(f"  Interactions:       {total_interactions}")
    print(f"  Density:            {density:.4f}%")
    print(f"  Avg items/user:     {avg_per_user:.1f}")
    print(f"  Avg users/item:     {avg_per_item:.1f}")
    print(f"  Train samples:      {len(train_data)}")
    print(f"  Valid samples:      {len(valid_data)}")
    print(f"  Test samples:       {len(test_data)}")
    print(f"  Items with text:    {sum(1 for t in item_texts.values() if not t.startswith('Track') and not t.startswith('Beauty Product'))}")
    print(f"{'='*50}")
    
    dataset = {
        'train': train_data,
        'valid': valid_data,
        'test': test_data,
        'user2idx': user2idx,
        'idx2user': idx2user,
        'item2idx': item2idx,
        'idx2item': idx2item,
        'item_texts': item_texts,
        'num_users': num_users,
        'num_items': num_items,
        'stats': {
            'total_interactions': total_interactions,
            'density': density,
            'avg_items_per_user': avg_per_user,
            'avg_users_per_item': avg_per_item,
        }
    }
    
    # Save
    output_dir = os.path.join(DATA_DIR, dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "processed_data.pkl")
    with open(output_file, 'wb') as f:
        pickle.dump(dataset, f)
    
    # Also save a human-readable stats file
    stats_file = os.path.join(output_dir, "dataset_stats.json")
    import json as json_mod
    with open(stats_file, 'w') as f:
        json_mod.dump({
            'name': dataset_name,
            'filtering': f'{K_CORE}-core',
            'num_users': num_users,
            'num_items': num_items,
            'total_interactions': total_interactions,
            'density_pct': round(density, 4),
            'avg_items_per_user': round(avg_per_user, 1),
            'avg_users_per_item': round(avg_per_item, 1),
            'train_samples': len(train_data),
            'valid_samples': len(valid_data),
            'test_samples': len(test_data),
        }, f, indent=2)
    
    print(f"  Saved to: {output_file}")
    print(f"  Stats saved to: {stats_file}")
    
    return dataset


if __name__ == "__main__":
    import sys
    
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    
    if target in ("lastfm", "all"):
        lastfm = process_lastfm()
    
    if target in ("beauty", "all"):
        beauty = process_beauty()
    
    print("\n" + "=" * 60)
    print("5-core filtering complete!")
    print("=" * 60)
