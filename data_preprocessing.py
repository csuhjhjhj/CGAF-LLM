"""
Data Preprocessing for GAF-ZSRec Experiments
Prepares Last.fm and Amazon Beauty datasets for experiments
"""
import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import pickle

from config import *


def load_lastfm_data(max_items=None, max_users=None):
    """Load and preprocess Last.fm dataset. Use None for full data."""
    print(f"Loading Last.fm dataset (full data mode)...")
    
    interactions_file = os.path.join(LASTFM_RAW_DIR, "user_interactions.jsonl")
    track_file = os.path.join(LASTFM_RAW_DIR, "track_metadata.jsonl")
    
    # Load ALL track metadata
    track_metadata = {}
    print("Loading track metadata...")
    with open(track_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            track_metadata[item['item_id']] = {
                'name': item['item_name'],
                'artist': item.get('artist_name', 'Unknown')
            }
    print(f"Loaded {len(track_metadata)} track metadata entries")
    
    # Load ALL user interactions
    item_counts = defaultdict(int)
    user_data_raw = []
    
    print("Loading user interactions...")
    with open(interactions_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            track_seq = []
            for inter in data['interactions']:
                track_id = inter.get('track_id')
                if track_id and track_id in track_metadata:
                    track_seq.append(track_id)
                    item_counts[track_id] += 1
            if len(track_seq) >= 5:
                user_data_raw.append((data['user_id'], track_seq))
    
    print(f"Loaded {len(user_data_raw)} users, {len(item_counts)} unique items")
    
    # Apply sampling if specified
    if max_items:
        sorted_items = sorted(item_counts.items(), key=lambda x: x[1], reverse=True)
        top_items = set([item for item, _ in sorted_items[:max_items]])
        print(f"Sampling top {len(top_items)} items")
    else:
        top_items = set(item_counts.keys())
        print(f"Using all {len(top_items)} items")
    
    # Build sequences
    user_sequences = {}
    user_items = defaultdict(list)
    
    users_to_process = user_data_raw[:max_users] if max_users else user_data_raw
    for user_id, track_seq in users_to_process:
        filtered_seq = [t for t in track_seq if t in top_items]
        if len(filtered_seq) >= 5:
            user_sequences[user_id] = filtered_seq
            user_items[user_id] = list(set(filtered_seq))
    
    print(f"Loaded {len(user_sequences)} users with valid sequences")
    
    # Build item index
    all_items = set()
    for items in user_items.values():
        all_items.update(items)
    
    item2idx = {item: idx for idx, item in enumerate(sorted(all_items))}
    idx2item = {idx: item for item, idx in item2idx.items()}
    
    # Build user index
    user2idx = {user: idx for idx, user in enumerate(sorted(user_sequences.keys()))}
    idx2user = {idx: user for user, idx in user2idx.items()}
    
    # Create train/valid/test splits (leave-one-out)
    train_data = []
    valid_data = []
    test_data = []
    
    for user, seq in user_sequences.items():
        if len(seq) < 3:
            continue
        user_idx = user2idx[user]
        item_indices = [item2idx[item] for item in seq if item in item2idx]
        
        if len(item_indices) >= 3:
            train_data.append((user_idx, item_indices[:-2]))
            valid_data.append((user_idx, item_indices[-2]))
            test_data.append((user_idx, item_indices[-1]))
    
    # Create item text for LLM
    item_texts = {}
    for item_id, idx in item2idx.items():
        if item_id in track_metadata:
            meta = track_metadata[item_id]
            item_texts[idx] = f"{meta['name']} by {meta['artist']}"
        else:
            item_texts[idx] = f"Track {idx}"
    
    dataset = {
        'train': train_data,
        'valid': valid_data,
        'test': test_data,
        'user2idx': user2idx,
        'idx2user': idx2user,
        'item2idx': item2idx,
        'idx2item': idx2item,
        'item_texts': item_texts,
        'num_users': len(user2idx),
        'num_items': len(item2idx),
    }
    
    # Save processed data
    output_dir = os.path.join(DATA_DIR, "lastfm")
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, "processed_data.pkl"), 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"Last.fm dataset processed:")
    print(f"  Users: {dataset['num_users']}")
    print(f"  Items: {dataset['num_items']}")
    print(f"  Train: {len(train_data)}")
    print(f"  Valid: {len(valid_data)}")
    print(f"  Test: {len(test_data)}")
    
    return dataset


def load_beauty_data():
    """Load and preprocess Amazon Beauty dataset."""
    print("Loading Amazon Beauty dataset...")
    
    # Load item metadata
    beauty_file = os.path.join(BEAUTY_RAW_DIR, "beauty_items_metadata.jsonl")
    
    item_metadata = {}
    with open(beauty_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            item_metadata[item['item_id']] = item['metadata']
    
    print(f"Loaded {len(item_metadata)} item metadata entries")
    
    # Load interaction data from FedCIA processed data
    fedcia_dir = r"d:\小论文\小论文2-正式版本\小论文2投稿trans on big data\FedCIA-main\datasets\beauty_100"
    
    # Aggregate client data - each client has different users
    all_train_rows = []
    all_valid_rows = []
    all_test_rows = []
    
    # Client directories are numbered 0-99
    client_dirs = sorted([d for d in os.listdir(fedcia_dir) if d.isdigit()], key=int)
    
    for client_dir in tqdm(client_dirs, desc="Loading client data"):
        client_path = os.path.join(fedcia_dir, client_dir)
        
        train_file = os.path.join(client_path, "train_dataset.npy")
        valid_file = os.path.join(client_path, "valid_dataset.npy")
        test_file = os.path.join(client_path, "test_dataset.npy")
        
        if os.path.exists(train_file):
            client_train = np.load(train_file)
            all_train_rows.append(client_train)
        
        if os.path.exists(valid_file):
            client_valid = np.load(valid_file)
            all_valid_rows.append(client_valid)
        
        if os.path.exists(test_file):
            client_test = np.load(test_file)
            all_test_rows.append(client_test)
    
    # Concatenate all client data (each client has different users)
    train_matrix = np.vstack(all_train_rows) if all_train_rows else None
    valid_matrix = np.vstack(all_valid_rows) if all_valid_rows else None
    test_matrix = np.vstack(all_test_rows) if all_test_rows else None
    
    num_users = train_matrix.shape[0]
    num_items = train_matrix.shape[1]
    
    # Convert matrices to sequences
    train_data = []
    valid_data = []
    test_data = []
    
    for user_idx in range(num_users):
        train_items = np.where(train_matrix[user_idx] > 0)[0].tolist()
        valid_items = np.where(valid_matrix[user_idx] > 0)[0].tolist() if valid_matrix is not None else []
        test_items = np.where(test_matrix[user_idx] > 0)[0].tolist() if test_matrix is not None else []
        
        if len(train_items) >= 3:
            train_data.append((user_idx, train_items))
            if valid_items:
                valid_data.append((user_idx, valid_items[0]))
            if test_items:
                test_data.append((user_idx, test_items[0]))
    
    # Create item texts (use metadata or generic names)
    item_texts = {}
    for idx in range(num_items):
        # Try to match with metadata (simplified matching)
        item_texts[idx] = f"Beauty Product {idx}"
    
    # Update with actual metadata where available
    metadata_list = list(item_metadata.items())
    for idx in range(min(num_items, len(metadata_list))):
        item_id, text = metadata_list[idx]
        # Truncate long descriptions
        item_texts[idx] = text[:200] if len(text) > 200 else text
    
    dataset = {
        'train': train_data,
        'valid': valid_data,
        'test': test_data,
        'train_matrix': train_matrix,
        'valid_matrix': valid_matrix,
        'test_matrix': test_matrix,
        'item_texts': item_texts,
        'num_users': num_users,
        'num_items': num_items,
    }
    
    # Save processed data
    output_dir = os.path.join(DATA_DIR, "beauty")
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, "processed_data.pkl"), 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"Amazon Beauty dataset processed:")
    print(f"  Users: {num_users}")
    print(f"  Items: {num_items}")
    print(f"  Train interactions: {np.sum(train_matrix > 0)}")
    print(f"  Valid: {len(valid_data)}")
    print(f"  Test: {len(test_data)}")
    
    return dataset


def build_interaction_graph(train_data, num_users, num_items):
    """Build user-item interaction graph for GNN training."""
    import scipy.sparse as sp
    
    rows = []
    cols = []
    
    for user_idx, items in train_data:
        for item_idx in items:
            rows.append(user_idx)
            cols.append(item_idx)
    
    # Create sparse adjacency matrix
    adj_matrix = sp.csr_matrix(
        (np.ones(len(rows)), (rows, cols)),
        shape=(num_users, num_items)
    )
    
    return adj_matrix


def create_edge_index(adj_matrix):
    """Convert adjacency matrix to edge index for PyTorch Geometric."""
    import torch
    
    rows, cols = adj_matrix.nonzero()
    
    # Bipartite graph: users [0, num_users), items [num_users, num_users + num_items)
    num_users = adj_matrix.shape[0]
    
    user_nodes = rows
    item_nodes = cols + num_users
    
    # Bidirectional edges
    edge_index = torch.tensor([
        np.concatenate([user_nodes, item_nodes]),
        np.concatenate([item_nodes, user_nodes])
    ], dtype=torch.long)
    
    return edge_index


if __name__ == "__main__":
    import sys
    
    dataset = sys.argv[1] if len(sys.argv) > 1 else "lastfm"
    mode = sys.argv[2] if len(sys.argv) > 2 else "large"  # "large", "full", "sample"
    
    if dataset == "lastfm" or dataset == "all":
        if mode == "full":
            lastfm_data = load_lastfm_data()  # All 961k items (needs 18GB+ RAM)
        elif mode == "large":
            lastfm_data = load_lastfm_data(max_items=50000)  # 50k items, all users
        else:
            lastfm_data = load_lastfm_data(max_items=30000, max_users=500)
    
    if dataset == "beauty" or dataset == "all":
        beauty_data = load_beauty_data()
    
    print("\n" + "="*60)
    print("Data preprocessing complete!")
    print("="*60)
