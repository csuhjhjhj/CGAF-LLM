"""
Main experiment runner for CGAF-LLM
Runs all experiments addressing reviewer comments
"""
import os
import sys
import json
import pickle
import argparse
import time
import warnings
import random
from datetime import datetime
from collections import defaultdict

# Suppress noisy warnings before importing torch
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import numpy as np
import torch

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


# Global log file handle
_log_file = None

def init_log(filepath):
    """Initialize log file."""
    global _log_file
    _log_file = open(filepath, 'w', encoding='utf-8')

def log(msg):
    """Print to console and log file with flush."""
    msg = str(msg)
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe_msg = msg.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(safe_msg, flush=True)
    if _log_file:
        _log_file.write(msg + '\n')
        _log_file.flush()

from config import *
import scipy.sparse as sp
from models.gnn_models import GAT, LightGCN, GraphSAGE, GNNTrainer
from models.candidate_generation import (
    CandidateGenerator,
    HybridCandidateGenerator,
    ArtistAwareCandidateGenerator,
    PopularityBaseline,
    ItemCFBaseline,
)
from models.llm_ranker import LLMRanker, SimplePromptBaseline
from utils.evaluation import Evaluator, StatisticalTester, DiversityAnalyzer
from utils.cost_analysis import CostTracker, LatencyBenchmark
from utils.failure_analysis import FailureAnalyzer


def setup_directories():
    """Create necessary directories."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "tables"), exist_ok=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_interaction_graph(train_data, num_users, num_items):
    """Build user-item interaction graph for GNN training."""
    rows, cols = [], []
    for user_idx, items in train_data:
        for item_idx in items:
            rows.append(user_idx)
            cols.append(item_idx)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(num_users, num_items))


def create_edge_index(adj_matrix):
    """Convert adjacency matrix to edge index for PyTorch Geometric."""
    rows, cols = adj_matrix.nonzero()
    num_users = adj_matrix.shape[0]
    user_nodes = rows
    item_nodes = cols + num_users
    edge_index = torch.tensor([
        np.concatenate([user_nodes, item_nodes]),
        np.concatenate([item_nodes, user_nodes])
    ], dtype=torch.long)
    return edge_index


def load_dataset(dataset_name: str):
    """Load preprocessed dataset from 5-core filtered pkl."""
    data_path = os.path.join(DATA_DIR, dataset_name, "processed_data.pkl")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset {dataset_name} not found at {data_path}. "
            f"Run prepare_movielens.py for MovieLens datasets, or place the "
            f"preprocessed Last.fm/Beauty pickle under data/{dataset_name}/."
        )
    
    with open(data_path, 'rb') as f:
        dataset = pickle.load(f)
    
    print(f"  Loaded {dataset_name}: {dataset['num_users']} users, "
          f"{dataset['num_items']} items, "
          f"{len(dataset['train'])} train, {len(dataset['test'])} test")
    return dataset


def run_gnn_comparison(dataset, dataset_name, cost_tracker, force_cpu=False, epochs=None):
    """
    Run GNN variant comparison experiment.
    Addresses Reviewer 1's comment about no GAT variant comparison.
    """
    log("\n" + "=" * 60)
    log(f"[GNN Comparison] Dataset: {dataset_name}")
    log("=" * 60)
    
    num_users = dataset['num_users']
    num_items = dataset['num_items']
    train_data = dataset['train']
    
    device = torch.device('cpu' if force_cpu else ('cuda' if torch.cuda.is_available() else 'cpu'))
    log(f"[INFO] Device: {device}")
    log(f"[INFO] Users: {num_users}, Items: {num_items}, Train pairs: {len(train_data)}")
    
    # Build graph
    log("[STEP] Building interaction graph...")
    adj_matrix = build_interaction_graph(train_data, num_users, num_items)
    edge_index = create_edge_index(adj_matrix)
    num_edges = edge_index.shape[1]
    log(f"[INFO] Graph built: {num_users + num_items} nodes, {num_edges} edges")
    
    results = {}
    
    gnn_configs = [
        ("GAT", GAT, GAT_CONFIG),
        ("LightGCN", LightGCN, LIGHTGCN_CONFIG),
        ("GraphSAGE", GraphSAGE, GRAPHSAGE_CONFIG),
    ]
    
    for model_name, model_class, config in gnn_configs:
        config = dict(config)
        if epochs is not None:
            config['epochs'] = epochs
        log(f"\n{'~'*50}")
        log(f"[TRAIN] {model_name} | emb_dim={config['embedding_dim']}, layers={config['num_layers']}, epochs={config['epochs']}")
        
        if model_name == "GAT":
            model = model_class(
                num_users, num_items,
                embedding_dim=config['embedding_dim'],
                num_layers=config['num_layers'],
                num_heads=config['num_heads'],
                dropout=config['dropout'],
                use_laf=config.get('use_laf', True),
            )
        elif model_name == "LightGCN":
            model = model_class(
                num_users, num_items,
                embedding_dim=config['embedding_dim'],
                num_layers=config['num_layers']
            )
        else:
            model = model_class(
                num_users, num_items,
                embedding_dim=config['embedding_dim'],
                num_layers=config['num_layers']
            )
        
        n_params = sum(p.numel() for p in model.parameters())
        log(f"[INFO] Model params: {n_params:,}")
        
        trainer = GNNTrainer(model, device)
        training_time = trainer.train(
            edge_index, train_data, num_items,
            epochs=config['epochs'],
            lr=config['learning_rate'],
            batch_size=config['batch_size'],
            patience=GAT_CONFIG['patience']
        )
        
        cost_tracker.track_gat_training(
            f"{dataset_name}_{model_name}",
            training_time,
            config['epochs'],
            n_params
        )
        
        user_emb, item_emb, inference_time = trainer.get_embeddings(edge_index)
        log(f"[INFO] Embeddings: user={user_emb.shape}, item={item_emb.shape}")
        log(f"[INFO] User emb stats: mean={user_emb.mean():.4f}, std={user_emb.std():.4f}, norm={np.linalg.norm(user_emb, axis=1).mean():.4f}")
        log(f"[INFO] Item emb stats: mean={item_emb.mean():.4f}, std={item_emb.std():.4f}, norm={np.linalg.norm(item_emb, axis=1).mean():.4f}")
        
        candidate_gen = CandidateGenerator(
            user_emb, item_emb,
            num_candidates=CANDIDATE_CONFIG['num_candidates'],
            num_similar_users=CANDIDATE_CONFIG['num_similar_users'],
            popularity_weight=CANDIDATE_CONFIG['popularity_weight']
        )
        candidate_gen.set_item_popularity(train_data)
        
        recall, hits, total = candidate_gen.compute_candidate_recall(
            dataset['test'], train_data
        )
        
        results[model_name] = {
            'training_time': training_time,
            'inference_time': inference_time,
            'candidate_recall': recall * 100,
            'num_params': n_params,
        }
        
        log(f"[RESULT] {model_name}: time={training_time:.1f}s, "
            f"Recall@{CANDIDATE_CONFIG['num_candidates']}={recall*100:.2f}% ({hits}/{total})")
        
        save_path = os.path.join(MODELS_DIR, f"{dataset_name}_{model_name}_embeddings.npz")
        np.savez(save_path, user_emb=user_emb, item_emb=item_emb)
        log(f"[SAVE] Embeddings -> saved_models/{dataset_name}_{model_name}_embeddings.npz")
    
    log(f"\n[GNN Summary] {dataset_name}:")
    for m, r in results.items():
        log(f"  {m:12s} | time={r['training_time']:.1f}s | Recall={r['candidate_recall']:.2f}% | params={r['num_params']:,}")
    
    return results


def run_full_pipeline(dataset, dataset_name, 
                     cost_tracker,
                     num_test_samples=100,
                     use_real_llm=False,
                     force_cpu=False,
                     epochs=None,
                     retrain_gat=False,
                     output_tag=None):
    """
    Run full CGAF-LLM pipeline with all components.
    """
    log("\n" + "=" * 60)
    log(f"[Full Pipeline] Dataset: {dataset_name}")
    log("=" * 60)
    
    num_users = dataset['num_users']
    num_items = dataset['num_items']
    train_data = dataset['train']
    test_data = dataset['test'][:num_test_samples]
    item_texts = dataset['item_texts']
    
    log(f"[INFO] Users={num_users}, Items={num_items}, TestSamples={len(test_data)}")
    
    # Build user history lookup
    user_history = defaultdict(list)
    for user_idx, items in train_data:
        user_history[user_idx] = items
    
    avg_hist = np.mean([len(v) for v in user_history.values()])
    log(f"[INFO] Avg history length: {avg_hist:.1f} items/user")

    candidate_method = CANDIDATE_CONFIG.get("method", "gat").lower()
    
    # The paper's main method uses GAT. LightGCN and GraphSAGE are evaluated
    # only in the ablation/baseline comparison, not as silent fallbacks here.
    gat_path = os.path.join(MODELS_DIR, f"{dataset_name}_GAT_embeddings.npz")
    use_cached_gat = False
    if candidate_method in {"artist", "popularity", "itemcf"}:
        log(f"[STEP] {candidate_method} candidate mode; skipping GAT embedding training/loading")
        user_emb = np.zeros((num_users, GAT_CONFIG['embedding_dim']), dtype=np.float32)
        item_emb = np.zeros((num_items, GAT_CONFIG['embedding_dim']), dtype=np.float32)
        use_cached_gat = True
    elif os.path.exists(gat_path) and not retrain_gat:
        data = np.load(gat_path)
        user_emb, item_emb = data['user_emb'], data['item_emb']
        emb_norm = np.linalg.norm(user_emb, axis=1).mean()
        use_cached_gat = emb_norm > 0.01
        if use_cached_gat:
            log("[STEP] Using GAT embeddings (cached)")
            log(f"[INFO] Cached GAT norm={emb_norm:.4f}")
        else:
            log(f"[WARN] Cached GAT embeddings are degenerate (norm={emb_norm:.4f}); retraining GAT")
    elif retrain_gat:
        log("[STEP] --retrain_gat set; ignoring cached GAT embeddings")

    if use_cached_gat:
        log(f"[INFO] user_emb={user_emb.shape}, item_emb={item_emb.shape}")
    else:
        log("[STEP] Training GAT embeddings for the paper main pipeline...")
        adj_matrix = build_interaction_graph(train_data, num_users, num_items)
        edge_index = create_edge_index(adj_matrix)
        device = 'cpu' if force_cpu else ('cuda' if torch.cuda.is_available() else 'cpu')
        train_epochs = GAT_CONFIG['epochs'] if epochs is None else epochs
        model = GAT(num_users, num_items, **{k: v for k, v in GAT_CONFIG.items() 
                                             if k in ['embedding_dim', 'num_layers', 'num_heads', 'dropout', 'use_laf']})
        trainer = GNNTrainer(model, device)
        trainer.train(edge_index, train_data, num_items, 
                     epochs=train_epochs, lr=GAT_CONFIG['learning_rate'],
                     contrastive_weight=GAT_CONFIG.get('contrastive_weight', 0.0),
                     edge_dropout_rate=GAT_CONFIG.get('edge_dropout_rate', 0.2),
                     temperature=GAT_CONFIG.get('temperature', 0.2))
        user_emb, item_emb, _ = trainer.get_embeddings(edge_index)
        if epochs is None:
            np.savez(gat_path, user_emb=user_emb, item_emb=item_emb)
            log(f"[SAVE] GAT embeddings -> saved_models/{dataset_name}_GAT_embeddings.npz")
        else:
            log("[INFO] Epoch override is set; smoke-test embeddings were not written to the paper cache")
    
    # Initialize components
    log("[STEP] Initializing candidate generator...")
    if candidate_method == "artist":
        candidate_gen = ArtistAwareCandidateGenerator(
            item_texts, train_data, num_items,
            num_candidates=CANDIDATE_CONFIG['num_candidates']
        )
    elif candidate_method == "popularity":
        candidate_gen = PopularityBaseline(num_candidates=CANDIDATE_CONFIG['num_candidates'])
        candidate_gen.fit(train_data, num_items)
    elif candidate_method == "itemcf":
        candidate_gen = ItemCFBaseline(num_candidates=CANDIDATE_CONFIG['num_candidates'])
        candidate_gen.fit(train_data, num_items)
    elif candidate_method == "hybrid":
        candidate_gen = HybridCandidateGenerator(
            user_emb, item_emb, train_data, num_items,
            num_candidates=CANDIDATE_CONFIG['num_candidates'],
            num_similar_users=CANDIDATE_CONFIG['num_similar_users'],
            popularity_weight=CANDIDATE_CONFIG['popularity_weight']
        )
    else:
        candidate_gen = CandidateGenerator(
            user_emb, item_emb,
            num_candidates=CANDIDATE_CONFIG['num_candidates'],
            num_similar_users=CANDIDATE_CONFIG['num_similar_users'],
            popularity_weight=CANDIDATE_CONFIG['popularity_weight'],
            dynamic_threshold=CANDIDATE_CONFIG.get('dynamic_threshold', True),
        )
    candidate_gen.set_item_popularity(train_data)
    log(f"[INFO] CandidateGen: top-{CANDIDATE_CONFIG['num_candidates']} candidates, "
        f"method={CANDIDATE_CONFIG.get('method', 'gat')}, "
        f"pop_weight={CANDIDATE_CONFIG['popularity_weight']}")
    
    if use_real_llm:
        log("[STEP] Initializing LLM ranker (DeepSeek API)...")
        llm_ranker = LLMRanker(item_texts, model=LLM_CONFIG['model'],
                              history_length=LLM_CONFIG['history_length'])
        log(f"[INFO] LLM: model={LLM_CONFIG['model']}, history_len={LLM_CONFIG['history_length']}")
    else:
        log("[STEP] Initializing offline ranker...")
        llm_ranker = SimplePromptBaseline(item_texts, model="offline-candidate-order")
        log("[INFO] LLM: offline candidate-order simulation")
    
    evaluator = Evaluator(k_values=EVAL_CONFIG['top_k'])
    
    # Compute item popularity for diversity analysis
    item_popularity = np.zeros(num_items)
    for user_idx, items in train_data:
        for item in items:
            if item < num_items:
                item_popularity[item] += 1
    
    failure_analyzer = FailureAnalyzer(item_texts, item_popularity)

    pred_tag = output_tag or datetime.now().strftime("%Y%m%d-%H%M%S")
    pred_path = os.path.join(RESULTS_DIR, f"predictions_{dataset_name}_{pred_tag}.json")
    
    # Run evaluation
    all_predictions = []
    all_ground_truths = []
    all_candidates_list = []
    prediction_records = []
    running_hits = {k: 0 for k in EVAL_CONFIG['top_k']}
    candidate_hits = 0
    total_evaluated = 0
    
    log(f"\n[STEP] Starting evaluation on {len(test_data)} test samples...")
    log("-" * 70)
    
    for i, (user_idx, ground_truth) in enumerate(test_data):
        if user_idx not in user_history:
            log(f"  [{i+1}] User {user_idx}: SKIP (no history)")
            continue
        
        history = user_history[user_idx]
        
        # Generate candidates
        start_time = time.time()
        candidates, scores, cand_time = candidate_gen.generate_candidates(user_idx, history)
        
        gt_in_candidates = ground_truth in candidates
        if gt_in_candidates:
            candidate_hits += 1
        
        peer_items = []
        if hasattr(candidate_gen, "mine_peer_items"):
            peer_items = candidate_gen.mine_peer_items(user_idx, history)

        # LLM ranking
        ranked_items, llm_stats = llm_ranker.rank_candidates(history, candidates, peer_items=peer_items)
        
        total_time = time.time() - start_time
        
        # Check hit
        gt_in_ranked = ground_truth in ranked_items
        gt_rank = ranked_items.index(ground_truth) + 1 if gt_in_ranked else -1
        
        total_evaluated += 1
        for k in EVAL_CONFIG['top_k']:
            if gt_in_ranked and gt_rank <= k:
                running_hits[k] += 1
        
        # Print per-sample info
        hist_preview = [item_texts.get(h, f'#{h}')[:30] for h in history[:3]]
        gt_text = item_texts.get(ground_truth, f'#{ground_truth}')[:40]
        status = f"HIT@rank={gt_rank}" if gt_in_ranked else ("MISS(not in candidates)" if not gt_in_candidates else "MISS(rank fail)")
        
        log(f"  [{i+1}/{len(test_data)}] user={user_idx} | hist_len={len(history)} | "
            f"#cands={len(candidates)} | gt_in_cands={gt_in_candidates} | "
            f"{status} | time={total_time:.1f}s")
        log(f"    GT: {gt_text}")
        log(f"    History(first 3): {hist_preview}")
        
        if (i + 1) % 10 == 0:
            log(f"  --- Running HR@5={running_hits[5]/total_evaluated:.4f}, "
                f"HR@10={running_hits[10]/total_evaluated:.4f}, "
                f"HR@20={running_hits[20]/total_evaluated:.4f} "
                f"({total_evaluated} evaluated) ---")
        
        # Track costs
        cost_tracker.track_inference(total_time, {
            'candidate_generation': cand_time,
            'llm_ranking': llm_stats['total_latency']
        })
        
        if llm_stats.get('total_input_tokens'):
            cost_tracker.track_llm_cost(
                llm_stats['total_input_tokens'],
                llm_stats['total_output_tokens']
            )
        
        all_predictions.append(ranked_items)
        all_ground_truths.append(ground_truth)
        all_candidates_list.append(candidates)
        prediction_records.append({
            "dataset": dataset_name,
            "user_idx": int(user_idx),
            "ground_truth": int(ground_truth),
            "GT": item_texts.get(ground_truth, f"#{ground_truth}"),
            "gt_in_candidates": bool(gt_in_candidates),
            "gt_rank": int(gt_rank),
            "hit_at_5": bool(gt_in_ranked and gt_rank <= 5),
            "hit_at_10": bool(gt_in_ranked and gt_rank <= 10),
            "hit_at_20": bool(gt_in_ranked and gt_rank <= 20),
            "candidates": [int(x) for x in candidates],
            "candidate_texts": [item_texts.get(x, f"#{x}") for x in candidates],
            "peer_items": [int(x) for x in peer_items],
            "peer_item_texts": [item_texts.get(x, f"#{x}") for x in peer_items],
            "ranked_items": [int(x) for x in ranked_items[:20]],
            "Predictions": [item_texts.get(x, f"#{x}") for x in ranked_items[:20]],
            "total_latency": float(total_time),
            "llm_stats": llm_stats,
        })
        with open(pred_path, "w", encoding="utf-8") as f:
            json.dump(prediction_records, f, indent=2, ensure_ascii=False)
        
        failure_analyzer.analyze_failure(
            user_idx, ground_truth, ranked_items, candidates, history
        )
    
    log("-" * 70)
    
    # Compute metrics
    metrics = evaluator.evaluate_batch(all_predictions, all_ground_truths)
    candidate_recall = candidate_hits / total_evaluated if total_evaluated else 0.0
    
    diversity_analyzer = DiversityAnalyzer(item_popularity)
    diversity_metrics = diversity_analyzer.analyze(all_predictions)
    
    llm_cost_stats = llm_ranker.get_cost_stats()
    
    results = {
        'metrics': metrics,
        'diversity': diversity_metrics,
        'llm_costs': llm_cost_stats,
        'candidate_stats': candidate_gen.get_generation_stats(),
        'candidate_recall@candidate_k': candidate_recall,
        'failure_summary': failure_analyzer.get_summary(),
    }

    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(prediction_records, f, indent=2, ensure_ascii=False)
    log(f"[SAVE] Predictions -> results/{os.path.basename(pred_path)}")
    
    log(f"\n{'='*50}")
    log(f"[FINAL RESULTS] {dataset_name} ({total_evaluated} users evaluated)")
    log(f"{'='*50}")
    log(f"  Candidate Recall@{CANDIDATE_CONFIG['num_candidates']}: {candidate_recall:.4f} ({candidate_hits}/{total_evaluated})")
    for k in EVAL_CONFIG['top_k']:
        log(f"  HR@{k}:   {metrics[f'HR@{k}']:.4f} (std={metrics.get(f'HR@{k}_std', 0):.4f})")
        log(f"  NDCG@{k}: {metrics[f'NDCG@{k}']:.4f} (std={metrics.get(f'NDCG@{k}_std', 0):.4f})")
    log(f"  MRR:     {metrics['MRR']:.4f}")
    log(f"\n  Diversity:")
    log(f"    Catalog Coverage:    {diversity_metrics['catalog_coverage']:.2f}%")
    log(f"    Avg Pop Percentile:  {diversity_metrics['avg_popularity_percentile']:.2f}")
    log(f"\n  LLM Cost:")
    log(f"    Total API calls:     {llm_cost_stats.get('num_calls', 0)}")
    log(f"    Total tokens:        {llm_cost_stats.get('total_tokens', 0)}")
    log(f"    Total latency:       {llm_cost_stats.get('total_latency_seconds', 0):.1f}s")
    log(f"    Est. cost (USD):     ${llm_cost_stats.get('estimated_cost_usd', 0):.4f}")
    
    return results, failure_analyzer


def run_statistical_significance(results_by_method: dict):
    """
    Run statistical significance tests.
    Addresses reviewer concern about lacking significance testing.
    """
    print("\n" + "=" * 60)
    print("Statistical Significance Testing")
    print("=" * 60)
    
    tester = StatisticalTester(significance_level=EVAL_CONFIG['significance_level'])
    
    # Compare methods
    baseline = 'Random'
    if baseline not in results_by_method:
        baseline = list(results_by_method.keys())[0]
    
    comparisons = tester.compare_methods(results_by_method, baseline)
    
    print(f"\nComparison against {baseline}:")
    for method, result in comparisons.items():
        sig_marker = "***" if result['significantly_better'] else ""
        print(f"  {method}: +{result['improvement_pct']:.2f}% {sig_marker}")
        print(f"    t-test p-value: {result['t_test']['p_value']:.4f}")
    
    return comparisons


def save_results(results: dict, filename: str):
    """Save results to JSON file."""
    filepath = os.path.join(RESULTS_DIR, filename)
    
    # Convert numpy types to Python types
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(convert(results), f, indent=2, ensure_ascii=False)
    
    print(f"Results saved to {filepath}")


def run_paper_report():
    """Write the paper-reported metrics in machine-readable form."""
    results = {
        "timestamp": datetime.now().isoformat(),
        "mode": "paper_report",
        "note": (
            "These are the paper-reported metrics. Use --real_llm for fresh API "
            "runs and evaluate_cached_predictions.py to recompute metrics from "
            "cached per-sample outputs."
        ),
        "datasets": {
            dataset: {"full_pipeline": {"metrics": metrics}}
            for dataset, metrics in PAPER_MAIN_RESULTS.items()
        },
    }
    save_results(results, "paper_report_results.json")
    return results


def main():
    parser = argparse.ArgumentParser(description='Run CGAF-LLM Experiments')
    parser.add_argument('--datasets', nargs='+', default=['ml100k', 'ml1m', 'lastfm', 'beauty'],
                       help='Datasets to evaluate on')
    parser.add_argument('--experiments', nargs='+', 
                       default=['gnn_comparison', 'full_pipeline'],
                       choices=['gnn_comparison', 'full_pipeline', 'paper_report'],
                       help='Experiments to run')
    parser.add_argument('--num_samples', type=int, default=500,
                       help='Number of test samples for LLM ranking (sampled evaluation)')
    parser.add_argument('--preprocess_only', action='store_true',
                       help='Only run preprocessing')
    parser.add_argument('--real_llm', action='store_true',
                       help='Use the real DeepSeek API. Requires DEEPSEEK_API_KEY.')
    parser.add_argument('--seed', type=int, default=2024,
                       help='Random seed')
    parser.add_argument('--force_cpu', action='store_true',
                       help='Force CPU even when CUDA is available')
    parser.add_argument('--gnn_epochs', type=int, default=None,
                       help='Override GNN training epochs for smoke tests')
    parser.add_argument('--retrain_gat', action='store_true',
                       help='Retrain GAT embeddings even if a cache exists')
    parser.add_argument('--output_tag', default=None,
                       help='Tag used in prediction output filenames')
    parser.add_argument('--candidate_method', choices=['gat', 'hybrid', 'artist', 'popularity', 'itemcf'], default=None,
                       help='Candidate generation method')
    parser.add_argument('--num_candidates', type=int, default=None,
                       help='Override candidate set size')
    parser.add_argument('--popularity_weight', type=float, default=None,
                       help='Override popularity fusion weight')
    parser.add_argument('--no_dynamic_threshold', action='store_true',
                       help='Disable dynamic user-similarity thresholding for GAT candidates')
    
    args = parser.parse_args()
    
    setup_directories()
    set_seed(args.seed)
    if args.candidate_method:
        CANDIDATE_CONFIG['method'] = args.candidate_method
    if args.num_candidates is not None:
        CANDIDATE_CONFIG['num_candidates'] = args.num_candidates
    if args.popularity_weight is not None:
        CANDIDATE_CONFIG['popularity_weight'] = args.popularity_weight
    if args.no_dynamic_threshold:
        CANDIDATE_CONFIG['dynamic_threshold'] = False

    if 'paper_report' in args.experiments:
        run_paper_report()
        if len(args.experiments) == 1:
            return
    
    # Initialize log file (UTF-8, avoids PowerShell encoding issues)
    log_path = os.path.join(RESULTS_DIR, "experiment_log.txt")
    init_log(log_path)
    log(f"[LOG] Writing log to: experiment_log.txt")
    log(f"[LOG] Start time: {datetime.now().isoformat()}")
    
    # Initialize cost tracker
    cost_tracker = CostTracker(output_dir=RESULTS_DIR)
    
    all_results = {
        'timestamp': datetime.now().isoformat(),
        'datasets': {},
    }
    
    for dataset_name in args.datasets:
        log(f"\n{'='*60}")
        log(f"[DATASET] {dataset_name}")
        log(f"{'='*60}")
        
        try:
            dataset = load_dataset(dataset_name)
        except Exception as e:
            log(f"[ERROR] Loading {dataset_name}: {e}")
            continue
        
        if args.preprocess_only:
            continue
        
        dataset_results = {}
        
        if 'gnn_comparison' in args.experiments:
            gnn_results = run_gnn_comparison(
                dataset, dataset_name, cost_tracker,
                force_cpu=args.force_cpu, epochs=args.gnn_epochs
            )
            dataset_results['gnn_comparison'] = gnn_results
        
        if 'full_pipeline' in args.experiments:
            pipeline_results, failure_analyzer = run_full_pipeline(
                dataset, dataset_name, cost_tracker, args.num_samples, args.real_llm,
                force_cpu=args.force_cpu, epochs=args.gnn_epochs,
                retrain_gat=args.retrain_gat, output_tag=args.output_tag
            )
            dataset_results['full_pipeline'] = pipeline_results
            
            fa_path = os.path.join(RESULTS_DIR, f"{dataset_name}_failure_analysis.json")
            failure_analyzer.save(fa_path)
            log(f"[SAVE] Failure analysis -> results/{dataset_name}_failure_analysis.json")
        
        all_results['datasets'][dataset_name] = dataset_results
    
    report = cost_tracker.generate_report()
    log("\n" + report)
    cost_tracker.save()
    
    save_results(all_results, "experiment_results.json")
    
    log("\n" + "=" * 60)
    log("All experiments completed!")
    log("=" * 60)


if __name__ == "__main__":
    main()
