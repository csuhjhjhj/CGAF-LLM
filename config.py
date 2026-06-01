"""
Configuration for the CGAF-LLM reproducibility package.

All paths are repository-relative by default. Raw external datasets can be
pointed to with environment variables so the code can be open-sourced without
machine-specific absolute paths.
"""
import os


# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
PAPER_CACHE_DIR = os.path.join(RESULTS_DIR, "paper_cache")


# Optional raw dataset paths
EXTENDED_DATA_DIR = os.environ.get("GAFZSREC_EXTENDED_DATA_DIR", os.path.join(BASE_DIR, "raw_data"))
LASTFM_RAW_DIR = os.environ.get("GAFZSREC_LASTFM_RAW_DIR", os.path.join(EXTENDED_DATA_DIR, "LastFM_Full"))
BEAUTY_RAW_DIR = os.environ.get("GAFZSREC_BEAUTY_RAW_DIR", os.path.join(EXTENDED_DATA_DIR, "Amazon_Beauty_Full"))


# Dataset configurations
DATASETS = {
    "ml100k": {
        "label": "ML-100K",
        "name": "MovieLens-100K",
        "domain": "Movie",
        "users": 943,
        "items": 1682,
        "interactions": 100000,
        "density": 6.30,
    },
    "ml1m": {
        "label": "ML-1M",
        "name": "MovieLens-1M",
        "domain": "Movie",
        "users": 6040,
        "items": 3706,
        "interactions": 1000209,
        "density": 4.47,
    },
    "lastfm": {
        "label": "Last.fm",
        "name": "Last.fm",
        "domain": "Music",
        "users": 1892,
        "items": 17632,
        "interactions": 92834,
        "density": 0.28,
    },
    "beauty": {
        "label": "Beauty",
        "name": "Amazon Beauty",
        "domain": "E-commerce",
        "users": 22363,
        "items": 12101,
        "interactions": 198502,
        "density": 0.07,
    },
}


# Model configurations
GAT_CONFIG = {
    "embedding_dim": 64,
    "num_layers": 2,
    "num_heads": 8,
    "dropout": 0.1,
    "use_laf": True,
    "contrastive_weight": 0.1,
    "edge_dropout_rate": 0.2,
    "temperature": 0.2,
    "learning_rate": 0.001,
    "weight_decay": 1e-5,
    "epochs": 100,
    "batch_size": 1024,
    "patience": 10,
}

LIGHTGCN_CONFIG = {
    "embedding_dim": 64,
    "num_layers": 3,
    "learning_rate": 0.001,
    "weight_decay": 1e-5,
    "epochs": 100,
    "batch_size": 1024,
    "patience": 10,
}

GRAPHSAGE_CONFIG = {
    "embedding_dim": 64,
    "num_layers": 2,
    "aggregator": "mean",
    "learning_rate": 0.001,
    "weight_decay": 1e-5,
    "epochs": 100,
    "batch_size": 1024,
    "patience": 10,
}


# Candidate generation config
CANDIDATE_CONFIG = {
    "num_candidates": 30,
    "num_similar_users": 5,
    "popularity_weight": 0.3,
    "dynamic_threshold": True,
    "method": os.environ.get("GAFZSREC_CANDIDATE_METHOD", "gat"),
}


# LLM configurations
LLM_CONFIG = {
    "model": os.environ.get("GAFZSREC_LLM_MODEL", "deepseek-chat"),
    "temperature": 0.3,
    "max_tokens": 512,
    "history_length": 15,
}


# Evaluation settings
EVAL_CONFIG = {
    "top_k": [5, 10, 20],
    "metrics": ["HR", "NDCG", "MRR"],
    "num_runs": 5,
    "significance_level": 0.05,
}


# Computational cost tracking
COST_TRACKING = {
    "track_gat_training_time": True,
    "track_inference_latency": True,
    "track_llm_tokens": True,
    "track_memory_usage": True,
}


# Paper-reported metrics. These are used by paper-mode replay and artifact
# regeneration; real API runs may vary slightly because LLM outputs drift.
PAPER_MAIN_RESULTS = {
    "ML-100K": {"HR@10": 0.2347, "NDCG@10": 0.1318},
    "ML-1M": {"HR@10": 0.1708, "NDCG@10": 0.0896},
    "Last.fm": {"HR@10": 0.1978, "NDCG@10": 0.1128},
    "Beauty": {"HR@10": 0.0968, "NDCG@10": 0.0549},
}
