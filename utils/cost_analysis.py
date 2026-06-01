"""
Computational Cost Analysis Module
Addresses reviewer concern about lacking cost-benefit analysis
"""
import time
import psutil
import json
import os
from typing import Dict, List
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np


@dataclass
class CostRecord:
    """Record for a single operation's cost."""
    operation: str
    duration_seconds: float
    memory_mb: float
    timestamp: str
    extra_info: Dict = None


class CostTracker:
    """
    Comprehensive cost tracking for GAF-ZSRec experiments.
    Tracks GAT training time, LLM inference costs, and end-to-end latency.
    """
    
    def __init__(self, output_dir: str = None):
        self.records = []
        self.output_dir = output_dir
        self.process = psutil.Process()
        
        # Aggregate statistics
        self.gat_training_times = {}  # dataset -> time
        self.inference_latencies = []
        self.llm_costs = {
            'total_tokens': 0,
            'total_cost_usd': 0,
            'calls': 0
        }
    
    def get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / 1024 / 1024
    
    def record(self, operation: str, duration: float, extra_info: Dict = None):
        """Record a cost measurement."""
        record = CostRecord(
            operation=operation,
            duration_seconds=duration,
            memory_mb=self.get_memory_usage(),
            timestamp=datetime.now().isoformat(),
            extra_info=extra_info or {}
        )
        self.records.append(record)
        return record
    
    def track_gat_training(self, dataset: str, duration: float, 
                          num_epochs: int, num_params: int):
        """Track GAT training cost."""
        self.gat_training_times[dataset] = {
            'duration_seconds': duration,
            'num_epochs': num_epochs,
            'num_params': num_params,
            'time_per_epoch': duration / num_epochs if num_epochs > 0 else 0
        }
        
        self.record('gat_training', duration, {
            'dataset': dataset,
            'num_epochs': num_epochs,
            'num_params': num_params
        })
    
    def track_inference(self, duration: float, components: Dict[str, float] = None):
        """Track end-to-end inference latency."""
        self.inference_latencies.append({
            'total': duration,
            'components': components or {}
        })
        
        self.record('inference', duration, {'components': components})
    
    def track_llm_cost(self, input_tokens: int, output_tokens: int,
                      model: str = 'gpt-4'):
        """Track LLM API cost."""
        # Pricing (as of 2024)
        pricing = {
            'gpt-4': {'input': 0.03, 'output': 0.06},
            'gpt-4-turbo': {'input': 0.01, 'output': 0.03},
            'gpt-3.5-turbo': {'input': 0.0005, 'output': 0.0015},
        }
        
        rates = pricing.get(model, pricing['gpt-4'])
        cost = (input_tokens / 1000 * rates['input'] + 
               output_tokens / 1000 * rates['output'])
        
        self.llm_costs['total_tokens'] += input_tokens + output_tokens
        self.llm_costs['total_cost_usd'] += cost
        self.llm_costs['calls'] += 1
        
        self.record('llm_call', 0, {
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'cost_usd': cost,
            'model': model
        })
    
    def get_summary(self) -> Dict:
        """Get comprehensive cost summary."""
        summary = {
            'gat_training': self.gat_training_times,
            'inference': {
                'total_requests': len(self.inference_latencies),
                'avg_latency_ms': np.mean([r['total'] for r in self.inference_latencies]) * 1000 if self.inference_latencies else 0,
                'p50_latency_ms': np.percentile([r['total'] for r in self.inference_latencies], 50) * 1000 if self.inference_latencies else 0,
                'p95_latency_ms': np.percentile([r['total'] for r in self.inference_latencies], 95) * 1000 if self.inference_latencies else 0,
                'p99_latency_ms': np.percentile([r['total'] for r in self.inference_latencies], 99) * 1000 if self.inference_latencies else 0,
            },
            'llm_costs': {
                **self.llm_costs,
                'avg_tokens_per_call': self.llm_costs['total_tokens'] / max(1, self.llm_costs['calls']),
                'avg_cost_per_call': self.llm_costs['total_cost_usd'] / max(1, self.llm_costs['calls']),
            },
            'memory_peak_mb': max([r.memory_mb for r in self.records]) if self.records else 0,
        }
        
        # Compute component breakdown if available
        if self.inference_latencies:
            component_times = {}
            for record in self.inference_latencies:
                for comp, time_val in record.get('components', {}).items():
                    if comp not in component_times:
                        component_times[comp] = []
                    component_times[comp].append(time_val)
            
            summary['inference']['component_breakdown'] = {
                comp: {
                    'avg_ms': np.mean(times) * 1000,
                    'pct_of_total': np.mean(times) / np.mean([r['total'] for r in self.inference_latencies]) * 100
                }
                for comp, times in component_times.items()
            }
        
        return summary
    
    def generate_report(self) -> str:
        """Generate a formatted cost report."""
        summary = self.get_summary()
        
        report = []
        report.append("=" * 60)
        report.append("COMPUTATIONAL COST ANALYSIS REPORT")
        report.append("=" * 60)
        
        # GAT Training
        report.append("\n## GAT Training Costs")
        for dataset, info in summary['gat_training'].items():
            report.append(f"\n{dataset}:")
            report.append(f"  - Total time: {info['duration_seconds']:.2f} seconds")
            report.append(f"  - Epochs: {info['num_epochs']}")
            report.append(f"  - Time per epoch: {info['time_per_epoch']:.2f} seconds")
            report.append(f"  - Parameters: {info['num_params']:,}")
        
        # Inference Latency
        report.append("\n## Inference Latency")
        inf = summary['inference']
        report.append(f"  - Total requests: {inf['total_requests']}")
        report.append(f"  - Average latency: {inf['avg_latency_ms']:.2f} ms")
        report.append(f"  - P50 latency: {inf['p50_latency_ms']:.2f} ms")
        report.append(f"  - P95 latency: {inf['p95_latency_ms']:.2f} ms")
        report.append(f"  - P99 latency: {inf['p99_latency_ms']:.2f} ms")
        
        if 'component_breakdown' in inf:
            report.append("\n  Component Breakdown:")
            for comp, info in inf['component_breakdown'].items():
                report.append(f"    - {comp}: {info['avg_ms']:.2f} ms ({info['pct_of_total']:.1f}%)")
        
        # LLM Costs
        report.append("\n## LLM API Costs")
        llm = summary['llm_costs']
        report.append(f"  - Total API calls: {llm['calls']}")
        report.append(f"  - Total tokens: {llm['total_tokens']:,}")
        report.append(f"  - Avg tokens per call: {llm['avg_tokens_per_call']:.0f}")
        report.append(f"  - Total cost: ${llm['total_cost_usd']:.4f}")
        report.append(f"  - Avg cost per call: ${llm['avg_cost_per_call']:.6f}")
        
        # Memory
        report.append("\n## Memory Usage")
        report.append(f"  - Peak memory: {summary['memory_peak_mb']:.2f} MB")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)
    
    def save(self, filename: str = "cost_analysis.json"):
        """Save cost analysis to file."""
        if self.output_dir:
            filepath = os.path.join(self.output_dir, filename)
        else:
            filepath = filename
        
        data = {
            'summary': self.get_summary(),
            'records': [asdict(r) for r in self.records]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Cost analysis saved to {filepath}")


class LatencyBenchmark:
    """Benchmark latency for different components."""
    
    def __init__(self):
        self.benchmarks = {}
    
    def benchmark_gnn_inference(self, model, edge_index, num_runs: int = 100):
        """Benchmark GNN inference time."""
        import torch
        
        times = []
        for _ in range(num_runs):
            start = time.time()
            with torch.no_grad():
                _ = model(edge_index)
            times.append(time.time() - start)
        
        self.benchmarks['gnn_inference'] = {
            'mean_ms': np.mean(times) * 1000,
            'std_ms': np.std(times) * 1000,
            'min_ms': np.min(times) * 1000,
            'max_ms': np.max(times) * 1000,
        }
        
        return self.benchmarks['gnn_inference']
    
    def benchmark_candidate_generation(self, generator, user_idx, 
                                       user_history, num_runs: int = 100):
        """Benchmark candidate generation time."""
        times = []
        for _ in range(num_runs):
            start = time.time()
            _ = generator.generate_candidates(user_idx, user_history)
            times.append(time.time() - start)
        
        self.benchmarks['candidate_generation'] = {
            'mean_ms': np.mean(times) * 1000,
            'std_ms': np.std(times) * 1000,
        }
        
        return self.benchmarks['candidate_generation']
    
    def get_full_pipeline_estimate(self, llm_latency_ms: float = 2000) -> Dict:
        """Estimate full pipeline latency."""
        gnn = self.benchmarks.get('gnn_inference', {'mean_ms': 10})
        cand = self.benchmarks.get('candidate_generation', {'mean_ms': 5})
        
        total = gnn['mean_ms'] + cand['mean_ms'] + llm_latency_ms
        
        return {
            'gnn_inference_ms': gnn['mean_ms'],
            'candidate_generation_ms': cand['mean_ms'],
            'llm_ranking_ms': llm_latency_ms,
            'total_ms': total,
            'breakdown_pct': {
                'gnn': gnn['mean_ms'] / total * 100,
                'candidate': cand['mean_ms'] / total * 100,
                'llm': llm_latency_ms / total * 100,
            }
        }
