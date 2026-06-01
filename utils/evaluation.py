"""
Evaluation Module for GAF-ZSRec
Implements metrics and statistical significance testing
"""
import numpy as np
from typing import List, Dict, Tuple
from scipy import stats
from collections import defaultdict


def hit_rate_at_k(ranked_items: List[int], ground_truth: int, k: int) -> float:
    """Compute Hit Rate @ K."""
    return 1.0 if ground_truth in ranked_items[:k] else 0.0


def ndcg_at_k(ranked_items: List[int], ground_truth: int, k: int) -> float:
    """Compute NDCG @ K."""
    for i, item in enumerate(ranked_items[:k]):
        if item == ground_truth:
            return 1.0 / np.log2(i + 2)
    return 0.0


def mrr(ranked_items: List[int], ground_truth: int) -> float:
    """Compute Mean Reciprocal Rank."""
    for i, item in enumerate(ranked_items):
        if item == ground_truth:
            return 1.0 / (i + 1)
    return 0.0


def precision_at_k(ranked_items: List[int], ground_truth: int, k: int) -> float:
    """Compute Precision @ K."""
    hits = 1 if ground_truth in ranked_items[:k] else 0
    return hits / k


class Evaluator:
    """Comprehensive evaluator for recommendation experiments."""
    
    def __init__(self, k_values: List[int] = [5, 10, 20]):
        self.k_values = k_values
        self.results = defaultdict(list)
    
    def evaluate_single(self, ranked_items: List[int], 
                       ground_truth: int) -> Dict[str, float]:
        """Evaluate a single recommendation."""
        metrics = {}
        
        for k in self.k_values:
            metrics[f'HR@{k}'] = hit_rate_at_k(ranked_items, ground_truth, k)
            metrics[f'NDCG@{k}'] = ndcg_at_k(ranked_items, ground_truth, k)
        
        metrics['MRR'] = mrr(ranked_items, ground_truth)
        
        return metrics
    
    def evaluate_batch(self, all_ranked_items: List[List[int]], 
                      all_ground_truths: List[int]) -> Dict[str, float]:
        """Evaluate a batch of recommendations."""
        batch_metrics = defaultdict(list)
        
        for ranked_items, ground_truth in zip(all_ranked_items, all_ground_truths):
            metrics = self.evaluate_single(ranked_items, ground_truth)
            for name, value in metrics.items():
                batch_metrics[name].append(value)
        
        # Compute averages
        avg_metrics = {}
        for name, values in batch_metrics.items():
            avg_metrics[name] = np.mean(values)
            avg_metrics[f'{name}_std'] = np.std(values)
        
        return avg_metrics
    
    def add_run_results(self, run_id: int, metrics: Dict[str, float]):
        """Add results from one experimental run."""
        for name, value in metrics.items():
            if not name.endswith('_std'):
                self.results[name].append(value)
    
    def get_final_results(self) -> Dict[str, Dict]:
        """Get final results with confidence intervals."""
        final = {}
        
        for metric_name, values in self.results.items():
            values = np.array(values)
            n = len(values)
            
            mean = np.mean(values)
            std = np.std(values, ddof=1) if n > 1 else 0
            se = std / np.sqrt(n) if n > 1 else 0
            
            # 95% confidence interval
            if n > 1:
                ci = stats.t.interval(0.95, n-1, loc=mean, scale=se)
            else:
                ci = (mean, mean)
            
            final[metric_name] = {
                'mean': mean,
                'std': std,
                'se': se,
                'ci_lower': ci[0],
                'ci_upper': ci[1],
                'n_runs': n
            }
        
        return final


class StatisticalTester:
    """
    Statistical significance testing for comparing methods.
    Addresses reviewer concern about lacking statistical significance tests.
    """
    
    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level
    
    def paired_t_test(self, scores1: List[float], scores2: List[float]) -> Dict:
        """
        Paired t-test for comparing two methods on same test set.
        """
        scores1 = np.array(scores1)
        scores2 = np.array(scores2)
        
        t_stat, p_value = stats.ttest_rel(scores1, scores2)
        
        mean_diff = np.mean(scores1 - scores2)
        std_diff = np.std(scores1 - scores2, ddof=1)
        
        significant = p_value < self.significance_level
        
        return {
            't_statistic': t_stat,
            'p_value': p_value,
            'mean_difference': mean_diff,
            'std_difference': std_diff,
            'significant': significant,
            'significance_level': self.significance_level
        }
    
    def wilcoxon_test(self, scores1: List[float], scores2: List[float]) -> Dict:
        """
        Wilcoxon signed-rank test (non-parametric alternative).
        """
        scores1 = np.array(scores1)
        scores2 = np.array(scores2)
        
        try:
            stat, p_value = stats.wilcoxon(scores1, scores2)
        except ValueError:
            # All differences are zero
            return {
                'statistic': 0,
                'p_value': 1.0,
                'significant': False
            }
        
        return {
            'statistic': stat,
            'p_value': p_value,
            'significant': p_value < self.significance_level
        }
    
    def compare_methods(self, method_results: Dict[str, List[float]], 
                       baseline_name: str) -> Dict[str, Dict]:
        """
        Compare all methods against a baseline.
        
        Args:
            method_results: Dict mapping method names to lists of per-sample scores
            baseline_name: Name of the baseline method
            
        Returns:
            Dictionary of statistical test results
        """
        if baseline_name not in method_results:
            raise ValueError(f"Baseline {baseline_name} not in results")
        
        baseline_scores = method_results[baseline_name]
        comparisons = {}
        
        for method_name, scores in method_results.items():
            if method_name == baseline_name:
                continue
            
            t_test = self.paired_t_test(scores, baseline_scores)
            wilcoxon = self.wilcoxon_test(scores, baseline_scores)
            
            improvement = (np.mean(scores) - np.mean(baseline_scores)) / np.mean(baseline_scores) * 100
            
            comparisons[method_name] = {
                'improvement_pct': improvement,
                't_test': t_test,
                'wilcoxon': wilcoxon,
                'significantly_better': t_test['significant'] and improvement > 0
            }
        
        return comparisons


class DiversityAnalyzer:
    """
    Analyze recommendation diversity and popularity bias.
    Addresses reviewer concern about potential popularity bias.
    """
    
    def __init__(self, item_popularity: np.ndarray):
        self.item_popularity = item_popularity
        self.popularity_percentiles = self._compute_percentiles()
    
    def _compute_percentiles(self) -> np.ndarray:
        """Compute popularity percentile for each item."""
        ranks = stats.rankdata(self.item_popularity)
        return ranks / len(ranks) * 100
    
    def catalog_coverage(self, all_recommendations: List[List[int]], 
                        k: int = 10) -> float:
        """
        Compute catalog coverage: % of items ever recommended.
        """
        recommended_items = set()
        for rec_list in all_recommendations:
            recommended_items.update(rec_list[:k])
        
        return len(recommended_items) / len(self.item_popularity) * 100
    
    def average_popularity_percentile(self, all_recommendations: List[List[int]], 
                                      k: int = 10) -> float:
        """
        Compute average popularity percentile of recommended items.
        Lower is better (recommending less popular items).
        """
        percentiles = []
        for rec_list in all_recommendations:
            for item in rec_list[:k]:
                if item < len(self.popularity_percentiles):
                    percentiles.append(self.popularity_percentiles[item])
        
        return np.mean(percentiles) if percentiles else 0
    
    def long_tail_ratio(self, all_recommendations: List[List[int]], 
                       k: int = 10, tail_threshold: float = 0.2) -> float:
        """
        Compute ratio of long-tail items in recommendations.
        Long-tail = items in bottom tail_threshold of popularity.
        """
        tail_items = np.where(self.popularity_percentiles <= tail_threshold * 100)[0]
        tail_set = set(tail_items)
        
        total_items = 0
        tail_count = 0
        
        for rec_list in all_recommendations:
            for item in rec_list[:k]:
                total_items += 1
                if item in tail_set:
                    tail_count += 1
        
        return tail_count / total_items * 100 if total_items > 0 else 0
    
    def analyze(self, all_recommendations: List[List[int]], 
               k: int = 10) -> Dict[str, float]:
        """Comprehensive diversity analysis."""
        return {
            'catalog_coverage': self.catalog_coverage(all_recommendations, k),
            'avg_popularity_percentile': self.average_popularity_percentile(all_recommendations, k),
            'long_tail_ratio': self.long_tail_ratio(all_recommendations, k),
        }
