"""
Systematic Failure Analysis Module
Addresses reviewer concern about insufficient failure analysis
"""
import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict
from dataclasses import dataclass
import json


@dataclass
class FailureCase:
    """Represents a single failure case for analysis."""
    user_idx: int
    ground_truth: int
    predicted_items: List[int]
    candidates: List[int]
    user_history: List[int]
    error_type: str
    details: Dict


class FailureAnalyzer:
    """
    Systematic analysis of recommendation failures.
    
    Error Categories:
    1. Candidate Miss: Ground truth not in candidate set (upstream failure)
    2. Ranking Miss: Ground truth in candidates but ranked poorly (LLM failure)
    3. Popularity Bias: Recommended popular items over niche preferences
    4. Genre/Category Mismatch: Recommended wrong category items
    """
    
    def __init__(self, item_texts: Dict[int, str], 
                 item_popularity: np.ndarray = None,
                 item_categories: Dict[int, str] = None):
        self.item_texts = item_texts
        self.item_popularity = item_popularity
        self.item_categories = item_categories or {}
        
        self.failure_cases = []
        self.error_counts = defaultdict(int)
        self.error_details = defaultdict(list)
    
    def analyze_failure(self, user_idx: int, ground_truth: int,
                       predicted_items: List[int], candidates: List[int],
                       user_history: List[int], k: int = 10) -> FailureCase:
        """
        Analyze a single failure case.
        
        Returns:
            FailureCase with error type and details
        """
        # Check if it's actually a failure
        if ground_truth in predicted_items[:k]:
            return None  # Not a failure
        
        details = {
            'ground_truth_text': self.item_texts.get(ground_truth, f"Item {ground_truth}"),
            'top_predictions': [self.item_texts.get(i, f"Item {i}") for i in predicted_items[:5]],
        }
        
        # Classify error type
        if ground_truth not in candidates:
            error_type = "candidate_miss"
            details['reason'] = "Ground truth item not in candidate set"
            
        elif ground_truth in candidates:
            rank_in_candidates = candidates.index(ground_truth)
            rank_in_predictions = predicted_items.index(ground_truth) if ground_truth in predicted_items else -1
            
            details['rank_in_candidates'] = rank_in_candidates
            details['rank_in_predictions'] = rank_in_predictions
            
            # Check for popularity bias
            if self.item_popularity is not None:
                gt_popularity = self.item_popularity[ground_truth] if ground_truth < len(self.item_popularity) else 0
                pred_popularity = np.mean([
                    self.item_popularity[i] if i < len(self.item_popularity) else 0 
                    for i in predicted_items[:k]
                ])
                
                details['gt_popularity'] = float(gt_popularity)
                details['avg_pred_popularity'] = float(pred_popularity)
                
                if pred_popularity > gt_popularity * 2:
                    error_type = "popularity_bias"
                    details['reason'] = "LLM favored popular items over ground truth"
                else:
                    error_type = "ranking_miss"
                    details['reason'] = "LLM failed to rank ground truth highly"
            else:
                error_type = "ranking_miss"
                details['reason'] = "Ground truth in candidates but poorly ranked"
        else:
            error_type = "unknown"
            details['reason'] = "Unknown error type"
        
        # Check for category mismatch
        if self.item_categories:
            gt_category = self.item_categories.get(ground_truth, "unknown")
            pred_categories = [self.item_categories.get(i, "unknown") for i in predicted_items[:k]]
            
            category_match_rate = sum(1 for c in pred_categories if c == gt_category) / k
            details['gt_category'] = gt_category
            details['category_match_rate'] = category_match_rate
            
            if category_match_rate < 0.3 and error_type == "ranking_miss":
                error_type = "category_mismatch"
                details['reason'] = "Recommended items from wrong category"
        
        # Create failure case
        case = FailureCase(
            user_idx=user_idx,
            ground_truth=ground_truth,
            predicted_items=predicted_items[:k],
            candidates=candidates,
            user_history=user_history[-10:],
            error_type=error_type,
            details=details
        )
        
        self.failure_cases.append(case)
        self.error_counts[error_type] += 1
        self.error_details[error_type].append(details)
        
        return case
    
    def analyze_user_sparsity(self) -> Dict:
        """Analyze correlation between user activity and failures."""
        sparse_user_failures = 0
        active_user_failures = 0
        
        for case in self.failure_cases:
            history_len = len(case.user_history)
            if history_len < 10:
                sparse_user_failures += 1
            else:
                active_user_failures += 1
        
        total = len(self.failure_cases)
        return {
            'sparse_user_failures': sparse_user_failures,
            'active_user_failures': active_user_failures,
            'sparse_user_pct': sparse_user_failures / total * 100 if total > 0 else 0,
            'active_user_pct': active_user_failures / total * 100 if total > 0 else 0,
        }
    
    def analyze_item_characteristics(self) -> Dict:
        """Analyze characteristics of failed items."""
        if self.item_popularity is None:
            return {}
        
        failed_item_popularities = []
        for case in self.failure_cases:
            gt = case.ground_truth
            if gt < len(self.item_popularity):
                failed_item_popularities.append(self.item_popularity[gt])
        
        if not failed_item_popularities:
            return {}
        
        # Compute percentiles
        all_pops = self.item_popularity[self.item_popularity > 0]
        
        return {
            'avg_failed_item_popularity': float(np.mean(failed_item_popularities)),
            'median_failed_item_popularity': float(np.median(failed_item_popularities)),
            'avg_all_item_popularity': float(np.mean(all_pops)),
            'pct_longtail_failures': sum(1 for p in failed_item_popularities 
                                        if p < np.percentile(all_pops, 20)) / len(failed_item_popularities) * 100
        }
    
    def get_error_distribution(self) -> Dict:
        """Get distribution of error types."""
        total = sum(self.error_counts.values())
        
        distribution = {}
        for error_type, count in self.error_counts.items():
            distribution[error_type] = {
                'count': count,
                'percentage': count / total * 100 if total > 0 else 0
            }
        
        return distribution
    
    def get_recoverable_errors(self) -> Dict:
        """
        Analyze which errors are recoverable at different pipeline stages.
        
        Candidate Miss: Not recoverable by LLM (upstream failure)
        Ranking Miss/Popularity Bias/Category Mismatch: Potentially recoverable with better prompting
        """
        recoverable = 0
        not_recoverable = 0
        
        for case in self.failure_cases:
            if case.error_type == "candidate_miss":
                not_recoverable += 1
            else:
                recoverable += 1
        
        total = len(self.failure_cases)
        
        return {
            'candidate_generation_errors': not_recoverable,
            'llm_ranking_errors': recoverable,
            'candidate_pct': not_recoverable / total * 100 if total > 0 else 0,
            'llm_pct': recoverable / total * 100 if total > 0 else 0,
        }
    
    def get_summary(self) -> Dict:
        """Get comprehensive failure analysis summary."""
        return {
            'total_failures': len(self.failure_cases),
            'error_distribution': self.get_error_distribution(),
            'recoverability': self.get_recoverable_errors(),
            'user_sparsity_analysis': self.analyze_user_sparsity(),
            'item_characteristics': self.analyze_item_characteristics(),
        }
    
    def get_example_cases(self, error_type: str = None, n: int = 5) -> List[Dict]:
        """Get example failure cases for qualitative analysis."""
        cases = self.failure_cases
        
        if error_type:
            cases = [c for c in cases if c.error_type == error_type]
        
        examples = []
        for case in cases[:n]:
            examples.append({
                'user_idx': case.user_idx,
                'error_type': case.error_type,
                'ground_truth': self.item_texts.get(case.ground_truth, f"Item {case.ground_truth}"),
                'top_predictions': case.details.get('top_predictions', []),
                'reason': case.details.get('reason', 'Unknown'),
                'user_history_sample': [
                    self.item_texts.get(i, f"Item {i}") for i in case.user_history[-5:]
                ]
            })
        
        return examples
    
    def generate_report(self) -> str:
        """Generate a formatted failure analysis report."""
        summary = self.get_summary()
        
        report = []
        report.append("=" * 60)
        report.append("SYSTEMATIC FAILURE ANALYSIS REPORT")
        report.append("=" * 60)
        
        report.append(f"\nTotal Failures Analyzed: {summary['total_failures']}")
        
        # Error Distribution
        report.append("\n## Error Type Distribution")
        for error_type, info in summary['error_distribution'].items():
            report.append(f"  - {error_type}: {info['count']} ({info['percentage']:.1f}%)")
        
        # Recoverability
        report.append("\n## Error Recoverability")
        rec = summary['recoverability']
        report.append(f"  - Candidate Generation Errors: {rec['candidate_generation_errors']} ({rec['candidate_pct']:.1f}%)")
        report.append(f"  - LLM Ranking Errors: {rec['llm_ranking_errors']} ({rec['llm_pct']:.1f}%)")
        
        # User Sparsity
        report.append("\n## User Activity Analysis")
        sparsity = summary['user_sparsity_analysis']
        report.append(f"  - Sparse User Failures (<10 history): {sparsity['sparse_user_pct']:.1f}%")
        report.append(f"  - Active User Failures: {sparsity['active_user_pct']:.1f}%")
        
        # Item Characteristics
        if summary['item_characteristics']:
            report.append("\n## Failed Item Characteristics")
            item_char = summary['item_characteristics']
            report.append(f"  - Avg Failed Item Popularity: {item_char['avg_failed_item_popularity']:.2f}")
            report.append(f"  - Avg All Item Popularity: {item_char['avg_all_item_popularity']:.2f}")
            report.append(f"  - Long-tail Item Failure Rate: {item_char['pct_longtail_failures']:.1f}%")
        
        # Example Cases
        report.append("\n## Example Failure Cases")
        for error_type in ['candidate_miss', 'ranking_miss', 'popularity_bias']:
            examples = self.get_example_cases(error_type, n=2)
            if examples:
                report.append(f"\n### {error_type.replace('_', ' ').title()}")
                for i, ex in enumerate(examples):
                    report.append(f"\n  Case {i+1}:")
                    report.append(f"    Ground Truth: {ex['ground_truth']}")
                    report.append(f"    Top Predictions: {', '.join(ex['top_predictions'][:3])}")
                    report.append(f"    Reason: {ex['reason']}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)
    
    def save(self, filepath: str):
        """Save failure analysis to JSON file."""
        data = {
            'summary': self.get_summary(),
            'examples': {
                error_type: self.get_example_cases(error_type, n=10)
                for error_type in self.error_counts.keys()
            }
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"Failure analysis saved to {filepath}")
