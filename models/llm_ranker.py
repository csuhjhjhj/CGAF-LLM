"""
LLM-based ranking module for CGAF-LLM.

Implements multi-step prompting and Graph-Aware Prompting (GAP), where
graph-mined peer items are injected as collaborative evidence in the final
ranking prompt.
"""
import time
import json
import os
import asyncio
import aiohttp
from typing import List, Dict, Tuple
try:
    import tiktoken
except ImportError:
    tiktoken = None

# DeepSeek API Configuration. Set DEEPSEEK_API_KEY in the environment for real API runs.
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
CONCURRENT_LIMIT = 10
MAX_RETRIES = 3


class LLMRanker:
    """
    Multi-step LLM-based ranking for zero-shot recommendation.
    Uses DeepSeek API for real LLM inference.
    Tracks token usage and latency for computational cost analysis.
    """
    
    def __init__(self, item_texts: Dict[int, str], model: str = "deepseek-chat",
                 history_length: int = 15):
        self.item_texts = item_texts
        self.model = model
        self.history_length = history_length
        self.api_key = DEEPSEEK_API_KEY
        self.base_url = DEEPSEEK_BASE_URL
        
        # Initialize tokenizer for cost estimation
        try:
            if tiktoken is None:
                raise ImportError("tiktoken is not installed")
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except:
            self.tokenizer = None
        
        # Cost tracking
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_latency = 0
        self.num_calls = 0
        self.step_latencies = {'step1': [], 'step2': [], 'step3': []}
        self.ranking_mode = os.environ.get("GAFZSREC_RANKING_MODE", "direct").lower()
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        return max(1, len(text) // 4)
    
    def get_item_text(self, item_idx: int) -> str:
        """Get text description for an item."""
        return self.item_texts.get(item_idx, f"Item {item_idx}")
    
    def create_step1_prompt(self, user_history: List[int]) -> str:
        """
        Step 1: Preference Summarization
        Ask LLM to summarize user preferences based on history.
        """
        history_items = user_history[-self.history_length:]
        history_texts = [self.get_item_text(item) for item in history_items]
        
        prompt = f"""Based on the user's interaction history, summarize their preferences in 2-3 sentences.

User's Recent Interactions:
{chr(10).join([f"- {text}" for text in history_texts])}

Summarize the user's preferences:"""
        
        return prompt
    
    def create_step2_prompt(self, preference_summary: str, 
                            candidates: List[int]) -> str:
        """
        Step 2: Representative Selection
        Select most representative items from candidates.
        """
        candidate_texts = [f"{i+1}. {self.get_item_text(item)}" 
                          for i, item in enumerate(candidates)]
        
        prompt = f"""Based on the user's preferences, select the 10 most relevant items from the candidates.

User Preferences: {preference_summary}

Candidate Items:
{chr(10).join(candidate_texts)}

Output the numbers of the top 10 most relevant items (comma-separated):"""
        
        return prompt
    
    def create_step3_prompt(self, preference_summary: str,
                            selected_items: List[int],
                            candidates: List[int]) -> str:
        """
        Step 3: Final Ranking
        Rank the selected items for final recommendation.
        """
        selected_texts = [f"{i+1}. {self.get_item_text(candidates[idx])}" 
                         for i, idx in enumerate(selected_items[:10])]
        
        prompt = f"""Rank these items from most to least likely to interest the user.

User Preferences: {preference_summary}

Items to Rank:
{chr(10).join(selected_texts)}

Output the ranking as numbers (most relevant first, comma-separated):"""
        
        return prompt

    def create_direct_prompt(self, user_history: List[int], candidates: List[int],
                             peer_items: List[int] | None = None) -> str:
        """Single prompt used for direct top-10 ranking from the full candidate set."""
        history_items = user_history[-self.history_length:]
        history_text = ", ".join(self.get_item_text(item) for item in history_items)
        candidate_text = ", ".join(self.get_item_text(item) for item in candidates)
        peer_text = ", ".join(self.get_item_text(item) for item in (peer_items or []))
        collaborative_block = (
            f"\nCollaborative Signal (users with similar graph preferences often interacted with): {peer_text}\n"
            if peer_text else ""
        )

        return f"""Candidate Set (candidate items): {candidate_text}
The items I have interacted with (history): {history_text}
{collaborative_block}

Step 1: What features are most important to me when selecting items? Consider:
1. Preferred categories, artists, genres, or product types
2. Themes and topics
3. Style and tone

Step 2: Select 3-5 most representative items from my history.

Step 3: From the Candidate Set, recommend exactly 10 items.
Focus on items that align with both my personal preferences and the collaborative signal when it is provided.
Important: Use ONLY this format for recommendations:
[1. Item Name]
[2. Item Name]
...
[10. Item Name]
No explanations needed. Just the numbered list.
Answer:"""
    
    def call_llm_sync(self, prompt: str, step: str) -> Tuple[str, float, int, int]:
        """
        Call DeepSeek API synchronously.
        Returns: (response, latency, input_tokens, output_tokens)
        """
        import requests

        input_tokens = self.count_tokens(prompt) if self.tokenizer else len(prompt) // 4
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set. Use offline mode or set the environment variable.")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a recommendation assistant. Follow instructions precisely and output in the requested format."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 512
        }
        
        start_time = time.time()
        
        for retry in range(MAX_RETRIES):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=60
                )
                
                if response.status_code == 200:
                    result_json = response.json()
                    result = result_json['choices'][0]['message']['content']
                    output_tokens = result_json.get('usage', {}).get('completion_tokens', len(result) // 4)
                    input_tokens = result_json.get('usage', {}).get('prompt_tokens', input_tokens)
                    break
                elif response.status_code in (401, 403):
                    raise RuntimeError(
                        f"DeepSeek authentication failed ({response.status_code}). "
                        "Check DEEPSEEK_API_KEY before running real LLM experiments."
                    )
                elif response.status_code == 429:
                    print(f"Rate limit, waiting... (retry {retry+1})")
                    time.sleep(2 ** retry)
                else:
                    print(f"API error {response.status_code}: {response.text[:200]}")
                    time.sleep(1)
            except Exception as e:
                print(f"Request failed: {e}, retry {retry+1}/{MAX_RETRIES}")
                time.sleep(2 ** retry)
        else:
            raise RuntimeError("DeepSeek API request failed after all retries.")
        
        latency = time.time() - start_time
        
        # Track costs
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_latency += latency
        self.num_calls += 1
        self.step_latencies[step].append(latency)
        
        return result, latency, input_tokens, output_tokens
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        return len(text) // 4
    
    def parse_item_list(self, response: str, max_items: int) -> List[int]:
        """Parse comma-separated item indices from LLM response."""
        try:
            # Extract numbers from response
            import re
            numbers = re.findall(r'\d+', response)
            indices = [int(n) - 1 for n in numbers if 0 < int(n) <= max_items]
            return indices[:max_items]
        except:
            return list(range(min(10, max_items)))

    def parse_ranked_items_by_text(self, response: str, candidates: List[int]) -> List[int]:
        """Parse ranked item names and map them back to candidate ids."""
        import re

        candidate_names = [self.get_item_text(item) for item in candidates]

        def norm(text):
            return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()

        norm_to_item = {norm(name): item for item, name in zip(candidates, candidate_names)}
        lines = re.findall(r"\[\s*\d+\.\s*([^\]]+)\]", response)
        if not lines:
            lines = []
            for line in response.splitlines():
                match = re.match(r"^\s*\d+[\.\)]\s*(.+)$", line.strip())
                if match:
                    lines.append(match.group(1).strip())

        ranked = []
        for raw in lines:
            raw_norm = norm(raw)
            matched_item = norm_to_item.get(raw_norm)
            if matched_item is None:
                for cand_norm, item in norm_to_item.items():
                    if raw_norm and (raw_norm in cand_norm or cand_norm in raw_norm):
                        matched_item = item
                        break
            if matched_item is not None and matched_item not in ranked:
                ranked.append(matched_item)

        for item in candidates:
            if item not in ranked:
                ranked.append(item)
        return ranked
    
    def rank_candidates(self, user_history: List[int], 
                       candidates: List[int],
                       peer_items: List[int] | None = None) -> Tuple[List[int], Dict]:
        """
        Perform multi-step ranking of candidates.
        
        Returns:
            ranked_items: List of item indices in ranked order
            stats: Dictionary of timing and cost statistics
        """
        total_start = time.time()
        stats = {
            'steps': {},
            'total_input_tokens': 0,
            'total_output_tokens': 0,
            'total_latency': 0,
        }

        if self.ranking_mode == "direct":
            prompt = self.create_direct_prompt(user_history, candidates, peer_items)
            response, latency, in_tok, out_tok = self.call_llm_sync(prompt, 'step3')
            stats['steps']['direct'] = {
                'latency': latency, 'input_tokens': in_tok, 'output_tokens': out_tok
            }
            ranked_items = self.parse_ranked_items_by_text(response, candidates)
            stats['total_latency'] = time.time() - total_start
            stats['total_input_tokens'] = in_tok
            stats['total_output_tokens'] = out_tok
            return ranked_items, stats
        
        # Step 1: Preference Summarization
        prompt1 = self.create_step1_prompt(user_history)
        response1, lat1, in_tok1, out_tok1 = self.call_llm_sync(prompt1, 'step1')
        stats['steps']['step1'] = {
            'latency': lat1, 'input_tokens': in_tok1, 'output_tokens': out_tok1
        }
        preference_summary = response1
        
        # Step 2: Representative Selection
        prompt2 = self.create_step2_prompt(preference_summary, candidates)
        response2, lat2, in_tok2, out_tok2 = self.call_llm_sync(prompt2, 'step2')
        stats['steps']['step2'] = {
            'latency': lat2, 'input_tokens': in_tok2, 'output_tokens': out_tok2
        }
        selected_indices = self.parse_item_list(response2, len(candidates))
        
        # Step 3: Final Ranking
        prompt3 = self.create_step3_prompt(preference_summary, selected_indices, candidates)
        response3, lat3, in_tok3, out_tok3 = self.call_llm_sync(prompt3, 'step3')
        stats['steps']['step3'] = {
            'latency': lat3, 'input_tokens': in_tok3, 'output_tokens': out_tok3
        }
        final_ranking = self.parse_item_list(response3, len(selected_indices))
        
        # Map back to original candidate indices
        ranked_items = []
        for rank_idx in final_ranking:
            if rank_idx < len(selected_indices):
                orig_idx = selected_indices[rank_idx]
                if orig_idx < len(candidates):
                    ranked_items.append(candidates[orig_idx])
        
        # Add remaining candidates not in ranking
        for idx in selected_indices:
            if idx < len(candidates) and candidates[idx] not in ranked_items:
                ranked_items.append(candidates[idx])
        
        for item in candidates:
            if item not in ranked_items:
                ranked_items.append(item)
        
        stats['total_latency'] = time.time() - total_start
        stats['total_input_tokens'] = in_tok1 + in_tok2 + in_tok3
        stats['total_output_tokens'] = out_tok1 + out_tok2 + out_tok3
        
        return ranked_items, stats
    
    def get_cost_stats(self) -> Dict:
        """Get comprehensive cost statistics."""
        # GPT-4 pricing (approximate)
        input_cost_per_1k = 0.03
        output_cost_per_1k = 0.06
        
        total_cost = (self.total_input_tokens / 1000 * input_cost_per_1k + 
                     self.total_output_tokens / 1000 * output_cost_per_1k)
        
        return {
            'total_input_tokens': self.total_input_tokens,
            'total_output_tokens': self.total_output_tokens,
            'total_tokens': self.total_input_tokens + self.total_output_tokens,
            'total_latency_seconds': self.total_latency,
            'num_calls': self.num_calls,
            'avg_latency_per_call': self.total_latency / max(1, self.num_calls),
            'avg_latency_per_user': self.total_latency / max(1, self.num_calls // 3),
            'estimated_cost_usd': total_cost,
            'step_latencies': {
                step: {
                    'mean': sum(times) / len(times) if times else 0,
                    'count': len(times)
                }
                for step, times in self.step_latencies.items()
            }
        }


class SimplePromptBaseline:
    """Single-prompt baseline for comparison."""
    
    def __init__(self, item_texts: Dict[int, str], model: str = "gpt-4"):
        self.item_texts = item_texts
        self.model = model
        self.total_latency = 0
        self.num_calls = 0
    
    def rank_candidates(self, user_history: List[int], 
                       candidates: List[int]) -> Tuple[List[int], Dict]:
        """Simple single-prompt ranking."""
        start_time = time.time()
        
        history_texts = [self.item_texts.get(item, f"Item {item}") 
                        for item in user_history[-15:]]
        candidate_texts = [f"{i+1}. {self.item_texts.get(item, f'Item {item}')}"
                          for i, item in enumerate(candidates)]
        
        # Simulate response
        time.sleep(0.1)
        latency = time.time() - start_time
        
        self.total_latency += latency
        self.num_calls += 1
        
        # Return candidates in original order (simulated)
        stats = {'total_latency': latency}
        return candidates, stats

    def get_cost_stats(self) -> Dict:
        return {
            'total_input_tokens': 0,
            'total_output_tokens': 0,
            'total_tokens': 0,
            'total_latency_seconds': self.total_latency,
            'num_calls': self.num_calls,
            'avg_latency_per_call': self.total_latency / max(1, self.num_calls),
            'avg_latency_per_user': self.total_latency / max(1, self.num_calls),
            'estimated_cost_usd': 0.0,
            'step_latencies': {}
        }
