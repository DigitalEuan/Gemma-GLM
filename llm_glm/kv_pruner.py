#!/usr/bin/env python3
"""
KV Cache Pruning — CRG Topology-Based Attention Memory
========================================================
Prunes the KV cache based on CRG graph topology.
Tokens that drift out of the active semantic region get suppressed.
"""
from typing import List, Dict, Tuple, Optional, Set
from .vector_engine import SVDVocabulary, hamming, classify, get_leech


class CRGKVPruner:
    """Prunes KV cache entries based on CRG topology relevance.
    
    Idea: In long-context generation, many tokens become irrelevant.
    Instead of keeping all KV pairs, we keep only those that are
    semantically connected to the current topic (via CRG distance).
    
    This reduces memory and focuses attention on relevant context.
    """
    
    def __init__(self, vocab: SVDVocabulary, crg,
                 max_cache_size: int = 100,
                 relevance_threshold: float = 0.3):
        self.vocab = vocab
        self.crg = crg
        self.max_cache_size = max_cache_size
        self.relevance_threshold = relevance_threshold
        
        # Track token positions and their CRG relevance
        self.token_history: List[Tuple[int, str, float]] = []  # (pos, word, relevance)
        self.active_zone: List[str] = []
    
    def update_zone(self, zone_words: List[str]):
        """Update the active semantic zone."""
        self.active_zone = zone_words
    
    def score_token(self, word: str) -> float:
        """Score a token's relevance to the current zone.
        Returns 0.0 (irrelevant) to 1.0 (highly relevant)."""
        if not self.active_zone:
            return 0.5  # neutral when no zone
        
        word_lower = word.lower().strip()
        
        # Check CRG distance
        if self.crg.is_known(word_lower):
            min_dist = self.crg.min_distance_to_zone(word_lower, self.active_zone)
            # Convert distance to relevance (0-6 → 1.0-0.0)
            relevance = max(0.0, 1.0 - min_dist / 6.0)
        else:
            # Unknown token — penalty + vector similarity
            if self.vocab:
                word_vec = self.vocab.get_vector(word_lower)
                zone_vecs = [self.vocab.get_vector(z) for z in self.active_zone]
                if zone_vecs:
                    avg_dist = sum(hamming(word_vec, zv) for zv in zone_vecs) / len(zone_vecs)
                    vec_relevance = max(0.0, 1.0 - avg_dist / 24.0)
                else:
                    vec_relevance = 0.3
            else:
                vec_relevance = 0.3
            # Unknown words get a penalty (they might be nonsense)
            relevance = vec_relevance * 0.5  # 50% penalty for not being in CRG
        
        return relevance
    
    def prune(self, token_ids: List[int], token_words: List[str],
              kv_cache) -> Tuple[List[int], List[str]]:
        """Prune KV cache to keep only relevant tokens.
        
        Args:
            token_ids: List of token ids in the cache
            token_words: Decoded words for each token
            kv_cache: The actual KV cache (model-specific format)
        
        Returns:
            (pruned_ids, pruned_words) — tokens to keep
        """
        if len(token_ids) <= self.max_cache_size:
            return token_ids, token_words
        
        # Score all tokens
        scored = []
        for i, (tid, word) in enumerate(zip(token_ids, token_words)):
            relevance = self.score_token(word)
            scored.append((i, tid, word, relevance))
        
        # Sort by relevance
        scored.sort(key=lambda x: -x[3])
        
        # Keep top-K most relevant
        kept = scored[:self.max_cache_size]
        kept.sort(key=lambda x: x[0])  # restore order
        
        pruned_ids = [tid for _, tid, _, _ in kept]
        pruned_words = [word for _, _, word, _ in kept]
        
        # Track what was pruned
        pruned_tokens = [(word, score) for _, _, word, score in scored[self.max_cache_size:]]
        if pruned_tokens:
            self.token_history.extend([
                (len(self.token_history), word, score)
                for word, score in pruned_tokens
            ])
        
        return pruned_ids, pruned_words
    
    def get_stats(self) -> dict:
        return {
            "active_zone": self.active_zone,
            "zone_size": len(self.active_zone),
            "total_pruned": len(self.token_history),
            "max_cache_size": self.max_cache_size,
            "relevance_threshold": self.relevance_threshold,
        }
