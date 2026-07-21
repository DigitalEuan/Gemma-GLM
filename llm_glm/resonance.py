#!/usr/bin/env python3
"""
Resonance Scorer — Geometric Resonance for Logit Biasing
=========================================================
Scores candidate tokens against the active Idea Zone centroid
and previous token context using Hamming proximity, NRCI stability,
and transition smoothness.
"""
from typing import List, Dict, Optional, Tuple
from .vector_engine import (
    SVDVocabulary, IdeaZone, hamming, classify, get_leech,
)


def geometric_resonance(candidate_vec: List[int],
                         zone_centroid: List[int],
                         prev_vec: Optional[List[int]] = None,
                         weights: Tuple[float, float, float] = (0.4, 0.4, 0.2),
                         ) -> float:
    """Compute geometric resonance score for a candidate token.
    
    Components:
      1. Hamming proximity to zone centroid (lower distance = higher score)
      2. NRCI stability (higher NRCI = more stable = better)
      3. Transition smoothness from previous token
    
    Returns: float in [0, 1], higher = more resonant.
    """
    w_prox, w_nrci, w_smooth = weights
    
    # 1. Hamming proximity (normalized 0-1, 1=identical)
    d_centroid = hamming(candidate_vec, zone_centroid)
    proximity = 1.0 - (d_centroid / 24.0)
    
    # 2. NRCI stability
    l = get_leech()
    nrci = float(l.calculate_nrci(candidate_vec))
    
    # 3. Transition smoothness
    if prev_vec is not None:
        d_prev = hamming(candidate_vec, prev_vec)
        smoothness = 1.0 - (d_prev / 24.0)
    else:
        smoothness = 0.5  # neutral when no context
    
    return w_prox * proximity + w_nrci * nrci + w_smooth * smoothness


class ResonanceScorer:
    """Scores a list of candidate tokens against the current context."""
    
    def __init__(self, vocab: SVDVocabulary, zone: IdeaZone,
                 bias_strength: float = 1.0,
                 weights: Tuple[float, float, float] = (0.4, 0.4, 0.2)):
        self.vocab = vocab
        self.zone = zone
        self.bias_strength = bias_strength
        self.weights = weights
        self.prev_vec: Optional[List[int]] = None
    
    def score_candidates(self, candidates: List[str]) -> List[Tuple[str, float]]:
        """Score all candidates. Returns [(word, resonance_score), ...] sorted desc."""
        centroid = self.zone.get_centroid()
        results = []
        for word in candidates:
            vec = self.vocab.get_vector(word)
            score = geometric_resonance(vec, centroid, self.prev_vec, self.weights)
            results.append((word, score))
        results.sort(key=lambda x: -x[1])
        return results
    
    def bias_logits(self, candidates: List[str],
                     base_logits: Dict[str, float]) -> Dict[str, float]:
        """Apply resonance bias to base logits.
        
        biased_logit = base_logit + bias_strength × resonance × 5.0
        (scale factor 5.0 brings resonance ~0.5-0.8 into meaningful logit range)
        """
        centroid = self.zone.get_centroid()
        biased = {}
        for word in candidates:
            vec = self.vocab.get_vector(word)
            resonance = geometric_resonance(vec, centroid, self.prev_vec, self.weights)
            base = base_logits.get(word, 0.0)
            biased[word] = base + self.bias_strength * resonance * 5.0
        return biased
    
    def update_context(self, selected_word: str):
        """Update previous token vector after a word is selected."""
        self.prev_vec = self.vocab.get_vector(selected_word)
        self.zone.update(selected_word, self.vocab)
