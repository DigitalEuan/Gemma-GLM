#!/usr/bin/env python3
"""
Hard Veto — Deterministic Geometric Constraints
=================================================
Applies hard binary masks to candidate tokens based on:
  1. NRCI threshold (tokens below noise floor get vetoed)
  2. Hamming distance from zone centroid (too far = no connection)
  3. Lattice class restrictions (optional: force Octad/Dodecad only)
  4. MOG sign-parity check (column parity across sextets)
"""
from typing import List, Dict, Set, Optional, Tuple
from .vector_engine import (
    SVDVocabulary, IdeaZone, hamming, classify, mog_quadrants,
)


class HardVeto:
    """Deterministic geometric constraint mask for candidate tokens."""
    
    def __init__(self, vocab: SVDVocabulary,
                 max_hamming: int = 16,
                 min_nrci: float = 0.55,
                 allowed_lattices: Optional[Set[str]] = None,
                 enforce_mog_parity: bool = False,
                 crg_taxonomy: Optional[Dict[str, dict]] = None,
                 max_crg_dist: int = 6):
        """
        Args:
            vocab: The SVD vocabulary for vector lookup
            max_hamming: Maximum Hamming distance from zone centroid (16 = allow most)
            min_nrci: Minimum NRCI to pass (0.55 = above noise floor)
            allowed_lattices: Set of allowed lattice class names (None = all)
            enforce_mog_parity: If True, veto tokens violating MOG column parity
        """
        self.vocab = vocab
        self.max_hamming = max_hamming
        self.min_nrci = min_nrci
        self.allowed_lattices = allowed_lattices
        self.enforce_mog_parity = enforce_mog_parity
        self.crg_taxonomy = crg_taxonomy or {}
        self.max_crg_dist = max_crg_dist
    
    def check(self, word: str, zone: IdeaZone) -> Tuple[bool, str]:
        """Check if a word passes all geometric constraints.
        
        Returns: (passes: bool, reason: str)
        """
        vec = self.vocab.get_vector(word)
        info = classify(vec)
        
        # 1. NRCI threshold
        if info["nrci"] < self.min_nrci:
            return False, f"NRCI {info['nrci']:.4f} < {self.min_nrci}"
        
        # 2. CRG taxonomy distance (CHECK FIRST — semantic grounding beats random vectors)
        crg_d = None
        if self.crg_taxonomy and hasattr(self, '_zone_words') and self._zone_words:
            crg_d = self._avg_crg_distance(word)
            if crg_d > self.max_crg_dist:
                return False, f"CRG dist {crg_d:.1f} > {self.max_crg_dist}"
        
        # 3. Hamming distance from zone (skip if CRG connection is strong)
        centroid = zone.get_centroid()
        d = hamming(vec, centroid)
        # Strong CRG connection (≤4) overrides Hamming check
        if d > self.max_hamming and (crg_d is None or crg_d > 4):
            return False, f"d_H {d} > {self.max_hamming}"
        
        # 4. Lattice class restriction
        if self.allowed_lattices and info["lattice"] not in self.allowed_lattices:
            return False, f"lattice '{info['lattice']}' not in {self.allowed_lattices}"
        
        # 5. MOG sign-parity (optional)
        if self.enforce_mog_parity:
            if not self._check_mog_parity(vec):
                return False, "MOG parity violation"
        
        return True, "pass"
    
    def set_zone_words(self, words: List[str]):
        """Set the zone context words for CRG distance computation."""
        self._zone_words = words
    
    def _avg_crg_distance(self, word: str) -> float:
        """MIN CRG distance from zone words to target word.
        Uses closest connection (most relevant zone word)."""
        if not self._zone_words:
            return 0
        dists = [self._crg_distance(z, word) for z in self._zone_words]
        return min(dists)
    
    def _crg_distance(self, a: str, b: str) -> int:
        """BFS distance in CRG taxonomy. is_a=1 hop, related=2 hops."""
        if a == b: return 0
        visited = {a}
        frontier = [(a, 0)]
        while frontier:
            next_frontier = []
            for node, cost in frontier:
                entry = self.crg_taxonomy.get(node, {})
                for neighbor in entry.get('is_a', []):
                    if neighbor == b: return cost + 1
                    if neighbor not in visited and cost + 1 <= self.max_crg_dist:
                        visited.add(neighbor)
                        next_frontier.append((neighbor, cost + 1))
                for neighbor in entry.get('related', []):
                    if neighbor == b: return cost + 2
                    if neighbor not in visited and cost + 2 <= self.max_crg_dist:
                        visited.add(neighbor)
                        next_frontier.append((neighbor, cost + 2))
            frontier = next_frontier
        return self.max_crg_dist + 1
    
    def filter_candidates(self, candidates: List[str],
                           zone: IdeaZone) -> Tuple[List[str], List[Tuple[str, str]]]:
        """Filter candidates through all constraints.
        
        Returns: (passed_words, [(vetoed_word, reason), ...])
        """
        passed = []
        vetoed = []
        for word in candidates:
            ok, reason = self.check(word, zone)
            if ok:
                passed.append(word)
            else:
                vetoed.append((word, reason))
        return passed, vetoed
    
    def _check_mog_parity(self, vec: List[int]) -> bool:
        """Check MOG column sign-parity across the 4×6 grid.
        Each of the 6 columns should have even parity (even number of 1s)."""
        for col in range(6):
            col_sum = sum(vec[row * 6 + col] for row in range(4))
            if col_sum % 2 != 0:
                return False
        return True
    
    def veto_mask(self, candidates: List[str],
                   zone: IdeaZone) -> Dict[str, bool]:
        """Return {word: True/False} mask for all candidates."""
        return {w: self.check(w, zone)[0] for w in candidates}
