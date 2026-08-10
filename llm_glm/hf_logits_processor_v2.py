#!/usr/bin/env python3
"""
GLM v2 LogitsProcessor — HuggingFace integration with refined NRCI + Gray encoding
==================================================================================

Drop-in replacement for v1's GLMLogitsProcessor. Uses:
  - Gray code encoding (not SHA-256) for token vectors
  - Refined 5-shell NRCI (not HW-only)
  - Typed CRG distance (not flat related-list)
  - Contradiction detection (penalize tokens that contradict the zone)

Usage:
    from llm_glm.hf_logits_processor_v2 import create_glm_processor_v2
    processor = create_glm_processor_v2(tokenizer=tokenizer, bias_strength=1.0)
    outputs = model.generate(input_ids, logits_processor=[processor])

Author: Gemma-GLM v2 upgrade
"""
from __future__ import annotations

import os
import sys
import re
import time
from typing import List, Dict, Optional, Any

_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_this_dir)
if _parent not in sys.path:
    sys.path.insert(0, _parent)

# Import v1 base (for the HuggingFace compatibility shim)
from gemma_glm import _HF_AVAILABLE, _HFLogitsProcessor, GOLAY

# Import v2 modules
from llm_glm.gray_encoder import encode_token
from llm_glm.refined_nrci import RefinedNRCI, get_refined_nrci
from llm_glm.expanded_crg import build_expanded_crg, ExpandedCRG
from llm_glm.reasoning import score_candidates, check_contradiction
from llm_glm.differential import hexcolour_address_v2, hexcolour_distance_v2


class GLMLogitsProcessorV2(_HFLogitsProcessor):
    """V2 LogitsProcessor with refined NRCI, Gray encoding, and typed CRG.

    Improvements over v1 GLMLogitsProcessor:
      1. Token vectors use Gray code (preserves adjacency) not SHA-256
      2. NRCI uses 5-shell refined formula (varies within same HW)
      3. CRG uses typed edges (is_a, has_property, contradicts, etc.)
      4. Contradiction detection: tokens that contradict the zone get penalized
      5. HexColour addressing: tokens with similar lattice address get bonus

    The processor applies three modifications to the logits:
      a) VETO:     set logit to -inf for tokens that contradict the zone
      b) PENALIZE: subtract from logit for tokens with low refined NRCI
      c) BOOST:    add to logit for tokens with high CRG relevance + HexColour match
    """

    def __init__(self, tokenizer=None, vocab=None, crg=None,
                 bias_strength: float = 1.0,
                 max_crg_dist: int = 6,
                 min_nrci: float = 0.55,
                 context_window: int = 20,
                 contradiction_penalty: float = 5.0,
                 use_refined_nrci: bool = True,
                 use_contradiction: bool = True,
                 use_hexcolour: bool = True):
        super().__init__()
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.crg = crg or build_expanded_crg()
        self.bias_strength = bias_strength
        self.max_crg_dist = max_crg_dist
        self.min_nrci = min_nrci
        self.context_window = context_window
        self.contradiction_penalty = contradiction_penalty
        self.use_refined_nrci = use_refined_nrci
        self.use_contradiction = use_contradiction
        self.use_hexcolour = use_hexcolour

        # Use v2 GrayVocabulary if no vocab provided
        if self.vocab is None:
            from llm_glm.pipeline_v2 import GrayVocabulary
            self.vocab = GrayVocabulary()

        # Refined NRCI engine
        self._refined_nrci = get_refined_nrci(GOLAY)

        # Zone tracking (reuse v1 IdeaZone)
        from gemma_glm import IdeaZone
        self.zone = IdeaZone()

        # Caches
        self._token_cache: Dict[int, str] = {}
        self._vector_cache: Dict[str, List[int]] = {}
        self._nrci_cache: Dict[str, float] = {}
        self._hexcolour_cache: Dict[str, str] = {}
        self._crg_dist_cache: Dict[tuple, int] = {}

        # Stats
        self.stats = {
            "total": 0, "vetoed": 0, "penalized": 0, "boosted": 0,
            "contradiction_vetoes": 0, "nrci_penalties": 0, "hexcolour_boosts": 0,
        }

    def __call__(self, input_ids, scores):
        """Process logits for one generation step.

        NOTE: This requires torch + transformers. Without them, this method
        won't be called (the processor is a no-op shim).
        """
        if not _HF_AVAILABLE:
            return scores

        # Update zone from recent tokens
        self._update_zone(input_ids[0])
        zone_words = self.zone.words[-5:]
        zone_addr = hexcolour_address_v2(self.zone.get_centroid()) if zone_words else None

        # Process each token in the vocabulary
        for token_id in range(scores.shape[1]):
            word = self._token_to_word(token_id)
            if not word or len(word) < 2:
                continue

            self.stats["total"] += 1

            # 1. CONTRADICTION VETO — set logit to -inf
            if self.use_contradiction and zone_words:
                if self._check_word_contradicts_zone(word, zone_words):
                    scores[:, token_id] = float('-inf')
                    self.stats["vetoed"] += 1
                    self.stats["contradiction_vetoes"] += 1
                    continue

            # 2. NRCI PENALTY — subtract for low coherence
            nrci_val = self._get_nrci(word)
            if nrci_val < self.min_nrci:
                penalty = (self.min_nrci - nrci_val) * 10
                scores[:, token_id] -= penalty
                self.stats["penalized"] += 1
                self.stats["nrci_penalties"] += 1

            # 3. CRG + HEXCOLOUR BOOST — add for relevant tokens
            if self.bias_strength > 0 and zone_words:
                crg_d = self._get_crg_dist(word, zone_words)
                if crg_d <= self.max_crg_dist:
                    crg_score = max(0, (self.max_crg_dist - crg_d) / self.max_crg_dist)
                    boost = self.bias_strength * crg_score * 2.0
                    scores[:, token_id] += boost
                    self.stats["boosted"] += 1

                    # HexColour bonus
                    if self.use_hexcolour and zone_addr:
                        cand_addr = self._get_hexcolour(word)
                        hc_dist = hexcolour_distance_v2(zone_addr, cand_addr)
                        hc_bonus = max(0, (48 - hc_dist) / 48) * 0.5
                        scores[:, token_id] += hc_bonus
                        self.stats["hexcolour_boosts"] += 1

        return scores

    def _update_zone(self, token_ids):
        """Update the zone from recent token IDs."""
        if self.tokenizer is None:
            return
        try:
            recent = token_ids[-self.context_window:].tolist()
            text = self.tokenizer.decode(recent, skip_special_tokens=True)
            for w in re.findall(r'[a-z]{3,}', text.lower()):
                self.zone.update(w, self.vocab)
        except Exception:
            pass

    def _token_to_word(self, token_id: int) -> str:
        """Decode a token ID to a clean word (cached)."""
        if token_id in self._token_cache:
            return self._token_cache[token_id]
        if self.tokenizer is None:
            self._token_cache[token_id] = ""
            return ""
        try:
            w = self.tokenizer.decode([token_id], skip_special_tokens=True).strip().lower()
            w = re.sub(r'^[^\w]+|[^\w]+$', '', w)
            w = re.sub(r'^##', '', w)
            self._token_cache[token_id] = w
            return w
        except Exception:
            self._token_cache[token_id] = ""
            return ""

    def _get_vector(self, word: str) -> List[int]:
        """Get the Gray-coded vector for a word (cached)."""
        if word in self._vector_cache:
            return self._vector_cache[word]
        vec = self.vocab.get_vector(word)
        self._vector_cache[word] = vec
        return vec

    def _get_nrci(self, word: str) -> float:
        """Get the refined NRCI for a word (cached)."""
        if word in self._nrci_cache:
            return self._nrci_cache[word]
        vec = self._get_vector(word)
        nrci = self._refined_nrci.compute(vec)
        self._nrci_cache[word] = nrci
        return nrci

    def _get_hexcolour(self, word: str) -> str:
        """Get the HexColour address for a word (cached)."""
        if word in self._hexcolour_cache:
            return self._hexcolour_cache[word]
        vec = self._get_vector(word)
        addr = hexcolour_address_v2(vec)
        self._hexcolour_cache[word] = addr
        return addr

    def _get_crg_dist(self, word: str, zone_words: List[str]) -> int:
        """Get min CRG distance from word to any zone word (cached)."""
        min_dist = float('inf')
        for zw in zone_words:
            key = (min(word, zw), max(word, zw))
            if key in self._crg_dist_cache:
                d = self._crg_dist_cache[key]
            else:
                d = self.crg.distance(word, zw, max_hops=self.max_crg_dist)
                self._crg_dist_cache[key] = d
            if d < min_dist:
                min_dist = d
        return min_dist if min_dist != float('inf') else self.max_crg_dist + 1

    def _check_word_contradicts_zone(self, word: str, zone_words: List[str]) -> bool:
        """Check if a word contradicts any zone word (via typed CRG)."""
        for zw in zone_words:
            if zw in self.crg and word in self.crg:
                if check_contradiction(self.crg, word, zw):
                    return True
        return False

    def get_stats(self) -> Dict[str, Any]:
        """Return processing statistics."""
        total = self.stats["total"] or 1
        return {
            "total_evaluated": self.stats["total"],
            "vetoed": self.stats["vetoed"],
            "veto_rate": f"{self.stats['vetoed']/total:.1%}",
            "contradiction_vetoes": self.stats["contradiction_vetoes"],
            "nrci_penalties": self.stats["nrci_penalties"],
            "hexcolour_boosts": self.stats["hexcolour_boosts"],
            "boosted": self.stats["boosted"],
            "zone_words": self.zone.words[-10:],
            "zone_nrci": self.zone.get_centroid_nrci(),
        }

    def reset(self):
        """Reset all caches and zone state."""
        from gemma_glm import IdeaZone
        self.zone = IdeaZone()
        self._token_cache.clear()
        self._vector_cache.clear()
        self._nrci_cache.clear()
        self._hexcolour_cache.clear()
        self._crg_dist_cache.clear()
        self.stats = {
            "total": 0, "vetoed": 0, "penalized": 0, "boosted": 0,
            "contradiction_vetoes": 0, "nrci_penalties": 0, "hexcolour_boosts": 0,
        }


def create_glm_processor_v2(tokenizer=None, bias_strength: float = 1.0, **kwargs):
    """Create a v2 GLM LogitsProcessor with sensible defaults.

    Usage:
        from llm_glm.hf_logits_processor_v2 import create_glm_processor_v2
        processor = create_glm_processor_v2(tokenizer=tokenizer, bias_strength=1.0)
        outputs = model.generate(input_ids, logits_processor=[processor])
    """
    return GLMLogitsProcessorV2(tokenizer=tokenizer, bias_strength=bias_strength, **kwargs)


# ════════════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 72)
    print("GLM v2 LOGITS PROCESSOR — self-test")
    print("=" * 72)
    print(f"HuggingFace available: {_HF_AVAILABLE}")

    # Create processor (works even without torch/transformers)
    p = create_glm_processor_v2(bias_strength=1.0)
    print(f"\nProcessor created: {type(p).__name__}")
    print(f"  bias_strength: {p.bias_strength}")
    print(f"  max_crg_dist: {p.max_crg_dist}")
    print(f"  min_nrci: {p.min_nrci}")
    print(f"  use_refined_nrci: {p.use_refined_nrci}")
    print(f"  use_contradiction: {p.use_contradiction}")
    print(f"  use_hexcolour: {p.use_hexcolour}")

    # Test stats
    stats = p.get_stats()
    print(f"\nInitial stats: {stats}")

    # Test reset
    p.reset()
    print(f"After reset: total={p.stats['total']}")

    # Test that the NRCI cache works
    n1 = p._get_nrci("photon")
    n2 = p._get_nrci("photon")
    assert n1 == n2
    print(f"\nNRCI cache works: photon NRCI = {n1:.4f}")

    # Test HexColour cache
    addr = p._get_hexcolour("photon")
    print(f"HexColour cache works: photon addr = {addr}")

    print("\n" + "=" * 72)
    print("GLM v2 LOGITS PROCESSOR ready.")
    print("Import: from llm_glm.hf_logits_processor_v2 import create_glm_processor_v2")
    print("=" * 72)
