#!/usr/bin/env python3
"""
Speculative Decoding — GLM Drafts, LLM Verifies
==================================================
Inverted speculative decoding:
  1. GLM proposes a draft sequence using deterministic geometric transitions
  2. LLM verifies each token (accepts or rejects)
  3. On rejection, LLM generates its own token

This is faster than standard generation because GLM's draft is instant
(no neural network forward pass), and the LLM only needs to verify.
"""
from typing import List, Dict, Tuple, Optional
from .vector_engine import SVDVocabulary, IdeaZone, hamming, classify, get_leech
from .resonance import geometric_resonance
from .dynamic_crg import DynamicCRG


class GLMDrafter:
    """Drafts token sequences using deterministic geometric transitions.
    
    Instead of running a full LLM forward pass, this uses:
    1. CRG graph traversal to find semantically connected words
    2. NRCI stability to ensure geometric coherence
    3. Resonance scoring to maintain topic relevance
    
    The draft is "free" (no GPU, no forward pass) — just graph walks.
    """
    
    def __init__(self, vocab: SVDVocabulary, crg: DynamicCRG,
                 zone: IdeaZone):
        self.vocab = vocab
        self.crg = crg
        self.zone = zone
    
    def draft(self, n_tokens: int = 5,
              temperature: float = 0.5) -> List[Tuple[str, float]]:
        """Draft n_tokens using geometric transitions.
        
        Returns: List of (word, confidence) pairs.
        Confidence = how sure the drafter is (0-1).
        """
        draft = []
        current_zone = list(self.zone.words[-5:])
        centroid = self.zone.get_centroid()
        
        for i in range(n_tokens):
            # Find candidates from CRG
            candidates = self._get_candidates(current_zone)
            
            if not candidates:
                break
            
            # Score candidates by resonance + CRG proximity
            scored = []
            for word in candidates:
                vec = self.vocab.get_vector(word)
                resonance = geometric_resonance(vec, centroid)
                crg_dist = self.crg.min_distance_to_zone(word, current_zone)
                crg_score = max(0, 1.0 - crg_dist / 6.0)
                
                # Combined score
                score = 0.6 * resonance + 0.4 * crg_score
                
                # Penalize already-drafted words
                if word in [w for w, _ in draft]:
                    score *= 0.3
                
                scored.append((word, score))
            
            scored.sort(key=lambda x: -x[1])
            
            # Pick top candidate (with temperature noise)
            if temperature > 0 and len(scored) > 1:
                import random
                # Weighted random selection
                weights = [s ** (1.0 / temperature) for _, s in scored]
                total = sum(weights)
                probs = [w / total for w in weights]
                idx = random.choices(range(len(scored)), weights=probs, k=1)[0]
                chosen_word, chosen_score = scored[idx]
            else:
                chosen_word, chosen_score = scored[0]
            
            draft.append((chosen_word, chosen_score))
            
            # Update zone for next token
            current_zone.append(chosen_word)
            current_zone = current_zone[-5:]  # keep last 5
        
        return draft
    
    def _get_candidates(self, zone_words: List[str]) -> List[str]:
        """Get candidate words from CRG connections to zone."""
        candidates = set()
        
        for zw in zone_words:
            node = self.crg.get_node(zw)
            if node:
                # Add related words
                for rel in node.related:
                    if self.vocab.get_vector(rel) != [0]*24:  # has a vector
                        candidates.add(rel)
                # Add is_a categories (and their members)
                for cat in node.is_a:
                    cat_node = self.crg.get_node(cat)
                    if cat_node:
                        for rel in cat_node.related:
                            candidates.add(rel)
        
        # Filter to words we have vectors for
        return [c for c in candidates if c in self.crg.nodes]
    
    def draft_and_verify(self, n_tokens: int = 5,
                          verify_fn=None) -> Dict:
        """Draft tokens and optionally verify each one.
        
        Args:
            n_tokens: Number of tokens to draft
            verify_fn: Optional function(word) → (accept: bool, reason: str)
        
        Returns:
            Dict with draft, accepted, rejected, stats
        """
        draft = self.draft(n_tokens)
        
        accepted = []
        rejected = []
        
        for word, confidence in draft:
            if verify_fn:
                accept, reason = verify_fn(word)
                if accept:
                    accepted.append((word, confidence, reason))
                else:
                    rejected.append((word, confidence, reason))
                    break  # stop drafting on first rejection
            else:
                accepted.append((word, confidence, "no verification"))
        
        return {
            "draft": draft,
            "accepted": accepted,
            "rejected": rejected,
            "acceptance_rate": len(accepted) / len(draft) if draft else 0,
            "draft_confidence": sum(c for _, c in draft) / len(draft) if draft else 0,
        }
