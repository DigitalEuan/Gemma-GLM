#!/usr/bin/env python3
"""
Pipeline — System 1/2 LLM-GLM Hybrid Loop
============================================
The full pipeline:
  1. System 1 (LLM) proposes candidate tokens
  2. System 2 (GLM) applies geometric constraints
  3. Hard veto masks invalid tokens
  4. Resonance biasing re-ranks survivors
  5. System 1 composes final output from constrained candidates
"""
from typing import List, Dict, Tuple, Optional, Any
from .vector_engine import SVDVocabulary, IdeaZone, classify, hamming
from .resonance import ResonanceScorer
from .hard_veto import HardVeto
from .math_engine import MathEngine


class PipelineResult:
    """Result of a single pipeline pass."""
    __slots__ = ("input_text", "raw_candidates", "vetoed", "passed",
                 "biased_logits", "selected", "math_results",
                 "zone_nrci", "zone_lattice", "stats")
    
    def __init__(self):
        self.input_text: str = ""
        self.raw_candidates: List[str] = []
        self.vetoed: List[Tuple[str, str]] = []
        self.passed: List[str] = []
        self.biased_logits: Dict[str, float] = {}
        self.selected: Optional[str] = None
        self.math_results: List[Any] = []
        self.zone_nrci: float = 0.0
        self.zone_lattice: str = ""
        self.stats: Dict[str, Any] = {}


class LLMPipeline:
    """Full System 1/2 hybrid pipeline."""
    
    def __init__(self, vocab: SVDVocabulary,
                 bias_strength: float = 1.0,
                 max_hamming: int = 16,
                 min_nrci: float = 0.55,
                 allowed_lattices: Optional[set] = None,
                 crg_taxonomy: Optional[dict] = None,
                 max_crg_dist: int = 6):
        self.vocab = vocab
        self.zone = IdeaZone(alpha=0.3)
        self.scorer = ResonanceScorer(vocab, self.zone, bias_strength=bias_strength)
        self.veto = HardVeto(vocab, max_hamming=max_hamming,
                              min_nrci=min_nrci,
                              allowed_lattices=allowed_lattices,
                              crg_taxonomy=crg_taxonomy,
                              max_crg_dist=max_crg_dist)
        self.math = MathEngine()
        self.history: List[PipelineResult] = []
    
    def process(self, input_text: str,
                 candidates: List[str],
                 base_logits: Optional[Dict[str, float]] = None,
                 apply_veto: bool = True,
                 apply_bias: bool = True,
                 check_math: bool = True) -> PipelineResult:
        """Run the full pipeline on one step.
        
        Args:
            input_text: The raw input text
            candidates: LLM's candidate next tokens
            base_logits: LLM's logits for each candidate (None = uniform)
            apply_veto: Whether to apply hard geometric constraints
            apply_bias: Whether to apply resonance biasing
            check_math: Whether to check for math expressions and compute exactly
        
        Returns: PipelineResult with all intermediate data
        """
        result = PipelineResult()
        result.input_text = input_text
        result.raw_candidates = list(candidates)
        
        # Update zone with input context words
        for word in input_text.lower().split():
            if len(word) >= 3 and word.isalpha():
                self.zone.update(word, self.vocab)
        
        # Update veto with current zone words for CRG distance
        self.veto.set_zone_words(self.zone.words[-5:])
        
        # Default uniform logits if none provided
        if base_logits is None:
            base_logits = {c: 0.0 for c in candidates}
        
        # Math check (System 2 exact computation)
        if check_math:
            result.math_results = self._check_math(input_text)
        
        # Phase 1: Hard veto
        working_candidates = list(candidates)
        if apply_veto:
            working_candidates, result.vetoed = self.veto.filter_candidates(
                working_candidates, self.zone)
            if not working_candidates:
                # Fallback: if everything gets vetoed, relax constraints
                working_candidates = list(candidates)
                result.vetoed = []
        result.passed = list(working_candidates)
        
        # Phase 2: Resonance biasing
        if apply_bias and working_candidates:
            result.biased_logits = self.scorer.bias_logits(working_candidates, base_logits)
            # Select top candidate
            result.selected = max(result.biased_logits, key=result.biased_logits.get)
        else:
            result.biased_logits = {w: base_logits.get(w, 0.0) for w in working_candidates}
            result.selected = max(result.biased_logits, key=result.biased_logits.get) if working_candidates else None
        
        # Update context with selected word
        if result.selected:
            self.scorer.update_context(result.selected)
        
        # Zone state
        result.zone_nrci = self.zone.get_centroid_nrci()
        result.zone_lattice = classify(self.zone.get_centroid())["lattice"]
        
        # Stats
        result.stats = {
            "total_candidates": len(candidates),
            "vetoed_count": len(result.vetoed),
            "passed_count": len(result.passed),
            "zone_nrci": result.zone_nrci,
            "zone_lattice": result.zone_lattice,
            "math_checks": len(result.math_results),
            "veto_rate": len(result.vetoed) / len(candidates) if candidates else 0,
        }
        
        self.history.append(result)
        return result
    
    def _check_math(self, text: str) -> list:
        """Detect and compute math expressions in text."""
        import re
        results = []
        # Check for arithmetic expressions
        expr_match = re.findall(r'(\d+[\.\d]*)\s*([+\-×*/])\s*(\d+[\.\d]*)', text)
        for a, op, b in expr_match[:3]:  # limit to 3
            try:
                a_val = float(a) if '.' in a else int(a)
                b_val = float(b) if '.' in b else int(b)
                if op == '+': r = self.math.add(a_val, b_val)
                elif op == '-': r = self.math.subtract(a_val, b_val)
                elif op in ('×', '*'): r = self.math.multiply(a_val, b_val)
                elif op == '/': r = self.math.divide(a_val, b_val)
                else: continue
                results.append(r)
            except Exception:
                pass
        return results
    
    def batch_process(self, steps: List[Dict]) -> List[PipelineResult]:
        """Process multiple steps. Each step = {"input": str, "candidates": [...], "logits": {...}}"""
        results = []
        for step in steps:
            r = self.process(
                input_text=step.get("input", ""),
                candidates=step.get("candidates", []),
                base_logits=step.get("logits"),
                apply_veto=step.get("veto", True),
                apply_bias=step.get("bias", True),
            )
            results.append(r)
        return results
    
    def reset(self):
        """Reset the pipeline state for a new conversation."""
        self.zone = IdeaZone(alpha=0.3)
        self.scorer = ResonanceScorer(self.vocab, self.zone)
        self.history = []
