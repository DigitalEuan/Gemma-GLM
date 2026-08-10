#!/usr/bin/env python3
"""
GLM v2 Agent — Interactive REPL with all v2 capabilities
=========================================================

Exposes all v2 features via an interactive REPL:
  - Gray code encoding (/encode, /compare)
  - Refined 5-shell NRCI (/nrci, /shells)
  - 2Δv differential transitions (/transition, /sequence)
  - TAX conservation law (/tax)
  - Typed CRG with syllogistic inference (/crg, /infer, /contradicts)
  - HexColour addressing (/hexcolour, /similar)
  - Analogical matching (/analogue)
  - Full v2 pipeline (/pipeline, /process)
  - Simplicial faces (/faces)

Author: Gemma-GLM v2 upgrade
"""
from __future__ import annotations

import os
import sys
import json
import time
import random
from typing import List, Dict, Optional, Any

_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_this_dir)
if _parent not in sys.path:
    sys.path.insert(0, _parent)

import gemma_glm as gg
from gemma_glm import GOLAY, LEECH, MATH, F

from llm_glm.gray_encoder import (
    encode_token, to_gray_24, gray_encode, gray_decode,
    encode_data_object, differential_vector, transitions_consistent,
)
from llm_glm.refined_nrci import (
    RefinedNRCI, get_refined_nrci, verify_tax_conservation, tax_conservation_residual,
)
from llm_glm.differential import (
    compute_2dv, apply_2dv, analyze_transitions, fingerprint_transition,
    hexcolour_address_v2, hexcolour_distance_v2,
)
from llm_glm.expanded_crg import build_expanded_crg, EDGE_LABELS
from llm_glm.reasoning import (
    syllogistic_inference, check_inheritance, check_contradiction,
    find_analogues, score_candidates,
)
from llm_glm.pipeline_v2 import create_v2_pipeline, GrayVocabulary, LLMPipelineV2


class GLMAgentV2:
    """Interactive REPL exposing all v2 capabilities."""

    BANNER = """
╔════════════════════════════════════════════════════════════════════╗
║  Gemma-GLM v2 — Geometric Language Machine (Upgraded)              ║
║  Gray code + 5-shell NRCI + Typed CRG + 2Δv + HexColour            ║
║                                                                    ║
║  Type /help for commands, or just talk.                            ║
╚════════════════════════════════════════════════════════════════════╝"""

    def __init__(self):
        self.pipe = create_v2_pipeline()
        self.crg = self.pipe.crg
        self.vocab = self.pipe.vocab
        self.rnrci = get_refined_nrci(GOLAY)

    def run(self):
        print(self.BANNER)
        while True:
            try:
                user = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break
            if not user:
                continue
            if user.startswith("/"):
                self._command(user)
            else:
                self._respond(user)

    def _command(self, cmd: str):
        parts = cmd.split()
        c = parts[0].lower()

        if c == "/help":
            self._help()
        elif c == "/encode" and len(parts) > 1:
            self._encode(parts[1])
        elif c == "/compare" and len(parts) > 2:
            self._compare(parts[1], parts[2])
        elif c == "/nrci" and len(parts) > 1:
            self._nrci(parts[1])
        elif c == "/shells" and len(parts) > 1:
            self._shells(parts[1])
        elif c == "/transition" and len(parts) > 2:
            self._transition(parts[1], parts[2])
        elif c == "/sequence":
            self._sequence()
        elif c == "/tax":
            self._tax()
        elif c == "/crg" and len(parts) > 1:
            self._crg(parts[1])
        elif c == "/infer":
            self._infer(" ".join(parts[1:]))
        elif c == "/contradicts" and len(parts) > 2:
            self._contradicts(parts[1], parts[2])
        elif c == "/hexcolour" and len(parts) > 1:
            self._hexcolour(parts[1])
        elif c == "/similar" and len(parts) > 1:
            self._similar(parts[1])
        elif c == "/analogue" and len(parts) > 1:
            self._analogue(parts[1])
        elif c == "/faces":
            self._faces()
        elif c == "/pipeline":
            self._pipeline(" ".join(parts[1:]))
        elif c == "/stats":
            self._stats()
        elif c == "/muon":
            self._muon()
        elif c == "/alpha_s":
            self._alpha_s()
        elif c == "/hubble":
            self._hubble()
        elif c == "/quit":
            print("Goodbye.")
            sys.exit(0)
        else:
            print(f"  Unknown command: {c}. Type /help for commands.")

    def _help(self):
        print("""
V2 Commands:
  ENCODING:
    /encode <word>          Show Gray-code encoding (24-bit vector)
    /compare <a> <b>        Compare two words (Hamming + HexColour distance)

  NRCI:
    /nrci <word>            Compute refined 5-shell NRCI
    /shells <word>          Show full 5-shell NRCI breakdown

  TRANSITIONS:
    /transition <a> <b>     Compute 2Δv differential vector
    /sequence               Demo: find invariant 2Δv across a sequence
    /tax                    Verify TAX conservation law (proven tautology)

  CRG:
    /crg <word>             Show CRG info (typed edges, ancestors, properties)
    /infer <question>       Syllogistic inference: "Is a photon a boson?"
    /contradicts <a> <b>    Check if a contradicts b (direct or inherited)

  HEXCOLOUR:
    /hexcolour <word>       Show HexColour lattice address
    /similar <word>         Find similar words by HexColour distance

  REASONING:
    /analogue <word>        Find analogical matches (shared ancestors + properties)
    /faces                  Show simplicial faces (3-cliques in CRG)

  PIPELINE:
    /pipeline <text>        Run v2 pipeline on text (needs candidates, uses defaults)
    /stats                  Show pipeline statistics

  PHYSICS:
    /muon                   Compute muon/electron mass ratio
    /alpha_s                Compute strong coupling constant
    /hubble                 Compute Hubble constant

  /quit                    Exit
""")

    def _encode(self, word: str):
        v = encode_token(word, mode="property")
        snapped, _ = GOLAY.snap_to_codeword(v)
        print(f"  Word:     {word}")
        print(f"  Raw:      {''.join(map(str, v))}  (HW={sum(v)})")
        print(f"  Snapped:  {''.join(map(str, snapped))}  (HW={sum(snapped)})")
        print(f"  Hex:      0x{sum((1<<(23-i)) for i in range(24) if snapped[i]):06X}")

    def _compare(self, a: str, b: str):
        va = self.vocab.get_vector(a)
        vb = self.vocab.get_vector(b)
        hd = sum(x ^ y for x, y in zip(va, vb))
        addr_a = hexcolour_address_v2(va)
        addr_b = hexcolour_address_v2(vb)
        hc_dist = hexcolour_distance_v2(addr_a, addr_b)
        print(f"  {a} vs {b}:")
        print(f"    Hamming distance:    {hd}/24")
        print(f"    HexColour distance:  {hc_dist}")
        print(f"    {a} address: {addr_a}")
        print(f"    {b} address: {addr_b}")

    def _nrci(self, word: str):
        v = self.vocab.get_vector(word)
        nrci = self.rnrci.compute(v)
        old_nrci = float(LEECH.calculate_nrci(v))
        print(f"  Word: {word}")
        print(f"  v1 NRCI (HW-only):      {old_nrci:.4f}")
        print(f"  v2 NRCI (5-shell):      {nrci:.4f}")
        print(f"  Improvement:            {abs(nrci - old_nrci):.4f}")

    def _shells(self, word: str):
        v = self.vocab.get_vector(word)
        bd = self.rnrci.describe(v)
        print(f"  Word: {word}")
        print(f"  Shell 0 (Golay):          {bd['shell0_golay']:.4f}")
        print(f"  Shell 1 (sign-parity):    {bd['shell1_sign_parity']:.4f}")
        print(f"  Shell 2 (sextet-balance): {bd['shell2_sextet_balance']:.4f}")
        print(f"  Shell 3 (coset-type):     {bd['shell3_coset_type']:.4f}")
        print(f"  Shell 4 (sextet-signed):  {bd['shell4_sextet_signed']:.4f}")
        print(f"  Total tax:                {bd['tax_total']:.4f}")
        print(f"  Refined NRCI:             {bd['nrci']:.4f}")
        print(f"  Sextet pattern:           {bd['sextet_pattern']}")

    def _transition(self, a: str, b: str):
        va = self.vocab.get_vector(a)
        vb = self.vocab.get_vector(b)
        delta = compute_2dv(va, vb)
        fp = fingerprint_transition(delta)
        print(f"  2Δv = c_out({b}) ⊕ c_in({a})")
        print(f"  Vector:   {''.join(map(str, delta))}")
        print(f"  HW:       {fp.hw}")
        print(f"  Magnitude: {fp.magnitude}")
        print(f"  Type:     {fp.type_hint}")
        print(f"  Sextets:  {fp.sextet_pattern}")

    def _sequence(self):
        """Demo: find invariant 2Δv across a sequence of transformations."""
        print("  Demo: Detecting invariant 2Δv across a sequence...")
        random.seed(42)
        # Simulate a fixed transformation rule
        rule = [0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1]
        inputs = [[random.randint(0, 1) for _ in range(24)] for _ in range(5)]
        outputs = [apply_2dv(v, rule) for v in inputs]
        analysis = analyze_transitions(inputs, outputs)
        print(f"  {analysis.description}")
        print(f"  Consistent: {analysis.consistent}")
        if analysis.fingerprint:
            print(f"  Invariant 2Δv HW: {analysis.fingerprint.hw}")
            print(f"  Type: {analysis.fingerprint.type_hint}")

    def _tax(self):
        print("  TAX Conservation Law: TAX(a⊕b) = TAX(a) + TAX(b) − 2·TAX(a∧b)")
        print("  (Proven tautology for Shell 0 on binary vectors)")
        print()
        random.seed(0)
        all_pass = True
        for trial in range(5):
            a = [random.randint(0, 1) for _ in range(24)]
            b = [random.randint(0, 1) for _ in range(24)]
            ok = verify_tax_conservation(a, b)
            residuals = tax_conservation_residual(a, b)
            status = "✓ PASS" if ok else "✗ FAIL"
            print(f"  trial {trial}: Shell 0 residual = {residuals['shell0']:.2e}  {status}")
            if not ok:
                all_pass = False
        print(f"\n  All trials: {'PASS' if all_pass else 'FAIL'}")

    def _crg(self, word: str):
        word = word.lower().strip()
        if word not in self.crg:
            print(f"  '{word}' not in CRG")
            return
        print(f"  Word: {word}")
        neighbors = self.crg.neighbours(word)
        if neighbors:
            print(f"  Edges ({len(neighbors)}):")
            for e in neighbors[:10]:
                print(f"    --{e.label}--> {e.dst}")
        ancestors = self.crg.is_a_chain(word)
        if ancestors:
            print(f"  is_a ancestors: {ancestors}")
        props = self.crg.inherited_properties(word)
        if props:
            print(f"  Inherited properties: {props}")
        direct_props = self.crg.neighbours_of_label(word, "has_property")
        if direct_props:
            print(f"  Direct properties: {direct_props}")

    def _infer(self, question: str):
        result = syllogistic_inference(self.crg, question)
        if result:
            print(f"  Q: {question}")
            print(f"  A: {result.answer}")
            print(f"  Type: {result.inference_type}")
            print(f"  Confidence: {result.confidence:.2f}")
            print(f"  Chain: {' → '.join(result.chain)}")
        else:
            print(f"  No inference found for: {question}")

    def _contradicts(self, a: str, b: str):
        c = check_contradiction(self.crg, a, b)
        print(f"  {a} contradicts {b}? {c}")
        if c:
            # Find the contradiction path
            for label in ("contradicts", "incompatible_with", "opposes", "violates"):
                for e in self.crg.out.get(a.lower(), []):
                    if e.dst == b.lower() and e.label == label:
                        print(f"    Direct: {a} --{label}--> {b}")
                        return
            print(f"    (Inherited via is_a chain)")

    def _hexcolour(self, word: str):
        v = self.vocab.get_vector(word)
        addr = hexcolour_address_v2(v)
        print(f"  Word: {word}")
        print(f"  HexColour address: {addr}")
        # Decode the address
        sextets = [int(addr[1+i*2:3+i*2], 16) for i in range(4)]
        for i, s in enumerate(sextets):
            weight = s >> 1
            parity = s & 1
            names = ["Reality", "Info", "Activation", "Potential"]
            print(f"    Sextet {i} ({names[i]}): weight={weight}, parity={parity}")

    def _similar(self, word: str):
        v = self.vocab.get_vector(word)
        addr = hexcolour_address_v2(v)
        # Compare against all CRG words
        test_words = list(self.crg.nodes)[:20]
        if word in test_words:
            test_words.remove(word)
        dists = []
        for w in test_words:
            wv = self.vocab.get_vector(w)
            wa = hexcolour_address_v2(wv)
            d = hexcolour_distance_v2(addr, wa)
            dists.append((w, d))
        dists.sort(key=lambda x: x[1])
        print(f"  Most similar to '{word}' by HexColour distance:")
        for w, d in dists[:10]:
            print(f"    {w:20s}  distance={d}")

    def _analogue(self, word: str):
        test_words = list(self.crg.nodes)[:15]
        if word in test_words:
            test_words.remove(word)
        matches = find_analogues(self.crg, word, test_words)
        print(f"  Analogical matches for '{word}':")
        for m in matches[:5]:
            print(f"    {m.match:20s}  similarity={m.similarity:.3f}  d={m.distance}")
            if m.shared_ancestors:
                print(f"      shared ancestors: {m.shared_ancestors}")
            if m.shared_properties:
                print(f"      shared properties: {m.shared_properties}")

    def _faces(self):
        faces = self.crg.find_simplicial_faces(max_count=20)
        print(f"  Found {len(faces)} simplicial faces (showing first 10):")
        for a, b, c in faces[:10]:
            print(f"    ({a}, {b}, {c})")

    def _pipeline(self, text: str):
        if not text:
            print("  Usage: /pipeline <text>")
            return
        # Use default candidates
        candidates = ["frequency", "kitchen", "boson", "umbrella", "field",
                      "wave", "protagonist", "electron"]
        r = self.pipe.process(text, candidates)
        print(f"  Input: {text}")
        print(f"  Selected: {r.selected}")
        print(f"  Zone NRCI: {r.zone_nrci:.4f}")
        print(f"  Zone HexColour: {r.zone_hexcolour}")
        if r.inference:
            print(f"  Inference: {r.inference.answer}")
        print(f"  Top 3 candidates:")
        for s in r.candidate_scores[:3]:
            print(f"    {s.word:15s} score={s.total_score:.3f}  d={s.crg_distance}  in_crg={s.in_crg}")

    def _stats(self):
        stats = self.crg.stats()
        print(f"  CRG stats:")
        print(f"    Nodes: {stats['nodes']}")
        print(f"    Edges: {stats['total_edges']}")
        print(f"    Labels: {stats['labels_used']}")
        print(f"    Top labels: {stats['top_labels'][:5]}")
        print(f"  Pipeline history: {len(self.pipe.history)} steps")

    def _muon(self):
        r = MATH.muon_ratio()
        t = r.fingerprint.get("target_error_pct", 0)
        v = r.fingerprint.get("verdict", "?")
        print(f"  m_μ/m_e = {r.approx:.4f}  (target: 206.7683, err: {t:.4f}% [{v}])")

    def _alpha_s(self):
        r = MATH.alpha_s()
        t = r.fingerprint.get("target_error_pct", 0)
        print(f"  α_s = {r.approx:.6f}  (target: 0.1181, err: {t:.4f}%)")

    def _hubble(self):
        r = MATH.hubble()
        t = r.fingerprint.get("target_error_pct", 0)
        print(f"  H₀ = {r.approx:.4f} km/s/Mpc  (target: 70.0, err: {t:.4f}%)")

    def _respond(self, text: str):
        """Respond to free text input using the v2 pipeline."""
        # Extract candidate words from the CRG (top related to zone)
        # For demo, use a default candidate set
        candidates = ["frequency", "energy", "mass", "wave", "field", "force",
                      "particle", "boson", "fermion", "light"]
        r = self.pipe.process(text, candidates)
        if r.inference:
            print(f"  {r.inference.answer}")
        if r.selected:
            print(f"  → {r.selected}")
        if r.math_results:
            for mr in r.math_results:
                print(f"  {mr.input_repr} = {mr.exact_str} ≈ {mr.approx}")


if __name__ == "__main__":
    agent = GLMAgentV2()
    agent.run()
