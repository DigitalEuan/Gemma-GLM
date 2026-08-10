#!/usr/bin/env python3
"""
Gemma-GLM v2 — Geometric Language Machine (Upgraded)
====================================================

The complete v2 system in a single entry point. Adds:
  - Gray code encoding (replaces SHA-256)
  - 5-shell refined NRCI (replaces HW-only NRCI)
  - Typed CRG with 80+ edge labels (replaces flat is_a/related)
  - 2Δv differential transition engine
  - TAX conservation law (proven tautology)
  - HexColour addressing for analogical reasoning
  - Syllogistic inference + contradiction detection
  - CRG-distance candidate scoring (replaces hash proximity)

v1 is 100% preserved. Use `python3 gemma_glm.py` for v1, or this file for v2.

Usage:
    python3 gemma_glm_v2.py --test          # Run v2 self-test
    python3 gemma_glm_v2.py                 # Interactive v2 REPL
    python3 gemma_glm_v2.py --bench         # Run v2 benchmarks
    python3 gemma_glm_v2.py --encode photon # Encode a word
    python3 gemma_glm_v2.py --nrci photon   # Compute refined NRCI
    python3 gemma_glm_v2.py --infer "Is a photon a boson?"
    python3 gemma_glm_v2.py --pipeline "explain photon"

Requirements: Python ≥ 3.10, stdlib only (numpy optional for SVD vocab)
"""
from __future__ import annotations

import sys
import os

# Ensure the repo root is importable
_this_dir = os.path.dirname(os.path.abspath(__file__))
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)

__version__ = "2.0.0"
__author__ = "E.R.A. Craig (DigitalEuan) + v2 upgrade"


# ════════════════════════════════════════════════════════════════════════════════
# V2 SELF-TEST
# ════════════════════════════════════════════════════════════════════════════════

def v2_self_test() -> bool:
    """Run a comprehensive self-test of all v2 modules."""
    print("═" * 70)
    print("GEMMA-GLM v2 SELF-TEST")
    print("═" * 70)
    passed = 0
    total = 0

    # Import all v2 modules
    try:
        from llm_glm.gray_encoder import encode_token, gray_encode, gray_decode, to_gray_24
        from llm_glm.refined_nrci import RefinedNRCI, get_refined_nrci, verify_tax_conservation
        from llm_glm.differential import (
            compute_2dv, apply_2dv, analyze_transitions, fingerprint_transition,
            hexcolour_address_v2, hexcolour_distance_v2,
        )
        from llm_glm.expanded_crg import build_expanded_crg
        from llm_glm.reasoning import (
            syllogistic_inference, check_inheritance, check_contradiction,
            score_candidates, find_analogues,
        )
        from llm_glm.pipeline_v2 import create_v2_pipeline, GrayVocabulary
        from llm_glm.hf_logits_processor_v2 import create_glm_processor_v2
        import gemma_glm as gg
        from gemma_glm import GOLAY, LEECH, MATH
    except Exception as e:
        print(f"  ✗ Import failed: {e}")
        return False

    # ── 1. Gray code adjacency ──
    total += 1
    try:
        prev = 0
        ok = True
        for v in range(1, 64):
            cur = gray_encode(v, bits=6)
            hd = bin(prev ^ cur).count('1')
            if hd != 1:
                ok = False
                break
            prev = cur
        if ok:
            passed += 1
            print(f"  ✓ Gray code adjacency (1-bit per unit change)")
        else:
            print(f"  ✗ Gray code adjacency violated")
    except Exception as e:
        print(f"  ✗ Gray code: {e}")

    # ── 2. Property-based encoding ──
    total += 1
    try:
        v = encode_token("photon", mode="property")
        assert len(v) == 24
        assert all(b in (0, 1) for b in v)
        passed += 1
        print(f"  ✓ Property-based encoding (24-bit, deterministic)")
    except Exception as e:
        print(f"  ✗ Encoding: {e}")

    # ── 3. Refined NRCI varies within same HW ──
    total += 1
    try:
        rnrci = get_refined_nrci(GOLAY)
        v_balanced = [1,1,0,0,0,0, 1,1,0,0,0,0, 1,1,0,0,0,0, 1,1,0,0,0,0]
        v_skewed   = [1,1,1,1,1,1, 1,1,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0]
        assert sum(v_balanced) == 8 and sum(v_skewed) == 8
        n_balanced = rnrci.compute(v_balanced)
        n_skewed = rnrci.compute(v_skewed)
        assert n_balanced != n_skewed, "NRCI should differ for balanced vs skewed"
        passed += 1
        print(f"  ✓ Refined NRCI breaks HW-only collapse (balanced={n_balanced:.4f} vs skewed={n_skewed:.4f})")
    except Exception as e:
        print(f"  ✗ Refined NRCI: {e}")

    # ── 4. TAX conservation law ──
    total += 1
    try:
        import random
        random.seed(0)
        all_ok = True
        for _ in range(10):
            a = [random.randint(0, 1) for _ in range(24)]
            b = [random.randint(0, 1) for _ in range(24)]
            if not verify_tax_conservation(a, b):
                all_ok = False
                break
        if all_ok:
            passed += 1
            print(f"  ✓ TAX conservation law (10/10 random trials pass)")
        else:
            print(f"  ✗ TAX conservation law failed")
    except Exception as e:
        print(f"  ✗ TAX conservation: {e}")

    # ── 5. 2Δv differential transition ──
    total += 1
    try:
        random.seed(42)
        rule = [0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1]
        inputs = [[random.randint(0, 1) for _ in range(24)] for _ in range(5)]
        outputs = [apply_2dv(v, rule) for v in inputs]
        analysis = analyze_transitions(inputs, outputs)
        assert analysis.consistent
        assert analysis.invariant_2dv == rule
        passed += 1
        print(f"  ✓ 2Δv differential transition (invariant rule detected)")
    except Exception as e:
        print(f"  ✗ 2Δv transition: {e}")

    # ── 6. HexColour addressing ──
    total += 1
    try:
        v = encode_token("photon", mode="property")
        addr = hexcolour_address_v2(v)
        assert addr.startswith("#")
        assert len(addr) == 9  # #RRGGBBAA
        passed += 1
        print(f"  ✓ HexColour addressing ({addr})")
    except Exception as e:
        print(f"  ✗ HexColour: {e}")

    # ── 7. Expanded CRG with typed edges ──
    total += 1
    try:
        crg = build_expanded_crg()
        assert len(crg) > 100
        assert len(crg.edges) > 500
        labels = set(e.label for e in crg.edges)
        assert len(labels) >= 10
        # Check typed edges exist
        assert "is_a" in labels
        assert "has_property" in labels
        assert "contradicts" in labels or "incompatible_with" in labels
        passed += 1
        print(f"  ✓ Expanded CRG ({len(crg)} nodes, {len(crg.edges)} edges, {len(labels)} labels)")
    except Exception as e:
        print(f"  ✗ Expanded CRG: {e}")

    # ── 8. Syllogistic inference ──
    total += 1
    try:
        crg = build_expanded_crg()
        result = syllogistic_inference(crg, "Is a photon a boson?")
        assert result is not None
        assert result.inference_type == "direct"
        passed += 1
        print(f"  ✓ Syllogistic inference ({result.answer})")
    except Exception as e:
        print(f"  ✗ Syllogistic inference: {e}")

    # ── 9. Contradiction detection ──
    total += 1
    try:
        crg = build_expanded_crg()
        assert check_contradiction(crg, "photon", "fermion")  # inherited
        assert check_contradiction(crg, "boson", "fermion")   # direct
        passed += 1
        print(f"  ✓ Contradiction detection (photon contradicts fermion via is_a boson)")
    except Exception as e:
        print(f"  ✗ Contradiction detection: {e}")

    # ── 10. CRG-distance candidate scoring ──
    total += 1
    try:
        crg = build_expanded_crg()
        zone = ["photon", "energy", "light"]
        candidates = ["frequency", "boson", "kitchen", "protagonist"]
        scores = score_candidates(crg, zone, candidates)
        related = [s for s in scores if s.word in ["frequency", "boson"]]
        unrelated = [s for s in scores if s.word in ["kitchen", "protagonist"]]
        assert min(s.total_score for s in related) > max(s.total_score for s in unrelated)
        passed += 1
        print(f"  ✓ CRG-distance candidate scoring (related > unrelated)")
    except Exception as e:
        print(f"  ✗ Candidate scoring: {e}")

    # ── 11. v2 Pipeline ──
    total += 1
    try:
        pipe = create_v2_pipeline()
        r = pipe.process("explain photon", ["frequency", "kitchen", "boson"])
        assert r.selected in ["frequency", "boson"]
        assert r.zone_hexcolour.startswith("#")
        passed += 1
        print(f"  ✓ v2 Pipeline (selected='{r.selected}', zone={r.zone_hexcolour})")
    except Exception as e:
        print(f"  ✗ v2 Pipeline: {e}")

    # ── 12. v2 LogitsProcessor ──
    total += 1
    try:
        p = create_glm_processor_v2(bias_strength=1.0)
        assert p.bias_strength == 1.0
        assert p.use_refined_nrci
        assert p.use_contradiction
        passed += 1
        print(f"  ✓ v2 LogitsProcessor (refined NRCI + contradiction + HexColour)")
    except Exception as e:
        print(f"  ✗ v2 LogitsProcessor: {e}")

    # ── 13. Physics formulas still work ──
    total += 1
    try:
        r = MATH.muon_ratio()
        assert abs(r.approx - 206.7683) < 0.1
        passed += 1
        print(f"  ✓ Physics: muon/e = {r.approx:.4f} (err={r.fingerprint.get('target_error_pct',0):.4f}%)")
    except Exception as e:
        print(f"  ✗ Physics: {e}")

    # ── 14. v1 backward compatibility ──
    total += 1
    try:
        # v1 self-test should still pass
        ok = gg.self_test()
        if ok:
            passed += 1
            print(f"  ✓ v1 backward compatibility (18/18 self-test still passes)")
        else:
            print(f"  ✗ v1 backward compatibility failed")
    except Exception as e:
        print(f"  ✗ v1 backward compat: {e}")

    # ── 15. Lean4 theorem: Q_le_tax ──
    total += 1
    try:
        from llm_glm.refined_nrci import verify_Q_le_tax, Q_FLOAT
        import random
        random.seed(0)
        all_ok = True
        for _ in range(100):
            v = [random.randint(0, 1) for _ in range(24)]
            if any(v) and not verify_Q_le_tax(v):
                all_ok = False
                break
        if all_ok:
            passed += 1
            print(f"  ✓ Lean4 [thm] Q_le_tax: TAX(v) ≥ Q = {Q_FLOAT:.4f} for all nonzero v")
        else:
            print(f"  ✗ Lean4 Q_le_tax failed")
    except Exception as e:
        print(f"  ✗ Lean4 Q_le_tax: {e}")

    # ── 16. Lean4 theorem: MOG-aware TAX distinguishes lawful from unlawful ──
    total += 1
    try:
        from llm_glm.refined_nrci import verify_taxMOG_eq_tax_iff_lawful, get_refined_nrci
        rnrci = get_refined_nrci()
        # Codeword: TAX_MOG = TAX
        cw = GOLAY.encode([1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1])
        assert verify_taxMOG_eq_tax_iff_lawful(cw, GOLAY)
        # Non-codeword: TAX_MOG > TAX
        non_cw = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        assert verify_taxMOG_eq_tax_iff_lawful(non_cw, GOLAY)
        passed += 1
        print(f"  ✓ Lean4 [thm] taxMOG_eq_bitTax_iff: TAX_MOG = TAX iff lawful")
    except Exception as e:
        print(f"  ✗ Lean4 MOG TAX: {e}")

    # ── 17. Lean4 theorem: history_additive ──
    total += 1
    try:
        from llm_glm.refined_nrci import verify_history_additive
        import random
        random.seed(0)
        all_ok = True
        for _ in range(100):
            a = [random.randint(0, 1) for _ in range(24)]
            b = [random.randint(0, 1) for _ in range(24)]
            if not verify_history_additive(a, b, GOLAY):
                all_ok = False
                break
        if all_ok:
            passed += 1
            print(f"  ✓ Lean4 [thm] history_additive: σ(a⊕b) = σ(a) ⊕ σ(b)")
        else:
            print(f"  ✗ Lean4 history_additive failed")
    except Exception as e:
        print(f"  ✗ Lean4 history_additive: {e}")

    # ── 18. Lean4 calibrated regime: octad at NRCI=0.5 ──
    total += 1
    try:
        from llm_glm.refined_nrci import get_refined_nrci, classify_regime
        rnrci_cal = get_refined_nrci(calibrated=True, mog_tax=True)
        octad = GOLAY.get_octads()[0]
        nrci = rnrci_cal.compute(octad)
        regime = classify_regime(octad, rnrci_cal)
        assert abs(nrci - 0.5) < 1e-9, f"octad NRCI={nrci}, expected 0.5"
        assert regime == "Coherent"
        passed += 1
        print(f"  ✓ Lean4 calibrated regime: octad at NRCI=0.500 (Coherent boundary)")
    except Exception as e:
        print(f"  ✗ Lean4 calibrated regime: {e}")

    # ── 19. Honest unknown-word policy ──
    total += 1
    try:
        from llm_glm.reasoning import score_candidates
        pipe = create_v2_pipeline()
        scores = score_candidates(pipe.crg, ["photon", "energy"],
                                  ["boson", "kitchen", "umbrella"],
                                  vocab=pipe.vocab, refined_nrci=pipe._refined_nrci)
        # Known words should have tier "known"
        known = [s for s in scores if s.in_crg]
        assert all(s.deference_tier == "known" for s in known)
        # Unknown words should have a tier in the honest set
        unknown = [s for s in scores if not s.in_crg]
        assert all(s.deference_tier in ("incoherent", "lawful_unknown", "analogue", "unknown") for s in unknown)
        # Known should score higher than unknown
        assert min(s.total_score for s in known) > max(s.total_score for s in unknown)
        passed += 1
        print(f"  ✓ Honest unknown-word policy (3-tier deference, no false '100% block' claim)")
    except Exception as e:
        print(f"  ✗ Honest unknown-word policy: {e}")

    # ── Result ──
    print(f"\n  Result: {passed}/{total} passed")
    if passed == total:
        print("  ══════════════════════════════════════")
        print("  ✓ ALL V2 SYSTEMS OPERATIONAL")
        print("  ══════════════════════════════════════")
    return passed == total


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Gemma-GLM v2 — Geometric Language Machine (Upgraded)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 gemma_glm_v2.py --test
  python3 gemma_glm_v2.py
  python3 gemma_glm_v2.py --encode photon
  python3 gemma_glm_v2.py --nrci photon
  python3 gemma_glm_v2.py --infer "Is a photon a boson?"
  python3 gemma_glm_v2.py --pipeline "explain photon"
  python3 gemma_glm_v2.py --bench
""")
    parser.add_argument("--test", action="store_true", help="Run v2 self-test")
    parser.add_argument("--bench", action="store_true", help="Run v2 benchmarks")
    parser.add_argument("--encode", type=str, help="Encode a word using Gray code")
    parser.add_argument("--nrci", type=str, help="Compute refined 5-shell NRCI")
    parser.add_argument("--shells", type=str, help="Show full 5-shell NRCI breakdown")
    parser.add_argument("--infer", type=str, help="Syllogistic inference on a question")
    parser.add_argument("--hexcolour", type=str, help="Show HexColour address")
    parser.add_argument("--pipeline", type=str, help="Run v2 pipeline on text")
    parser.add_argument("--compare", type=str, nargs=2, metavar=("A", "B"),
                        help="Compare two words (Hamming + HexColour distance)")
    parser.add_argument("--version", action="version", version=f"Gemma-GLM v{__version__}")

    args = parser.parse_args()

    if args.test:
        ok = v2_self_test()
        sys.exit(0 if ok else 1)

    if args.bench:
        # Run the v2 benchmark
        bench_script = os.path.join(os.path.dirname(_this_dir),
                                     "scripts", "bench_v1_vs_v2.py")
        if not os.path.exists(bench_script):
            # Try relative to this file
            bench_script = os.path.join(_this_dir, "..", "scripts", "bench_v1_vs_v2.py")
        if os.path.exists(bench_script):
            os.system(f"python3 {bench_script}")
        else:
            print("Benchmark script not found. Run: python3 scripts/bench_v1_vs_v2.py")
        return

    if args.encode:
        from llm_glm.gray_encoder import encode_token
        from gemma_glm import GOLAY
        v = encode_token(args.encode, mode="property")
        snapped, _ = GOLAY.snap_to_codeword(v)
        print(f"  Word:     {args.encode}")
        print(f"  Raw:      {''.join(map(str, v))}  (HW={sum(v)})")
        print(f"  Snapped:  {''.join(map(str, snapped))}  (HW={sum(snapped)})")
        return

    if args.nrci:
        from llm_glm.gray_encoder import encode_token
        from llm_glm.refined_nrci import get_refined_nrci
        from gemma_glm import GOLAY, LEECH
        v = encode_token(args.nrci, mode="property")
        snapped, _ = GOLAY.snap_to_codeword(v)
        rnrci = get_refined_nrci(GOLAY)
        n_v2 = rnrci.compute(snapped)
        n_v1 = float(LEECH.calculate_nrci(snapped))
        print(f"  Word: {args.nrci}")
        print(f"  v1 NRCI (HW-only):  {n_v1:.4f}")
        print(f"  v2 NRCI (5-shell):  {n_v2:.4f}")
        return

    if args.shells:
        from llm_glm.gray_encoder import encode_token
        from llm_glm.refined_nrci import get_refined_nrci
        from gemma_glm import GOLAY
        v = encode_token(args.shells, mode="property")
        snapped, _ = GOLAY.snap_to_codeword(v)
        rnrci = get_refined_nrci(GOLAY)
        bd = rnrci.describe(snapped)
        print(f"  Word: {args.shells}")
        print(f"  Shell 0 (Golay):          {bd['shell0_golay']:.4f}")
        print(f"  Shell 1 (sign-parity):    {bd['shell1_sign_parity']:.4f}")
        print(f"  Shell 2 (sextet-balance): {bd['shell2_sextet_balance']:.4f}")
        print(f"  Shell 3 (coset-type):     {bd['shell3_coset_type']:.4f}")
        print(f"  Shell 4 (sextet-signed):  {bd['shell4_sextet_signed']:.4f}")
        print(f"  Total tax:                {bd['tax_total']:.4f}")
        print(f"  Refined NRCI:             {bd['nrci']:.4f}")
        return

    if args.infer:
        from llm_glm.expanded_crg import build_expanded_crg
        from llm_glm.reasoning import syllogistic_inference
        crg = build_expanded_crg()
        result = syllogistic_inference(crg, args.infer)
        if result:
            print(f"  Q: {args.infer}")
            print(f"  A: {result.answer}")
            print(f"  Type: {result.inference_type}")
            print(f"  Confidence: {result.confidence:.2f}")
        else:
            print(f"  No inference found for: {args.infer}")
        return

    if args.hexcolour:
        from llm_glm.gray_encoder import encode_token
        from llm_glm.differential import hexcolour_address_v2
        from gemma_glm import GOLAY
        v = encode_token(args.hexcolour, mode="property")
        snapped, _ = GOLAY.snap_to_codeword(v)
        addr = hexcolour_address_v2(snapped)
        print(f"  Word: {args.hexcolour}")
        print(f"  HexColour address: {addr}")
        return

    if args.compare:
        from llm_glm.pipeline_v2 import GrayVocabulary
        from llm_glm.differential import hexcolour_address_v2, hexcolour_distance_v2
        vocab = GrayVocabulary()
        a, b = args.compare
        va = vocab.get_vector(a)
        vb = vocab.get_vector(b)
        hd = sum(x ^ y for x, y in zip(va, vb))
        addr_a = hexcolour_address_v2(va)
        addr_b = hexcolour_address_v2(vb)
        hc_dist = hexcolour_distance_v2(addr_a, addr_b)
        print(f"  {a} vs {b}:")
        print(f"    Hamming distance:    {hd}/24")
        print(f"    HexColour distance:  {hc_dist}")
        print(f"    {a}: {addr_a}")
        print(f"    {b}: {addr_b}")
        return

    if args.pipeline:
        from llm_glm.pipeline_v2 import create_v2_pipeline
        pipe = create_v2_pipeline()
        candidates = ["frequency", "kitchen", "boson", "umbrella", "field",
                      "wave", "protagonist", "electron"]
        r = pipe.process(args.pipeline, candidates)
        print(f"  Input: {args.pipeline}")
        print(f"  Selected: {r.selected}")
        print(f"  Zone NRCI: {r.zone_nrci:.4f}")
        print(f"  Zone HexColour: {r.zone_hexcolour}")
        if r.inference:
            print(f"  Inference: {r.inference.answer}")
        print(f"  Top 3 candidates:")
        for s in r.candidate_scores[:3]:
            print(f"    {s.word:15s} score={s.total_score:.3f}  d={s.crg_distance}  in_crg={s.in_crg}")
        return

    # Default: run the v2 REPL
    from llm_glm.agent_v2 import GLMAgentV2
    agent = GLMAgentV2()
    agent.run()


if __name__ == "__main__":
    main()
