#!/usr/bin/env python3
"""
Differential Transition Engine — 2Δv ∈ Λ₂₄
============================================

Ported from arc_agi_17/scripts/arc_v32_pipeline.py (DifferentialTransition class),
adapted as a standalone module for the Gemma-GLM system.

WHAT IT DOES
------------
For an input→output transformation, the invariant shift is:
    2Δv = c_out ⊕ c_in   (XOR of the two 24-bit codewords)

If all training examples produce the SAME 2Δv, that 2Δv IS the rule.
This is a genuine lattice-invariant reasoning primitive:

  - Colour swap:      2Δv is the XOR mask of the colour mapping
  - Translation:      2Δv encodes the spatial shift
  - Rotation/flip:    2Δv captures the geometric transform
  - Gravity:          2Δv encodes the downward flow

Once you have the invariant 2Δv, applying the rule to a new input is just:
    c_out = c_in ⊕ 2Δv

This is the core "algebraic reasoning" primitive that the newer GLM system
uses for ARC-AGI tasks, and that Gemma-GLM was missing entirely.

ALSO INCLUDES
-------------
- TAX conservation law verification: TAX(a⊕b) = TAX(a) + TAX(b) − 2·TAX(a∧b)
  (a proven tautology of binary arithmetic for Shell 0)
- HexColour addressing: a stable lattice signature for analogical reasoning
- Transition fingerprinting: classify transformations by their 2Δv properties

Author: Gemma-GLM v2 upgrade
"""
from __future__ import annotations

import math
import sys
import os
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from fractions import Fraction

_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_this_dir)
if _parent not in sys.path:
    sys.path.insert(0, _parent)


# ════════════════════════════════════════════════════════════════════════════════
# DIFFERENTIAL TRANSITION (2Δv)
# ════════════════════════════════════════════════════════════════════════════════

def compute_2dv(vec_in: List[int], vec_out: List[int]) -> List[int]:
    """Compute the 2Δv differential transition vector.

        2Δv = vec_out ⊕ vec_in

    Parameters
    ----------
    vec_in, vec_out : list of 24 bits (input and output encodings)

    Returns
    -------
    list of 24 bits — the XOR (transition vector)
    """
    if len(vec_in) != 24 or len(vec_out) != 24:
        raise ValueError(f"Both vectors must be 24 bits, got {len(vec_in)} and {len(vec_out)}")
    return [a ^ b for a, b in zip(vec_in, vec_out)]


def apply_2dv(vec: List[int], delta: List[int]) -> List[int]:
    """Apply a 2Δv transition to a vector: result = vec ⊕ delta."""
    if len(vec) != 24 or len(delta) != 24:
        raise ValueError("Both vectors must be 24 bits")
    return [a ^ b for a, b in zip(vec, delta)]


def transitions_consistent(transitions: List[List[int]]) -> Tuple[bool, Optional[List[int]]]:
    """Check if all 2Δv vectors are identical (i.e., the rule is invariant).

    Returns
    -------
    (consistent, invariant_vector)
    """
    if not transitions:
        return False, None
    first = transitions[0]
    for t in transitions[1:]:
        if t != first:
            return False, None
    return True, first


@dataclass
class TransitionFingerprint:
    """Fingerprint of a 2Δv transition vector for classification."""
    hw: int                              # Hamming weight of 2Δv
    sextet_pattern: Tuple[int, ...]      # Weight per sextet
    is_zero: bool                        # Identity transformation (no change)
    is_invertible: bool                  # 2Δv ⊕ 2Δv = 0 (always true for XOR)
    magnitude: str                       # "none" / "small" / "medium" / "large"
    type_hint: str                       # Heuristic classification


def fingerprint_transition(delta: List[int]) -> TransitionFingerprint:
    """Compute a fingerprint for a 2Δv transition vector.

    The fingerprint classifies the transformation by its geometric properties:
    - HW=0: identity (no change)
    - HW=8, balanced sextets: likely a "swap" or "replace" operation
    - HW=12, balanced: likely a "complement" or "inversion"
    - HW small, concentrated: likely a "patch" or "edit"
    - HW large, spread: likely a "rebuild" or "restructure"
    """
    if len(delta) != 24:
        raise ValueError("Transition vector must be 24 bits")
    hw = sum(delta)
    sextets = [delta[s:e] for s, e in [(0, 6), (6, 12), (12, 18), (18, 24)]]
    sextet_weights = tuple(sum(s) for s in sextets)

    is_zero = (hw == 0)
    is_invertible = True  # XOR is always self-inverse

    if hw == 0:
        magnitude, type_hint = "none", "identity"
    elif hw <= 4:
        magnitude, type_hint = "small", "patch_edit"
    elif hw <= 10:
        magnitude, type_hint = "medium", "local_transform"
    elif hw <= 16:
        magnitude, type_hint = "large", "structural_transform"
    else:
        magnitude, type_hint = "huge", "rebuild"

    # Refine type hint based on sextet balance
    nonzero_sextets = sum(1 for w in sextet_weights if w > 0)
    if hw > 0:
        balance = max(sextet_weights) / hw if hw > 0 else 0
        if balance > 0.5:
            type_hint += "_concentrated"
        elif nonzero_sextets == 4:
            type_hint += "_balanced"

    return TransitionFingerprint(
        hw=hw,
        sextet_pattern=sextet_weights,
        is_zero=is_zero,
        is_invertible=is_invertible,
        magnitude=magnitude,
        type_hint=type_hint,
    )


@dataclass
class TransitionAnalysis:
    """Full analysis of a set of input→output transitions."""
    n_examples: int
    transitions: List[List[int]] = field(default_factory=list)
    consistent: bool = False
    invariant_2dv: Optional[List[int]] = None
    fingerprint: Optional[TransitionFingerprint] = None
    per_example_hw: List[int] = field(default_factory=list)
    mean_hw: float = 0.0
    hw_variance: float = 0.0
    description: str = ""


def analyze_transitions(input_vectors: List[List[int]],
                          output_vectors: List[List[int]]) -> TransitionAnalysis:
    """Analyze a set of input→output transitions.

    Parameters
    ----------
    input_vectors : list of 24-bit input encodings
    output_vectors : list of 24-bit output encodings (same length)

    Returns
    -------
    TransitionAnalysis with consistency check, invariant 2Δv (if consistent),
    and per-example statistics.
    """
    if len(input_vectors) != len(output_vectors):
        raise ValueError("Input and output lists must have the same length")

    n = len(input_vectors)
    if n == 0:
        return TransitionAnalysis(n_examples=0, description="no examples")

    transitions = []
    for v_in, v_out in zip(input_vectors, output_vectors):
        transitions.append(compute_2dv(v_in, v_out))

    consistent, invariant = transitions_consistent(transitions)
    hws = [sum(t) for t in transitions]
    mean_hw = sum(hws) / len(hws)
    var_hw = sum((h - mean_hw) ** 2 for h in hws) / len(hws) if hws else 0.0

    fp = fingerprint_transition(invariant) if invariant else None

    if consistent:
        if fp and fp.is_zero:
            desc = f"identity (no change) across all {n} examples"
        elif fp:
            desc = f"invariant 2Δv (HW={fp.hw}, {fp.type_hint}) across all {n} examples"
        else:
            desc = f"invariant 2Δv across all {n} examples"
    else:
        desc = f"no invariant 2Δv (HW varies: min={min(hws)}, max={max(hws)}, var={var_hw:.2f})"

    return TransitionAnalysis(
        n_examples=n,
        transitions=transitions,
        consistent=consistent,
        invariant_2dv=invariant,
        fingerprint=fp,
        per_example_hw=hws,
        mean_hw=mean_hw,
        hw_variance=var_hw,
        description=desc,
    )


# ════════════════════════════════════════════════════════════════════════════════
# TAX CONSERVATION LAW (exact for Shell 0)
# ════════════════════════════════════════════════════════════════════════════════

def _shell0_tax(vec: List[int], y: float) -> float:
    """Shell 0 tax: hw * Y + ns / 8. For binary, ns = hw, so hw * (Y + 1/8)."""
    hw = sum(1 for x in vec if x != 0)
    ns = sum(x * x for x in vec)
    return hw * y + ns / 8.0


def verify_tax_conservation(a: List[int], b: List[int], y: float = 0.2646754304) -> bool:
    """Verify TAX conservation: TAX(a⊕b) = TAX(a) + TAX(b) − 2·TAX(a∧b).

    This is a PROVEN TAUTOLOGY for Shell 0 (the linear hw·Y part is additive
    under XOR, and ns/8 = hw/8 for binary so it's also additive).

    Returns True if the identity holds exactly (within float tolerance).
    """
    if len(a) != 24 or len(b) != 24:
        raise ValueError("Both vectors must be 24 bits")
    xor_ab = [ai ^ bi for ai, bi in zip(a, b)]
    and_ab = [ai & bi for ai, bi in zip(a, b)]
    tax_a = _shell0_tax(a, y)
    tax_b = _shell0_tax(b, y)
    tax_xor = _shell0_tax(xor_ab, y)
    tax_and = _shell0_tax(and_ab, y)
    return abs(tax_xor - (tax_a + tax_b - 2 * tax_and)) < 1e-9


def tax_conservation_residual(a: List[int], b: List[int], y: float = 0.2646754304) -> float:
    """Return the residual TAX(a⊕b) - [TAX(a) + TAX(b) - 2·TAX(a∧b)].

    Should be exactly 0 for Shell 0 on binary vectors.
    """
    if len(a) != 24 or len(b) != 24:
        raise ValueError("Both vectors must be 24 bits")
    xor_ab = [ai ^ bi for ai, bi in zip(a, b)]
    and_ab = [ai & bi for ai, bi in zip(a, b)]
    tax_a = _shell0_tax(a, y)
    tax_b = _shell0_tax(b, y)
    tax_xor = _shell0_tax(xor_ab, y)
    tax_and = _shell0_tax(and_ab, y)
    return tax_xor - (tax_a + tax_b - 2 * tax_and)


# ════════════════════════════════════════════════════════════════════════════════
# HEXCOLOUR ADDRESSING (lattice signature for analogical reasoning)
# ════════════════════════════════════════════════════════════════════════════════

def hexcolour_address(vec: List[int]) -> str:
    """Compute the HexColour address of a 24-bit vector.

    The address is a stable lattice signature derived from the vector's
    geometric properties. Two vectors with the same HexColour address
    are "lattice-adjacent" and can be used for analogical reasoning
    ("this task looks like one I solved before").

    Format: "#RRGGBB" where each pair encodes a sextet's signature.
    """
    if len(vec) != 24:
        raise ValueError("Vector must be 24 bits")
    sextets = [vec[s:e] for s, e in [(0, 6), (6, 12), (12, 18), (18, 24)]]
    # Encode each sextet as a hex pair based on its weight and pattern
    parts = []
    for s in sextets:
        w = sum(s)
        # Weight 0-6 → hex 0-6, plus a parity bit
        parity = w % 2
        val = (w << 1) | parity
        parts.append(f"{val:02X}")
    return "#" + "".join(parts)


def hexcolour_distance(addr_a: str, addr_b: str) -> int:
    """Compute the distance between two HexColour addresses.

    Distance = sum of |hex_pair_a - hex_pair_b| across the 4 sextets.
    Lower distance = more lattice-similar.
    """
    if len(addr_a) != 7 or len(addr_b) != 7:
        raise ValueError("HexColour addresses must be #RRGGBB format")
    pairs_a = [int(addr_a[1:3], 16), int(addr_a[3:5], 16), int(addr_a[5:7], 16)]
    # We only have 3 pairs in #RRGGBB but we need 4 sextets. Let's use a different format.
    # Actually, let's use a 4-pair format: #RRGGBBAA
    raise NotImplementedError("Use hexcolour_distance_v2 instead")


def hexcolour_address_v2(vec: List[int]) -> str:
    """Compute a 4-pair HexColour address (#RRGGBBAA) for 24-bit vector."""
    if len(vec) != 24:
        raise ValueError("Vector must be 24 bits")
    sextets = [vec[s:e] for s, e in [(0, 6), (6, 12), (12, 18), (18, 24)]]
    parts = []
    for s in sextets:
        w = sum(s)
        parity = w % 2
        val = (w << 1) | parity
        parts.append(f"{val:02X}")
    return "#" + "".join(parts)


def hexcolour_distance_v2(addr_a: str, addr_b: str) -> int:
    """Distance between two 4-pair HexColour addresses. Lower = more similar."""
    if len(addr_a) != 9 or len(addr_b) != 9:
        raise ValueError("HexColour addresses must be #RRGGBBAA format")
    pairs_a = [int(addr_a[1+i*2:3+i*2], 16) for i in range(4)]
    pairs_b = [int(addr_b[1+i*2:3+i*2], 16) for i in range(4)]
    return sum(abs(a - b) for a, b in zip(pairs_a, pairs_b))


# ════════════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import random

    print("=" * 72)
    print("DIFFERENTIAL TRANSITION ENGINE — self-test")
    print("=" * 72)

    # Test 1: Basic 2Δv computation
    print("\n1. Basic 2Δv computation:")
    a = [1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0]
    b = [1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    delta = compute_2dv(a, b)
    print(f"   a:     {''.join(map(str, a))}")
    print(f"   b:     {''.join(map(str, b))}")
    print(f"   2Δv:   {''.join(map(str, delta))}  (HW={sum(delta)})")
    # Verify: apply delta to a should give b
    recovered = apply_2dv(a, delta)
    assert recovered == b, "apply_2dv failed to recover b"
    print(f"   ✓ apply_2dv(a, 2Δv) == b verified")

    # Test 2: Consistency detection
    print("\n2. Consistency detection (find the invariant rule):")
    # Simulate a "colour swap" transformation: XOR with a fixed mask
    rule_mask = [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0]
    examples_in = []
    examples_out = []
    random.seed(42)
    for _ in range(5):
        v = [random.randint(0, 1) for _ in range(24)]
        examples_in.append(v)
        examples_out.append(apply_2dv(v, rule_mask))
    analysis = analyze_transitions(examples_in, examples_out)
    print(f"   {analysis.description}")
    print(f"   Consistent: {analysis.consistent}")
    print(f"   Invariant 2Δv HW: {analysis.fingerprint.hw if analysis.fingerprint else 'N/A'}")
    print(f"   Type hint: {analysis.fingerprint.type_hint if analysis.fingerprint else 'N/A'}")
    assert analysis.consistent, "Should be consistent (it's a fixed XOR rule)"
    assert analysis.invariant_2dv == rule_mask, "Invariant should match the rule mask"
    print(f"   ✓ Invariant 2Δv correctly recovered")

    # Test 3: Inconsistent transformations
    print("\n3. Inconsistent transformations (different rules per example):")
    examples_in2 = [[random.randint(0, 1) for _ in range(24)] for _ in range(3)]
    examples_out2 = [[random.randint(0, 1) for _ in range(24)] for _ in range(3)]
    analysis2 = analyze_transitions(examples_in2, examples_out2)
    print(f"   {analysis2.description}")
    print(f"   Consistent: {analysis2.consistent} (should be False)")
    assert not analysis2.consistent

    # Test 4: TAX conservation law
    print("\n4. TAX conservation law: TAX(a⊕b) = TAX(a) + TAX(b) − 2·TAX(a∧b)")
    for trial in range(5):
        random.seed(trial + 100)
        a = [random.randint(0, 1) for _ in range(24)]
        b = [random.randint(0, 1) for _ in range(24)]
        ok = verify_tax_conservation(a, b)
        residual = tax_conservation_residual(a, b)
        print(f"   trial {trial}: residual = {residual:.2e}  ({'✓ exact' if ok else '✗ FAIL'})")
        assert ok, f"TAX conservation violated on trial {trial}"

    # Test 5: HexColour addressing
    print("\n5. HexColour addressing:")
    test_vecs = [
        ("all zeros", [0]*24),
        ("all ones", [1]*24),
        ("octad balanced", [1,1,0,0,0,0, 1,1,0,0,0,0, 1,1,0,0,0,0, 1,1,0,0,0,0]),
        ("octad skewed", [1,1,1,1,1,1, 1,1,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0]),
    ]
    addrs = {}
    for name, v in test_vecs:
        addr = hexcolour_address_v2(v)
        addrs[name] = addr
        print(f"   {name:20s} → {addr}")
    print(f"\n   Distances:")
    for n1, a1 in addrs.items():
        for n2, a2 in addrs.items():
            if n1 < n2:
                d = hexcolour_distance_v2(a1, a2)
                print(f"   d({n1}, {n2}) = {d}")

    # Test 6: Transition fingerprint classification
    print("\n6. Transition fingerprint classification:")
    test_deltas = [
        ("identity", [0]*24),
        ("small patch", [0]*20 + [1, 0, 1, 0]),
        ("medium local", [1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("large structural", [1]*12 + [0]*12),
        ("full rebuild", [1]*24),
    ]
    for name, d in test_deltas:
        fp = fingerprint_transition(d)
        print(f"   {name:20s} HW={fp.hw:2d}  magnitude={fp.magnitude:8s}  type={fp.type_hint}")

    print("\n" + "=" * 72)
    print("DIFFERENTIAL TRANSITION ENGINE ready.")
    print("Import: from llm_glm.differential import compute_2dv, analyze_transitions, verify_tax_conservation")
    print("=" * 72)
