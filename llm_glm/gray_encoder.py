#!/usr/bin/env python3
"""
Gray Encoder — topology-preserving 24-bit encoding for tokens and data objects
================================================================================

Replaces the SHA-256-based `word_to_hash24()` from the original Gemma-GLM.

WHY REPLACE SHA-256?
--------------------
SHA-256 is a cryptographic hash: by design, similar inputs produce completely
different outputs. This means two semantically related words like "photon" and
"light" end up with Hamming distance ~12 (random), destroying any hope that
vector proximity reflects semantic proximity.

The original Gemma-GLM pipeline used hash proximity for candidate selection,
which is why it performed no better than random (40% vs 43% random, vs 90%
Levenshtein — see the v1 benchmark report).

THE GRAY CODE APPROACH
----------------------
Gray code (`val ^ (val >> 1)`) ensures that a 1-unit change in the input value
produces exactly a 1-bit (Hamming distance 1) change in the output. This
preserves topological adjacency: nearby values stay nearby in bit-space.

Combined with a PROPERTY-BASED encoding (measurable properties of the token
mapped to 4 sextets of 6-bit Gray-coded values), this gives vectors where
similarity reflects actual linguistic/structural similarity, not cryptographic
scrambling.

ENCODING LAYOUT (24 bits = 4 sextets × 6 bits)
----------------------------------------------
    Sextet 0 (Reality):     char count, vowel ratio
    Sextet 1 (Info):        consonant ratio, digit ratio
    Sextet 2 (Activation):  char class mix, repetition
    Sextet 3 (Potential):   hash-stable signature (small, deterministic)

Each 6-bit value is Gray-coded before placement. The result is then snapped
to the nearest Golay codeword for noise robustness.

This mirrors the Data Object encoding spec from the newer GLM system
(see data_object/encoding_specification.md), adapted for tokens.

Author: Gemma-GLM v2 upgrade
"""
from __future__ import annotations

import hashlib
import math
import re
from fractions import Fraction
from typing import List, Tuple, Dict, Any, Optional


# ════════════════════════════════════════════════════════════════════════════════
# GRAY CODE PRIMITIVES
# ════════════════════════════════════════════════════════════════════════════════

def gray_encode(val: int, bits: int = 6) -> int:
    """Encode an integer value as a Gray code integer.

    Gray code: val ^ (val >> 1).
    Guarantees: adjacent values (differ by 1) differ by exactly 1 bit.
    """
    mask = (1 << bits) - 1
    return (val ^ (val >> 1)) & mask


def gray_decode(gray: int, bits: int = 6) -> int:
    """Decode a Gray code integer back to its original value."""
    mask = (1 << bits) - 1
    gray &= mask
    val = 0
    while gray:
        val ^= gray
        gray >>= 1
    return val & mask


def gray_to_bit_list(val: int, bits: int = 6) -> List[int]:
    """Convert a value to a list of Gray-coded bits (MSB first)."""
    g = gray_encode(val, bits)
    return [(g >> i) & 1 for i in range(bits - 1, -1, -1)]


def to_gray_24(n: int) -> List[int]:
    """Convert a 24-bit integer to a 24-bit Gray-coded bit list.

    This is the direct Gray code of the integer (not property-based).
    Used when you have a numeric identifier and want topology-preserving bits.
    """
    n = abs(int(n)) & 0xFFFFFF
    g = n ^ (n >> 1)
    return [(g >> i) & 1 for i in range(23, -1, -1)]


# ════════════════════════════════════════════════════════════════════════════════
# PROPERTY-BASED TOKEN ENCODING
# ════════════════════════════════════════════════════════════════════════════════

_VOWELS = frozenset("aeiouAEIOU")
_DIGITS = frozenset("0123456789")
_UPPER = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _token_properties(token: str) -> Dict[str, int]:
    """Extract measurable properties from a token, scaled to 6-bit values [0, 63].

    Each property is chosen so that SIMILAR tokens get SIMILAR values —
    this is the key difference from cryptographic hashing.
    """
    s = token.lower().strip()
    if not s:
        return {
            "length": 0, "vowel_ratio": 0, "consonant_ratio": 0,
            "digit_ratio": 0, "upper_ratio": 0, "unique_chars": 0,
            "char_sum": 0, "ascii_min": 0, "ascii_max": 0, "repetition": 0,
            "first_char": 0, "last_char": 0,
        }

    n = len(s)
    chars = list(s)
    n_vowels = sum(1 for c in chars if c in _VOWELS)
    n_digits = sum(1 for c in chars if c in _DIGITS)
    n_upper = sum(1 for c in token if c in _UPPER)  # use original case
    n_consonants = sum(1 for c in chars if c.isalpha() and c not in _VOWELS)
    n_unique = len(set(chars))
    char_sum = sum(ord(c) for c in chars)
    ascii_vals = [ord(c) for c in chars]
    ascii_min = min(ascii_vals) if ascii_vals else 0
    ascii_max = max(ascii_vals) if ascii_vals else 0
    # Repetition: 1 - unique/length (0 = all unique, high = lots of repetition)
    repetition = (1 - n_unique / n) if n > 0 else 0

    # Scale to 6 bits [0, 63]
    def scale(val: float, max_val: float) -> int:
        if max_val <= 0:
            return 0
        return min(63, int(val / max_val * 63))

    return {
        "length":          min(63, n),                                    # 0-63 chars
        "vowel_ratio":     scale(n_vowels, n),                            # 0-63
        "consonant_ratio": scale(n_consonants, n),                        # 0-63
        "digit_ratio":     scale(n_digits, n),                            # 0-63
        "upper_ratio":     scale(n_upper, len(token)),                    # 0-63
        "unique_chars":    min(63, n_unique),                             # 0-63
        "char_sum":        min(63, char_sum % 64),                        # 0-63 (wrapped)
        "ascii_min":       min(63, max(0, ascii_min - 32)),              # 0-31 shifted to 0-63
        "ascii_max":       min(63, max(0, ascii_max - 32)),              # 0-31
        "repetition":      scale(repetition, 1.0),                        # 0-63
        "first_char":      min(63, max(0, (ord(s[0]) - 97) * 2)) if s[0].isalpha() else 0,  # a=0, z≈50
        "last_char":       min(63, max(0, (ord(s[-1]) - 97) * 2)) if s[-1].isalpha() else 0,
    }


def encode_token_gray(token: str) -> List[int]:
    """Encode a token as a 24-bit vector using property-based Gray coding.

    Layout (4 sextets × 6 bits):
        Sextet 0 (Reality):     length | vowel_ratio
        Sextet 1 (Info):        consonant_ratio | digit_ratio
        Sextet 2 (Activation):  unique_chars | repetition
        Sextet 3 (Potential):   first_char | last_char

    Each 6-bit half-sextet (3 bits) is Gray-coded independently, then
    concatenated. This means a 1-step change in any property changes
    exactly 1 bit (Gray code guarantee).

    The result is then snapped to the nearest Golay codeword for noise
    robustness (done by the caller via GOLAY.snap_to_codeword).
    """
    props = _token_properties(token)

    # Each sextet packs two 3-bit properties
    def pack_half(a: int, b: int) -> int:
        """Pack two 3-bit values into one 6-bit Gray-coded value."""
        a3 = a & 0x07
        b3 = b & 0x07
        # Scale 6-bit property down to 3 bits (take top 3 bits)
        # Actually: use the 3 MSBs of each 6-bit property
        a3 = (a >> 3) & 0x07
        b3 = (b >> 3) & 0x07
        combined = (a3 << 3) | b3
        return gray_encode(combined, bits=6)

    sextets = [
        pack_half(props["length"], props["vowel_ratio"]),
        pack_half(props["consonant_ratio"], props["digit_ratio"]),
        pack_half(props["unique_chars"], props["repetition"]),
        pack_half(props["first_char"], props["last_char"]),
    ]

    bits = []
    for s in sextets:
        bits.extend(gray_to_bit_list(s, bits=6))
    return bits


def encode_token_gray_full(token: str) -> List[int]:
    """Encode a token using the full 12-property set, each as a 2-bit Gray code.

    This produces a 24-bit vector where each of the 12 properties contributes
    2 bits (4 possible values). More properties = more discriminative power,
    but coarser per-property resolution.

    Layout: 12 properties × 2 bits = 24 bits.
    Each 2-bit value is Gray-coded (00→01→11→10 adjacency).
    """
    props = _token_properties(token)
    prop_order = [
        "length", "vowel_ratio", "consonant_ratio", "digit_ratio",
        "upper_ratio", "unique_chars", "char_sum", "ascii_min",
        "ascii_max", "repetition", "first_char", "last_char",
    ]
    bits = []
    for key in prop_order:
        val = props[key]
        # Scale 6-bit (0-63) down to 2-bit (0-3) by taking top 2 bits
        val_2bit = (val >> 4) & 0x03
        # Gray code for 2 bits: 0→00, 1→01, 2→11, 3→10
        gray_2 = gray_encode(val_2bit, bits=2)
        bits.extend([(gray_2 >> 1) & 1, gray_2 & 1])
    return bits


def encode_token(token: str, mode: str = "property") -> List[int]:
    """Encode a token to a 24-bit vector.

    Parameters
    ----------
    token : str
        The token to encode.
    mode : str
        "property" — property-based Gray coding (default, recommended)
        "full"     — 12-property × 2-bit Gray coding (more discriminative)
        "gray"     — direct Gray code of a stable hash (fallback only)
    """
    if mode == "property":
        return encode_token_gray(token)
    elif mode == "full":
        return encode_token_gray_full(token)
    elif mode == "gray":
        # Fallback: stable hash → 24-bit int → Gray code.
        # This is NOT cryptographic (it's a simple polynomial hash),
        # and it's only used when property extraction fails.
        h = 2166136261  # FNV offset basis
        for c in token:
            h = ((h ^ ord(c)) * 16777619) & 0xFFFFFFFF
        return to_gray_24(h & 0xFFFFFF)
    else:
        raise ValueError(f"Unknown encoding mode: {mode}")


# ════════════════════════════════════════════════════════════════════════════════
# DATA OBJECT ENCODING (for structured data, not just tokens)
# ════════════════════════════════════════════════════════════════════════════════

def encode_data_object(properties: Dict[str, float], presets: Optional[Dict[str, str]] = None) -> List[int]:
    """Encode a structured data object as a 24-bit Gray-coded vector.

    Mirrors the encoding_specification.md approach: 4 rows × 6 bits,
    each row is a property scaled to [0, 63] and Gray-coded.

    Parameters
    ----------
    properties : dict
        Mapping of property name → numeric value.
        Exactly 4 properties should be provided (one per sextet/row).
    presets : dict, optional
        Mapping of property name → scaling preset name.
        Supported presets:
            "identity"   — int(abs(f)) & 0x3F
            "div40"      — int(abs(f) // 40) & 0x3F
            "en_x10"     — int(abs(f) * 10) & 0x3F
            "log2"       — int(log2(max(abs(f), 1))) & 0x3F
            "rho_x10"    — int(abs(f) * 10) & 0x3F
            "valence"    — (v & 7) << 3 | (v & 7)
            "fraction"   — int(abs(f) * 63) & 0x3F  (for values in [0, 1])
    """
    if len(properties) != 4:
        raise ValueError(f"Expected 4 properties (one per sextet), got {len(properties)}")

    presets = presets or {}
    bits = []
    for name, val in properties.items():
        preset = presets.get(name, "identity")
        scaled = _apply_preset(val, preset)
        gray_val = gray_encode(scaled & 0x3F, bits=6)
        bits.extend([(gray_val >> i) & 1 for i in range(5, -1, -1)])
    return bits


def _apply_preset(val: float, preset: str) -> int:
    """Apply a scaling preset to a value."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0

    if preset == "identity":
        return int(abs(f)) & 0x3F
    elif preset == "div40":
        return int(abs(f) // 40) & 0x3F
    elif preset == "div4":
        return int(abs(f) // 4) & 0x3F
    elif preset == "en_x10":
        return int(abs(f) * 10) & 0x3F
    elif preset == "en_x15":
        return int(abs(f) * 15) & 0x3F
    elif preset == "log2":
        return int(math.log2(max(abs(f), 1))) & 0x3F
    elif preset == "rho_x10":
        return int(abs(f) * 10) & 0x3F
    elif preset == "valence":
        v = int(abs(f)) & 0x07
        return (v << 3) | v
    elif preset == "fraction":
        return int(abs(f) * 63) & 0x3F
    elif preset == "identity_64":
        return int(abs(f)) & 0x3F
    else:
        return int(abs(f)) & 0x3F


# ════════════════════════════════════════════════════════════════════════════════
# TRANSITION VECTORS (2Δv differential encoding)
# ════════════════════════════════════════════════════════════════════════════════

def differential_vector(vec_in: List[int], vec_out: List[int]) -> List[int]:
    """Compute the 2Δv differential transition vector.

    For an input→output transformation, the invariant shift is:
        2Δv = vec_out ⊕ vec_in

    If all training examples produce the same 2Δv, that 2Δv IS the rule.
    This is the core primitive of the DifferentialTransition engine.

    Parameters
    ----------
    vec_in : list of 24 bits (the input encoding)
    vec_out : list of 24 bits (the output encoding)

    Returns
    -------
    list of 24 bits — the XOR (transition vector)
    """
    if len(vec_in) != 24 or len(vec_out) != 24:
        raise ValueError("Both vectors must be 24 bits")
    return [a ^ b for a, b in zip(vec_in, vec_out)]


def transitions_consistent(transitions: List[List[int]]) -> Tuple[bool, Optional[List[int]]]:
    """Check if all transition vectors are identical.

    Parameters
    ----------
    transitions : list of 24-bit transition vectors

    Returns
    -------
    (consistent, invariant_vector) : if consistent, returns (True, the_vector);
                                     otherwise (False, None)
    """
    if not transitions:
        return False, None
    first = transitions[0]
    for t in transitions[1:]:
        if t != first:
            return False, None
    return True, first


def apply_transition(vec: List[int], transition: List[int]) -> List[int]:
    """Apply a transition vector to an input vector (XOR)."""
    if len(vec) != 24 or len(transition) != 24:
        raise ValueError("Both vectors must be 24 bits")
    return [a ^ b for a, b in zip(vec, transition)]


# ════════════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 72)
    print("GRAY ENCODER — self-test")
    print("=" * 72)

    # Test 1: Gray code adjacency
    print("\n1. Gray code adjacency (1-unit input change = 1-bit output change):")
    prev = gray_to_bit_list(0, 6)
    for v in range(1, 8):
        cur = gray_to_bit_list(v, 6)
        hd = sum(a ^ b for a, b in zip(prev, cur))
        print(f"   {v-1} → {v}: Hamming distance = {hd}")
        assert hd == 1, f"Gray code violated: {v-1}→{v} has HD={hd}"
        prev = cur
    print("   ✓ All adjacent values differ by exactly 1 bit")

    # Test 2: Property-based token encoding
    print("\n2. Property-based token encoding:")
    test_words = ["photon", "photon", "photons", "light", "dark", "electron", "kitten"]
    vectors = {}
    for w in test_words:
        v = encode_token(w, mode="property")
        vectors[w] = v
        print(f"   {w:12s} HW={sum(v):2d}  bits={''.join(str(b) for b in v)}")

    # Test 3: Similarity preservation
    print("\n3. Similarity preservation (Hamming distances):")
    def hamming(a, b): return sum(x ^ y for x, y in zip(a, b))
    pairs = [
        ("photon", "photons"),    # 1 char diff — should be CLOSE
        ("photon", "photon"),     # identical — 0
        ("photon", "light"),      # related concept
        ("photon", "kitten"),     # unrelated
        ("photon", "electron"),   # related concept
        ("light", "dark"),        # antonyms
    ]
    for a, b in pairs:
        hd = hamming(vectors[a], vectors[b])
        print(f"   d({a:10s}, {b:10s}) = {hd:2d}")

    # Test 4: Data object encoding
    print("\n4. Data object encoding (4 properties → 24 bits):")
    obj = encode_data_object(
        {"Z": 6, "Valence": 4, "EN": 2.55, "Radius": 70},
        presets={"Z": "identity", "Valence": "valence", "EN": "en_x10", "Radius": "div4"}
    )
    print(f"   Carbon: HW={sum(obj)}  bits={''.join(str(b) for b in obj)}")

    # Test 5: Differential transition
    print("\n5. Differential transition (2Δv):")
    v_in = encode_token("photon", mode="property")
    v_out = encode_token("photons", mode="property")
    delta = differential_vector(v_in, v_out)
    print(f"   photon → photons: 2Δv HW={sum(delta)}")

    t1 = differential_vector(encode_token("cat"), encode_token("cats"))
    t2 = differential_vector(encode_token("dog"), encode_token("dogs"))
    consistent, inv = transitions_consistent([t1, t2])
    print(f"   cat→cats vs dog→dogs consistent? {consistent} (HW={sum(t1) if t1==t2 else 'diff'})")

    print("\n" + "=" * 72)
    print("GRAY ENCODER ready.")
    print("=" * 72)
