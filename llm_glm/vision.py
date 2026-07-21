#!/usr/bin/env python3
"""
Vision Engine — Visual NRCI and MOG Patch Processing
=====================================================
Maps image patches to 24-bit MOG states and computes
visual coherence, dual-modality resonance, and mass defect.
"""
from typing import List, Dict, Tuple, Optional
from .vector_engine import (
    SVDVocabulary, hamming, snap_to_codeword, classify,
    get_leech, get_golay, vector_to_hex, lattice_class,
)


def patches_to_mog(patch_vectors: List[List[int]]) -> List[List[int]]:
    """Take 24 patch vectors (from vision encoder) and snap each to Golay codeword.
    Returns list of 24 snapped 24-bit vectors (one per MOG position)."""
    g = get_golay()
    snapped = []
    for vec in patch_vectors:
        if len(vec) != 24:
            raise ValueError(f"Patch vector must be 24 bits, got {len(vec)}")
        s, _ = g.snap_to_codeword(list(vec))
        snapped.append(s)
    return snapped


def visual_nrci(patches: List[List[int]]) -> Dict:
    """Compute NRCI statistics across all patches in an image.
    
    Returns dict with mean/min/max/std NRCI, lattice distribution,
    cymatic plateau hits, and per-patch details.
    """
    l = get_leech()
    nrcis = []
    lattice_dist = {}
    details = []
    
    for i, patch in enumerate(patches):
        info = classify(patch)
        nrcis.append(info["nrci"])
        lat = info["lattice"]
        lattice_dist[lat] = lattice_dist.get(lat, 0) + 1
        details.append(info)
    
    mean_nrci = sum(nrcis) / len(nrcis) if nrcis else 0
    std_nrci = (sum((x - mean_nrci) ** 2 for x in nrcis) / len(nrcis)) ** 0.5 if nrcis else 0
    
    # Cymatic plateau detection
    plateau_072 = sum(1 for n in nrcis if abs(n - 0.7196) < 0.05)
    plateau_050 = sum(1 for n in nrcis if abs(n - 0.50) < 0.05)
    
    # Quality verdict
    if mean_nrci > 0.74:
        verdict = "HIGH_COHERENCE"
    elif mean_nrci > 0.68:
        verdict = "MODERATE"
    else:
        verdict = "LOW_COHERENCE"
    
    return {
        "nrci_mean": mean_nrci,
        "nrci_min": min(nrcis) if nrcis else 0,
        "nrci_max": max(nrcis) if nrcis else 0,
        "nrci_std": std_nrci,
        "lattice_dist": lattice_dist,
        "plateau_072_hits": plateau_072,
        "plateau_050_hits": plateau_050,
        "total_patches": len(patches),
        "verdict": verdict,
        "details": details,
    }


def image_centroid(patches: List[List[int]], alpha: float = 0.3) -> List[int]:
    """Compute EMA centroid of all image patches, snapped to codeword."""
    centroid = [0.0] * 24
    for patch in patches:
        for i in range(24):
            centroid[i] = alpha * patch[i] + (1 - alpha) * centroid[i]
    bits = [1 if c > 0.5 else 0 for c in centroid]
    snapped, _ = snap_to_codeword(bits)
    return snapped


def text_visual_resonance(text_vec: List[int],
                           visual_vec: List[int]) -> Dict:
    """Compute dual-modality resonance between a text and visual vector.
    
    Returns: resonance classification, Hamming distance, mass defect.
    """
    d_h = hamming(text_vec, visual_vec)
    
    # AND operation (with Golay snap to handle Hodge Gap)
    and_vec = [a & b for a, b in zip(text_vec, visual_vec)]
    and_hw = sum(and_vec)
    
    # Mass defect: M = 2 × wt(AND)
    mass_defect = 2 * and_hw
    
    # Syndrome relaxation on AND result
    snapped_and, _ = snap_to_codeword(and_vec)
    snapped_nrci = float(get_leech().calculate_nrci(snapped_and))
    
    # Resonance classification
    if d_h <= 2:
        resonance = "HIGH"
    elif d_h <= 6:
        resonance = "MODERATE"
    elif d_h <= 10:
        resonance = "LOW"
    else:
        resonance = "NONE"
    
    return {
        "hamming_distance": d_h,
        "resonance": resonance,
        "and_hw": and_hw,
        "mass_defect": mass_defect,
        "snapped_and_nrci": snapped_nrci,
        "text_lattice": lattice_class(sum(text_vec)),
        "visual_lattice": lattice_class(sum(visual_vec)),
    }


def batch_visual_resonance(text_vecs: Dict[str, List[int]],
                             visual_vec: List[int]) -> List[Tuple[str, Dict]]:
    """Score multiple text vectors against a single visual vector.
    Returns sorted list of (word, resonance_info) by ascending Hamming distance."""
    results = []
    for word, tvec in text_vecs.items():
        info = text_visual_resonance(tvec, visual_vec)
        results.append((word, info))
    results.sort(key=lambda x: x[1]["hamming_distance"])
    return results
