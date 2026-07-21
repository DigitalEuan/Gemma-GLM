#!/usr/bin/env python3
"""
ValueGeometry Integration — Self-Assembling Token Geometry
============================================================
Integrates Euan Craig's ValueGeometry system into the LLM-GLM hybrid.

What it adds:
1. Gray→Golay→NRCI pipeline for token encoding (replaces hash vectors)
2. Self-assembling profiles for every token (grid shape, dimension, imbalance)
3. Propeller wobble as a structural coherence metric
4. Primality via NRCI (4-way verdict)
5. Lattice membership (Gaussian/Eisenstein) for token classification
6. 144° Platonic structure for geometric grounding

Key insight: every token gets an integer ID from the tokenizer.
ValueGeometry gives that integer a geometric profile. No parameters. No fitting.
"""
import sys, os, math
from typing import Dict, List, Tuple, Optional, Any

_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_this_dir)
if _parent not in sys.path:
    sys.path.insert(0, _parent)

# Import ValueGeometry engines
from value_geometry import (
    GOLAY, LEECH, PP,
    profile, propeller_report, gray_golay_pipeline,
    primality_nrci, platonic_144_report,
    ValueGeometryProfile, to_gray_code,
    is_sum_of_two_squares, is_eisenstein_representable,
    is_prime, omega, prime_factors,
)

from llm_glm.vector_engine import (
    SVDVocabulary, IdeaZone, hamming, classify, get_leech, get_golay,
    vector_to_hex, lattice_class, snap_to_codeword,
)
from llm_glm.dynamic_crg import DynamicCRG


# ══════════════════════════════════════════════════════════════════════════════
# TOKEN → INTEGER → GEOMETRY
# ══════════════════════════════════════════════════════════════════════════════

def token_to_integer(token: str) -> int:
    """Convert a token string to a deterministic integer.
    Uses SHA-256 hash → first 4 bytes → integer."""
    import hashlib
    h = hashlib.sha256(token.lower().strip().encode()).digest()
    return int.from_bytes(h[:4], 'big')


def token_profile(token: str) -> Dict[str, Any]:
    """Get the full ValueGeometry profile for a token.
    
    Returns the token's self-assembling geometric profile:
    - grid_shape: square (Gaussian) or hexagonal (Eisenstein)
    - omega: number of distinct prime factors (dimension)
    - imbalance: coefficient of variation of log(prime factors)
    - wobble_class: Smooth / Light / Moderate / Heavy
    - is_gaussian: representable as sum of two squares
    - is_eisenstein: representable in Eisenstein integers
    - nrci: Gray→Golay→NRCI coherence score
    - primality: 4-way primality verdict
    """
    n = token_to_integer(token)
    
    # ValueGeometry profile
    try:
        p = profile(n)
        pf_str = p.factorisation_str
        omega_val = p.omega
        grid = p.grid_shape
        imbalance = p.imbalance
        wobble = p.wobble_class
        is_gauss = p.is_gaussian
        is_eisen = p.is_eisenstein
        is_prim = p.is_prime
        dim = p.dimension
    except (ValueError, ZeroDivisionError):
        pf_str = "?"
        omega_val = 0
        grid = "unknown"
        imbalance = 0.0
        wobble = "Unknown"
        is_gauss = False
        is_eisen = False
        is_prim = False
        dim = 0
    
    # Gray→Golay→NRCI pipeline
    try:
        pipeline = gray_golay_pipeline(n)
        nrci_val = pipeline["nrci"]
        lattice = pipeline["lattice_class"]
        band = pipeline["band"]
        gray_hw = pipeline["gray_hw"]
        snap_hw = pipeline["snap_hw"]
    except Exception:
        nrci_val = 0.0
        lattice = "Unknown"
        band = "UNKNOWN"
        gray_hw = 0
        snap_hw = 0
    
    # Primality via NRCI
    try:
        prim = primality_nrci(n)
        prim_verdict = prim["verdict"]
    except Exception:
        prim_verdict = "UNKNOWN"
    
    return {
        "token": token,
        "integer": n,
        "factorisation": pf_str,
        "omega": omega_val,
        "dimension": dim,
        "grid_shape": grid,
        "is_gaussian": is_gauss,
        "is_eisenstein": is_eisen,
        "imbalance": round(imbalance, 4),
        "wobble_class": wobble,
        "is_prime": is_prim,
        "nrci": nrci_val,
        "lattice_class": lattice,
        "nrci_band": band,
        "gray_hw": gray_hw,
        "snap_hw": snap_hw,
        "primality_verdict": prim_verdict,
    }


# ══════════════════════════════════════════════════════════════════════════════
# VALUEGEOMETRY-BASED VECTOR ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class VGVectorEngine:
    """Uses ValueGeometry's Gray→Golay→NRCI pipeline for token vectors.
    
    Instead of hash-based vectors, this encodes tokens through:
    1. token → integer (SHA-256 hash)
    2. integer → Gray code (24-bit)
    3. Gray code → Golay snap (nearest codeword)
    4. Golay codeword → NRCI (coherence score)
    
    The result: every token's vector is a Golay codeword with
    exact NRCI, lattice class, and structural coherence.
    """
    
    def __init__(self):
        self._cache: Dict[str, List[int]] = {}
        self._profile_cache: Dict[str, Dict] = {}
    
    def get_vector(self, token: str) -> List[int]:
        """Get 24-bit Golay codeword for a token."""
        key = token.lower().strip()
        if key in self._cache:
            return self._cache[key]
        
        n = token_to_integer(key)
        gray = to_gray_code(n, 24)
        snapped, _ = GOLAY.snap_to_codeword(gray)
        self._cache[key] = snapped
        return snapped
    
    def get_nrci(self, token: str) -> float:
        """Get exact NRCI for a token."""
        vec = self.get_vector(token)
        return float(LEECH.calculate_nrci(vec))
    
    def get_profile(self, token: str) -> Dict[str, Any]:
        """Get full ValueGeometry profile for a token."""
        key = token.lower().strip()
        if key not in self._profile_cache:
            self._profile_cache[key] = token_profile(key)
        return self._profile_cache[key]
    
    def classify_token(self, token: str) -> Dict[str, Any]:
        """Full structural classification of a token."""
        vec = self.get_vector(token)
        info = classify(vec)
        profile = self.get_profile(token)
        
        return {
            **info,
            **profile,
            "hex": f"0x{vector_to_hex(vec):06X}",
        }
    
    def structural_coherence(self, token: str) -> float:
        """Combined coherence metric: NRCI × (1 - imbalance) × primality_bonus.
        
        Higher = more structurally coherent.
        """
        p = self.get_profile(token)
        nrci = p["nrci"]
        imbalance = p["imbalance"]
        is_prime = p["is_prime"]
        
        # Base coherence from NRCI
        coherence = nrci
        
        # Penalty for wobble (imbalance)
        coherence *= (1.0 - imbalance * 0.5)
        
        # Bonus for primes (perfectly balanced, ω=1)
        if is_prime:
            coherence = min(1.0, coherence * 1.1)
        
        return coherence


# ══════════════════════════════════════════════════════════════════════════════
# VALUEGEOMETRY RESONANCE SCORER
# ══════════════════════════════════════════════════════════════════════════════

class VGResonanceScorer:
    """Resonance scoring using ValueGeometry structural coherence.
    
    Combines:
    1. Hamming proximity to zone centroid (from GLM)
    2. NRCI stability (from Golay/Leech)
    3. Structural coherence (from ValueGeometry profiles)
    4. Grid compatibility (Gaussian/Eisenstein lattice matching)
    """
    
    def __init__(self, vg_engine: VGVectorEngine, zone: IdeaZone):
        self.vg = vg_engine
        self.zone = zone
    
    def score(self, token: str) -> Dict[str, float]:
        """Score a token against the current zone.
        
        Returns dict with individual scores and combined resonance.
        """
        vec = self.vg.get_vector(token)
        centroid = self.zone.get_centroid()
        profile = self.vg.get_profile(token)
        
        # 1. Hamming proximity (0-1, higher=closer)
        d = hamming(vec, centroid)
        proximity = 1.0 - d / 24.0
        
        # 2. NRCI stability (0-1, higher=more stable)
        nrci = profile["nrci"]
        
        # 3. Structural coherence (NRCI × imbalance × primality)
        coherence = self.vg.structural_coherence(token)
        
        # 4. Grid compatibility (do token and zone share lattice type?)
        centroid_profile = self._zone_grid_profile()
        token_grid = profile["grid_shape"]
        grid_match = 1.0 if token_grid == centroid_profile else 0.5
        
        # Combined resonance (weighted)
        resonance = (
            0.30 * proximity +      # geometric closeness
            0.30 * nrci +           # substrate stability
            0.25 * coherence +      # structural coherence
            0.15 * grid_match       # lattice compatibility
        )
        
        return {
            "proximity": round(proximity, 4),
            "nrci": round(nrci, 4),
            "coherence": round(coherence, 4),
            "grid_match": round(grid_match, 4),
            "resonance": round(resonance, 4),
            "wobble_class": profile["wobble_class"],
            "grid_shape": profile["grid_shape"],
            "primality": profile["primality_verdict"],
        }
    
    def _zone_grid_profile(self) -> str:
        """Determine the dominant grid shape of the current zone."""
        grids = {}
        for word in self.zone.words[-5:]:
            p = self.vg.get_profile(word)
            g = p["grid_shape"]
            grids[g] = grids.get(g, 0) + 1
        if not grids:
            return "unknown"
        return max(grids, key=grids.get)


# ══════════════════════════════════════════════════════════════════════════════
# VALUEGEOMETRY CRG ENHANCER
# ══════════════════════════════════════════════════════════════════════════════

class VGCRGEnhancer:
    """Enhances the Dynamic CRG with ValueGeometry structural data.
    
    When a new word is encountered, its ValueGeometry profile provides:
    - Grid shape → lattice classification
    - Omega (dimension) → complexity class
    - Wobble → structural stability
    - Primality → fundamental vs composite
    
    This gives the CRG richer node metadata for inference.
    """
    
    def __init__(self, vg_engine: VGVectorEngine, crg: DynamicCRG):
        self.vg = vg_engine
        self.crg = crg
    
    def enhance_node(self, word: str) -> Dict[str, Any]:
        """Enhance a CRG node with ValueGeometry data.
        
        If the word is not in the CRG, creates a speculative node
        with geometric metadata.
        """
        profile = self.vg.get_profile(word)
        
        # Determine categories from ValueGeometry
        vg_categories = []
        
        # Grid shape → lattice type
        if profile["grid_shape"] == "square":
            vg_categories.append("gaussian")
        elif profile["grid_shape"] == "hexagonal":
            vg_categories.append("eisenstein")
        
        # Omega → complexity
        if profile["omega"] == 0:
            vg_categories.append("identity")
        elif profile["omega"] == 1:
            vg_categories.append("fundamental")  # prime
        elif profile["omega"] == 2:
            vg_categories.append("binary")
        elif profile["omega"] <= 4:
            vg_categories.append("composite")
        else:
            vg_categories.append("complex")
        
        # Primality → structural role
        if profile["is_prime"]:
            vg_categories.append("prime")
        
        # Wobble → stability
        if profile["wobble_class"] == "Smooth":
            vg_categories.append("stable")
        elif profile["wobble_class"] == "Heavy":
            vg_categories.append("unstable")
        
        # NRCI band → coherence
        if profile["nrci_band"] == "IN-BAND":
            vg_categories.append("coherent")
        elif profile["nrci_band"] == "SUBLIMINAL":
            vg_categories.append("subliminal")
        
        # Create or update CRG node
        if not self.crg.is_known(word):
            self.crg.encounter(
                word,
                context=f"VG profile: {profile['factorisation']}, grid={profile['grid_shape']}, "
                        f"ω={profile['omega']}, wobble={profile['wobble_class']}",
                known_neighbors=[],
            )
        
        node = self.crg.get_node(word)
        if node:
            # Add VG categories
            for cat in vg_categories:
                if cat not in node.is_a:
                    node.is_a.append(cat)
        
        return {
            "word": word,
            "vg_categories": vg_categories,
            "profile": profile,
            "node_speculative": node.speculative if node else True,
        }
    
    def structural_distance(self, word_a: str, word_b: str) -> Dict[str, Any]:
        """Compute structural distance between two tokens using ValueGeometry.
        
        Combines:
        1. CRG graph distance
        2. Grid shape compatibility
        3. Omega difference (dimension gap)
        4. Wobble class similarity
        """
        pa = self.vg.get_profile(word_a)
        pb = self.vg.get_profile(word_b)
        
        # CRG distance
        crg_d = self.crg.distance(word_a, word_b)
        
        # Grid compatibility (same = 0, different = 2)
        grid_d = 0 if pa["grid_shape"] == pb["grid_shape"] else 2
        
        # Omega difference
        omega_d = abs(pa["omega"] - pb["omega"])
        
        # Wobble difference
        wobble_map = {"Smooth": 0, "Light": 1, "Moderate": 2, "Heavy": 3, "Unknown": 2}
        wobble_d = abs(wobble_map.get(pa["wobble_class"], 2) - wobble_map.get(pb["wobble_class"], 2))
        
        # Combined structural distance
        combined = crg_d + 0.5 * grid_d + 0.3 * omega_d + 0.2 * wobble_d
        
        return {
            "crg_distance": crg_d,
            "grid_distance": grid_d,
            "omega_distance": omega_d,
            "wobble_distance": wobble_d,
            "combined_distance": round(combined, 2),
            "a_profile": pa,
            "b_profile": pb,
        }


# ══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE
# ══════════════════════════════════════════════════════════════════════════════

# Module-level singletons
_VG_ENGINE: Optional[VGVectorEngine] = None

def get_vg_engine() -> VGVectorEngine:
    global _VG_ENGINE
    if _VG_ENGINE is None:
        _VG_ENGINE = VGVectorEngine()
    return _VG_ENGINE

def vg_profile(token: str) -> Dict[str, Any]:
    """Quick access to token profile."""
    return get_vg_engine().get_profile(token)

def vg_classify(token: str) -> Dict[str, Any]:
    """Quick access to full token classification."""
    return get_vg_engine().classify_token(token)

def vg_resonance(token: str, zone_words: List[str]) -> float:
    """Quick resonance score against zone words."""
    from llm_glm.vector_engine import SVDVocabulary
    vg = get_vg_engine()
    zone = IdeaZone()
    # Use VG vectors for zone
    for w in zone_words:
        zone.update(w, SVDVocabulary())  # dummy vocab, zone uses hash
    scorer = VGResonanceScorer(vg, zone)
    return scorer.score(token)["resonance"]
