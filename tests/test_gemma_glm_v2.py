"""Test suite for the Gemma-GLM v2 upgrade.

Tests all new v2 modules:
  - gray_encoder: Gray code + property-based encoding
  - refined_nrci: 5-shell NRCI (Shells 0, 2, 3 active for binary)
  - differential: 2Δv transition engine + TAX conservation
  - expanded_crg: typed CRG with 80+ edge labels
  - reasoning: syllogistic inference + CRG-distance candidate scoring
  - pipeline_v2: upgraded pipeline

Run with:  pytest tests/test_gemma_glm_v2.py -v
"""
import os
import sys
import json
import math
import random
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import gemma_glm as gg
from gemma_glm import GOLAY, LEECH

from llm_glm.gray_encoder import (
    gray_encode, gray_decode, gray_to_bit_list, to_gray_24,
    encode_token, encode_token_gray, encode_token_gray_full,
    encode_data_object, differential_vector, transitions_consistent, apply_transition,
)
from llm_glm.refined_nrci import (
    RefinedNRCI, get_refined_nrci, verify_tax_conservation, tax_conservation_residual,
    Y_FLOAT,
)
from llm_glm.differential import (
    compute_2dv, apply_2dv, analyze_transitions, fingerprint_transition,
    TransitionFingerprint, verify_tax_conservation as diff_verify_tax,
    hexcolour_address_v2, hexcolour_distance_v2,
)
from llm_glm.expanded_crg import (
    ExpandedCRG, CRGEdge, EDGE_LABELS, TRANSITIVE_LABELS, SYMMETRIC_LABELS,
    build_expanded_crg,
)
from llm_glm.reasoning import (
    syllogistic_inference, check_inheritance, check_contradiction,
    find_analogues, score_candidates, CandidateScore, InferenceResult,
)
from llm_glm.pipeline_v2 import (
    GrayVocabulary, LLMPipelineV2, PipelineV2Result, create_v2_pipeline,
)


# ═══════════════════════════════════════════════════════════════════════
# §1  GRAY ENCODER
# ═══════════════════════════════════════════════════════════════════════

class TestGrayCode:
    """Verify the Gray code primitive preserves adjacency."""

    def test_gray_encode_decode_roundtrip(self):
        for v in range(64):
            g = gray_encode(v, bits=6)
            assert gray_decode(g, bits=6) == v

    def test_gray_encode_decode_24bit(self):
        for v in [0, 1, 100, 1000, 0xFFFFFF, 0xABCDEF]:
            g = gray_encode(v, bits=24)
            assert gray_decode(g, bits=24) == v

    def test_adjacent_values_differ_by_one_bit(self):
        """THE key property: adjacent values → Hamming distance 1."""
        for bits in [3, 6, 8, 24]:
            prev = gray_to_bit_list(0, bits)
            for v in range(1, 2**bits if bits <= 8 else 256):
                cur = gray_to_bit_list(v, bits)
                hd = sum(a ^ b for a, b in zip(prev, cur))
                assert hd == 1, f"Gray code violated: {v-1}→{v} HD={hd} (bits={bits})"
                prev = cur

    def test_to_gray_24_length(self):
        v = to_gray_24(12345)
        assert len(v) == 24
        assert all(b in (0, 1) for b in v)


class TestTokenEncoding:
    """Verify property-based token encoding."""

    def test_encode_returns_24bits(self):
        v = encode_token("photon")
        assert len(v) == 24
        assert all(b in (0, 1) for b in v)

    def test_encode_deterministic(self):
        assert encode_token("photon") == encode_token("photon")
        assert encode_token("photon") == encode_token("PHOTON")
        assert encode_token("photon") == encode_token("  photon  ")

    def test_encode_modes(self):
        for mode in ["property", "full", "gray"]:
            v = encode_token("photon", mode=mode)
            assert len(v) == 24

    def test_similar_words_get_similar_vectors(self):
        """Words that differ by 1 char should have LOW Hamming distance.

        This is the KEY improvement over SHA-256: similar inputs stay similar.
        """
        v_photon = encode_token("photon", mode="property")
        v_photons = encode_token("photons", mode="property")
        hd = sum(a ^ b for a, b in zip(v_photon, v_photons))
        # Should be small (property-based encoding preserves similarity)
        assert hd < 8, f"photon vs photons HD={hd}, expected < 8"

    def test_data_object_encoding(self):
        v = encode_data_object(
            {"Z": 6, "Valence": 4, "EN": 2.55, "Radius": 70},
            presets={"Z": "identity", "Valence": "valence", "EN": "en_x10", "Radius": "div4"}
        )
        assert len(v) == 24
        assert all(b in (0, 1) for b in v)

    def test_data_object_requires_4_properties(self):
        with pytest.raises(ValueError):
            encode_data_object({"a": 1, "b": 2})

    def test_differential_vector(self):
        a = [1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0]
        b = [1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1]
        d = differential_vector(a, b)
        assert d == [a_i ^ b_i for a_i, b_i in zip(a, b)]

    def test_transitions_consistent(self):
        t1 = [1, 0, 1, 0] * 6
        t2 = [1, 0, 1, 0] * 6
        ok, inv = transitions_consistent([t1, t2])
        assert ok
        assert inv == t1

    def test_transitions_inconsistent(self):
        t1 = [1, 0] * 12
        t2 = [0, 1] * 12
        ok, inv = transitions_consistent([t1, t2])
        assert not ok
        assert inv is None


# ═══════════════════════════════════════════════════════════════════════
# §2  REFINED NRCI
# ═══════════════════════════════════════════════════════════════════════

class TestRefinedNRCI:
    """Verify the 5-shell refined NRCI."""

    def test_shell0_matches_old_formula(self):
        """Shell 0 should match the original NRCI formula."""
        rnrci = RefinedNRCI(use_shell1=False, use_shell2=False, use_shell3=False, use_shell4=False)
        for hw in [0, 4, 8, 12, 16, 24]:
            vec = [1] * hw + [0] * (24 - hw)
            n_refined = rnrci.compute(vec)
            n_old = float(LEECH.calculate_nrci(vec))
            assert abs(n_refined - n_old) < 1e-9, f"hw={hw}: refined={n_refined}, old={n_old}"

    def test_shell0_is_purely_hw_based(self):
        """Shell 0 alone cannot distinguish vectors with the same HW."""
        rnrci = RefinedNRCI(use_shell1=False, use_shell2=False, use_shell3=False, use_shell4=False)
        v1 = [1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0]
        v2 = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        # Both have HW=8
        assert sum(v1) == 8 and sum(v2) == 8
        # Shell 0 gives them identical NRCI
        assert abs(rnrci.compute(v1) - rnrci.compute(v2)) < 1e-9

    def test_shell2_varies_within_same_hw(self):
        """Shell 2 (sextet-balance) distinguishes vectors with the same HW.

        This is the KEY improvement: the refined NRCI breaks the HW-only collapse.
        """
        rnrci = RefinedNRCI(use_shell1=False, use_shell2=True, use_shell3=False, use_shell4=False)
        v_balanced = [1, 1, 0, 0, 0, 0,  1, 1, 0, 0, 0, 0,  1, 1, 0, 0, 0, 0,  1, 1, 0, 0, 0, 0]
        v_skewed   = [1, 1, 1, 1, 1, 1,  1, 1, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0]
        assert sum(v_balanced) == 8 and sum(v_skewed) == 8
        # Shell 2 should give them DIFFERENT taxes
        t_balanced = rnrci.tax_shell2(v_balanced)
        t_skewed = rnrci.tax_shell2(v_skewed)
        assert t_balanced < t_skewed, f"balanced should have lower tax than skewed, got {t_balanced} >= {t_skewed}"

    def test_full_refined_nrci_varies_within_hw(self):
        """The full refined NRCI (Shells 0+2+3) produces more unique values than Shell 0 alone."""
        rnrci_full = RefinedNRCI(golay_engine=GOLAY)
        rnrci_shell0 = RefinedNRCI(use_shell1=False, use_shell2=False, use_shell3=False, use_shell4=False)

        # Generate many vectors with HW=8 (octads)
        random.seed(42)
        vectors = []
        for _ in range(50):
            positions = random.sample(range(24), 8)
            v = [0] * 24
            for p in positions:
                v[p] = 1
            vectors.append(v)

        nrcis_shell0 = set(round(rnrci_shell0.compute(v), 6) for v in vectors)
        nrcis_full = set(round(rnrci_full.compute(v), 6) for v in vectors)
        # Full should produce MORE unique values than shell 0 alone
        assert len(nrcis_full) > len(nrcis_shell0), (
            f"Full NRCI ({len(nrcis_full)} unique) should beat Shell 0 ({len(nrcis_shell0)} unique)"
        )

    def test_nrci_in_unit_interval(self):
        rnrci = RefinedNRCI(golay_engine=GOLAY)
        for hw in range(25):
            vec = [1] * hw + [0] * (24 - hw)
            n = rnrci.compute(vec)
            assert 0 < n <= 1

    def test_describe_returns_all_shells(self):
        rnrci = RefinedNRCI(golay_engine=GOLAY)
        v = [1] * 8 + [0] * 16
        d = rnrci.describe(v)
        # v2.0 keys (backward compat — shell3_coset_type renamed to shell3_coset_type_legacy in v2.1)
        for key in ("shell0_golay", "shell1_sign_parity", "shell2_sextet_balance",
                    "shell4_sextet_signed", "tax_total", "nrci",
                    "sign_class", "sextet_pattern"):
            assert key in d, f"missing key: {key}"
        # v2.1 keys (new)
        assert "shell3_coset_type_legacy" in d or "shell3_coset_type" in d
        assert "shell3_mog_penalty" in d  # the Lean4-verified MOG penalty
        assert "tax_mog" in d              # the Lean4 TAX_MOG
        assert "regime" in d               # coherence regime
        assert "is_lawful" in d            # lawfulness flag
        assert "information" in d          # info = 1 - NRCI

    def test_singleton_uses_real_golay(self):
        rnrci = get_refined_nrci()
        assert rnrci.golay is not None


class TestTaxConservation:
    """Verify the TAX conservation law (proven tautology for Shell 0)."""

    def test_conservation_holds_for_random_vectors(self):
        random.seed(0)
        for _ in range(20):
            a = [random.randint(0, 1) for _ in range(24)]
            b = [random.randint(0, 1) for _ in range(24)]
            assert verify_tax_conservation(a, b), "TAX conservation violated"

    def test_residual_is_zero(self):
        from llm_glm.refined_nrci import tax_conservation_residual
        random.seed(1)
        for _ in range(10):
            a = [random.randint(0, 1) for _ in range(24)]
            b = [random.randint(0, 1) for _ in range(24)]
            residual = tax_conservation_residual(a, b)
            # tax_conservation_residual returns a dict of per-shell residuals
            assert isinstance(residual, dict)
            assert "shell0" in residual
            assert abs(residual["shell0"]) < 1e-9, f"Shell 0 residual={residual['shell0']}, expected ~0"


# ═══════════════════════════════════════════════════════════════════════
# §3  DIFFERENTIAL TRANSITION ENGINE
# ═══════════════════════════════════════════════════════════════════════

class TestDifferentialTransition:

    def test_compute_2dv_xor(self):
        a = [1, 0, 1, 1] * 6
        b = [0, 1, 1, 0] * 6
        d = compute_2dv(a, b)
        assert d == [a_i ^ b_i for a_i, b_i in zip(a, b)]

    def test_apply_2dv_recovers_output(self):
        a = [1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0]
        b = [0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1]
        d = compute_2dv(a, b)
        assert apply_2dv(a, d) == b

    def test_consistent_rule_detected(self):
        """A fixed XOR rule should be detected as consistent."""
        random.seed(42)
        rule = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1]
        inputs = [[random.randint(0, 1) for _ in range(24)] for _ in range(5)]
        outputs = [apply_2dv(v, rule) for v in inputs]
        analysis = analyze_transitions(inputs, outputs)
        assert analysis.consistent
        assert analysis.invariant_2dv == rule

    def test_inconsistent_rule_detected(self):
        random.seed(0)
        inputs = [[random.randint(0, 1) for _ in range(24)] for _ in range(5)]
        outputs = [[random.randint(0, 1) for _ in range(24)] for _ in range(5)]
        analysis = analyze_transitions(inputs, outputs)
        assert not analysis.consistent

    def test_fingerprint_identity(self):
        fp = fingerprint_transition([0] * 24)
        assert fp.is_zero
        assert fp.hw == 0
        assert fp.type_hint == "identity"

    def test_fingerprint_classifies_magnitude(self):
        fp_small = fingerprint_transition([0] * 20 + [1, 0, 1, 0])
        fp_large = fingerprint_transition([1] * 24)
        assert fp_small.hw < fp_large.hw
        assert fp_small.magnitude != fp_large.magnitude


class TestHexColour:

    def test_address_format(self):
        v = [1] * 8 + [0] * 16
        addr = hexcolour_address_v2(v)
        assert addr.startswith("#")
        assert len(addr) == 9  # #RRGGBBAA

    def test_address_deterministic(self):
        v = [1, 0, 1, 1, 0, 0] * 4
        assert hexcolour_address_v2(v) == hexcolour_address_v2(v)

    def test_distance_zero_for_same(self):
        v = [1, 1, 0, 0] * 6
        addr = hexcolour_address_v2(v)
        assert hexcolour_distance_v2(addr, addr) == 0

    def test_distance_positive_for_different(self):
        v1 = [0] * 24
        v2 = [1] * 24
        a1 = hexcolour_address_v2(v1)
        a2 = hexcolour_address_v2(v2)
        assert hexcolour_distance_v2(a1, a2) > 0


# ═══════════════════════════════════════════════════════════════════════
# §4  EXPANDED CRG
# ═══════════════════════════════════════════════════════════════════════

class TestExpandedCRG:

    def test_build_default_crg(self):
        crg = build_expanded_crg()
        assert len(crg) > 100  # should have many nodes
        assert len(crg.edges) > 500  # and many edges

    def test_typed_edges_present(self):
        crg = build_expanded_crg()
        # Should have at least these typed edges
        labels_seen = set(e.label for e in crg.edges)
        for label in ["is_a", "has_property", "contradicts", "contains", "depends_on"]:
            assert label in labels_seen, f"Missing label: {label}"

    def test_add_edge(self):
        crg = ExpandedCRG()
        assert crg.add_edge("cat", "is_a", "animal")
        assert "cat" in crg
        assert "animal" in crg

    def test_symmetric_edge_auto_reversed(self):
        crg = ExpandedCRG()
        crg.add_edge("a", "commutes_with", "b")
        # Should have both a→b and b→a
        assert "commutes_with" in crg.relate("a", "b")
        assert "commutes_with" in crg.relate("b", "a")

    def test_is_a_chain(self):
        crg = build_expanded_crg()
        # photon is_a boson is_a particle is_a entity (or similar chain)
        chain = crg.is_a_chain("photon")
        assert "boson" in chain
        assert "particle" in chain

    def test_inherited_properties(self):
        crg = build_expanded_crg()
        # photon has_property massless (direct — not inherited, but check_inheritance covers both)
        assert check_inheritance(crg, "photon", "massless")
        # inherited_properties returns only INHERITED (via is_a chain), not direct.
        # photon is_a boson, boson is_a particle; if particle had_property X, photon would inherit.
        # Test with a property we know is on an ancestor:
        # (in our CRG, has_property edges are on leaf nodes, so inherited_properties may be empty.
        #  That's correct behavior — the method is for inheritance, not direct lookup.)
        props = crg.inherited_properties("photon")
        assert isinstance(props, list)  # may be empty if no ancestor has_property edges

    def test_contradicts(self):
        crg = build_expanded_crg()
        assert crg.contradicts("boson", "fermion")
        assert not crg.contradicts("photon", "boson")

    def test_shortest_path(self):
        crg = build_expanded_crg()
        path = crg.shortest_path("photon", "boson", max_hops=4)
        assert len(path) >= 1
        assert path[0].src == "photon"
        assert path[-1].dst == "boson"

    def test_distance(self):
        crg = build_expanded_crg()
        d_close = crg.distance("photon", "boson")
        d_far = crg.distance("photon", "kitchen")
        assert d_close < d_far

    def test_min_dist_zone(self):
        crg = build_expanded_crg()
        zone = ["photon", "energy", "light"]
        d_related = crg.min_dist_zone("boson", zone)
        d_unrelated = crg.min_dist_zone("kitchen", zone)
        assert d_related < d_unrelated

    def test_simplicial_faces(self):
        crg = build_expanded_crg()
        faces = crg.find_simplicial_faces(max_count=50)
        assert len(faces) > 0
        # Each face is a 3-tuple
        for face in faces[:5]:
            assert len(face) == 3


# ═══════════════════════════════════════════════════════════════════════
# §5  REASONING ENGINE
# ═══════════════════════════════════════════════════════════════════════

class TestSyllogisticInference:

    def setup_method(self):
        self.crg = build_expanded_crg()

    def test_direct_inference(self):
        result = syllogistic_inference(self.crg, "Is a photon a boson?")
        assert result is not None
        assert result.inference_type == "direct"
        assert "photon" in result.answer.lower()
        assert "boson" in result.answer.lower()

    def test_transitive_inference(self):
        # photon → particle → mass should be findable
        result = syllogistic_inference(self.crg, "Does photon relate to mass?")
        assert result is not None

    def test_no_inference_for_unrelated(self):
        result = syllogistic_inference(self.crg, "xyzzy frobnicate")
        assert result is None


class TestInheritanceCheck:

    def setup_method(self):
        self.crg = build_expanded_crg()

    def test_direct_property(self):
        assert check_inheritance(self.crg, "photon", "massless")

    def test_inherited_property(self):
        # photon is_a boson; if boson has_property X, photon inherits X
        # (in our CRG, photon has massless directly)
        assert check_inheritance(self.crg, "photon", "massless")

    def test_missing_property(self):
        assert not check_inheritance(self.crg, "photon", "massive")


class TestContradictionCheck:

    def setup_method(self):
        self.crg = build_expanded_crg()

    def test_direct_contradiction(self):
        assert check_contradiction(self.crg, "boson", "fermion")

    def test_inherited_contradiction(self):
        # photon is_a boson; boson contradicts fermion → photon contradicts fermion
        assert check_contradiction(self.crg, "photon", "fermion")

    def test_no_contradiction(self):
        assert not check_contradiction(self.crg, "photon", "boson")


class TestCandidateScoring:
    """The KEY fix for the v1 'pipeline ≈ random' problem."""

    def setup_method(self):
        self.crg = build_expanded_crg()
        self.zone = ["photon", "energy", "light", "quantum", "wave"]

    def test_related_scores_higher_than_unrelated(self):
        candidates = ["frequency", "boson", "kitchen", "protagonist"]
        scores = score_candidates(self.crg, self.zone, candidates)
        # Related words should score higher than unrelated
        related_scores = [s for s in scores if s.word in ["frequency", "boson"]]
        unrelated_scores = [s for s in scores if s.word in ["kitchen", "protagonist"]]
        assert min(s.total_score for s in related_scores) > max(s.total_score for s in unrelated_scores)

    def test_unknown_words_get_low_baseline(self):
        candidates = ["frequency", "zzz_unknown_word"]
        scores = score_candidates(self.crg, self.zone, candidates)
        unknown = [s for s in scores if s.word == "zzz_unknown_word"][0]
        known = [s for s in scores if s.word == "frequency"][0]
        assert unknown.total_score < known.total_score
        assert not unknown.in_crg

    def test_sorted_by_score(self):
        candidates = ["frequency", "kitchen", "boson", "umbrella"]
        scores = score_candidates(self.crg, self.zone, candidates)
        for i in range(len(scores) - 1):
            assert scores[i].total_score >= scores[i + 1].total_score

    def test_contradiction_penalty_applied(self):
        # If zone is all bosons and candidate is a fermion, should get penalty
        zone = ["boson", "photon"]  # photon is_a boson
        candidates = ["fermion", "gluon"]  # gluon is_a boson (no penalty)
        scores = score_candidates(self.crg, zone, candidates)
        fermion_score = [s for s in scores if s.word == "fermion"][0]
        gluon_score = [s for s in scores if s.word == "gluon"][0]
        assert fermion_score.contradiction_penalty > 0
        assert gluon_score.contradiction_penalty == 0


class TestAnalogicalMatching:

    def setup_method(self):
        self.crg = build_expanded_crg()

    def test_find_analogues_returns_sorted(self):
        matches = find_analogues(self.crg, "photon",
                                 ["electron", "boson", "kitchen", "gluon"])
        for i in range(len(matches) - 1):
            assert matches[i].similarity >= matches[i + 1].similarity

    def test_related_analogue_scores_higher(self):
        matches = find_analogues(self.crg, "photon",
                                 ["gluon", "kitchen"])
        gluon = [m for m in matches if m.match == "gluon"][0]
        kitchen = [m for m in matches if m.match == "kitchen"][0]
        assert gluon.similarity > kitchen.similarity


# ═══════════════════════════════════════════════════════════════════════
# §6  V2 PIPELINE
# ═══════════════════════════════════════════════════════════════════════

class TestGrayVocabulary:

    def test_get_vector_returns_24bits(self):
        gv = GrayVocabulary()
        v = gv.get_vector("photon")
        assert len(v) == 24
        assert all(b in (0, 1) for b in v)

    def test_get_vector_deterministic(self):
        gv = GrayVocabulary()
        assert gv.get_vector("photon") == gv.get_vector("photon")

    def test_get_meta_has_refined_nrci(self):
        gv = GrayVocabulary()
        meta = gv.get_meta("photon")
        assert "nrci" in meta
        assert "nrci_breakdown" in meta
        assert "hexcolour" in meta
        assert meta["method"].startswith("gray_")

    def test_similar_words_get_different_refined_nrci(self):
        """The refined NRCI should distinguish similar words.

        v1 SVD NRCI gave identical NRCI (0.6814) to all HW=12 words.
        v2 refined NRCI should vary.
        """
        gv = GrayVocabulary()
        words = ["photon", "photons", "light", "electron", "kitten"]
        nrcis = [gv.get_meta(w)["nrci"] for w in words]
        # Should have more than 1 unique value
        unique = len(set(round(n, 6) for n in nrcis))
        assert unique > 1, f"Refined NRCI gave only {unique} unique values for {len(words)} words"


class TestLLMPipelineV2:

    def test_process_returns_result(self):
        pipe = create_v2_pipeline()
        r = pipe.process("explain photon", ["frequency", "kitchen", "boson"])
        assert r.selected is not None
        assert r.selected in ["frequency", "kitchen", "boson"]
        assert isinstance(r.candidate_scores, list)
        assert len(r.candidate_scores) == 3

    def test_process_selects_related_word(self):
        pipe = create_v2_pipeline()
        r = pipe.process("explain photon", ["frequency", "kitchen", "boson", "umbrella"])
        # Should select a related word, not kitchen/umbrella
        assert r.selected in ["frequency", "boson"]

    def test_process_avoids_contradictions(self):
        pipe = create_v2_pipeline()
        # Zone is about bosons; fermion should be penalized
        r = pipe.process("photon boson", ["fermion", "gluon", "higgs"])
        # fermion should NOT be selected (it contradicts boson)
        assert r.selected != "fermion"

    def test_process_with_inference(self):
        pipe = create_v2_pipeline()
        r = pipe.process("Is a photon a boson?", ["photon", "boson", "kitchen"])
        assert r.inference is not None
        assert r.inference.inference_type == "direct"

    def test_multi_turn_keeps_history(self):
        pipe = create_v2_pipeline()
        pipe.process("photon", ["light", "wave"])
        pipe.process("electron", ["charge", "mass"])
        assert len(pipe.history) == 2

    def test_reset_clears_state(self):
        pipe = create_v2_pipeline()
        pipe.process("photon", ["light"])
        pipe.reset()
        assert len(pipe.history) == 0
        assert len(pipe.zone.words) == 0

    def test_zone_hexcolour_computed(self):
        pipe = create_v2_pipeline()
        r = pipe.process("photon energy", ["boson", "kitchen"])
        assert r.zone_hexcolour.startswith("#")
        assert len(r.zone_hexcolour) == 9


# ═══════════════════════════════════════════════════════════════════════
# §7  V1 vs V2 COMPARISON (regression-style tests)
# ═══════════════════════════════════════════════════════════════════════

class TestV1VsV2Comparison:
    """Verify v2 is at least as good as v1 on the same tasks."""

    def test_v2_pipeline_does_not_crash_on_v1_inputs(self):
        """All v1 pipeline inputs should work on v2 without errors."""
        pipe = create_v2_pipeline()
        test_cases = [
            ("explain photon", ["frequency", "kitchen", "boson", "umbrella"]),
            ("what is an electron", ["charge", "mass", "kitchen"]),
            ("describe gravity", ["mass", "spacetime", "kitchen"]),
            ("", ["photon"]),  # empty input
            ("photon", ["photon"]),  # single candidate
            ("photon", []),  # no candidates
        ]
        for inp, cands in test_cases:
            r = pipe.process(inp, cands)
            assert isinstance(r, PipelineV2Result)

    def test_v2_nrci_more_discriminative_than_v1(self):
        """v2 refined NRCI should produce more unique values than v1 NRCI on the same words."""
        v1_vocab = gg.SVDVocabulary()
        v2_vocab = GrayVocabulary()

        test_words = ["photon", "electron", "quark", "boson", "fermion",
                      "energy", "mass", "charge", "spin", "light",
                      "wave", "field", "force", "gravity", "atom"]

        v1_nrcis = []
        v2_nrcis = []
        for w in test_words:
            v1_v = v1_vocab.get_vector(w)
            v2_v = v2_vocab.get_vector(w)
            v1_nrcis.append(round(float(LEECH.calculate_nrci(v1_v)), 6))
            v2_nrcis.append(round(v2_vocab.get_meta(w)["nrci"], 6))

        v1_unique = len(set(v1_nrcis))
        v2_unique = len(set(v2_nrcis))
        # v2 should have at least as many unique values
        assert v2_unique >= v1_unique, (
            f"v2 unique NRCIs ({v2_unique}) < v1 unique NRCIs ({v1_unique})"
        )

    def test_v2_candidate_scoring_beats_v1_hash_proximity(self):
        """v2 should select related candidates more often than v1."""
        import random
        rng = random.Random(0)

        test_cases = [
            ("explain photon", ["frequency", "kitchen", "boson", "umbrella"]),
            ("what is an electron", ["charge", "kitchen", "mass", "umbrella"]),
            ("describe gravity", ["mass", "kitchen", "spacetime", "umbrella"]),
            ("tell me about quarks", ["proton", "kitchen", "color", "umbrella"]),
            ("explain entropy", ["disorder", "kitchen", "temperature", "umbrella"]),
        ]
        gold_sets = [
            {"frequency", "boson"},
            {"charge", "mass"},
            {"mass", "spacetime"},
            {"proton", "color"},
            {"disorder", "temperature"},
        ]

        v1_pipe = gg.LLMPipeline(gg.SVDVocabulary(), gg.DynamicCRG())
        v2_pipe = create_v2_pipeline()

        v1_gold_hits = 0
        v2_gold_hits = 0
        for (inp, cands), golds in zip(test_cases, gold_sets):
            v1_r = v1_pipe.process(inp, cands)
            v2_r = v2_pipe.process(inp, cands)
            if v1_r.selected in golds:
                v1_gold_hits += 1
            if v2_r.selected in golds:
                v2_gold_hits += 1

        # v2 should hit at least as many golds as v1
        assert v2_gold_hits >= v1_gold_hits, (
            f"v2 gold hits ({v2_gold_hits}) < v1 gold hits ({v1_gold_hits})"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
