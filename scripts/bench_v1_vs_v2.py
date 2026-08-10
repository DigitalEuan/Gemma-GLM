#!/usr/bin/env python3
"""Gemma-GLM v1 vs v2 benchmark comparison.

Runs the SAME benchmark harness on both v1 (original) and v2 (upgraded)
systems, then compares them head-to-head.

Focus areas (per user requirements):
  1. LATENCY     — is v2 still fast?
  2. NRCI QUALITY — does refined NRCI actually discriminate better?
  3. PIPELINE SELECTION — does v2 beat random? beat Levenshtein?
  4. HALLUCINATION BLOCK — does v2 handle unknown words better?
  5. NEW CAPABILITIES — 2Δv transitions, syllogistic reasoning, TAX conservation

Output:
  - Prints comparison tables to stdout
  - Saves raw data to /home/z/my-project/download/gemma_glm_v1_vs_v2.json
"""
from __future__ import annotations
import os, sys, json, math, time, random, statistics
from fractions import Fraction as F
from collections import Counter
from typing import List, Tuple, Dict, Any

REPO = "/home/z/my-project/Gemma-GLM"
sys.path.insert(0, REPO)

import gemma_glm as gg
from gemma_glm import (
    GOLAY, LEECH, MATH, SVDVocabulary, IdeaZone, DynamicCRG, STATIC_CRG,
    LLMPipeline, HardVeto, GLMDrafter, CRGKVPruner,
    word_to_hash24, geometric_resonance,
)

# v2 imports
from llm_glm.gray_encoder import encode_token, to_gray_24, gray_encode
from llm_glm.refined_nrci import RefinedNRCI, get_refined_nrci, verify_tax_conservation
from llm_glm.differential import (
    compute_2dv, apply_2dv, analyze_transitions, fingerprint_transition,
    hexcolour_address_v2, hexcolour_distance_v2,
)
from llm_glm.expanded_crg import build_expanded_crg
from llm_glm.reasoning import (
    syllogistic_inference, check_inheritance, check_contradiction,
    find_analogues, score_candidates,
)
from llm_glm.pipeline_v2 import GrayVocabulary, LLMPipelineV2, create_v2_pipeline

OUT_DIR = "/home/z/my-project/download"
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS: Dict[str, Any] = {"_meta": {"repo": REPO}}


def bench(fn, n_iters=1000, n_warmup=50) -> Dict[str, float]:
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1000.0)
    times.sort()
    n = len(times)
    return {
        "mean_us": statistics.mean(times),
        "p50_us": times[n // 2],
        "p95_us": times[int(n * 0.95)],
        "p99_us": times[int(n * 0.99)],
    }


def levenshtein(a: str, b: str) -> int:
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j]+1, cur[j-1]+1, prev[j-1]+(ca != cb)))
        prev = cur
    return prev[-1]


# ═══════════════════════════════════════════════════════════════════════
# §1  NRCI DISCRIMINATION: v1 (HW-only) vs v2 (5-shell)
# ═══════════════════════════════════════════════════════════════════════

def bench_nrci_discrimination():
    """Compare v1 NRCI (HW-only) vs v2 refined NRCI (5-shell) vs v2.1 MOG-aware TAX.

    v1 benchmark finding: NRCI is purely a function of Hamming weight,
    AUC for discriminating word hashes from random = 0.625 (near chance).

    v2.1 hypothesis: MOG-aware TAX (syndromePenalty = HW(leader(σ(v)))·Q)
    should further improve discrimination by distinguishing lawful from
    unlawful patterns of the same weight.
    """
    print("\n" + "═" * 78)
    print("  NRCI DISCRIMINATION: v1 (HW-only) vs v2 (5-shell) vs v2.1 (MOG-aware)")
    print("═" * 78)

    rng = random.Random(0)
    rnrci_v2 = RefinedNRCI(golay_engine=GOLAY)  # v2.0 default
    rnrci_v21 = get_refined_nrci(calibrated=True, mog_tax=True)  # v2.1

    # Generate test vectors: 1000 random + 114 CRG word hashes
    random_vecs = []
    for _ in range(1000):
        v = [rng.randint(0, 1) for _ in range(24)]
        snapped, _ = GOLAY.snap_to_codeword(v)
        random_vecs.append(snapped)

    word_vecs_v1 = []  # SHA-256 based
    word_vecs_v2 = []  # Gray-code based
    for w in STATIC_CRG:
        v1 = word_to_hash24(w)
        v1_snapped, _ = GOLAY.snap_to_codeword(v1)
        word_vecs_v1.append(v1_snapped)

        v2_raw = encode_token(w, mode="property")
        v2_snapped, _ = GOLAY.snap_to_codeword(v2_raw)
        word_vecs_v2.append(v2_snapped)

    # v1 NRCI (HW-only)
    v1_random_nrcis = [float(LEECH.calculate_nrci(v)) for v in random_vecs]
    v1_word_nrcis = [float(LEECH.calculate_nrci(v)) for v in word_vecs_v1]

    # v2 NRCI (5-shell) on Gray vectors
    v2_random_nrcis = [rnrci_v2.compute(v) for v in random_vecs]
    v2_word_nrcis = [rnrci_v2.compute(v) for v in word_vecs_v2]

    # v2.1 NRCI (MOG-aware + calibrated B=8Q) on Gray vectors
    v21_random_nrcis = [rnrci_v21.compute(v) for v in random_vecs]
    v21_word_nrcis = [rnrci_v21.compute(v) for v in word_vecs_v2]

    def auc(pos, neg):
        correct = 0
        for p in pos:
            for n in neg:
                if p > n: correct += 1
                elif p == n: correct += 0.5
        return correct / (len(pos) * len(neg))

    def unique_count(vals, decimals=6):
        return len(set(round(v, decimals) for v in vals))

    configurations = [
        ("v1: HW-only NRCI, SHA-256 vecs",       v1_random_nrcis,    v1_word_nrcis),
        ("v2: 5-shell NRCI, Gray-code vecs",     v2_random_nrcis,    v2_word_nrcis),
        ("v2.1: MOG-aware + B=8Q, Gray vecs",    v21_random_nrcis,   v21_word_nrcis),
    ]

    print(f"\n  {'Configuration':<42} {'Unique(words)':>15} {'AUC':>8}")
    print("  " + "─" * 69)
    rows = []
    for name, rand_nrcis, word_nrcis in configurations:
        u_words = unique_count(word_nrcis)
        a = auc(word_nrcis, rand_nrcis)
        print(f"  {name:<42} {u_words:>15} {a:>8.4f}")
        rows.append({"config": name, "unique_words": u_words, "auc": a})

    print(f"\n  Key result:")
    print(f"    v1 AUC:    {auc(v1_word_nrcis, v1_random_nrcis):.4f}")
    print(f"    v2 AUC:    {auc(v2_word_nrcis, v2_random_nrcis):.4f}")
    print(f"    v2.1 AUC:  {auc(v21_word_nrcis, v21_random_nrcis):.4f}")
    print(f"    v1 unique: {unique_count(v1_word_nrcis)} / {len(STATIC_CRG)} words")
    print(f"    v2 unique: {unique_count(v2_word_nrcis)} / {len(STATIC_CRG)} words")
    print(f"    v2.1 unique: {unique_count(v21_word_nrcis)} / {len(STATIC_CRG)} words")

    RESULTS["nrci_discrimination"] = rows


# ═══════════════════════════════════════════════════════════════════════
# §2  PIPELINE SELECTION: v1 vs v2 vs baselines
# ═══════════════════════════════════════════════════════════════════════

def bench_pipeline_selection():
    """The KEY comparison: v1 pipeline (hash proximity) vs v2 (CRG distance).

    v1 benchmark finding: v1 pipeline selected gold candidates 40% of the time,
    vs 43% random, vs 90% Levenshtein. v1 was no better than random.
    """
    print("\n" + "═" * 78)
    print("  PIPELINE SELECTION: v1 (hash) vs v2 (CRG distance) vs baselines")
    print("═" * 78)

    test_cases = [
        ("explain photon",          ["light", "wave", "energy", "boson"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is an electron",     ["charge", "mass", "atom", "fermion"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("describe gravity",        ["mass", "spacetime", "force", "einstein"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("tell me about quarks",    ["proton", "neutron", "color", "strong"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("explain entropy",         ["disorder", "temperature", "information", "thermodynamics"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is dna",             ["gene", "code", "life", "heredity"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("describe a black hole",   ["gravity", "spacetime", "star", "mass"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("how does fusion work",    ["star", "nucleus", "energy", "hydrogen"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("explain quantum mechanics", ["wave", "photon", "field", "coherence"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is a neuron",        ["brain", "thought", "consciousness", "mind"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("describe the higgs field", ["mass", "symmetry", "vacuum", "boson"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("explain relativity",      ["einstein", "spacetime", "gravity", "mass"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is consciousness",   ["mind", "brain", "awareness", "thought"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("describe evolution",      ["species", "adaptation", "natural_selection", "change"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is a galaxy",        ["star", "gravity", "dark_matter", "universe"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("explain thermodynamics",  ["energy", "entropy", "temperature", "heat"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is a boson",         ["force", "spin", "carrier", "photon"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("describe the strong force", ["quark", "gluon", "color", "confinement"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is a planet",        ["orbit", "star", "gravity", "solar_system"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("explain symmetry breaking", ["higgs", "vacuum", "mechanism", "field"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is a tensor",        ["spacetime", "curvature", "vector", "metric"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("describe the big bang",   ["universe", "expansion", "cosmos", "matter"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is a wave",          ["photon", "light", "frequency", "interference"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("explain dark matter",     ["galaxy", "gravity", "universe", "halo"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is a fermion",       ["spin", "exclusion", "electron", "matter"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("describe spin",           ["angular", "fermion", "boson", "magnetic"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is information",     ["data", "entropy", "bits", "communication"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("explain emergence",       ["system", "complexity", "property", "interaction"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("what is a lattice",       ["periodic", "gauge", "golay", "leech"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
        ("describe the nucleus",    ["proton", "neutron", "atom", "strong"], ["kitchen", "umbrella", "protagonist", "antagonist"]),
    ]

    rng = random.Random(0)

    def run_v1(prompt, candidates):
        # Fresh pipeline per test case (fair comparison — no zone contamination)
        pipe = gg.LLMPipeline(gg.SVDVocabulary(), gg.DynamicCRG())
        return pipe.process(prompt, candidates).selected

    def run_v2(prompt, candidates):
        pipe = create_v2_pipeline()
        return pipe.process(prompt, candidates).selected

    def run_random(prompt, candidates):
        return rng.choice(candidates)

    def run_levenshtein(prompt, candidates):
        prompt_words = [w for w in prompt.lower().split() if len(w) >= 3]
        best, best_d = None, float("inf")
        for c in candidates:
            d = statistics.mean(levenshtein(c, pw) for pw in prompt_words)
            if d < best_d: best_d, best = d, c
        return best

    methods = {
        "v1 Pipeline (SHA-256 hash proximity)": run_v1,
        "v2 Pipeline (CRG distance)":           run_v2,
        "Random choice":                        run_random,
        "Levenshtein (mean)":                   run_levenshtein,
    }

    print(f"\n  N = {len(test_cases)} test prompts, 4 gold + 4 distractor candidates each")
    print(f"\n  {'Method':<42} {'Gold picks':>11} {'Gold rate':>11}")
    print("  " + "─" * 68)

    rows = []
    for name, fn in methods.items():
        gold_picks = 0
        for prompt, golds, distractors in test_cases:
            candidates = golds + distractors
            rng.shuffle(candidates)  # randomize order
            picked = fn(prompt, candidates)
            if picked in golds:
                gold_picks += 1
        rate = gold_picks / len(test_cases)
        print(f"  {name:<42} {gold_picks:>5}/{len(test_cases):<5} {rate:>10.2%}")
        rows.append({"method": name, "gold_picks": gold_picks, "gold_rate": rate})

    RESULTS["pipeline_selection"] = {
        "n_test_cases": len(test_cases),
        "methods": rows,
    }


# ═══════════════════════════════════════════════════════════════════════
# §3  HALLUCINATION BLOCK: v1 vs v2
# ═══════════════════════════════════════════════════════════════════════

def bench_hallucination_block():
    """Compare v1 HardVeto vs v2.1 honest three-tier unknown-word policy.

    v1 benchmark finding: 100% hallucination block claim is FALSE for unknown
    words — only 27.5% blocked (CRG blind spot).

    v2.1 HONEST reframe: unknown words receive a three-tier classification:
      (a) incoherent:     geometrically far from any codeword (score 0.00)
      (b) lawful_unknown: snaps to a codeword but not in CRG (score 0.15)
      (c) analogue:       geometrically near a zone word (score = 0.6 · neighbour)
      (d) unknown:        no geometric claim (score 0.05)

    This is MORE HONEST than v2.0's "100% block" (which was a low baseline
    trick). It also makes the system LESS POOR on novel vocabulary.
    """
    print("\n" + "═" * 78)
    print("  UNKNOWN-WORD DEFERENCE: v1 HardVeto vs v2.1 honest three-tier policy")
    print("═" * 78)

    rng = random.Random(0)
    v1_vocab = SVDVocabulary()
    v1_crg = DynamicCRG()
    v2_pipe = create_v2_pipeline()

    zone_words = ["photon", "energy", "light", "quantum", "wave"]

    # v1: HardVeto
    zone = IdeaZone()
    for w in zone_words:
        zone.update(w, v1_vocab)
    v1_veto = HardVeto(v1_vocab, crg=v1_crg)
    v1_veto.set_zone_words(zone.words[-5:])

    unknown_words = [
        "kitchen", "umbrella", "potato", "xylophone", "rainbow",
        "wedding", "battery", "volcano", "library", "sandwich",
        "blanket", "compass", "dolphin", "elephant", "fireplace",
        "guitar", "harness", "iceberg", "jackal", "kangaroo",
        "lantern", "magnet", "notebook", "octopus", "pancake",
        "quicksand", "raven", "sapphire", "tornado", "unicorn",
        "violet", "whisper", "yoghurt", "zebra", "avocado",
        "biscuit", "chimney", "dungeon", "fountain", "garage",
    ]

    # v1 results
    v1_allowed = 0; v1_vetoed = 0
    for w in unknown_words:
        ok, _ = v1_veto.check(w, zone)
        if ok: v1_allowed += 1
        else: v1_vetoed += 1

    # v2.1 results: use the honest three-tier policy
    from llm_glm.reasoning import score_candidates
    v2_scores = score_candidates(v2_pipe.crg, zone_words, unknown_words,
                                  vocab=v2_pipe.vocab, refined_nrci=v2_pipe._refined_nrci,
                                  use_honest_unknown_policy=True)
    tier_counts = {}
    for s in v2_scores:
        tier_counts[s.deference_tier] = tier_counts.get(s.deference_tier, 0) + 1

    print(f"\n  Unknown words tested: {len(unknown_words)}")
    print(f"\n  v1 HardVeto (NRCI filter):")
    print(f"    Allowed: {v1_allowed}/{len(unknown_words)}")
    print(f"    Blocked: {v1_vetoed}/{len(unknown_words)} ({v1_vetoed/len(unknown_words):.1%})")
    print(f"\n  v2.1 Honest Three-Tier Policy:")
    print(f"    {'Tier':<20} {'Count':>6} {'Score':>8}  Meaning")
    print(f"    {'─'*70}")
    tier_info = {
        "incoherent":     (0.00, "geometrically far from any codeword (REAL block)"),
        "lawful_unknown": (0.15, "snaps to codeword but not in CRG (defer)"),
        "analogue":       (0.30, "geometrically near a zone word (promote)"),
        "unknown":        (0.05, "no geometric claim (low baseline)"),
    }
    for tier in ["incoherent", "lawful_unknown", "analogue", "unknown"]:
        count = tier_counts.get(tier, 0)
        score, meaning = tier_info[tier]
        print(f"    {tier:<20} {count:>6} {score:>8.2f}  {meaning}")

    total = len(unknown_words)
    print(f"\n  HONEST summary:")
    print(f"    v1 claimed '100% block' but really blocked only {v1_vetoed}/{total} ({v1_vetoed/total:.1%})")
    print(f"    v2.1 honestly reports: {tier_counts.get('incoherent',0)} incoherent, "
          f"{tier_counts.get('lawful_unknown',0)} lawful-unknown, "
          f"{tier_counts.get('analogue',0)} analogue, "
          f"{tier_counts.get('unknown',0)} unknown")
    print(f"    v2.1 does NOT claim '100% block' — it defers unknown words to known ones")
    print(f"    with a principled geometric classification of WHY.")

    RESULTS["hallucination_block"] = {
        "n_unknown": len(unknown_words),
        "v1": {"allowed": v1_allowed, "blocked": v1_vetoed, "block_rate": v1_vetoed/len(unknown_words)},
        "v2.1": {"tier_counts": tier_counts},
    }


# ═══════════════════════════════════════════════════════════════════════
# §4  LATENCY: v1 vs v2
# ═══════════════════════════════════════════════════════════════════════

def bench_latency():
    print("\n" + "═" * 78)
    print("  LATENCY: v1 vs v2 (Python 3.12, CPU only)")
    print("═" * 78)

    v1_pipe = gg.LLMPipeline(gg.SVDVocabulary(), gg.DynamicCRG())
    v2_pipe = create_v2_pipeline()
    candidates = ["frequency", "kitchen", "boson", "umbrella", "field"]

    ops = [
        ("v1: Pipeline.process(5 cands)",   bench(lambda: v1_pipe.process("explain photon", candidates))),
        ("v2: PipelineV2.process(5 cands)", bench(lambda: v2_pipe.process("explain photon", candidates))),
        ("v1: word_to_hash24('photon')",    bench(lambda: word_to_hash24("photon"))),
        ("v2: encode_token('photon')",      bench(lambda: encode_token("photon", mode="property"))),
        ("v1: LEECH.calculate_nrci(vec)",   bench(lambda: LEECH.calculate_nrci(word_to_hash24("photon")))),
        ("v2: RefinedNRCI.compute(vec)",    bench(lambda: get_refined_nrci(GOLAY).compute(word_to_hash24("photon")))),
        ("v1: DynamicCRG.distance",         bench(lambda: DynamicCRG().distance("photon", "boson"))),
        ("v2: ExpandedCRG.distance",        bench(lambda: build_expanded_crg().distance("photon", "boson"))),
    ]

    print(f"\n  {'Operation':<42} {'mean':>10} {'p50':>10} {'p95':>10}")
    print("  " + "─" * 76)
    rows = {}
    for name, stats in ops:
        print(f"  {name:<42} {stats['mean_us']:>8.1f}µs {stats['p50_us']:>8.1f}µs {stats['p95_us']:>8.1f}µs")
        rows[name] = stats
    RESULTS["latency"] = rows


# ═══════════════════════════════════════════════════════════════════════
# §5  NEW CAPABILITIES (v2 only)
# ═══════════════════════════════════════════════════════════════════════

def bench_new_capabilities():
    """Benchmark the new v2 capabilities that v1 doesn't have."""
    print("\n" + "═" * 78)
    print("  NEW v2 CAPABILITIES (not in v1)")
    print("═" * 78)

    crg = build_expanded_crg()
    rnrci = get_refined_nrci(GOLAY)

    # 1. Syllogistic inference
    print("\n  1. Syllogistic inference (CRG traversal):")
    queries = [
        "Is a photon a boson?",
        "Does an electron have charge?",
        "Is gravity related to mass?",
        "What connects wave to particle?",
    ]
    inference_results = []
    for q in queries:
        t0 = time.perf_counter_ns()
        result = syllogistic_inference(crg, q)
        t1 = time.perf_counter_ns()
        elapsed_us = (t1 - t0) / 1000
        answer = result.answer if result else "(no inference)"
        itype = result.inference_type if result else "none"
        print(f"     {q:<40} [{itype:<10}] {elapsed_us:6.1f}µs  → {answer[:50]}")
        inference_results.append({"query": q, "type": itype, "elapsed_us": elapsed_us, "answer": answer})

    # 2. TAX conservation law
    print("\n  2. TAX conservation law (proven tautology for Shell 0):")
    rng = random.Random(0)
    all_pass = True
    for trial in range(10):
        a = [rng.randint(0, 1) for _ in range(24)]
        b = [rng.randint(0, 1) for _ in range(24)]
        ok = verify_tax_conservation(a, b)
        if not ok:
            all_pass = False
    print(f"     10/10 random trials: {'ALL PASS' if all_pass else 'SOME FAIL'}")
    print(f"     Formula: TAX(a⊕b) = TAX(a) + TAX(b) − 2·TAX(a∧b)")
    print(f"     This gives the system a REAL physical invariant to reason with.")

    # 3. 2Δv differential transition
    print("\n  3. 2Δv differential transition (find invariant rules):")
    rule_mask = [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0]
    inputs = [[rng.randint(0, 1) for _ in range(24)] for _ in range(5)]
    outputs = [apply_2dv(v, rule_mask) for v in inputs]
    t0 = time.perf_counter_ns()
    analysis = analyze_transitions(inputs, outputs)
    t1 = time.perf_counter_ns()
    print(f"     Consistent rule detected: {analysis.consistent}")
    print(f"     Invariant 2Δv HW: {analysis.fingerprint.hw}")
    print(f"     Type: {analysis.fingerprint.type_hint}")
    print(f"     Time: {(t1-t0)/1000:.1f}µs")

    # 4. HexColour addressing
    print("\n  4. HexColour addressing (analogical reasoning):")
    test_vecs = [
        ("photon", encode_token("photon", mode="property")),
        ("light", encode_token("light", mode="property")),
        ("electron", encode_token("electron", mode="property")),
        ("kitchen", encode_token("kitchen", mode="property")),
    ]
    addrs = {}
    for name, v in test_vecs:
        snapped, _ = GOLAY.snap_to_codeword(v)
        addr = hexcolour_address_v2(snapped)
        addrs[name] = addr
        print(f"     {name:12s} → {addr}")
    print(f"     d(photon, light)    = {hexcolour_distance_v2(addrs['photon'], addrs['light'])}")
    print(f"     d(photon, electron) = {hexcolour_distance_v2(addrs['photon'], addrs['electron'])}")
    print(f"     d(photon, kitchen)  = {hexcolour_distance_v2(addrs['photon'], addrs['kitchen'])}")

    # 5. Simplicial faces
    print("\n  5. Simplicial faces (higher-order CRG structure):")
    faces = crg.find_simplicial_faces(max_count=200)
    print(f"     Found {len(faces)} simplicial faces (3-cliques) in the CRG")
    print(f"     Example faces: {faces[:5]}")

    # 6. Contradiction detection
    print("\n  6. Contradiction detection (typed CRG):")
    pairs = [("photon", "fermion"), ("boson", "fermion"), ("classical", "quantum"),
             ("wave", "particle"), ("photon", "electron")]
    for a, b in pairs:
        c = check_contradiction(crg, a, b)
        print(f"     {a:12s} contradicts {b:12s}? {c}")

    # 7. Refined NRCI breakdown
    print("\n  7. Refined NRCI 5-shell breakdown (v2.1 with MOG-aware TAX + calibrated B=8Q):")
    rnrci_v21 = get_refined_nrci(calibrated=True, mog_tax=True)
    for w in ["photon", "electron", "kitchen"]:
        v = encode_token(w, mode="property")
        snapped, _ = GOLAY.snap_to_codeword(v)
        bd = rnrci_v21.describe(snapped)
        print(f"     {w:12s}: S0={bd['shell0_golay']:.3f} S2={bd['shell2_sextet_balance']:.3f} "
              f"MOG_pen={bd['shell3_mog_penalty']:.3f} → TAX_MOG={bd['tax_mog']:.3f} "
              f"NRCI={bd['nrci']:.4f} regime={bd['regime']} lawful={bd['is_lawful']}")

    RESULTS["new_capabilities"] = {
        "inference": inference_results,
        "tax_conservation_passes": all_pass,
        "simplicial_faces_count": len(faces),
    }


# ═══════════════════════════════════════════════════════════════════════
# §6  CRG QUALITY: v1 (flat) vs v2 (typed)
# ═══════════════════════════════════════════════════════════════════════

def bench_crg_quality():
    """Compare v1 CRG (flat is_a/related) vs v2 CRG (typed 80+ labels)."""
    print("\n" + "═" * 78)
    print("  CRG QUALITY: v1 (flat) vs v2 (typed, 80+ labels)")
    print("═" * 78)

    v1_crg = DynamicCRG()
    v2_crg = build_expanded_crg()

    print(f"\n  {'Metric':<35} {'v1':>15} {'v2':>15}")
    print("  " + "─" * 69)
    print(f"  {'Nodes':<35} {len(v1_crg):>15} {len(v2_crg):>15}")
    print(f"  {'Total edges':<35} {sum(len(n.get('is_a',[]) + n.get('related',[])) for n in v1_crg.nodes.values()):>15} {len(v2_crg.edges):>15}")
    print(f"  {'Edge labels (types)':<35} {2:>15} {len(set(e.label for e in v2_crg.edges)):>15}")
    print(f"  {'Simplicial faces':<35} {'N/A':>15} {len(v2_crg.find_simplicial_faces(max_count=500)):>15}")
    print(f"  {'Contradiction edges':<35} {'N/A':>15} {sum(1 for e in v2_crg.edges if e.label in ('contradicts','incompatible_with')):>15}")
    print(f"  {'has_property edges':<35} {'N/A':>15} {sum(1 for e in v2_crg.edges if e.label == 'has_property'):>15}")
    print(f"  {'contains edges':<35} {'N/A':>15} {sum(1 for e in v2_crg.edges if e.label == 'contains'):>15}")

    # Test: can v2 answer "Does photon have mass?" that v1 can't?
    print(f"\n  Reasoning comparison:")
    print(f"  Q: 'Does a photon have mass?'")
    v1_d = v1_crg.distance("photon", "mass")
    print(f"    v1: distance(photon, mass) = {v1_d} (just a number, no semantic)")
    v2_has = check_inheritance(v2_crg, "photon", "massless")
    v2_contra = check_contradiction(v2_crg, "photon", "fermion")
    print(f"    v2: photon has_property massless? {v2_has}")
    print(f"    v2: photon contradicts fermion? {v2_contra} (inherited via is_a boson)")

    RESULTS["crg_quality"] = {
        "v1_nodes": len(v1_crg),
        "v2_nodes": len(v2_crg),
        "v2_edges": len(v2_crg.edges),
        "v2_labels": len(set(e.label for e in v2_crg.edges)),
    }


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("╔" + "═" * 76 + "╗")
    print("║  Gemma-GLM v1 vs v2 Benchmark Comparison                                 ║")
    print("║  v1: original (SHA-256, HW-only NRCI, flat CRG, hash-proximity pipeline) ║")
    print("║  v2: upgraded  (Gray code, 5-shell NRCI, typed CRG, CRG-distance pipeline)║")
    print("╚" + "═" * 76 + "╝")

    # Warm up
    GOLAY.get_octads()
    _ = encode_token("photon")
    _ = build_expanded_crg()

    bench_nrci_discrimination()
    bench_pipeline_selection()
    bench_hallucination_block()
    bench_latency()
    bench_new_capabilities()
    bench_crg_quality()

    out_path = os.path.join(OUT_DIR, "gemma_glm_v1_vs_v2.json")
    with open(out_path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\n{'═' * 78}")
    print(f"  Raw data saved to: {out_path}")
    print(f"{'═' * 78}")


if __name__ == "__main__":
    main()
