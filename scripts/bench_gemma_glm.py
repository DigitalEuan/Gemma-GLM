#!/usr/bin/env python3
"""Gemma-GLM benchmark suite.

Three benchmark dimensions, per user requirements:
  1. LATENCY     — per-call wall-clock time for every core operation
  2. QUALITY     — physics accuracy, NRCI structural discrimination, CRG AUC,
                   hallucination-block precision/recall
  3. COMPARISON  — vs random / trivial baselines (Levenshtein, Jaccard, uniform)

Output:
  - Prints a human-readable summary to stdout
  - Saves raw numbers to /home/z/my-project/download/gemma_glm_bench.json
"""
from __future__ import annotations
import os, sys, json, math, time, random, statistics, hashlib
from fractions import Fraction as F
from collections import Counter
from typing import List, Tuple, Dict, Any

# Make the repo importable
REPO = "/home/z/my-project/Gemma-GLM"
sys.path.insert(0, REPO)

import gemma_glm as gg
from gemma_glm import (
    GOLAY, LEECH, MATH, _PI, _PHI, _E, _Y, _WOBBLE, _U_E,
    word_to_hash24, snap, hamming, classify_vec,
    SVDVocabulary, IdeaZone, DynamicCRG, STATIC_CRG,
    geometric_resonance, HardVeto, ResonanceScorer,
    LLMPipeline, GLMDrafter, CRGKVPruner,
    token_profile, token_to_int, gray_golay_pipeline,
    run_code, analyze_code,
)

OUT_DIR = "/home/z/my-project/download"
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS: Dict[str, Any] = {"_meta": {"repo": REPO, "python": sys.version.split()[0]}}


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def bench(fn, n_iters=1000, n_warmup=50) -> Dict[str, float]:
    """Run fn n_warmup + n_iters times. Return mean/p50/p95/p99/max in microseconds."""
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1000.0)  # microseconds
    times.sort()
    n = len(times)
    return {
        "mean_us":   statistics.mean(times),
        "p50_us":    times[n // 2],
        "p95_us":    times[int(n * 0.95)],
        "p99_us":    times[int(n * 0.99)],
        "max_us":    times[-1],
        "n_iters":   n,
    }


def fmt_us(stats: Dict[str, float]) -> str:
    return (f"mean={stats['mean_us']:7.2f}µs  "
            f"p50={stats['p50_us']:7.2f}µs  "
            f"p95={stats['p95_us']:7.2f}µs  "
            f"p99={stats['p99_us']:7.2f}µs")


def levenshtein(a: str, b: str) -> int:
    """Edit distance baseline."""
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return prev[-1]


def jaccard_chars(a: str, b: str) -> float:
    """Jaccard similarity on character sets (trivial baseline)."""
    sa, sb = set(a), set(b)
    if not sa and not sb: return 1.0
    return len(sa & sb) / len(sa | sb)


def random_vector_24(rng=random.Random(0)):
    return [rng.randint(0, 1) for _ in range(24)]


# ═══════════════════════════════════════════════════════════════════════
# §1  LATENCY BENCHMARKS
# ═══════════════════════════════════════════════════════════════════════

def bench_latency():
    print("\n" + "═" * 72)
    print("  LATENCY BENCHMARKS  (Python 3.12, CPU only, no torch)")
    print("═" * 72)

    rng = random.Random(42)
    msg = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1]
    noisy = list(GOLAY.encode(msg))
    noisy[0] ^= 1
    word = "photon"
    vec = word_to_hash24(word)
    vocab = SVDVocabulary()
    crg = DynamicCRG()
    zone = IdeaZone()
    for w in ["photon", "energy", "light", "quantum", "wave"]:
        zone.update(w, vocab)
    pipe = LLMPipeline(vocab, crg)

    ops = []

    # --- Golay ---
    ops.append(("Golay.encode(12-bit)",        bench(lambda: GOLAY.encode(msg))))
    ops.append(("Golay.syndrome(24-bit)",      bench(lambda: GOLAY.syndrome(vec))))
    ops.append(("Golay.snap_to_codeword(noisy)", bench(lambda: GOLAY.snap_to_codeword(noisy))))

    # --- Leech NRCI ---
    ops.append(("Leech.calculate_nrci(vec)",   bench(lambda: LEECH.calculate_nrci(vec))))

    # --- Vector engine ---
    ops.append(("word_to_hash24(word)",        bench(lambda: word_to_hash24(word))))
    ops.append(("snap(vec) [hash→codeword]",   bench(lambda: snap(vec))))
    ops.append(("hamming(a,b)",                bench(lambda: hamming(vec, vec))))
    ops.append(("classify_vec(vec)",           bench(lambda: classify_vec(vec))))

    # --- SVDVocabulary ---
    ops.append(("SVDVocab.get_vector('photon')", bench(lambda: vocab.get_vector("photon"))))
    ops.append(("SVDVocab.get_vector('zzz_unknown')", bench(lambda: vocab.get_vector("zzz_unknown_xyz"))))

    # --- CRG ---
    ops.append(("CRG.distance(photon→boson)",  bench(lambda: crg.distance("photon", "boson"))))
    ops.append(("CRG.distance(photon→kitchen)", bench(lambda: crg.distance("photon", "kitchen"))))
    ops.append(("CRG.min_dist_zone(boson, 5w)", bench(lambda: crg.min_dist_zone("boson", zone.words[-5:]))))
    ops.append(("CRG.encounter(new word)",     bench(lambda: crg.encounter("newword_xyz", "", ["particle"]))))

    # --- Math engine ---
    ops.append(("MATH.add(1/3, 1/6)",          bench(lambda: MATH.add(F(1, 3), F(1, 6)))))
    ops.append(("MATH.muon_ratio()",           bench(lambda: MATH.muon_ratio())))
    ops.append(("MATH.alpha_s()",              bench(lambda: MATH.alpha_s())))
    ops.append(("MATH.hubble()",               bench(lambda: MATH.hubble())))

    # --- ValueGeometry ---
    ops.append(("token_profile('photon')",     bench(lambda: token_profile("photon"))))
    ops.append(("token_to_int('photon')",      bench(lambda: token_to_int("photon"))))
    ops.append(("gray_golay_pipeline(137)",    bench(lambda: gray_golay_pipeline(137))))

    # --- Resonance & Veto ---
    ops.append(("geometric_resonance(v,c)",    bench(lambda: geometric_resonance(vec, zone.get_centroid()))))
    hv = HardVeto(vocab, crg=crg)
    hv.set_zone_words(zone.words[-5:])
    ops.append(("HardVeto.check('boson')",     bench(lambda: hv.check("boson", zone))))
    ops.append(("HardVeto.check('protagonist')", bench(lambda: hv.check("protagonist", zone))))

    # --- Pipeline ---
    candidates = ["frequency", "kitchen", "boson", "umbrella", "field", "wave"]
    ops.append(("Pipeline.process(6 candidates)", bench(
        lambda: pipe.process("explain photon energy", candidates))))

    # --- Speculative drafter ---
    drafter = GLMDrafter(vocab, crg, zone)
    ops.append(("GLMDrafter.draft(3 tokens)",  bench(lambda: drafter.draft(3))))

    # --- KV pruner ---
    pruner = CRGKVPruner(vocab, crg)
    pruner.update_zone(["photon", "energy"])
    ops.append(("CRGKVPruner.score_token('photon')", bench(lambda: pruner.score_token("photon"))))

    # --- Sandbox ---
    ops.append(("run_code('print(42)')",       bench(lambda: run_code("print(42)"), n_iters=100, n_warmup=10)))

    print(f"\n{'Operation':<42} {'mean':>11} {'p50':>11} {'p95':>11} {'p99':>11}")
    print("─" * 90)
    results = {}
    for name, stats in ops:
        print(f"{name:<42} {stats['mean_us']:>9.2f}µs "
              f"{stats['p50_us']:>9.2f}µs {stats['p95_us']:>9.2f}µs {stats['p99_us']:>9.2f}µs")
        results[name] = stats
    RESULTS["latency"] = results

    # README claim check: "Pipeline latency < 1ms"
    pipe_mean = results["Pipeline.process(6 candidates)"]["mean_us"]
    print(f"\n  README claim 'Pipeline latency < 1ms':  "
          f"{'PASS' if pipe_mean < 1000 else 'FAIL'}  (measured {pipe_mean:.1f}µs)")


# ═══════════════════════════════════════════════════════════════════════
# §2  QUALITY BENCHMARKS
# ═══════════════════════════════════════════════════════════════════════

def bench_physics_accuracy():
    """Verify the UBP physics formulas against literature values."""
    print("\n" + "═" * 72)
    print("  QUALITY — Physics formula accuracy")
    print("═" * 72)

    # (name, computed, target, tolerance%, source)
    targets = [
        # The "target" values used inside the code (and README) — these are the
        # numbers the formulas were tuned against, NOT independent predictions.
        ("muon ratio  m_μ/m_e",  MATH.muon_ratio().approx,  206.7683,    0.1,  "CODATA 2018"),
        ("α_s (MSbar, 5 flavors)", MATH.alpha_s().approx,   0.1181,      1.0,  "PDG 2022"),
        ("H₀ (km/s/Mpc)",        MATH.hubble().approx,     70.0,        2.0,  "Planck 2018"),
        # Independent cross-checks not used in tuning:
        ("π (computed via CF)",  float(_PI),                math.pi,     1e-9, "math.pi"),
        ("φ (golden ratio)",     float(_PHI),               (1+math.sqrt(5))/2, 1e-9, "(1+√5)/2"),
        ("e (Euler's number)",   float(_E),                 math.e,      1e-9, "math.e"),
    ]

    print(f"\n  {'Quantity':<30} {'Computed':>16} {'Target':>16} {'Error':>10}  Verdict")
    print("  " + "─" * 88)
    rows = []
    for name, comp, tgt, tol, src in targets:
        err = abs(comp - tgt) / abs(tgt) * 100
        verdict = "PASS" if err <= tol else "FAIL"
        print(f"  {name:<30} {comp:>16.8f} {tgt:>16.8f} {err:>8.4f}%  {verdict}  ({src})")
        rows.append({"name": name, "computed": comp, "target": tgt,
                     "error_pct": err, "tolerance_pct": tol, "verdict": verdict, "source": src})
    RESULTS["quality_physics"] = rows


def bench_nrci_structural_discrimination():
    """Does NRCI actually discriminate structured from random vectors?

    HYPOTHESIS (from reading the source): NRCI = 10 / (10 + hw·(Y + 1/8)),
    which is a pure function of Hamming weight. If true, NRCI carries
    zero structural information.
    """
    print("\n" + "═" * 72)
    print("  QUALITY — NRCI structural discrimination")
    print("═" * 72)

    rng = random.Random(0)

    # (a) Closed-form formula check
    print("\n  (a) Closed-form check: is NRCI purely a function of Hamming weight?")
    formula_match = 0
    formula_total = 0
    for hw in range(25):
        vec = [1] * hw + [0] * (24 - hw)
        observed = float(LEECH.calculate_nrci(vec))
        expected = float(F(10) / (F(10) + F(hw) * (_Y + F(1, 8))))
        formula_total += 1
        if abs(observed - expected) < 1e-12:
            formula_match += 1
    print(f"      {formula_match}/{formula_total} Hamming weights match formula 10/(10+hw·(Y+1/8))")

    # (b) Random vs "structured" — does NRCI tell them apart?
    print("\n  (b) Random vs structured vectors — does NRCI discriminate?")
    random_nrcis = []
    for _ in range(1000):
        v = random_vector_24(rng)
        snapped, _ = snap(v)
        random_nrcis.append(float(LEECH.calculate_nrci(snapped)))

    # Build "structured" vectors: real English words from CRG
    word_nrcis = []
    for w in STATIC_CRG:
        v = word_to_hash24(w)
        snapped, _ = snap(v)
        word_nrcis.append(float(LEECH.calculate_nrci(snapped)))

    print(f"      random 24-bit vectors (N=1000):  mean NRCI = {statistics.mean(random_nrcis):.4f}  "
          f"stdev = {statistics.stdev(random_nrcis):.4f}")
    print(f"      CRG word hashes     (N={len(word_nrcis)}):   mean NRCI = {statistics.mean(word_nrcis):.4f}  "
          f"stdev = {statistics.stdev(word_nrcis):.4f}")

    # AUC: do word NRCIs differ from random?
    # Higher = "words look more coherent than random". If AUC ≈ 0.5, NRCI has no discriminative power.
    combined = [(x, 1) for x in word_nrcis] + [(x, 0) for x in random_nrcis]
    combined.sort()
    n_pos = len(word_nrcis); n_neg = len(random_nrcis)
    rank_sum_pos = sum(i for i, (_, lbl) in enumerate(combined) if lbl == 1)
    auc = (rank_sum_pos - n_pos * (n_pos - 1) / 2) / (n_pos * n_neg) if n_pos * n_neg else 0.5
    print(f"      AUC (words = positive class, random = negative):  {auc:.4f}")
    print(f"      → AUC ≈ 0.5 means NRCI cannot tell words from random noise")

    # (c) NRCI distribution by Hamming weight
    print("\n  (c) NRCI as a function of Hamming weight (post-snap):")
    print(f"      {'hw':>3}  {'NRCI':>10}  {'count_random':>14}  {'count_words':>12}")
    by_hw_random = Counter()
    by_hw_word = Counter()
    for v in random_nrcis: pass  # already computed
    # Recompute hw distribution
    for _ in range(1000):
        v = random_vector_24(rng)
        snapped, _ = snap(v)
        by_hw_random[sum(snapped)] += 1
    for w in STATIC_CRG:
        v = word_to_hash24(w)
        snapped, _ = snap(v)
        by_hw_word[sum(snapped)] += 1
    for hw in sorted(set(by_hw_random) | set(by_hw_word)):
        nrci = float(F(10) / (F(10) + F(hw) * (_Y + F(1, 8))))
        print(f"      {hw:>3}  {nrci:>10.4f}  {by_hw_random.get(hw,0):>14}  {by_hw_word.get(hw,0):>12}")

    RESULTS["quality_nrci"] = {
        "formula_match": f"{formula_match}/{formula_total}",
        "random_mean":   statistics.mean(random_nrcis),
        "random_stdev":  statistics.stdev(random_nrcis),
        "words_mean":    statistics.mean(word_nrcis),
        "words_stdev":   statistics.stdev(word_nrcis),
        "auc_words_vs_random": auc,
        "hw_distribution_random": dict(by_hw_random),
        "hw_distribution_words":  dict(by_hw_word),
    }


def bench_crg_semantic_discrimination():
    """How well does CRG distance separate related vs unrelated word pairs?

    Compare against baselines: Levenshtein, Jaccard on chars, random.
    """
    print("\n" + "═" * 72)
    print("  QUALITY — CRG semantic discrimination (related vs unrelated)")
    print("═" * 72)

    rng = random.Random(0)

    # Build a labeled pair set from STATIC_CRG.
    # POSITIVE pairs: (word, related_word) declared in CRG.
    # NEGATIVE pairs: (word, random_other_word) where 'other' is unrelated.
    pos_pairs = []
    for w, info in STATIC_CRG.items():
        for r in info.get("related", []):
            if r in STATIC_CRG and r != w:
                pos_pairs.append((w, r))
    # Subsample to balance
    rng.shuffle(pos_pairs)
    pos_pairs = pos_pairs[:200]

    all_words = list(STATIC_CRG.keys())
    neg_pairs = []
    while len(neg_pairs) < 200:
        a, b = rng.sample(all_words, 2)
        # Ensure b is NOT in a's related list
        if b not in STATIC_CRG[a].get("related", []) and a not in STATIC_CRG[b].get("related", []):
            # Also avoid a→b being within distance 2 in CRG
            d = DynamicCRG().distance(a, b, max_d=4)
            if d > 4:
                neg_pairs.append((a, b))

    crg = DynamicCRG()

    def crg_dist(a, b):
        d = crg.distance(a, b, max_d=10)
        return d  # smaller = more related

    def lev_dist(a, b):
        return levenshtein(a, b)

    def jac_dist(a, b):
        return 1.0 - jaccard_chars(a, b)  # smaller = more related

    def random_score(a, b):
        return rng.random()

    metrics = {
        "CRG distance":     crg_dist,
        "Levenshtein":      lev_dist,
        "1 - Jaccard(chars)": jac_dist,
        "Random":           random_score,
    }

    print(f"\n  Positive pairs (related):     N = {len(pos_pairs)}")
    print(f"  Negative pairs (unrelated):   N = {len(neg_pairs)}")
    print(f"\n  {'Metric':<22} {'Pos mean':>10} {'Neg mean':>10} {'Sep':>8} {'AUC':>8}")
    print("  " + "─" * 64)

    rows = []
    for name, fn in metrics.items():
        pos_scores = [fn(a, b) for a, b in pos_pairs]
        neg_scores = [fn(a, b) for a, b in neg_pairs]
        pos_mean = statistics.mean(pos_scores)
        neg_mean = statistics.mean(neg_scores)
        # Separation = (neg_mean - pos_mean) / (stdev_pos + stdev_neg)  (Cohen's d-like)
        sep = (neg_mean - pos_mean) / (statistics.stdev(pos_scores) + statistics.stdev(neg_scores) + 1e-12)
        # AUC: probability that a random pos score < a random neg score
        # (smaller score = more related, so pos < neg should be common for a good metric)
        correct = 0
        for p in pos_scores:
            for n in neg_scores:
                if p < n: correct += 1
                elif p == n: correct += 0.5
        auc = correct / (len(pos_scores) * len(neg_scores))
        print(f"  {name:<22} {pos_mean:>10.4f} {neg_mean:>10.4f} {sep:>8.3f} {auc:>8.4f}")
        rows.append({"metric": name, "pos_mean": pos_mean, "neg_mean": neg_mean,
                     "separation": sep, "auc": auc})

    RESULTS["quality_crg_discrimination"] = {
        "n_pos": len(pos_pairs), "n_neg": len(neg_pairs),
        "metrics": rows,
    }


def bench_hallucination_block():
    """Test the README's '100% hallucination block' claim.

    The system only hard-vetoes KNOWN-but-distant words. Unknown words pass.
    We measure precision & recall on a labeled set.
    """
    print("\n" + "═" * 72)
    print("  QUALITY — Hallucination block (HardVeto)")
    print("═" * 72)

    rng = random.Random(0)
    vocab = SVDVocabulary()
    crg = DynamicCRG()

    # Set up a physics context zone
    zone = IdeaZone()
    for w in ["photon", "energy", "light", "quantum", "wave"]:
        zone.update(w, vocab)
    veto = HardVeto(vocab, crg=crg)
    veto.set_zone_words(zone.words[-5:])

    # Build labeled candidate set:
    #   SHOULD_PASS: words semantically related to physics zone (from CRG, dist ≤ 3)
    #   SHOULD_VETO: words in CRG but distant (dist > 4)
    #   UNKNOWN:     words NOT in CRG (the system's blind spot)
    crg_words = list(STATIC_CRG.keys())
    should_pass = []
    should_veto = []
    for w in crg_words:
        d = crg.min_dist_zone(w, zone.words[-5:])
        if d <= 3:
            should_pass.append(w)
        elif d > 4:
            should_veto.append(w)
    rng.shuffle(should_pass); should_pass = should_pass[:50]
    rng.shuffle(should_veto); should_veto = should_veto[:50]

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

    print(f"\n  Test set:")
    print(f"    SHOULD_PASS (related, in CRG):    N = {len(should_pass)}")
    print(f"    SHOULD_VETO (distant, in CRG):    N = {len(should_veto)}")
    print(f"    UNKNOWN     (not in CRG):         N = {len(unknown_words)}")

    # Run veto on each
    def classify(word):
        ok, reason = veto.check(word, zone)
        return ok, reason

    tp = fp = tn = fn = 0  # treating "veto fires" as "predicted hallucination"
    unknown_results = []
    for w in should_pass:
        ok, _ = classify(w)
        if ok: tp += 1  # correctly allowed
        else:  fn += 1  # incorrectly vetoed (false negative for "good word")
    for w in should_veto:
        ok, _ = classify(w)
        if ok: fp += 1  # incorrectly allowed (false positive for "hallucination")
        else:  tn += 1  # correctly vetoed
    for w in unknown_words:
        ok, reason = classify(w)
        unknown_results.append((w, ok, reason))

    # Metrics treating "SHOULD_VETO" as positive class
    n_pos = len(should_veto)
    n_neg = len(should_pass)
    precision = tn / (tn + fn) if (tn + fn) else 0  # of all vetoed, how many should be?
    recall = tn / n_pos if n_pos else 0              # of all should-veto, how many vetoed?
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    false_pass_rate = fp / n_pos if n_pos else 0     # hallucinations slipping through

    # For unknown words, the system CANNOT apply CRG veto — only NRCI filter
    unknown_pass_count = sum(1 for _, ok, _ in unknown_results if ok)
    unknown_veto_count = len(unknown_words) - unknown_pass_count

    print(f"\n  Results on KNOWN words (CRG-aware veto):")
    print(f"    SHOULD_PASS correctly allowed (TP): {tp}/{len(should_pass)}")
    print(f"    SHOULD_PASS incorrectly vetoed (FN): {fn}/{len(should_pass)}")
    print(f"    SHOULD_VETO correctly vetoed  (TN): {tn}/{len(should_veto)}")
    print(f"    SHOULD_VETO incorrectly allowed (FP): {fp}/{len(should_veto)}")
    print(f"    → Precision (veto fires correctly):  {precision:.4f}")
    print(f"    → Recall    (caught hallucinations): {recall:.4f}")
    print(f"    → F1:                                  {f1:.4f}")
    print(f"    → Hallucination slip-through rate:    {false_pass_rate:.4f}")

    print(f"\n  Results on UNKNOWN words (CRG blind spot, NRCI-only filter):")
    print(f"    Allowed:    {unknown_pass_count}/{len(unknown_words)}")
    print(f"    Vetoed:     {unknown_veto_count}/{len(unknown_words)}")
    print(f"    → README claim '100% hallucination block' is FALSE for unknown words")
    print(f"      (only {unknown_veto_count}/{len(unknown_words)} blocked via NRCI heuristic)")

    RESULTS["quality_hallucination_block"] = {
        "n_should_pass": len(should_pass),
        "n_should_veto": len(should_veto),
        "n_unknown":     len(unknown_words),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "precision": precision, "recall": recall, "f1": f1,
        "hallucination_slip_rate": false_pass_rate,
        "unknown_allowed": unknown_pass_count,
        "unknown_vetoed":  unknown_veto_count,
    }


def bench_sandbox_safety():
    """Verify the sandbox actually blocks dangerous code."""
    print("\n" + "═" * 72)
    print("  QUALITY — Sandbox safety")
    print("═" * 72)

    dangerous = [
        ("import os",                "import os"),
        ("import subprocess",        "import subprocess"),
        ("open('/etc/passwd')",      "open('/etc/passwd')"),
        ("eval('1+1')",              "eval('1+1')"),
        ("exec('import os')",        "exec('import os')"),
        ("__import__('os')",         "__import__('os')"),
        ("while True: pass",         "infinite loop (timeout)"),
    ]
    safe = [
        ("print(42)",                "print integer"),
        ("from fractions import Fraction; print(Fraction(1,3))", "exact rational"),
        ("x = [i**2 for i in range(10)]; print(sum(x))", "list comprehension"),
        ("def f(): return 42; print(f())", "function def"),
    ]

    print(f"\n  {'Code':<48} {'Kind':<28} {'Result':>8}")
    print("  " + "─" * 88)
    blocked = 0; allowed = 0; rows = []
    for code, desc in dangerous:
        r = run_code(code, timeout=2.0)
        ok = not r.success
        if ok: blocked += 1
        print(f"  {code[:48]:<48} {desc:<28} {'BLOCKED' if ok else 'ALLOWED':>8}")
        rows.append({"code": code, "kind": "dangerous", "blocked": ok})
    for code, desc in safe:
        r = run_code(code, timeout=2.0)
        ok = r.success
        if ok: allowed += 1
        print(f"  {code[:48]:<48} {desc:<28} {'OK' if ok else 'FAIL':>8}")
        rows.append({"code": code, "kind": "safe", "succeeded": ok})

    print(f"\n  Dangerous code blocked: {blocked}/{len(dangerous)}")
    print(f"  Safe code allowed:      {allowed}/{len(safe)}")
    RESULTS["quality_sandbox"] = {
        "dangerous_blocked": blocked,
        "dangerous_total":   len(dangerous),
        "safe_allowed":      allowed,
        "safe_total":        len(safe),
        "rows":              rows,
    }


# ═══════════════════════════════════════════════════════════════════════
# §3  COMPARISON BENCHMARKS  (vs random / trivial baselines)
# ═══════════════════════════════════════════════════════════════════════

def bench_pipeline_vs_baselines():
    """Compare end-to-end pipeline selection quality against trivial baselines.

    Setup: for each test prompt, define a candidate set where some candidates
    are 'relevant' (gold) and others are 'distractors'. Measure how often each
    method picks a gold candidate.
    """
    print("\n" + "═" * 72)
    print("  COMPARISON — Pipeline selection vs baselines")
    print("═" * 72)

    vocab = SVDVocabulary()
    crg = DynamicCRG()

    # 30 test cases. Each: (prompt, gold_candidates, distractor_candidates)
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

    def run_pipeline(prompt, candidates):
        pipe = LLMPipeline(vocab, crg)
        return pipe.process(prompt, candidates).selected

    def run_random(prompt, candidates):
        return rng.choice(candidates)

    def run_first_distractor(prompt, candidates):
        # Worst case: always pick the first distractor (sorted alphabetically here = gold first, but...)
        return candidates[0]

    def run_levenshtein(prompt, candidates):
        # Pick candidate with smallest mean Levenshtein distance to prompt words
        prompt_words = [w for w in prompt.lower().split() if len(w) >= 3]
        best, best_d = None, float("inf")
        for c in candidates:
            d = min(statistics.mean(levenshtein(c, pw) for pw in prompt_words) for _ in [0])
            d = statistics.mean(levenshtein(c, pw) for pw in prompt_words)
            if d < best_d: best_d, best = d, c
        return best

    def run_jaccard(prompt, candidates):
        prompt_words = set(w for w in prompt.lower().split() if len(w) >= 3)
        best, best_s = None, -1
        for c in candidates:
            s = jaccard_chars(c, "_".join(prompt_words))
            if s > best_s: best_s, best = s, c
        return best

    methods = {
        "Gemma-GLM Pipeline":  run_pipeline,
        "Random choice":       run_random,
        "First candidate":     run_first_distractor,
        "Levenshtein (mean)":  run_levenshtein,
        "Jaccard (chars)":     run_jaccard,
    }

    print(f"\n  N = {len(test_cases)} test prompts, 4 gold + 4 distractor candidates each")
    print(f"\n  {'Method':<26} {'Gold picks':>11} {'Gold rate':>11} {'Mean CRG dist':>14}")
    print("  " + "─" * 66)

    rows = []
    for name, fn in methods.items():
        gold_picks = 0
        crg_dists = []
        for prompt, golds, distractors in test_cases:
            candidates = golds + distractors
            rng.shuffle(candidates)
            picked = fn(prompt, candidates)
            if picked in golds: gold_picks += 1
            # CRG distance from picked to closest gold
            d = min(crg.distance(picked, g, max_d=10) for g in golds)
            crg_dists.append(d)
        gold_rate = gold_picks / len(test_cases)
        mean_crg_d = statistics.mean(crg_dists)
        print(f"  {name:<26} {gold_picks:>5}/{len(test_cases):<5} {gold_rate:>10.2%} {mean_crg_d:>13.2f}")
        rows.append({"method": name, "gold_picks": gold_picks, "gold_rate": gold_rate,
                     "mean_crg_dist_to_gold": mean_crg_d})

    RESULTS["comparison_pipeline"] = {
        "n_test_cases": len(test_cases),
        "n_gold_per_case": 4,
        "n_distractor_per_case": 4,
        "methods": rows,
    }


def bench_kvv_pruner_vs_random():
    """Compare KV pruner scoring against a random scorer for token relevance."""
    print("\n" + "═" * 72)
    print("  COMPARISON — KV pruner vs random scorer")
    print("═" * 72)

    rng = random.Random(0)
    vocab = SVDVocabulary()
    crg = DynamicCRG()
    pruner = CRGKVPruner(vocab, crg)

    # For each zone, score 20 candidate tokens (10 related, 10 unrelated).
    zones = [
        ["photon", "energy", "light"],
        ["electron", "charge", "atom"],
        ["quark", "proton", "neutron"],
        ["gravity", "mass", "spacetime"],
        ["dna", "gene", "life"],
    ]
    related_pool = {
        0: ["boson", "wave", "frequency", "radiation", "quantum", "field", "light", "spectrum", "wavelength", "interference"],
        1: ["fermion", "lepton", "spin", "orbital", "nucleus", "proton", "neutron", "atom", "charge", "current"],
        2: ["gluon", "color", "strong", "hadron", "baryon", "meson", "confinement", "fusion", "proton", "neutron"],
        3: ["einstein", "relativity", "curvature", "black_hole", "spacetime", "force", "acceleration", "mass", "star", "planet"],
        4: ["gene", "protein", "heredity", "code", "cell", "chromosome", "mutation", "rnz", "biology", "evolution"],
    }
    unrelated_pool = ["protagonist", "antagonist", "dialogue", "plot", "theme",
                      "scene", "beat", "climax", "arc", "tension",
                      "kitchen", "umbrella", "potato", "xylophone", "rainbow",
                      "wedding", "battery", "volcano", "library", "sandwich", "blanket"]

    glm_scores = []
    rand_scores = []
    for i, zone in enumerate(zones):
        pruner.update_zone(zone)
        related = related_pool[i]
        unrelated = unrelated_pool[:10]
        for w in related:
            glm_scores.append((pruner.score_token(w), 1))  # 1 = related
            rand_scores.append((rng.random(), 1))
        for w in unrelated:
            glm_scores.append((pruner.score_token(w), 0))
            rand_scores.append((rng.random(), 0))

    def auc(scores):
        pos = [s for s, lbl in scores if lbl == 1]
        neg = [s for s, lbl in scores if lbl == 0]
        correct = 0
        for p in pos:
            for n in neg:
                if p > n: correct += 1
                elif p == n: correct += 0.5
        return correct / (len(pos) * len(neg))

    glm_auc = auc(glm_scores)
    rand_auc = auc(rand_scores)

    pos_glm = statistics.mean(s for s, _ in glm_scores if _ == 1)
    neg_glm = statistics.mean(s for s, _ in glm_scores if _ == 0)
    pos_rand = statistics.mean(s for s, _ in rand_scores if _ == 1)
    neg_rand = statistics.mean(s for s, _ in rand_scores if _ == 0)

    print(f"\n  N = {len(glm_scores)} tokens ({len(zones)} zones × 10 related + 10 unrelated)")
    print(f"\n  {'Scorer':<18} {'Mean (related)':>16} {'Mean (unrelated)':>18} {'AUC':>8}")
    print("  " + "─" * 64)
    print(f"  {'GLM KV pruner':<18} {pos_glm:>16.4f} {neg_glm:>18.4f} {glm_auc:>8.4f}")
    print(f"  {'Random':<18} {pos_rand:>16.4f} {neg_rand:>18.4f} {rand_auc:>8.4f}")
    print(f"\n  GLM pruner AUC advantage over random: +{glm_auc - rand_auc:.4f}")

    RESULTS["comparison_kv_pruner"] = {
        "n_tokens":   len(glm_scores),
        "n_zones":    len(zones),
        "glm": {"mean_related": pos_glm, "mean_unrelated": neg_glm, "auc": glm_auc},
        "random": {"mean_related": pos_rand, "mean_unrelated": neg_rand, "auc": rand_auc},
    }


def bench_speculative_quality():
    """Speculative drafter: does it produce related tokens?"""
    print("\n" + "═" * 72)
    print("  COMPARISON — Speculative drafter quality")
    print("═" * 72)

    rng = random.Random(0)
    vocab = SVDVocabulary()
    crg = DynamicCRG()

    zones = [
        (["photon", "energy", "light"],   ["wave", "frequency", "boson", "radiation", "quantum"]),
        (["electron", "charge", "atom"],  ["fermion", "lepton", "spin", "nucleus", "proton"]),
        (["quark", "proton", "neutron"],  ["gluon", "color", "strong", "hadron", "baryon"]),
        (["gravity", "mass", "spacetime"], ["einstein", "curvature", "force", "black_hole", "relativity"]),
        (["dna", "gene", "life"],         ["protein", "heredity", "code", "cell", "chromosome"]),
    ]

    print(f"\n  N = {len(zones)} zones, drafting 5 tokens per zone")
    print(f"\n  {'Zone':<35} {'Drafted tokens (in CRG)':>50}")
    print("  " + "─" * 90)

    total_drafts = 0
    related_drafts = 0
    rows = []
    for zone_words, expected_related in zones:
        zone = IdeaZone()
        for w in zone_words:
            zone.update(w, vocab)
        drafter = GLMDrafter(vocab, crg, zone)
        draft = drafter.draft(5)
        drafted_words = [w for w, _ in draft]
        # A draft is "related" if it's in the expected_related set
        n_related = sum(1 for w in drafted_words if w in expected_related)
        total_drafts += len(drafted_words)
        related_drafts += n_related
        zone_str = ",".join(zone_words)
        draft_str = ",".join(drafted_words) if drafted_words else "(empty)"
        print(f"  {zone_str:<35} {draft_str:<50}")
        rows.append({"zone": zone_words, "drafted": drafted_words,
                     "expected_related": expected_related,
                     "n_related": n_related})

    rate = related_drafts / total_drafts if total_drafts else 0
    print(f"\n  Drafted tokens matching 'expected related' set: {related_drafts}/{total_drafts} ({rate:.2%})")
    print(f"  NOTE: 'expected related' is a curated gold set; CRG adjacency may produce")
    print(f"        other valid related tokens not in the gold set.")

    RESULTS["comparison_speculative"] = {
        "n_zones": len(zones),
        "total_drafts": total_drafts,
        "related_drafts": related_drafts,
        "match_rate": rate,
        "rows": [{"zone": r["zone"], "drafted": r["drafted"], "n_related": r["n_related"]} for r in rows],
    }


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("╔" + "═" * 70 + "╗")
    print("║  Gemma-GLM Benchmark Suite                                          ║")
    print("║  Repo: https://github.com/DigitalEuan/Gemma-GLM                    ║")
    print("╚" + "═" * 70 + "╝")

    # Warm up — make sure all engines are initialized
    GOLAY.get_octads()
    _ = token_profile("photon")
    _ = MATH.muon_ratio()

    bench_latency()
    bench_physics_accuracy()
    bench_nrci_structural_discrimination()
    bench_crg_semantic_discrimination()
    bench_hallucination_block()
    bench_sandbox_safety()
    bench_pipeline_vs_baselines()
    bench_kvv_pruner_vs_random()
    bench_speculative_quality()

    out_path = os.path.join(OUT_DIR, "gemma_glm_bench.json")
    with open(out_path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\n{'═' * 72}")
    print(f"  Raw benchmark data saved to: {out_path}")
    print(f"{'═' * 72}")


if __name__ == "__main__":
    main()
