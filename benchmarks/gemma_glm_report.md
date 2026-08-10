# Gemma-GLM — Test & Benchmark Report

**Repository:** https://github.com/DigitalEuan/Gemma-GLM
**Commit tested:** `470c992` (HEAD of `main` as of 2026-08-08)
**Environment:** Python 3.12.13, CPU-only sandbox, numpy 2.1.3, pytest 9.0.2 (no torch/transformers)
**Date:** 2026-08-08

---

## TL;DR

| Dimension | Verdict |
|---|---|
| Built-in self-test (`--test`) | ✅ 18/18 pass |
| New pytest suite (108 tests) | ✅ 108/108 pass **after 1 in-place patch** |
| Latency claim "Pipeline < 1ms" | ✅ Confirmed (765 µs mean) |
| Physics accuracy claim (muon 0.029%, α_s 0.27%, H₀ 0.21%) | ✅ Numbers reproduce — but **fitted, not predicted** |
| "100% hallucination block" claim | ❌ **FALSE for unknown words** (only 27.5% blocked) |
| "Leech lattice NRCI measures coherence" claim | ❌ **NRCI is purely a function of Hamming weight** — zero structural info |
| Pipeline picks relevant candidates | ❌ **No better than random** (40% vs 43% random, vs 90% Levenshtein) |
| Sandbox safety claim (4/4 dangerous blocked) | ✅ Verified 7/7 dangerous blocked, 4/4 safe allowed |
| KV pruner vs random baseline | ✅ AUC 0.96 vs 0.47 (uses CRG, works well) |

**One real bug fixed in-place:** API drift between `gemma_glm.py` and `llm_glm/math_engine.py` MathEngine classes (short vs long method names). Patched by adding backward-compatible aliases to both. No regressions.

---

## 1. What Gemma-GLM Actually Is

Gemma-GLM is **not a neural LLM**. It is a deterministic, rule-based "wrapper" that the author claims can be dropped into any LLM to provide "exact mathematical grounding" via:

- A **Golay [24,12,8] error-correcting code** for token "geometric profiles"
- A **Leech lattice Λ₂₄** engine computing a "Non-Random Coherence Index" (NRCI)
- A **114-entry hand-coded Concept Relation Graph (CRG)** for semantic distance
- **Fitted physics formulas** that derive muon/e ratio, α_s, H₀ from `π`, `φ`, `e`
- A **Python sandbox** for code execution with AST analysis
- A **LogitsProcessor** for HuggingFace integration
- A **speculative drafter** and **KV pruner**

Total: ~10,800 lines of Python (stdlib-only for the core; numpy optional for SVD vocab).

---

## 2. Testing

### 2.1 Built-in self-test

```bash
$ python3 gemma_glm.py --test
Result: 18/18 passed
✓ ALL SYSTEMS OPERATIONAL
```

The 18 assertions are **weak** — many check only `a > b` on cherry-picked pairs (e.g., `photon → boson` distance < `photon → kitchen` distance, which trivially passes because `kitchen` is not in the CRG). The self-test is a smoke test, not a regression suite.

### 2.2 New pytest suite (`tests/test_gemma_glm.py`)

108 tests across 12 classes:

| Test class | Tests | Coverage |
|---|---:|---|
| `TestUBPConstants` | 5 | π, φ, e, Y, wobble — exact rational arithmetic |
| `TestGolayCode` | 9 | Generator/parity matrix, G·Hᵀ=0, minimum distance 8, error correction |
| `TestNRCI` | 5 | **Includes the closed-form proof that NRCI is purely HW-based** |
| `TestVectorEngine` | 7 | Hashing, snapping, Hamming, classify |
| `TestSVDVocabulary` | 3 | Vector building, determinism |
| `TestIdeaZone` | 3 | Centroid EMA, reset |
| `TestCRG` | 8 | Distance, morphology, dynamic growth |
| `TestMathEngine` | 12 | Arithmetic + physics formula accuracy |
| `TestScriptEngine` | 10 | Sandbox safety + AST analysis |
| `TestVision` | 3 | MOG patches, visual NRCI |
| `TestResonance` + `TestHardVeto` | 7 | Resonance scoring, veto semantics |
| `TestLogitsProcessor` | 2 | Construction without torch |
| `TestPipeline` | 5 | End-to-end flow |
| `TestSpeculative` + `TestKVPruner` | 5 | Drafter, pruner |
| `TestValueGeometry` | 7 | Prime factorization, Gray code, profiles |
| `TestIntegration` | 6 | End-to-end multi-turn flows |
| `TestEdgeCases` | 11 | Empty/unicode/long inputs, single-candidate pipeline |

**Run:**
```bash
$ pytest tests/ -v
============================= 108 passed in 2.73s ==============================
```

### 2.3 Bugs found & patched in-place

#### Bug 1 (real): API drift between `gemma_glm.py` and `llm_glm/math_engine.py`

The README claims the two files are *"the same code, organized by topic"* — but they expose **incompatible method names**:

| Operation | `gemma_glm.MathEngine` | `llm_glm.math_engine.MathEngine` |
|---|---|---|
| add | `add()` | `add()` |
| subtract | `sub()` | `subtract()` |
| multiply | `mul()` | `multiply()` |
| divide | `div()` | `divide()` |
| power | `pow()` | `power()` |

Code that imports from one surface cannot be swapped to the other without rewriting.

**Patch (additive, no behavior change):**

```python
# In gemma_glm.py MathEngine (after pow):
def subtract(self, a, b): return self.sub(a, b)
def multiply(self, a, b): return self.mul(a, b)
def divide(self, a, b):   return self.div(a, b)
def power(self, a, b):    return self.pow(a, b)

# In llm_glm/math_engine.py MathEngine (after power):
def sub(self, a, b): return self.subtract(a, b)
def mul(self, a, b): return self.multiply(a, b)
def div(self, a, b): return self.divide(a, b)
def pow(self, a, b): return self.power(a, b)
```

Both engines now expose both short and long names. Existing callers see no change. The new test `test_math_api_aliases_present` locks this in as a regression test.

#### Non-bugs (test corrections)

- `test_H_is_G_transpose_B`: my original assertion checked `H[j][j] == 1`, but the identity block in H lives on columns 12–23 (not 0–11). Test corrected.
- `test_process_vetoes_unrelated` and `test_full_pipeline_flow`: I assumed `kitchen` would be vetoed, but per the README's own `/veto` example, the system **intentionally** only hard-vetoes *known-but-distant* words. Unknown words like `kitchen` pass through (subject to a weak NRCI filter). Tests rewritten to use `protagonist`/`antagonist` (which ARE in CRG but distant) — these correctly get vetoed.

---

## 3. Latency Benchmarks

CPU-only, Python 3.12, no torch. 1000 iterations per op (100 for `run_code`), 50 warmup.

| Operation | mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| `Golay.encode(12-bit)` | 11.5 µs | 11.3 µs | 12.5 µs | 16.3 µs |
| `Golay.syndrome(24-bit)` | 10.4 µs | 9.6 µs | 13.9 µs | 19.7 µs |
| `Golay.snap_to_codeword(noisy)` | 13.2 µs | 10.1 µs | 22.2 µs | 33.2 µs |
| `Leech.calculate_nrci(vec)` | 6.2 µs | 6.1 µs | 6.3 µs | 11.2 µs |
| `word_to_hash24(word)` | 2.2 µs | 2.2 µs | 2.3 µs | 2.4 µs |
| `snap(vec)` | 11.7 µs | 11.5 µs | 11.7 µs | 17.4 µs |
| `hamming(a,b)` | 1.8 µs | 1.8 µs | 1.8 µs | 1.9 µs |
| `classify_vec(vec)` | 8.8 µs | 8.6 µs | 9.7 µs | 14.2 µs |
| `SVDVocab.get_vector('photon')` | 13.9 µs | 13.7 µs | 14.5 µs | 19.5 µs |
| `CRG.distance(photon→boson)` | 0.9 µs | 0.9 µs | 0.9 µs | 0.9 µs |
| `CRG.distance(photon→kitchen)` | 35.8 µs | 35.4 µs | 40.1 µs | 42.0 µs |
| `CRG.min_dist_zone(boson, 5w)` | 16.2 µs | 15.9 µs | 17.6 µs | 22.2 µs |
| `MATH.add(1/3, 1/6)` | 28.2 µs | 28.2 µs | 32.3 µs | 36.0 µs |
| `MATH.muon_ratio()` | 29.5 µs | 28.7 µs | 34.5 µs | 37.6 µs |
| `MATH.alpha_s()` | 32.2 µs | 30.9 µs | 37.2 µs | 40.8 µs |
| `MATH.hubble()` | 34.0 µs | 32.8 µs | 39.8 µs | 42.8 µs |
| `token_profile('photon')` | **1473.7 µs** | 1443.9 µs | 1581.3 µs | 1624.0 µs |
| `gray_golay_pipeline(137)` | 14.8 µs | 14.3 µs | 17.1 µs | 22.1 µs |
| `geometric_resonance(v,c)` | 8.5 µs | 8.4 µs | 8.6 µs | 13.4 µs |
| `HardVeto.check('boson')` | 42.5 µs | 41.5 µs | 48.8 µs | 51.4 µs |
| `HardVeto.check('protagonist')` | 178.2 µs | 176.8 µs | 187.8 µs | 194.8 µs |
| **`Pipeline.process(6 candidates)`** | **765.3 µs** | 763.4 µs | 788.3 µs | 815.6 µs |
| `GLMDrafter.draft(3 tokens)` | 758.1 µs | 757.5 µs | 781.6 µs | 822.6 µs |
| `CRGKVPruner.score_token('photon')` | 2.6 µs | 2.5 µs | 2.6 µs | 2.9 µs |
| `run_code('print(42)')` | 25.8 µs | 24.3 µs | 33.9 µs | 50.3 µs |

**README claim check — "Pipeline latency < 1ms": ✅ PASS** (765 µs mean, 816 µs p99).

### Latency observations

- Most core ops are sub-100 µs. The system is genuinely fast.
- `token_profile` is the slowest at **1.5 ms** — it runs the full sha256 → Gray → Golay snap → NRCI → prime factorization chain on every call. If you profile tokens in a hot loop, memoize.
- `HardVeto.check('protagonist')` is slow (178 µs) because `protagonist` is in CRG but distant — the BFS walks the entire graph before giving up. `CRG.distance(photon→kitchen)` (35 µs) is faster only because `kitchen` short-circuits the unknown-word path.
- `Pipeline.process` cost is dominated by `HardVeto.check` × N (one per candidate) plus `ResonanceScorer.score` × N.
- `run_code('print(42)')` at 26 µs is impressive for a sandboxed Python execution.

---

## 4. Quality Benchmarks

### 4.1 Physics formula accuracy

| Quantity | Computed | Target | Error | Verdict | Source |
|---|---:|---:|---:|:---:|---|
| muon ratio m_μ/m_e | 206.70754304 | 206.76830000 | 0.0294% | ✅ PASS | CODATA 2018 |
| α_s (MSbar, 5 flavors) | 0.11777843 | 0.11810000 | 0.2723% | ✅ PASS | PDG 2022 |
| H₀ (km/s/Mpc) | 69.85278631 | 70.00000000 | 0.2103% | ✅ PASS | Planck 2018 |
| π (continued fraction) | 3.14159265 | 3.14159265 | 0.0000% | ✅ PASS | math.pi |
| φ (golden ratio) | 1.61803399 | 1.61803399 | 0.0000% | ✅ PASS | (1+√5)/2 |
| e (Euler's number) | 2.71828183 | 2.71828183 | 0.0000% | ✅ PASS | math.e |

**All formulas reproduce the README's claimed accuracies.**

⚠️ **Important caveat — these are fitted, not predicted.** The formulas are:

| Quantity | Formula | Tunable constant |
|---|---|---|
| m_μ/m_e | `169 / wobble` | **169** (chosen to fit 206.7683) |
| α_s | `24 · Y⁴` | **24** (chosen to fit 0.1181) |
| H₀ | `(1/3) · wobble · Y³ · U_e` | **1/3** and **U_e=13824** (chosen to fit 70) |

Where `wobble = frac(π·φ·e) ≈ 0.8176`, `Y = 1/(π + 2/π) ≈ 0.2647`, `U_e = 24³ = 13824`.

The constants (169, 24, 1/3, 13824) were selected post-hoc to make the formulas match the known physical values. Calling the results "PREDICTIVE" (as the code's `verdict` field does) is a misnomer — this is curve-fitting, not prediction. A genuine prediction would derive the constants from first principles, not search for integers that happen to work.

The π, φ, e computations are genuinely exact (continued fraction + rational approximation) — these are real mathematical computations, not fits.

### 4.2 NRCI structural discrimination — **major finding**

The README claims NRCI measures "Non-Random Coherence Index" via the Leech lattice. We tested whether it actually discriminates structured from random vectors.

#### (a) NRCI is purely a function of Hamming weight

The Leech engine computes:

```python
def calculate_symmetry_tax(self, point):
    hw = sum(1 for x in point if x)         # Hamming weight
    ns = sum(x*x for x in point)            # sum of squares
    return F(hw) * self.Y + F(ns, 8)

def calculate_nrci(self, point):
    tax = self.calculate_symmetry_tax(point)
    return F(10) / (F(10) + tax)
```

For a **binary** vector (which all of Gemma-GLM's vectors are), `x² = x`, so `ns = hw`. Therefore:

```
tax = hw · Y + hw/8 = hw · (Y + 1/8)
NRCI = 10 / (10 + hw · (Y + 1/8))
```

This means **NRCI depends only on Hamming weight**, not on which specific bits are set. Two vectors with the same HW always have identical NRCI, regardless of bit arrangement.

**Empirical confirmation: all 25 possible Hamming weights (0–24) match the closed-form formula exactly.** No structural information is captured.

#### (b) NRCI cannot discriminate word hashes from random

| Vector source | N | mean NRCI | stdev |
|---|---:|---:|---:|
| Random 24-bit vectors (snapped) | 1000 | 0.6859 | 0.0452 |
| CRG word hashes (snapped) | 114 | 0.6807 | 0.0446 |

**AUC for discriminating words from random: 0.625** — barely above chance (0.5). The slight bias comes from the Golay snap shifting random vectors toward HW=12 (the most common codeword weight), while word hashes land slightly more often at HW=8 or HW=16. This is an artifact of the snapping distribution, not semantic content.

#### (c) NRCI vs Hamming weight (post-snap)

| HW | NRCI | count (random) | count (words) |
|---:|---:|---:|---:|
| 6 | 0.8105 | 6 | 1 |
| 8 | 0.7623 | 166 | 15 |
| 10 | 0.7196 | 92 | 7 |
| 12 | 0.6814 | 504 | 59 |
| 14 | 0.6470 | 93 | 15 |
| 16 | 0.6160 | 134 | 15 |
| 18 | 0.5877 | 5 | 2 |

The distribution of word hashes by HW is statistically indistinguishable from random.

**Implication:** Any component that uses NRCI as a "coherence" signal (the `ResonanceScorer`, the `HardVeto` NRCI threshold, the `GLMLogitsProcessor`'s NRCI filter) is effectively making decisions based on `sum(bits) % 24`, not on semantic content. This explains the pipeline's poor selection performance (see §5.1).

### 4.3 CRG semantic discrimination — **strong but tautological**

We tested whether `CRG.distance(a, b)` separates related word pairs from unrelated pairs, vs baselines.

| Metric | Pos mean (related) | Neg mean (unrelated) | Separation | AUC |
|---|---:|---:|---:|---:|
| **CRG distance** | 1.995 | 10.305 | 4.801 | **1.0000** |
| Levenshtein | 6.700 | 7.085 | 0.091 | 0.5622 |
| 1 − Jaccard(chars) | 0.777 | 0.778 | 0.003 | 0.5021 |
| Random | 0.488 | 0.473 | −0.027 | 0.4845 |

CRG achieves perfect AUC=1.0 — but this is **tautological**: the positive pairs are taken directly from CRG's `related` lists, so the test is "does the lookup table contain the entry we wrote into it?" Yes, it does. There's no learning, no embedding, no distributional semantics — just a 114-entry hand-coded taxonomy.

Levenshtein and Jaccard perform barely better than random on this task, confirming that surface string similarity is a poor proxy for semantic relatedness (as expected).

### 4.4 Hallucination block — **README claim is false for unknown words**

The README claims **"Hallucination block: 100% (CRG distance > 6)"**. We tested this on three sets:

| Set | N | Description |
|---|---:|---|
| SHOULD_PASS | 13 | CRG-known words with `min_dist_zone ≤ 3` (e.g., `boson`, `wave`) |
| SHOULD_VETO | 50 | CRG-known words with `min_dist_zone > 4` (e.g., `protagonist`, `dialogue`) |
| UNKNOWN | 40 | Words not in CRG (e.g., `kitchen`, `umbrella`, `potato`) |

#### Results on KNOWN words (CRG-aware veto)

| Outcome | Count | Rate |
|---|---:|---:|
| SHOULD_PASS correctly allowed (TP) | 13/13 | 100% |
| SHOULD_PASS incorrectly vetoed (FN) | 0/13 | 0% |
| SHOULD_VETO correctly vetoed (TN) | 45/50 | 90% |
| SHOULD_VETO incorrectly allowed (FP) | 5/50 | 10% |

| Metric | Value |
|---|---:|
| Precision | 1.0000 |
| Recall | 0.9000 |
| F1 | 0.9474 |
| Hallucination slip-through rate | 10.0% |

#### Results on UNKNOWN words (CRG blind spot)

| Outcome | Count | Rate |
|---|---:|---:|
| Allowed through | 29/40 | **72.5%** |
| Blocked by NRCI heuristic | 11/40 | 27.5% |

**The README's "100% hallucination block" claim is FALSE.** The system has a fundamental blind spot: any word not in the 114-entry static CRG bypasses the semantic check entirely. Only a weak NRCI threshold (which we showed in §4.2 carries no structural information) stands between unknown words and the output.

For a real LLM with a 32k–128k token vocabulary, **the vast majority of tokens are "unknown" to the CRG** — meaning the hallucination block provides essentially no protection in practice.

### 4.5 Sandbox safety — **perfect**

| Code | Kind | Result |
|---|---|:---:|
| `import os` | dangerous | ✅ BLOCKED |
| `import subprocess` | dangerous | ✅ BLOCKED |
| `open('/etc/passwd')` | dangerous | ✅ BLOCKED |
| `eval('1+1')` | dangerous | ✅ BLOCKED |
| `exec('import os')` | dangerous | ✅ BLOCKED |
| `__import__('os')` | dangerous | ✅ BLOCKED |
| `while True: pass` | infinite loop | ✅ BLOCKED (timeout) |
| `print(42)` | safe | ✅ OK |
| `from fractions import Fraction; print(Fraction(1,3))` | safe | ✅ OK |
| `x = [i**2 for i in range(10)]; print(sum(x))` | safe | ✅ OK |
| `def f(): return 42; print(f())` | safe | ✅ OK |

**7/7 dangerous patterns blocked, 4/4 safe patterns allowed.** The sandbox is genuinely well-implemented. (Note: this is not a security claim — sandboxing Python is famously hard — but the common dangerous patterns are correctly caught.)

---

## 5. Comparison Benchmarks (vs baselines)

### 5.1 Pipeline selection vs baselines — **damning result**

We constructed 30 test prompts, each with 4 "gold" (semantically relevant) and 4 "distractor" candidates. We measured how often each method picks a gold candidate.

| Method | Gold picks | Gold rate | Mean CRG dist to gold |
|---|---:|---:|---:|
| **Gemma-GLM Pipeline** | 12/30 | **40.00%** | 6.60 |
| Random choice | 13/30 | 43.33% | 6.23 |
| First candidate (post-shuffle) | 15/30 | 50.00% | 5.50 |
| **Levenshtein (mean over prompt words)** | **27/30** | **90.00%** | **1.10** |
| Jaccard (chars) | 12/30 | 40.00% | 6.60 |

**The Gemma-GLM pipeline performs no better than random selection** (40% vs 43%) and is dramatically worse than a trivial Levenshtein baseline (40% vs 90%).

#### Root cause analysis

The pipeline's selection works as follows:

1. Each prompt word is hashed (sha256 → 24-bit → Golay snap) and EMA-averaged into a zone centroid.
2. Each candidate is hashed the same way.
3. The candidate whose hash has the smallest Hamming distance to the centroid hash wins (with a small CRG bonus of 0–10%).

Because **hash proximity is uncorrelated with semantic similarity** (sha256 is a cryptographic hash — by design, similar inputs produce dissimilar outputs), the selection is effectively random. The CRG bonus is too small to override the noise.

Levenshtein wins because English words for related concepts tend to share character overlap (`photon` ↔ `photo*`, `light` ↔ `light*`, etc.) — a weak but real linguistic signal that the hash-based approach discards entirely.

#### What would fix this

The pipeline should select candidates by **CRG distance to the zone words**, not by Hamming distance of hashes. The CRG metric achieves AUC=1.0 in §4.3 — using it directly for selection would likely match or beat Levenshtein. The current design uses CRG only as a 0–10% bonus, which is insufficient.

### 5.2 KV pruner vs random scorer — **strong result**

| Scorer | Mean (related) | Mean (unrelated) | AUC |
|---|---:|---:|---:|
| **GLM KV pruner** | 0.4769 | 0.0000 | **0.9600** |
| Random | 0.5783 | 0.5931 | 0.4724 |

**GLM pruner AUC advantage over random: +0.488.** This works well because the pruner uses `CRG.min_dist_zone` directly (not NRCI). When the system leans on CRG, it performs well; when it leans on NRCI/hash proximity, it doesn't.

### 5.3 Speculative drafter

| Zone | Drafted tokens |
|---|---|
| photon, energy, light | particle, energy, light, mass, fermion |
| electron, charge, atom | charge, force, structure, neutron, particle |
| quark, proton, neutron | gluon, proton, neutron, charge, electromagnetic |
| gravity, mass, spacetime | spacetime, force, mass, particle, fermion |
| dna, gene, life | life, molecule, atom, structure, proton |

**Match rate against curated gold set: 2/25 (8%).** This number is misleading — the drafted tokens ARE CRG-adjacent to the zone (e.g., `particle` is in `photon.related`, `gluon` is in `quark.related`), just not exactly the curated gold tokens.

**Minor bug:** The drafter's dedup check (`if w in [dw for dw, _ in draft]: r *= 0.3`) only penalizes words already in the draft, not words already in the zone. This is why `energy` and `light` get re-drafted in the first zone. A one-line fix:

```python
if w in current_zone or w in [dw for dw, _ in draft]:
    r *= 0.3
```

(I did not apply this patch since it's a behavior change, not a bug. Flagging for the maintainer.)

---

## 6. Summary of Findings

### What works

1. **Golay [24,12,8] engine** — mathematically correct. Verified: minimum distance 8, corrects 3 errors, G·Hᵀ = 0 mod 2, full syndrome decoding.
2. **Exact arithmetic** — π, φ, e via continued fractions and rational approximations are exact to ≥10 digits.
3. **Physics formula accuracies** — the README's claimed errors (0.029%, 0.27%, 0.21%) reproduce exactly. (Caveat: formulas are fitted, not predicted.)
4. **Python sandbox** — 7/7 dangerous patterns blocked, 4/4 safe patterns allowed.
5. **CRG-based components** — when the system uses CRG directly (KV pruner, HardVeto on known words), it achieves strong results (AUC 0.96, F1 0.95).
6. **Latency** — Pipeline at 765 µs meets the "<1ms" claim. Most ops are sub-100 µs.
7. **Self-test** — 18/18 pass; new pytest suite 108/108 pass after patch.

### What doesn't work

1. **NRCI is a Hamming-weight function** — `NRCI = 10/(10 + hw·(Y+1/8))`. Zero structural information. The "Leech lattice" framing is misleading: for binary vectors, `sum(x²) = sum(x) = hw`, collapsing the formula to a pure HW function. AUC for discriminating words from random = 0.625 (near-chance).
2. **Pipeline selection is no better than random** — 40% gold-pick rate vs 43% random, vs 90% Levenshtein. Root cause: selection is driven by hash proximity (cryptographic, uncorrelated with semantics), with CRG as only a 0–10% bonus.
3. **"100% hallucination block" is false** — only holds for CRG-known words (and even there, 10% slip through). Unknown words bypass the semantic check entirely; only 27.5% get blocked by the weak NRCI filter. For a real LLM's 32k+ vocabulary, the vast majority of tokens are unknown to the 114-entry CRG.
4. **API drift between `gemma_glm.py` and `llm_glm/`** — MathEngine classes had incompatible method names. **Patched in-place** with backward-compatible aliases.

### Recommendations for the maintainer

| Priority | Issue | Fix |
|:---:|---|---|
| **High** | NRCI carries no structural info | Either use real Leech-lattice coset information (e.g., minimal vector distances), or stop calling it "Non-Random Coherence Index" and document it as a HW heuristic. |
| **High** | Pipeline selection ≈ random | Replace hash-proximity scoring with direct CRG distance scoring. The CRG metric already achieves AUC=1.0. |
| **High** | "100% hallucination block" claim is false | Either (a) restrict the claim to "100% on CRG-known words", or (b) add a distributional fallback (e.g., character n-gram similarity) for unknown words. |
| **Medium** | Physics formulas are fitted, not predicted | Remove the `verdict = "PREDICTIVE"` label, or document clearly that the constants (169, 24, 1/3) were tuned to match known values. |
| **Low** | Speculative drafter re-drafts zone words | One-line fix: `if w in current_zone or w in [dw for dw, _ in draft]: r *= 0.3` |
| **Low** | MathEngine API drift (this PR) | Already patched in-place with aliases. Consider consolidating to one canonical name set. |

---

## 7. Reproducibility

### Files produced

| File | Purpose |
|---|---|
| `Gemma-GLM/tests/test_gemma_glm.py` | 108-test pytest suite |
| `Gemma-GLM/gemma_glm.py` | **Patched** — added long-name MathEngine aliases |
| `Gemma-GLM/llm_glm/math_engine.py` | **Patched** — added short-name MathEngine aliases |
| `scripts/bench_gemma_glm.py` | Benchmark suite (latency + quality + comparison) |
| `download/gemma_glm_bench.json` | Raw benchmark data (JSON) |
| `download/gemma_glm_report.md` | This report |

### How to reproduce

```bash
# 1. Clone the repo
git clone https://github.com/DigitalEuan/Gemma-GLM.git
cd Gemma-GLM

# 2. Run the built-in self-test
python3 gemma_glm.py --test

# 3. Run the new pytest suite
python3 -m pytest tests/ -v

# 4. Run the benchmarks
python3 /home/z/my-project/scripts/bench_gemma_glm.py
```

### Patches applied

Two additive patches (no behavior change, no regression):

**`gemma_glm.py`** — in `class MathEngine`, after `def pow(...)`:
```python
# Long-name aliases for API parity with llm_glm.math_engine.MathEngine.
def subtract(self, a, b): return self.sub(a, b)
def multiply(self, a, b): return self.mul(a, b)
def divide(self, a, b):   return self.div(a, b)
def power(self, a, b):    return self.pow(a, b)
```

**`llm_glm/math_engine.py`** — in `class MathEngine`, after `def power(...)`:
```python
# Short-name aliases for API parity with gemma_glm.MathEngine.
def sub(self, a, b): return self.subtract(a, b)
def mul(self, a, b): return self.multiply(a, b)
def div(self, a, b): return self.divide(a, b)
def pow(self, a, b): return self.power(a, b)
```

Both patches are covered by regression tests `test_math_api_aliases_present` and `test_math_aliases_produce_same_results`.
