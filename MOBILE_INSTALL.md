# Gemma-GLM v2.1 — Mobile Installation Guide

**Version:** 2.1.0 · August 2026
**Tested on:** Android (Termux), iPhone (iSH), iPad (Pythonista)

---

## What You Get

Gemma-GLM v2.1 running on your phone or tablet — fully offline, no cloud, no internet required for the GLM core. The system provides:

- **Geometric Language Machine** — Gray code encoding, 5-shell refined NRCI, MOG-aware TAX
- **Typed Concept Relation Graph** — 419 nodes, 1263 edges, 14 edge labels
- **Syllogistic inference** — "Is a photon a boson?" → direct edge lookup
- **Contradiction detection** — photon contradicts fermion (inherited via is_a)
- **2Δv transition engine** — detect invariant transformation rules
- **HexColour addressing** — analogical reasoning via lattice signatures
- **Honest unknown-word policy** — three-tier deference (incoherent / lawful_unknown / unknown)
- **8 Lean4-verified theorems** — Q_le_tax, history_additive, taxMOG_eq_bitTax_iff, etc.
- **Interactive REPL** — 20+ commands for exploration

**No numpy required. No torch required. No internet required.** Python ≥ 3.10, stdlib only.

---

## File Size

| Component | Size |
|-----------|------|
| Core Python files (13 files) | ~536 KB |
| Full repo (with tests, benchmarks) | ~732 KB |
| CRG cache (auto-created on first run) | ~50 KB |
| **Total for mobile** | **~586 KB** |

Fits on any device. Runs in ~10 MB RAM.

---

## What Works Offline (GLM core)

- ✅ Gray code token encoding
- ✅ 5-shell refined NRCI with MOG-aware TAX
- ✅ Typed CRG (419 nodes, 14 edge labels)
- ✅ Syllogistic inference + contradiction detection
- ✅ 2Δv differential transition analysis
- ✅ HexColour analogical reasoning
- ✅ Coherence regime classification (OnBit / Coherent / Transitional / Subcoherent)
- ✅ Exact physics math (muon ratio, α_s, Hubble — via v1 compat)
- ✅ Python code sandbox (write, validate, run safely)
- ✅ 8 Lean4 theorem verifications
- ✅ Self-test (19 checks + 18 v1 compat checks)

## What Needs a Local LLM (Gemma)

- Natural language conversation
- Complex reasoning over unseen text
- Text generation / completion
- The LogitsProcessor integration (requires torch + transformers)

---

## Quick Start (All Platforms)

```
1. Get the files onto your device (see platform-specific sections below)
2. python3 gemma_glm_v2.py --test     # verify it works (19 checks)
3. python3 gemma_glm_v2.py            # interactive REPL
4. > /help                            # see all commands
```

---

## Android (Termux) — Recommended

### Step 1: Install Termux

Download from **[F-Droid](https://f-droid.org/en/packages/com.termux/)** (NOT the Play Store — that version is outdated and broken).

If you can't access F-Droid, download the APK directly from the [Termux GitHub releases](https://github.com/termux/termux-app/releases).

### Step 2: Install Python

```bash
pkg update && pkg upgrade -y
pkg install python git
```

Verify:
```bash
python3 --version    # should be 3.10+
```

### Step 3: Get Gemma-GLM v2.1

**Option A: Clone from GitHub (recommended)**

```bash
git clone https://github.com/DigitalEuan/Gemma-GLM.git
cd Gemma-GLM
```

**Option B: Download the zip**

```bash
# Download the v2.1 release zip (if hosted on GitHub releases)
pkg install wget
wget https://github.com/DigitalEuan/Gemma-GLM/archive/refs/tags/v2.1.zip
unzip v2.1.zip
cd Gemma-GLM-2.1
```

**Option C: Copy from your computer**

On your computer:
```bash
# Create a minimal package (no .git, no tests, no benchmarks)
cd /path/to/Gemma-GLM
zip -r /tmp/gemma-glm-v2.1-mobile.zip \
    gemma_glm.py gemma_glm_v2.py ubp_unified_v5.py value_geometry.py \
    llm_glm/
# Transfer to phone via USB, ADB, or cloud storage
```

On your phone (after transferring):
```bash
cd ~
unzip gemma-glm-v2.1-mobile.zip -d Gemma-GLM
cd Gemma-GLM
```

**Option D: Create files manually (last resort)**

If you can't transfer files, you can create each file with `nano`:
```bash
mkdir -p ~/Gemma-GLM/llm_glm
cd ~/Gemma-GLM
nano gemma_glm_v2.py    # paste contents, Ctrl+O to save, Ctrl+X to exit
# Repeat for each file (see "Minimum file set" below)
```

### Step 4: Verify it works

```bash
cd ~/Gemma-GLM
python3 gemma_glm_v2.py --test
```

Expected output:
```
  Result: 19/19 passed
  ══════════════════════════════════════
  ✓ ALL V2 SYSTEMS OPERATIONAL
  ══════════════════════════════════════
```

### Step 5: Run the interactive REPL

```bash
python3 gemma_glm_v2.py
```

```
╔════════════════════════════════════════════════════════════════════╗
║  Gemma-GLM v2 — Geometric Language Machine (Upgraded)              ║
║  Gray code + 5-shell NRCI + Typed CRG + 2Δv + HexColour            ║
║                                                                    ║
║  Type /help for commands, or just talk.                            ║
╚════════════════════════════════════════════════════════════════════╝

> /help
> /encode photon
> /nrci photon
> /infer Is a photon a boson?
> /hexcolour photon
> /tax
> /quit
```

### Step 6: (Optional) Make it easy to launch

```bash
# Create a launcher script
cat > ~/bin/glm << 'EOF'
#!/data/data/com.termux/files/usr/bin/bash
cd ~/Gemma-GLM
python3 gemma_glm_v2.py "$@"
EOF
chmod +x ~/bin/glm

# Now just type: glm --test
# Or: glm (for interactive mode)
```

---

## iPhone / iPad

### Option A: iSH (Free — recommended for testing)

[iSH](https://ish.app/) is a free Linux shell for iOS that runs real Python.

1. Install **iSH** from the App Store
2. Open iSH and install Python:
   ```bash
   apk update
   apk add python3 py3-pip
   ```
3. Get the files (use Option C or D from Android — transfer via iOS Files app, or use `wget` if you host the files):
   ```bash
   # If you have a URL:
   wget https://github.com/DigitalEuan/Gemma-GLM/archive/refs/tags/v2.1.zip
   unzip v2.1.zip
   cd Gemma-GLM-2.1
   ```
4. Run:
   ```bash
   python3 gemma_glm_v2.py --test
   python3 gemma_glm_v2.py
   ```

**Note:** iSH is slower than native (it's an x86 emulator). The self-test takes ~10 seconds. Interactive use is fine.

### Option B: Pythonista ($10 — best experience)

[Pythonista](https://omz-software.com/pythonista/) is a native Python IDE for iOS.

1. Install **Pythonista** from the App Store
2. Create a new folder called `Gemma-GLM`
3. Inside it, create these files (copy-paste from your computer via the Pythonista file transfer, or use the built-in editor):
   - `gemma_glm.py`
   - `gemma_glm_v2.py`
   - `ubp_unified_v5.py`
   - `value_geometry.py`
   - `llm_glm/` (create the folder, then each `.py` file inside)
4. Run `gemma_glm_v2.py` — the `if __name__ == "__main__"` block launches the REPL

**Note:** Pythonista doesn't have `argparse` CLI support in the usual way. To use `--test`, add this to the end of `gemma_glm_v2.py`:
```python
# Pythonista helper: run --test when this script is executed
import sys
if not sys.argv[1:]:
    sys.argv = ["gemma_glm_v2.py", "--test"]
main()
```

### Option C: a-Shell (Free)

[a-Shell](https://holzschu.github.io/a-Shell_iOS/) is a free terminal for iOS with Python.

1. Install **a-Shell** from the App Store
2. Transfer files via the Files app (drag the `Gemma-GLM` folder into a-Shell's directory)
3. Run:
   ```bash
   cd Gemma-GLM
   python3 gemma_glm_v2.py --test
   ```

---

## Running Gemma (the LLM) on Mobile

The GLM core works standalone. To add natural language generation, you need a local Gemma model. Here's how to get one running on your phone.

### What you need

- **Phone with 4+ GB RAM** (Gemma 2B Q4 needs ~3 GB to run)
- **~2 GB free storage** for the model file
- **A GGUF model runner**

### Option 1: Termux + llama.cpp (Android — most flexible)

This gives you a local OpenAI-compatible API server that Gemma-GLM can talk to.

#### Step 1: Build llama.cpp in Termux

```bash
pkg install clang cmake git make
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
make GGML_OPENBLAS=1    # ~5 minutes to compile
```

#### Step 2: Download a Gemma model

```bash
# Create a models directory
mkdir -p ~/models && cd ~/models

# Download Gemma 2B in GGUF format (Q4_K_M quantization, ~1.5 GB)
# Option A: From HuggingFace (requires free account + token)
#   Go to https://huggingface.co/google/gemma-2b
#   Accept the license, then:
pip install huggingface_hub
huggingface-cli download google/gemma-2b-GGUF gemma-2b.gguf.q4_k_m.bin --local-dir ~/models/

# Option B: From a mirror (if HuggingFace is slow)
#   Search "gemma 2b gguf q4" on HuggingFace for community mirrors
#   Example:
wget https://huggingface.co/USER/gemma-2b-gguf/resolve/main/gemma-2b-q4_k_m.gguf -O ~/models/gemma-2b.gguf
```

#### Step 3: Start the LLM server

```bash
cd ~/llama.cpp
./server -m ~/models/gemma-2b.gguf --port 8080 --host 127.0.0.1
```

This runs an OpenAI-compatible API at `http://127.0.0.1:8080`.

#### Step 4: Connect Gemma-GLM to it

In a new Termux session (swipe from the left edge → New Session):
```bash
cd ~/Gemma-GLM
python3 gemma_glm_v2.py --api http://127.0.0.1:8080/v1/completions
```

Now you can talk to the combined Gemma + GLM system. The GLM verifies and biases Gemma's outputs using the refined NRCI, typed CRG, and contradiction detection.

### Option 2: PocketPal (iOS/Android — easiest, no terminal)

[PocketPal](https://github.com/pocketpal-ai/pocketpal-ai) is a free app that runs GGUF models natively on your phone.

1. Install **PocketPal** from the App Store / Play Store
2. Download a Gemma 2B GGUF model from HuggingFace (inside the app's model browser)
3. Start a chat in PocketPal
4. **Limitation:** PocketPal doesn't expose an API server, so you can't connect Gemma-GLM to it directly. Use PocketPal for standalone Gemma chat, and use Gemma-GLM separately for geometric reasoning.

### Option 3: MLC LLM (Android — native app)

[MLC LLM](https://mlc.ai/mlc-llm/) provides native Android apps that run models faster than llama.cpp.

1. Install **MLC Chat** from the Play Store
2. Download the Gemma 2B model (if available in the model list)
3. **Limitation:** Like PocketPal, MLC Chat doesn't expose an API. It's a standalone chat app.

### Which should I choose?

| Use case | Recommendation |
|---|---|
| **Just want the GLM core** (geometric reasoning, CRG, inference) | Don't install Gemma at all. Run `python3 gemma_glm_v2.py` |
| **Want Gemma + GLM integrated on Android** | Termux + llama.cpp (Option 1) |
| **Want standalone Gemma chat on phone** | PocketPal or MLC Chat (Options 2/3) |
| **Want standalone Gemma chat on iPhone** | PocketPal (Option 2) |

---

## Minimum File Set

If you're tight on space or transferring manually, here are the 13 files you need (536 KB total):

```
Gemma-GLM/
├── gemma_glm.py              (89 KB — v1 core, required for compat)
├── gemma_glm_v2.py           (22 KB — v2.1 CLI entry point)
├── ubp_unified_v5.py         (157 KB — UBP engine, shared)
├── value_geometry.py         (63 KB — ValueGeometry, shared)
└── llm_glm/
    ├── __init__.py           (4 KB — v2.1 exports)
    ├── gray_encoder.py       (19 KB — Gray code encoding)
    ├── refined_nrci.py       (36 KB — 5-shell NRCI + Lean4 theorems)
    ├── differential.py       (18 KB — 2Δv transitions + HexColour)
    ├── expanded_crg.py       (25 KB — typed CRG + memoization)
    ├── reasoning.py          (24 KB — syllogistic inference + scoring)
    ├── pipeline_v2.py        (22 KB — v2.1 pipeline)
    ├── hf_logits_processor_v2.py (13 KB — HuggingFace integration)
    └── agent_v2.py           (17 KB — interactive REPL)
```

You can skip the `tests/` and `benchmarks/` folders for mobile use.

---

## Command Reference (v2.1 REPL)

Type `/help` in the REPL for the full list. Key commands:

### Encoding
| Command | What it does |
|---|---|
| `/encode <word>` | Show Gray-code encoding (24-bit vector) |
| `/compare <a> <b>` | Compare two words (Hamming + HexColour distance) |

### NRCI
| Command | What it does |
|---|---|
| `/nrci <word>` | Compute refined 5-shell NRCI (v1 vs v2.1) |
| `/shells <word>` | Full 5-shell breakdown + regime + lawfulness |

### Transitions
| Command | What it does |
|---|---|
| `/transition <a> <b>` | Compute 2Δv differential vector |
| `/sequence` | Demo: find invariant 2Δv across a sequence |
| `/tax` | Verify TAX conservation law (proven tautology) |

### CRG
| Command | What it does |
|---|---|
| `/crg <word>` | Show CRG info (typed edges, ancestors, properties) |
| `/infer <question>` | Syllogistic inference: "Is a photon a boson?" |
| `/contradicts <a> <b>` | Check if a contradicts b (direct or inherited) |

### HexColour
| Command | What it does |
|---|---|
| `/hexcolour <word>` | Show HexColour lattice address |
| `/similar <word>` | Find similar words by HexColour distance |

### Reasoning
| Command | What it does |
|---|---|
| `/analogue <word>` | Find analogical matches (shared ancestors + properties) |
| `/faces` | Show simplicial faces (3-cliques in CRG) |

### Pipeline
| Command | What it does |
|---|---|
| `/pipeline <text>` | Run v2.1 pipeline on text |
| `/stats` | Show CRG + pipeline statistics |

### Physics (v1 compat)
| Command | What it does |
|---|---|
| `/muon` | Compute muon/electron mass ratio |
| `/alpha_s` | Compute strong coupling constant |
| `/hubble` | Compute Hubble constant |

### Utility
| Command | What it does |
|---|---|
| `/quit` | Exit |

---

## CLI Mode (non-interactive)

```bash
# Self-test
python3 gemma_glm_v2.py --test

# Encode a word
python3 gemma_glm_v2.py --encode photon

# Compute NRCI
python3 gemma_glm_v2.py --nrci photon

# Full 5-shell breakdown
python3 gemma_glm_v2.py --shells photon

# Syllogistic inference
python3 gemma_glm_v2.py --infer "Is a photon a boson?"

# HexColour address
python3 gemma_glm_v2.py --hexcolour photon

# Compare two words
python3 gemma_glm_v2.py --compare photon light

# Run the pipeline
python3 gemma_glm_v2.py --pipeline "explain photon"
```

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'gemma_glm'"

You're not in the right directory. The `llm_glm/` modules import from `gemma_glm.py`, which must be in the same parent directory.

```bash
cd ~/Gemma-GLM    # or wherever you put the files
python3 gemma_glm_v2.py --test
```

### "ModuleNotFoundError: No module named 'llm_glm'"

The `llm_glm/` folder must be in the same directory as `gemma_glm.py` and `gemma_glm_v2.py`. Check:
```bash
ls -la
# Should show:
# gemma_glm.py
# gemma_glm_v2.py
# llm_glm/    ← this folder
```

### "ImportError: cannot import name 'X' from 'llm_glm'"

You have an old version of the files. Re-download or re-copy the v2.1 files.

### Self-test fails on "v1 backward compatibility"

Your `gemma_glm.py` is modified or outdated. Restore the original from the repo.

### Termux: "CMake is not able to find openssl"

When building llama.cpp:
```bash
pkg install openssl-dev
```

### Termux: llama.cpp server won't start

Check the model path is correct:
```bash
ls -la ~/models/gemma-2b.gguf
# Should show a ~1.5 GB file
```

If the file is missing or smaller, re-download (the download may have been interrupted).

### iPhone (iSH): too slow

iSH emulates x86 on ARM, so it's 5-10× slower than native. For production use on iPhone, get Pythonista (native Python) or use a computer.

### Pythonista: argparse doesn't work

Pythonista doesn't pass command-line arguments. Add this to the end of `gemma_glm_v2.py`:
```python
import sys
if not sys.argv[1:]:
    sys.argv = ["gemma_glm_v2.py", "--test"]
main()
```

---

## Performance Expectations

| Platform | Self-test time | Interactive latency |
|---|---|---|
| Desktop (any) | ~3 seconds | ~0.5 ms per pipeline step |
| Android (Termux, modern phone) | ~5 seconds | ~1 ms per pipeline step |
| iPhone (Pythonista) | ~4 seconds | ~1 ms per pipeline step |
| iPhone (iSH) | ~10 seconds | ~3 ms per pipeline step |
| Raspberry Pi 4 | ~8 seconds | ~2 ms per pipeline step |

The GLM core is fast. The bottleneck (if you add Gemma) is the LLM inference: Gemma 2B Q4 generates ~5-10 tokens/second on a modern phone via llama.cpp.

---

## Connecting to a Desktop LLM (Alternative)

If your phone can't run Gemma locally, you can run Gemma on your computer and connect your phone to it over Wi-Fi.

### On your computer:
```bash
# Install Ollama (https://ollama.ai)
ollama run gemma:2b
# Ollama runs on port 11434 by default

# Or use llama.cpp
./server -m gemma-2b.gguf --host 0.0.0.0 --port 8080
```

### On your phone (same Wi-Fi network):
```bash
# Find your computer's local IP (e.g., 192.168.1.100)
python3 gemma_glm_v2.py --api http://192.168.1.100:8080/v1/completions
```

This gives you the full Gemma + GLM system with the LLM running on your more powerful computer.

---

## What's Different from v1 Mobile Install

| Aspect | v1 | v2.1 |
|---|---|---|
| Files to transfer | 1 file (`gemma_glm.py`, 90 KB) | 13 files (~536 KB) |
| numpy required? | No (fallback to hash) | No (uses Gray code) |
| Self-test | 18 checks | 19 checks (includes Lean4 theorems) |
| Commands | 12 | 20+ |
| Lean4 theorems | 0 | 8 verified |
| Hallucination claim | "100% block" (false) | Honest three-tier deference |
| CRG | 2 label types | 14 label types |
| Latency | ~600 µs/step | ~512 µs/step (with memoization) |

The v1 single-file approach was simpler to transfer, but v2.1's 13 files are still small enough for any mobile device. Use `git clone` or a zip transfer for the easiest setup.

---

## Getting the Files

### From GitHub (recommended)
```bash
git clone https://github.com/DigitalEuan/Gemma-GLM.git
cd Gemma-GLM
python3 gemma_glm_v2.py --test
```

### From a zip release
Download the latest release zip from the [GitHub releases page](https://github.com/DigitalEuan/Gemma-GLM/releases) and extract it on your device.

### Manual transfer
Create a zip on your computer with just the 13 essential files:
```bash
cd /path/to/Gemma-GLM
zip -r gemma-glm-v2.1-mobile.zip \
    gemma_glm.py gemma_glm_v2.py ubp_unified_v5.py value_geometry.py \
    llm_glm/__init__.py llm_glm/gray_encoder.py llm_glm/refined_nrci.py \
    llm_glm/differential.py llm_glm/expanded_crg.py llm_glm/reasoning.py \
    llm_glm/pipeline_v2.py llm_glm/agent_v2.py llm_glm/hf_logits_processor_v2.py
# Transfer gemma-glm-v2.1-mobile.zip to your phone
```

---

## Need Help?

1. Run `python3 gemma_glm_v2.py --test` — if all 19 checks pass, the system is working correctly.
2. Check the [V2_README.md](V2_README.md) for full documentation.
3. Check the [benchmarks/](benchmarks/) folder for performance comparisons.
4. Open an issue on [GitHub](https://github.com/DigitalEuan/Gemma-GLM/issues) if something is broken.


====

# V1.0 GLM Agent — Mobile Installation Guide

## What You Get

A single Python file (`glm_agent.py`, ~45KB) that gives you:
- Interactive REPL with GLM verification
- Exact physics math (muon ratio, α_s, Hubble constant)
- Python code sandbox (write, validate, run safely)
- CRG knowledge graph (100+ concepts, self-growing)
- ValueGeometry profiles for any word
- Works 100% offline — no internet needed

---

## Android (Termux) — Recommended

### 1. Install Termux
- Download from [F-Droid](https://f-droid.org/en/packages/com.termux/) (NOT Play Store — that version is outdated)
- Or: `pkg install termux` if you have it already

### 2. Install Python
```bash
pkg update && pkg upgrade
pkg install python
```

### 3. Download the agent
```bash
# Option A: Copy from your computer
# Connect phone to computer, copy glm_agent.py to phone storage

# Option B: Download from GitHub (if you push it there)
# curl -O https://raw.githubusercontent.com/YOUR_REPO/glm_agent.py

# Option C: Create it directly
# (paste the file contents into termux using nano)
nano glm_agent.py
# paste contents, save with Ctrl+O, exit with Ctrl+X
```

### 4. Run it
```bash
python3 glm_agent.py
```

### 5. (Optional) Add to PATH
```bash
chmod +x glm_agent.py
mkdir -p ~/bin
ln -s $(pwd)/glm_agent.py ~/bin/glm
# Now just type: glm
```

---

## iPhone/iPad (Pythonista or Juno)

### Option A: Pythonista ($10 App Store)
1. Install Pythonista from App Store
2. Create new script, paste `glm_agent.py` contents
3. Run it

### Option B: Juno (Free, Jupyter-based)
1. Install Juno from App Store
2. Create new notebook
3. Paste `glm_agent.py` contents into a cell
4. Run the cell

### Option C: iSH (Free, Linux shell)
1. Install iSH from App Store
2. `apk add python3`
3. Create `glm_agent.py` and run

---

## Linux/macOS

```bash
# No install needed — just run
python3 glm_agent.py

# Or make it executable
chmod +x glm_agent.py
./glm_agent.py
```

---

## Windows

```powershell
# Install Python from python.org if not installed
python glm_agent.py
```

---

## Usage Examples

### Interactive Mode
```bash
python3 glm_agent.py

> /muon
  m_μ/m_e = 206.7075
  Target:  206.7683
  Error:   0.0294%

> /alpha_s
  α_s = 0.117778

> /profile photon
  Token:       photon
  Grid:        square
  ω (dim):     3
  NRCI:        0.6470

> /code from fractions import Fraction
  print(Fraction(1,3) + Fraction(1,6))
  Output: 1/2

> what is the muon mass ratio
  The muon/electron mass ratio is 206.7075
```

### Command Line Mode
```bash
# ValueGeometry profile
python3 glm_agent.py --profile photon

# Exact math
python3 glm_agent.py --math "169 / 0.817580227176"

# Run code
python3 glm_agent.py --code "print(sum(range(100)))"

# Self-test
python3 glm_agent.py --test
```

### With Local LLM (Gemma on device)
```bash
# If you have a local LLM server (e.g., llama.cpp, ollama)
python3 glm_agent.py --api http://localhost:8080/v1/completions
```

---

## Connecting to a Local LLM

### Option 1: llama.cpp (Gemma 2B)
```bash
# On your phone or computer
./server -m gemma-2b.gguf --port 8080

# Then in another terminal
python3 glm_agent.py --api http://localhost:8080/v1/completions
```

### Option 2: Ollama
```bash
ollama run gemma:2b
# Ollama runs on port 11434 by default
python3 glm_agent.py --api http://localhost:11434/api/generate
```

### Option 3: Any OpenAI-compatible API
```bash
python3 glm_agent.py --api http://YOUR_SERVER:PORT/v1/completions
```

---

## Commands Reference

| Command | What It Does |
|---------|-------------|
| `/help` | Show all commands |
| `/muon` | Compute muon/electron mass ratio |
| `/alpha_s` | Compute strong coupling constant |
| `/hubble` | Compute Hubble constant |
| `/profile <word>` | ValueGeometry profile |
| `/code <python>` | Run code in sandbox |
| `/validate <file>` | Validate a Python file |
| `/draft [n]` | Draft n related tokens |
| `/zone` | Show current context zone |
| `/crg <word>` | CRG info for a word |
| `/crgstats` | CRG statistics |
| `/vision` | Demo visual NRCI |
| `/quit` | Save and exit |

Just type naturally to talk to the agent. It detects math expressions and physics questions automatically.

---

## File Size

| Component | Size |
|-----------|------|
| `glm_agent.py` | 45 KB |
| CRG cache (auto-created) | ~50 KB |
| **Total** | **~95 KB** |

Fits on any device. Runs in ~2MB RAM.

---

## What Works Offline

- ✓ Exact math (fractions, no floating-point drift)
- ✓ Physics constants (muon, α_s, H₀, etc.)
- ✓ Python code sandbox (analyze, validate, run)
- ✓ CRG knowledge graph (100+ concepts)
- ✓ ValueGeometry profiles
- ✓ Visual NRCI scoring
- ✓ Dynamic knowledge growth

## What Needs Internet/LLM

- Natural language conversation (needs LLM)
- Complex reasoning (needs LLM)
- Image processing with real models (needs torch)
