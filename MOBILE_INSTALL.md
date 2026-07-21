# GLM Agent — Mobile Installation Guide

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
