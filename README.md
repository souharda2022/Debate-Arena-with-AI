<<<<<<< HEAD
# Debate-Arena-with-AI

=======
>>>>>>> 95358fb (Clean commit - removed venv and temp repo)
# ⚔️ Multi-Model Debate Arena

**Orchestrate debates between local LLMs with real-time opinion-space topology tracking.**

Watch 6+ AI models argue over a topic in structured rounds, while embedding models map the "opinion space" in 3D — tracking how arguments cluster, drift, and converge toward consensus.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Server (:8420)                │
│                                                         │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐   │
│  │ REST API │  │WebSocket │  │  Static Frontend   │   │
│  └─────┬────┘  └─────┬────┘  └────────────────────┘   │
│        │             │                                  │
│  ┌─────▼─────────────▼──────┐                          │
│  │   Debate Orchestrator    │                          │
│  │                          │                          │
│  │  ┌────────┐ ┌────────┐  │  ┌──────────────────┐   │
│  │  │Debaters│ │ Judge  │  │  │ Topology Tracker │   │
│  │  │(6 LLMs)│ │(32b/70b│  │  │  UMAP + HDBSCAN │   │
│  │  └───┬────┘ └───┬────┘  │  └────────┬─────────┘   │
│  └──────┼──────────┼───────┘           │              │
│         │          │                    │              │
│  ┌──────▼──────────▼────────────────────▼──────────┐  │
│  │              Ollama API (localhost:11434)        │  │
│  │  mistral:7b  gemma  llama3.2  deepseek  qwen3  │  │
│  │  nomic-embed-text    mxbai-embed-large          │  │
│  └─────────────────────────────────────────────────┘  │
│                                                        │
│  ┌───────────────┐                                    │
│  │ SQLite Store  │  debate history & results          │
│  └───────────────┘                                    │
└────────────────────────────────────────────────────────┘
```

## Quick Start

```bash
cd /Data/Sifat/projects/debate-arena

# 1. Setup (creates venv, installs deps, checks Ollama)
chmod +x setup.sh
./setup.sh

# 2. Activate venv
source .venv/bin/activate

# 3a. Run with Web UI
cd src && python -m debate_arena.main
# → Open http://localhost:8420

# 3b. Or run from CLI
python scripts/run_debate.py "Is consciousness computable?"
python scripts/run_debate.py --rounds 3 "Should we colonize Mars?"
```

## How It Works

### Debate Flow
1. **Round starts** → all debaters generate arguments concurrently (controlled by semaphore)
2. **Topology analysis** → arguments are embedded via `nomic-embed-text`, reduced to 3D via UMAP, clustered via HDBSCAN
3. **Judge evaluation** → `deepseek-r1:32b` scores each argument on coherence, novelty, persuasiveness, evidence quality
4. **Consensus check** → if cosine distance drops below threshold, debate ends early
5. **Repeat** until max rounds or consensus

### Opinion Space Topology
- Each argument is embedded into a high-dimensional vector
- UMAP reduces to 3D for visualization
- HDBSCAN identifies clusters of similar positions
- Consensus is measured by average pairwise cosine distance
- States: `DIVERGING` → `CLUSTERING` → `CONVERGING` → `CONSENSUS` (or `DEADLOCK`)

### Models Used
| Role | Model | Purpose |
|------|-------|---------|
| Judge | `deepseek-r1:32b` | Evaluates arguments, provides structured scores |
| Debater | `mistral:7b` | The Rationalist |
| Debater | `gemma:latest` | The Pragmatist |
| Debater | `llama3.2:latest` | The Devil's Advocate |
| Debater | `deepseek-llm:7b` | The Systems Thinker |
| Debater | `qwen3:0.6b` | The Minimalist |
| Debater | `tinyllama:1.1b` | The Wild Card |
| Embedder | `nomic-embed-text` | Primary argument embedding |
| Embedder | `mxbai-embed-large` | Secondary (cross-validation) |

## Configuration

Edit `config/default.yaml` to:
- Switch judge to `deepseek-r1:70b` (if your 128GB RAM allows)
- Add/remove debaters
- Tune consensus thresholds
- Adjust concurrency settings

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/debates` | Start a new debate |
| `GET` | `/api/debates` | List past debates |
| `GET` | `/api/debates/{id}` | Get full debate result |
| `GET` | `/api/config` | Get current config |
| `GET` | `/api/health` | Health check |
| `WS` | `/ws` | Live event stream |

## Project Structure

```
debate-arena/
├── config/default.yaml      # All configuration
├── src/debate_arena/
│   ├── main.py              # FastAPI app
│   ├── config.py            # Config loader
│   ├── models.py            # Pydantic domain models
│   ├── engine/
│   │   ├── debate.py        # Orchestrator
│   │   ├── debater.py       # Debater agent
│   │   └── judge.py         # Judge agent
│   ├── topology/
│   │   ├── embedder.py      # Ollama embedding client
│   │   └── tracker.py       # UMAP + HDBSCAN + consensus
│   ├── api/
│   │   └── routes.py        # REST + WebSocket
│   └── storage/
│       └── db.py            # SQLite persistence
├── frontend/index.html       # Full dashboard (single file)
├── scripts/run_debate.py     # CLI runner
└── setup.sh                  # One-command setup
```
