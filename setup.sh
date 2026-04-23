#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"

echo "╔══════════════════════════════════════════════╗"
echo "║   Multi-Model Debate Arena — Setup           ║"
echo "╚══════════════════════════════════════════════╝"

# Create virtual environment
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/4] Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
else
    echo "[1/4] Virtual environment already exists."
fi

source "$VENV_DIR/bin/activate"

# Upgrade pip
echo "[2/4] Upgrading pip..."
pip install --upgrade pip -q

# Install dependencies
echo "[3/4] Installing dependencies..."
pip install -q \
    fastapi==0.115.6 \
    uvicorn[standard]==0.34.0 \
    websockets==14.1 \
    httpx==0.28.1 \
    pydantic==2.10.4 \
    pydantic-settings==2.7.1 \
    pyyaml==6.0.2 \
    numpy==2.2.1 \
    scikit-learn==1.6.1 \
    umap-learn==0.5.7 \
    hdbscan==0.8.40 \
    aiosqlite==0.20.0 \
    rich==13.9.4 \
    typer==0.15.1 \
    jinja2==3.1.5

# Verify ollama connectivity
echo "[4/4] Verifying Ollama connection..."
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "  ✓ Ollama is running"
    MODEL_COUNT=$(curl -s http://localhost:11434/api/tags | python3 -c "import sys,json; print(len(json.load(sys.stdin).get('models',[])))")
    echo "  ✓ $MODEL_COUNT models available"
else
    echo "  ✗ Ollama not reachable at localhost:11434"
    echo "    Make sure ollama is running: docker ps | grep ollama"
    exit 1
fi

echo ""
echo "Setup complete. Activate with:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "Run the arena:"
echo "  python -m debate_arena.main"
echo "  # or CLI:"
echo "  python scripts/run_debate.py --topic 'Is consciousness computable?'"
