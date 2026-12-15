#!/usr/bin/env bash
# Finishes the remaining steps on this Mac: CI fix, DSPy run with the local Ollama model, commit, push.
#   cd ~/Claude/scm-ai-agent && bash finish_on_mac.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
mkdir -p reports
exec > >(tee reports/finish_run.log) 2>&1
source .venv/bin/activate || { echo "Run bash run_on_mac.sh first"; exit 1; }
MODEL="${SCM_DSPY_MODEL:-ollama_chat/qwen3.5:4b}"

echo "=== Tests (exactly as CI runs them) ==="
pytest -q || echo "TESTS FAILED"

echo "=== Ollama ==="
if ! curl -s -m 3 http://localhost:11434/api/tags >/dev/null; then
  open -a Ollama 2>/dev/null || (ollama serve >/dev/null 2>&1 &)
  for _ in $(seq 1 30); do curl -s -m 2 http://localhost:11434/api/tags >/dev/null && break; sleep 2; done
fi
curl -s -m 3 http://localhost:11434/api/tags >/dev/null && echo "Ollama is running" || echo "OLLAMA NOT RUNNING"

echo "=== DSPy Text2SQL with $MODEL (takes several minutes) ==="
if [[ "$MODEL" == ollama* ]] && ! curl -s -m 3 http://localhost:11434/api/tags >/dev/null; then
  echo "SKIPPED: Ollama is not running. Install it (brew install ollama, or the app from ollama.com), start it, run again."
else
  SCM_DSPY_MODEL="$MODEL" python scripts/dspy_text2sql.py || echo "DSPY FAILED"
fi

echo "=== Commit and push ==="
git add -A
git commit -qm "Fix CI import path (pytest.ini); DSPy Text2SQL with local Ollama model" && echo committed
git push && echo PUSHED || echo "PUSH FAILED"
echo "=== Done ==="
