#!/usr/bin/env bash
# One command for everything that needs your own Mac (GPU, Hugging Face download, your GitHub login):
#   cd ~/Claude/scm-ai-agent && bash run_on_mac.sh
# Optional first: export GOOGLE_API_KEY=...   (runs the DSPy optimisation with Gemini)
# Commits use the git name/email already configured on this Mac. Output is saved to reports/mac_run.log.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
mkdir -p reports
exec > >(tee reports/mac_run.log) 2>&1
step() { echo; echo "=== $* ==="; }

step "Python"
PY=""
for c in python3.13 python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then echo "Need Python 3.11+. Install it with: brew install python@3.13   then run this script again."; exit 1; fi
"$PY" --version

step "Install (first run takes a few minutes)"
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt -r requirements-mlops.txt -r finetune/requirements.txt || { echo "pip install failed"; exit 1; }

step "Tests"
python -m pytest -q || echo "TESTS FAILED"

step "Fine-tune DistilBERT router (Hugging Face)"
python finetune/make_router_data.py
python finetune/train_router.py || echo "FINE-TUNING FAILED"
if [ -d models/router ]; then
  SCM_ROUTER_MODEL=models/router python scripts/eval.py | head -9
  SCM_ROUTER_MODEL=models/router python scripts/eval.py --set 2 | head -9
fi

step "DSPy Text2SQL optimisation"
export GEMINI_API_KEY="${GEMINI_API_KEY:-${GOOGLE_API_KEY:-}}"
if [ -n "$GEMINI_API_KEY" ]; then python scripts/dspy_text2sql.py || echo "DSPY FAILED"
else echo "Skipped: no GOOGLE_API_KEY. Get a free key at aistudio.google.com, export GOOGLE_API_KEY=..., run again."; fi

step "Baseline evaluations + quality gate"
python scripts/eval.py | head -9
python scripts/eval.py --set 2 | head -9
python scripts/eval_text2sql.py | head -3
python scripts/eval_text2sql.py --heldout | head -3
python scripts/quality_gate.py || echo "QUALITY GATE FAILED"

step "Commit results"
git add -A
if git commit -qm "Results from Mac run: DistilBERT router fine-tune, DSPy Text2SQL"; then echo committed
else echo "Nothing committed (no changes, or git has no name/email: git config --global user.name / user.email)"; fi

step "Push to GitHub"
REPO=2311Srajan/scm-ai-agent
if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
  if gh repo view "$REPO" >/dev/null 2>&1; then
    git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$REPO.git"
    git push -u origin main
  else
    gh repo create "$REPO" --public --source . --remote origin --push \
      --description "LangGraph multi-agent supply-chain assistant: RAG (FAISS), Text2SQL, DSPy, Spark, MLflow"
  fi
else
  git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$REPO.git"
  if ! git push -u origin main; then
    echo "Push failed. Create an EMPTY public repo named scm-ai-agent at https://github.com/new"
    echo "(no README, no .gitignore), then run:  git push -u origin main"
  fi
fi

step "Done"
echo "Results: reports/router_finetune.json, reports/dspy_text2sql.json, reports/mac_run.log"
