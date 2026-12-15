#!/usr/bin/env bash
# Scores LLM mode (Gemini) on the held-out questions:   bash run_llm_eval.sh
# The key is typed at a hidden prompt, is not saved to any file, and nothing is pushed.
# New AI Studio "AQ." keys are rejected by older models (401 ACCESS_TOKEN_TYPE_UNSUPPORTED), so this
# first sends one tiny request to each candidate model and uses the first one that accepts the key.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
[ -d .venv ] && source .venv/bin/activate || { echo "No .venv here. Run bash run_on_mac.sh first."; exit 1; }
if [ -z "${GOOGLE_API_KEY:-}" ]; then
  # Read the key straight from the clipboard (copy it in AI Studio first), so nothing has to be pasted.
  CLIP="$(pbpaste 2>/dev/null | tr -d '[:space:]')"
  case "$CLIP" in
    AQ.*|AIza*) GOOGLE_API_KEY="$CLIP"; echo "Using the Gemini key from the clipboard." ;;
    *) read -rsp "No Gemini key on the clipboard. Paste your key (hidden), then Enter: " GOOGLE_API_KEY; echo ;;
  esac
  unset CLIP
  export GOOGLE_API_KEY
fi
GOOGLE_API_KEY="$(printf '%s' "$GOOGLE_API_KEY" | tr -d '[:space:]')"; export GOOGLE_API_KEY
echo "Key received: starts with ${GOOGLE_API_KEY:0:3}..., ${#GOOGLE_API_KEY} characters (Gemini keys start with AQ. or AIza)"
CANDIDATES="${SCM_GEMINI_MODEL:-gemini-3.6-flash gemini-flash-latest gemini-3-flash gemini-2.5-flash}"
MODEL=""
for m in $CANDIDATES; do
  printf "Trying %s ... " "$m"
  if out=$(python - "$m" 2>&1 <<'PY'
import sys
from langchain_google_genai import ChatGoogleGenerativeAI
ChatGoogleGenerativeAI(model=sys.argv[1], temperature=0, max_retries=0, timeout=60).invoke("Reply with OK")
PY
  ); then echo "works"; MODEL="$m"; break
  else echo "no"; echo "$out" | grep -oE "'message': '[^']{0,160}|[0-9]{3} [A-Z_]+|reason': '[A-Z_]+" | head -3 | sed 's/^/     /'; fi
done
[ -n "$MODEL" ] || { echo "No model accepted this key. See https://discuss.ai.google.dev (AQ. key 401 reports)."; exit 1; }
export SCM_GEMINI_MODEL="$MODEL"
echo "Using $MODEL"
python scripts/eval_llm.py 2>&1 | tee reports/llm_eval_run.log
