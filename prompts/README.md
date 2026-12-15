# Prompt library

Every prompt the LLM mode uses, with its versions and test results.

- `<name>/<version>.txt` is the prompt text. `$name` marks a variable.
- `registry.json` holds each prompt's purpose, variables, active version, change notes, SHA-256 and results.
- `scm_agent/prompts.py` loads them: `prompts.render("text2sql", schema=..., question=...)`.

## Results

<!-- results:start -->
| Prompt | Version | Status | Question set | Model | Measure | Score |
|---|---|---|---|---|---|---|
| [router](router/v1.txt) | v1 | active | questions_set2 (held out) | gemini-3.5-flash-lite | routing exact match | [22/30](../reports/eval_llm_set2.json) |
| [specialist_agent](specialist_agent/v1.txt) | v1 | active | questions_set2 (held out) | gemini-3.5-flash-lite | correct data fetched (whole workflow) | [26/30](../reports/eval_llm_set2.json) |
| [composer](composer/v1.txt) | v1 | active | questions_set2 (held out) | gemini-3.5-flash-lite | answers with every number in the tool results | [29/30](../reports/prompt_eval_composer_v1.json) |
| [text2sql](text2sql/v1.txt) | v1 | active | text2sql_heldout | gemini-3.5-flash-lite | execution accuracy | [11/15](../reports/eval_llm_text2sql.json) |
| [text2sql](text2sql/v1.txt) | v1 | active | text2sql_heldout | gemini-3.6-flash | execution accuracy | [11/15](../reports/eval_llm_text2sql_gemini-3.6-flash.json) |
| [text2sql](text2sql/v2.txt) | v2 | candidate | - | - | - | not scored |
| [text2sql_retry](text2sql_retry/v1.txt) | v1 | active | - | - | - | not scored |
<!-- results:end -->

**How to read this.**

- The v1 texts were in the Python code until this folder was added. They were moved here unchanged, so the earlier Gemini results still belong to them.
- `router`, `specialist_agent` and `composer` ran together in one evaluation of 30 held-out questions. The 26/30 counts whether the right data was fetched. It does not judge the wording of the answer.
- The composer check re-runs the tool calls saved in that report and looks for any SKU, PO number, date or number in Gemini's answer that the tools did not return. It catches invented figures. It also flags correct sums the model worked out itself, and does not catch a right number used in the wrong place.
- `text2sql` v2 is a **candidate**. It targets the misses v1 made on `text2sql_heldout`, so that set is no longer a fair test for it. Both versions are compared on `text2sql_set3`, 15 new questions written before either version was run on them.

## Rules

1. Never edit a released version. Its SHA-256 is in the registry and a test fails if the text changes. Add `v2.txt`, `v3.txt` and so on.
2. A new version starts as `candidate`. It becomes `active` only after it beats the active one on questions it was not written from.
3. Evaluation reports record the prompt versions they used.

## Commands

```bash
python scripts/eval_prompts.py --grounding         # composer check on saved answers, no API key
export GOOGLE_API_KEY=...
python scripts/eval_prompts.py --text2sql v1 v2    # about 30 requests; updates the table above
SCM_PROMPT_TEXT2SQL=v2 python -m scm_agent "Delayed orders per supplier" --llm
```
