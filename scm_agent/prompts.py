"""Versioned prompt library. Prompt text lives in prompts/<name>/<version>.txt, not in the code.

prompts/registry.json says which version of each prompt is active and what each version was tested on.
A released version is never edited: its SHA-256 is in the registry and a test checks it, so a reported
score always belongs to the exact text that produced it. To change a prompt, add a new version.

  render("text2sql", schema=..., question=...)      active version
  SCM_PROMPT_TEXT2SQL=v2 python -m scm_agent ...    try another version without touching the code
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from string import Template

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


@lru_cache(maxsize=1)
def registry():
    return json.loads((PROMPTS / "registry.json").read_text(encoding="utf-8"))


def version(name):
    """Version in use: the SCM_PROMPT_<NAME> environment variable, else the active one in the registry."""
    entry = registry()[name]
    chosen = os.environ.get(f"SCM_PROMPT_{name.upper()}") or entry["active"]
    if chosen not in entry["versions"]:
        raise KeyError(f"prompt {name!r} has no version {chosen!r}; known: {', '.join(entry['versions'])}")
    return chosen


@lru_cache(maxsize=None)
def text(name, ver):
    return (PROMPTS / name / f"{ver}.txt").read_text(encoding="utf-8").removesuffix("\n")


def sha256(name, ver):
    return hashlib.sha256(text(name, ver).encode("utf-8")).hexdigest()


def render(name, **variables):
    """Fill in the prompt. Missing or unexpected variables raise an error instead of reaching the model."""
    expected = set(registry()[name]["variables"])
    if set(variables) != expected:
        raise ValueError(f"prompt {name!r} needs {sorted(expected)}, got {sorted(variables)}")
    return Template(text(name, version(name))).substitute(variables)


def versions_in_use():
    """Recorded in every LLM evaluation report, so a score can be traced to its prompts."""
    return {name: version(name) for name in registry()}
