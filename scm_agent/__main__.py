"""CLI: python -m scm_agent "Which SKUs in Pune are below reorder point?"  [--llm]"""
import os
import sys

from .graph import ask, gemini_llm


def main():
    args = [a for a in sys.argv[1:] if a != "--llm"]
    if not args:
        print(__doc__)
        return
    llm = gemini_llm() if "--llm" in sys.argv and os.environ.get("GOOGLE_API_KEY") else None
    if "--llm" in sys.argv and llm is None:
        print("GOOGLE_API_KEY is not set, running offline.\n")
    out = ask(" ".join(args), llm=llm)
    print("\n".join(out["trace"]))
    print("\n" + out["answer"])
    print(f"\n({out['latency_ms']} ms)")


if __name__ == "__main__":
    main()
