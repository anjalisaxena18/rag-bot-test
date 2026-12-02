"""CLI script to run answer(question) from the command line."""

from __future__ import annotations

import argparse
import json

from vectra_rag import answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the Vectra IT KB assistant.")
    parser.add_argument("question", nargs="*", help="Staff question to answer.")
    args = parser.parse_args()

    if args.question:
        q = " ".join(args.question)
        print(json.dumps(answer(q), indent=2))
        return

    print("Vectra IT Assistant (type 'exit' to quit)")
    while True:
        try:
            q = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        print(json.dumps(answer(q), indent=2))


if __name__ == "__main__":
    main()
