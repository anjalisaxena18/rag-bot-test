"""CLI script to ingest Vectra KB Markdown articles into the configured vector store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vectra_rag.config import DEFAULT_KB_DIR, get_settings
from vectra_rag.pipeline import ingest_kb


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Vectra IT KB articles.")
    parser.add_argument(
        "--kb-dir",
        type=Path,
        default=DEFAULT_KB_DIR,
        help="Path to the directory containing KB *.md files.",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Do not clear existing records before upserting.",
    )
    args = parser.parse_args()

    settings = get_settings()
    summary = ingest_kb(
        kb_dir=args.kb_dir,
        settings=settings,
        clear_existing=not args.no_clear,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
