"""Knowledge base frontmatter parser and table-safe Markdown chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import yaml

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)
H2_SPLIT_RE = re.compile(r"(?m)(?=^##\s+)")


@dataclass(frozen=True)
class KBDocument:
    doc_id: str
    title: str
    status: str
    effective_date: str
    owner: str
    body: str
    source_file: str
    superseded_by: str | None = None
    supersedes: str | None = None


@dataclass(frozen=True)
class KBChunk:
    chunk_id: str
    doc_id: str
    title: str
    status: str
    effective_date: str
    owner: str
    section: str
    text: str
    source_file: str

    def metadata(self) -> dict[str, str]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "status": self.status,
            "effective_date": self.effective_date,
            "owner": self.owner,
            "section": self.section,
            "source_file": self.source_file,
        }


def _normalize_date(value: object) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    return str(value or "").strip()


def parse_markdown_article(path: Path) -> KBDocument:
    """Parse YAML frontmatter and markdown body from a KB article file."""
    raw = path.read_text(encoding="utf-8")
    match = FRONTMATTER_RE.match(raw)
    if not match:
        raise ValueError(f"Missing YAML frontmatter in {path}")

    meta = yaml.safe_load(match.group(1)) or {}
    body = match.group(2).strip()

    for required in ("doc_id", "title", "status", "effective_date"):
        if not meta.get(required):
            raise ValueError(f"Missing required frontmatter field '{required}' in {path}")

    return KBDocument(
        doc_id=str(meta["doc_id"]).strip(),
        title=str(meta["title"]).strip(),
        status=str(meta["status"]).strip().lower(),
        effective_date=_normalize_date(meta["effective_date"]),
        owner=str(meta.get("owner", "")).strip(),
        body=body,
        source_file=path.name,
        superseded_by=(
            str(meta["superseded_by"]).strip() if meta.get("superseded_by") else None
        ),
        supersedes=str(meta["supersedes"]).strip() if meta.get("supersedes") else None,
    )


def _split_by_h2_preserving_tables(body: str) -> list[tuple[str, str]]:
    """Split a Markdown document by `## ` headings without splitting Markdown tables.

    All current KB articles are concise (~0.5-1.3 KB), and Markdown tables live inside
    a single section or article, so splitting strictly at `## ` boundaries keeps every
    table intact with its header row.
    """
    parts = [part.strip() for part in H2_SPLIT_RE.split(body) if part.strip()]
    if not parts:
        return [("Overview", body)]

    sections: list[tuple[str, str]] = []
    intro_buffer: list[str] = []

    for part in parts:
        if part.startswith("## "):
            first_line, _, rest = part.partition("\n")
            heading = first_line[3:].strip()
            content = part
            if intro_buffer:
                # Attach short article title/intro to the first section so context isn't orphaned
                combined = "\n\n".join(intro_buffer) + "\n\n" + content
                intro_buffer.clear()
                sections.append((heading, combined.strip()))
            else:
                sections.append((heading, content.strip()))
        else:
            intro_buffer.append(part)

    if intro_buffer:
        sections.append(("Overview", "\n\n".join(intro_buffer).strip()))

    return sections


def chunk_document(doc: KBDocument) -> list[KBChunk]:
    """Convert a KBDocument into table-safe, metadata-enriched chunks."""
    sections = _split_by_h2_preserving_tables(doc.body)
    chunks: list[KBChunk] = []

    for idx, (section, content) in enumerate(sections):
        enriched_text = (
            f"[{doc.doc_id} | {doc.title} | Section: {section} | Status: {doc.status}]\n"
            f"{content}"
        )
        chunks.append(
            KBChunk(
                chunk_id=f"{doc.doc_id}::chunk-{idx}",
                doc_id=doc.doc_id,
                title=doc.title,
                status=doc.status,
                effective_date=doc.effective_date,
                owner=doc.owner,
                section=section,
                text=enriched_text,
                source_file=doc.source_file,
            )
        )

    return chunks


def load_kb_chunks(
    kb_dir: Path,
    skip_statuses: Iterable[str] = ("unverified",),
) -> tuple[list[KBChunk], list[KBDocument]]:
    """Load and chunk all `.md` articles in `kb_dir`, skipping disallowed statuses."""
    skip_set = {s.strip().lower() for s in skip_statuses}
    chunks: list[KBChunk] = []
    skipped_docs: list[KBDocument] = []

    for md_path in sorted(kb_dir.glob("*.md")):
        doc = parse_markdown_article(md_path)
        if doc.status in skip_set:
            skipped_docs.append(doc)
            continue
        chunks.extend(chunk_document(doc))

    return chunks, skipped_docs
