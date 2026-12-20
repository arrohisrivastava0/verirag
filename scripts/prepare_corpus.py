"""Prepare the FastAPI English documentation corpus for VeriRAG.

Reads raw Markdown files and referenced docs_src snippets, cleans MkDocs
syntax/HTML/macros, splits by headings and word windows, and writes
data/corpus.jsonl alongside summary statistics.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path
from typing import Any

import yaml

LANG_BY_EXT: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".html": "html",
    ".css": "css",
    ".sh": "bash",
    ".bash": "bash",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".sql": "sql",
    ".txt": "text",
}

INCLUDE_BANG_RE = re.compile(r"\{!\s*>?\s*([^!\n]+?)\s*!\}")
INCLUDE_STAR_RE = re.compile(r"\{\*\s*([^\*\n]+?)\s*\*\}")
FENCE_RE = re.compile(r"(^```[^\n]*\n.*?^```[ \t]*$)", re.MULTILINE | re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
ADMONITION_OPEN_RE = re.compile(r"^([ \t]*)///\s*([A-Za-z0-9_-]+)(?:\s*\|\s*(.+?))?\s*$")
ADMONITION_CLOSE_RE = re.compile(r"^[ \t]*///\s*$")
TAB_RE = re.compile(r'^([ \t]*)===\s+"(.+?)"\s*$')
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>\n]*>")
MACRO_RE = re.compile(r"\{\{[^}]+\}\}")
ATTR_LIST_RE = re.compile(r"\s*\{\s*[#.][^}\n]+\}")


def resolve_includes(text: str, raw_dir: Path) -> str:
    """Replace {!...! } and {* ... *} include directives with fenced code."""

    def _load_snippet(rel_path_str: str) -> str | None:
        if "docs_src/" not in rel_path_str:
            return None
        sub = rel_path_str[rel_path_str.index("docs_src/") :].strip()
        snippet_path = raw_dir / sub
        if not snippet_path.is_file():
            return None
        lang = LANG_BY_EXT.get(snippet_path.suffix.lower(), "")
        code = snippet_path.read_text(encoding="utf-8", errors="replace").rstrip()
        return f"```{lang}\n{code}\n```"

    def _replace_bang(match: re.Match[str]) -> str:
        ref = match.group(1).strip().split()[0]
        loaded = _load_snippet(ref)
        return loaded if loaded is not None else ""

    def _replace_star(match: re.Match[str]) -> str:
        ref = match.group(1).strip().split()[0]
        loaded = _load_snippet(ref)
        return loaded if loaded is not None else ""

    text = INCLUDE_BANG_RE.sub(_replace_bang, text)
    text = INCLUDE_STAR_RE.sub(_replace_star, text)
    return text


def _clean_prose_segment(segment: str) -> str:
    """Clean MkDocs admonitions, tabs, HTML, and macros outside code fences."""
    segment = HTML_COMMENT_RE.sub("", segment)
    segment = MACRO_RE.sub("", segment)
    segment = ATTR_LIST_RE.sub("", segment)

    cleaned_lines: list[str] = []
    for line in segment.splitlines():
        if ADMONITION_CLOSE_RE.match(line):
            continue
        admon_match = ADMONITION_OPEN_RE.match(line)
        if admon_match:
            indent, kind, title = admon_match.groups()
            label = title.strip() if title else kind.strip().capitalize()
            cleaned_lines.append(f"{indent}{label}:")
            continue
        tab_match = TAB_RE.match(line)
        if tab_match:
            indent, label = tab_match.groups()
            cleaned_lines.append(f"{indent}{label.strip()}:")
            continue
        line = HTML_TAG_RE.sub("", line)
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def clean_markdown(text: str, raw_dir: Path, keep_fenced_code_blocks: bool = True) -> str:
    """Resolve includes and clean prose while preserving fenced code blocks."""
    text = resolve_includes(text, raw_dir)
    parts = FENCE_RE.split(text)
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        if FENCE_RE.fullmatch(part):
            if keep_fenced_code_blocks:
                out.append(part)
        else:
            out.append(_clean_prose_segment(part))
    joined = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def split_by_headings(text: str, fallback_page_title: str) -> list[tuple[str, str]]:
    """Split cleaned Markdown into (heading_path, section_text) pairs."""
    lines = text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []
    current_lines: list[str] = []
    page_title = fallback_page_title
    in_fence = False

    def _current_title() -> str:
        if not heading_stack:
            return page_title
        titles = [t for _, t in heading_stack]
        if titles[0] != page_title and heading_stack[0][0] > 1:
            titles = [page_title, *titles]
        return " > ".join(titles)

    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        if not in_fence:
            h_match = HEADING_RE.match(line)
            if h_match:
                if current_lines:
                    body = "\n".join(current_lines).strip()
                    if body:
                        sections.append((_current_title(), body))
                    current_lines = []

                level = len(h_match.group(1))
                title = h_match.group(2).strip()
                if level == 1 and not heading_stack:
                    page_title = title
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue

        current_lines.append(line)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((_current_title(), body))

    return sections


def chunk_words(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Split text into overlapping word windows of at most max_words."""
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    step = max(1, max_words - overlap_words)
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return chunks


def build_corpus(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Process all Markdown docs according to config and return passages + stats."""
    corpus_cfg = config["corpus"]
    chunk_cfg = config["chunking"]

    raw_dir = Path(corpus_cfg["raw_dir"])
    docs_dir = Path(corpus_cfg["docs_dir"])
    commit_hash = corpus_cfg["commit_hash"]

    max_words = int(chunk_cfg["max_words"])
    overlap_words = int(chunk_cfg["overlap_words"])
    keep_fences = bool(chunk_cfg.get("keep_fenced_code_blocks", True))
    drop_empty_pages = bool(chunk_cfg.get("drop_empty_pages", True))

    md_files = sorted(docs_dir.rglob("*.md"))
    passages: list[dict[str, Any]] = []
    dropped_empty_pages = 0
    dropped_empty_chunks = 0
    active_pages = 0

    for md_path in md_files:
        rel_doc = md_path.relative_to(docs_dir).as_posix()
        page_key = rel_doc[:-3] if rel_doc.endswith(".md") else rel_doc
        source_path = md_path.relative_to(raw_dir).as_posix()
        fallback_title = Path(page_key).name.replace("-", " ").replace("_", " ").title()

        raw_text = md_path.read_text(encoding="utf-8", errors="replace")
        cleaned = clean_markdown(raw_text, raw_dir=raw_dir, keep_fenced_code_blocks=keep_fences)
        if not cleaned.strip():
            if drop_empty_pages:
                dropped_empty_pages += 1
                continue

        sections = split_by_headings(cleaned, fallback_page_title=fallback_title)
        if not sections:
            if drop_empty_pages:
                dropped_empty_pages += 1
                continue

        page_chunk_idx = 0
        for section_title, section_body in sections:
            word_chunks = chunk_words(section_body, max_words=max_words, overlap_words=overlap_words)
            if not word_chunks:
                dropped_empty_chunks += 1
                continue
            for chunk_text in word_chunks:
                if not chunk_text.strip():
                    dropped_empty_chunks += 1
                    continue
                passages.append(
                    {
                        "id": f"{page_key}::{page_chunk_idx}",
                        "title": section_title,
                        "text": chunk_text,
                        "source_path": source_path,
                        "commit_hash": commit_hash,
                    }
                )
                page_chunk_idx += 1

        if page_chunk_idx > 0:
            active_pages += 1
        elif drop_empty_pages:
            dropped_empty_pages += 1

    word_counts = [len(p["text"].split()) for p in passages]
    stats = {
        "total_md_files": len(md_files),
        "active_pages": active_pages,
        "dropped_empty_pages": dropped_empty_pages,
        "dropped_empty_chunks": dropped_empty_chunks,
        "chunk_count": len(passages),
        "word_count_min": min(word_counts) if word_counts else 0,
        "word_count_median": statistics.median(word_counts) if word_counts else 0,
        "word_count_max": max(word_counts) if word_counts else 0,
    }
    return passages, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VeriRAG corpus from FastAPI docs.")
    parser.add_argument("--config", default="configs/chunking.yaml", help="Path to chunking YAML config.")
    parser.add_argument("--print-sample", type=int, default=0, help="Print N random chunks in full.")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    passages, stats = build_corpus(config)

    output_path = Path(config["corpus"]["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for passage in passages:
            f.write(json.dumps(passage, ensure_ascii=False) + "\n")

    print("=== Corpus Stats ===")
    for k, v in stats.items():
        print(f"{k}: {v}")

    if args.print_sample > 0 and passages:
        rng = random.Random(int(config.get("seed", 42)))
        sample = rng.sample(passages, min(args.print_sample, len(passages)))
        print(f"\n=== {len(sample)} Random Chunks (seed={config.get('seed', 42)}) ===")
        for idx, p in enumerate(sample, 1):
            wc = len(p["text"].split())
            print(f"\n--- Sample {idx} | id={p['id']} | words={wc} ---")
            print(f"title: {p['title']}")
            print(f"source_path: {p['source_path']}")
            print(f"commit_hash: {p['commit_hash']}")
            print(f"text:\n{p['text']}")


if __name__ == "__main__":
    main()
