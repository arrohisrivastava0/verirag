"""Prepare the FastAPI English documentation corpus for VeriRAG.

Reads raw Markdown files and referenced docs_src snippets, cleans MkDocs
syntax/HTML/macros, preserves line breaks and indentation inside fenced code
blocks, splits by headings and word/line windows, merges small chunks within
each section, and writes data/corpus.jsonl alongside summary statistics.
"""

from __future__ import annotations

import argparse
import hashlib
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


def _word_count(text: str) -> int:
    return len(text.split())


def _chunk_prose_words(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Whitespace-normalize prose and split into overlapping word windows."""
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


def _chunk_code_block_by_lines(fence_block: str, max_words: int, overlap_words: int) -> list[str]:
    """Split a large fenced code block by complete lines, preserving indentation."""
    lines = fence_block.splitlines()
    if len(lines) < 2:
        return _chunk_prose_words(fence_block, max_words, overlap_words)

    open_fence = lines[0]
    close_fence = lines[-1] if lines[-1].strip().startswith("```") else "```"
    code_lines = lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]

    fence_overhead = _word_count(open_fence) + _word_count(close_fence)
    budget = max(10, max_words - fence_overhead)

    if sum(_word_count(ln) for ln in code_lines) <= budget:
        return [fence_block]

    chunks: list[str] = []
    n = len(code_lines)
    start = 0

    while start < n:
        end = start
        cur_words = 0
        last_stmt_boundary = -1

        while end < n:
            lw = _word_count(code_lines[end])
            if cur_words + lw > budget and end > start:
                break
            cur_words += lw
            end += 1
            # Prefer breaking at blank lines or unindented lines (top-level statements)
            if end < n and (not code_lines[end].strip() or not code_lines[end].startswith((" ", "\t"))):
                last_stmt_boundary = end

        if end < n and last_stmt_boundary > start and cur_words > budget // 2:
            end = last_stmt_boundary

        slice_lines = code_lines[start:end]
        # Fallback if a single line exceeds budget
        if len(slice_lines) == 1 and _word_count(slice_lines[0]) > budget:
            for sub in _chunk_prose_words(slice_lines[0], budget, min(overlap_words, budget // 2)):
                chunks.append(f"{open_fence}\n{sub}\n{close_fence}")
        else:
            chunks.append(f"{open_fence}\n" + "\n".join(slice_lines) + f"\n{close_fence}")

        if end >= n:
            break

        # Compute line-level overlap up to overlap_words
        ov_words = 0
        next_start = end
        while next_start > start + 1 and ov_words < overlap_words:
            cand = next_start - 1
            w = _word_count(code_lines[cand])
            if ov_words + w > overlap_words and next_start < end:
                break
            ov_words += w
            next_start = cand
        start = next_start if next_start < end else end

    return chunks


def chunk_section(section_body: str, max_words: int, overlap_words: int) -> list[str]:
    """Chunk a section into <=max_words pieces, preserving code block formatting."""
    parts = FENCE_RE.split(section_body)
    atomic_blocks: list[tuple[bool, str]] = []
    for part in parts:
        if not part or not part.strip():
            continue
        is_code = bool(FENCE_RE.fullmatch(part))
        if is_code:
            atomic_blocks.append((True, part.strip("\n")))
        else:
            normalized = " ".join(part.split())
            if normalized:
                atomic_blocks.append((False, normalized))

    chunks: list[str] = []
    cur_parts: list[str] = []
    cur_words = 0

    def _flush() -> None:
        nonlocal cur_parts, cur_words
        if cur_parts:
            chunks.append("\n\n".join(cur_parts))
            cur_parts = []
            cur_words = 0

    for is_code, block in atomic_blocks:
        bw = _word_count(block)
        if cur_parts and cur_words + bw <= max_words:
            cur_parts.append(block)
            cur_words += bw
            continue

        _flush()
        if bw <= max_words:
            cur_parts = [block]
            cur_words = bw
        elif is_code:
            for code_chunk in _chunk_code_block_by_lines(block, max_words, overlap_words):
                chunks.append(code_chunk)
        else:
            for prose_chunk in _chunk_prose_words(block, max_words, overlap_words):
                chunks.append(prose_chunk)

    _flush()
    return chunks


def merge_small_chunks(
    chunks: list[str], min_words: int = 20, max_words: int = 180
) -> tuple[list[str], int, list[str]]:
    """Merge chunks under min_words into previous (preferred) or next chunk in same section."""
    if len(chunks) <= 1:
        unmerged = [c for c in chunks if _word_count(c) < min_words]
        return list(chunks), 0, unmerged

    result = list(chunks)
    merged_count = 0
    i = 0
    while i < len(result):
        if _word_count(result[i]) < min_words:
            if i > 0 and _word_count(result[i - 1]) + _word_count(result[i]) <= max_words:
                result[i - 1] = f"{result[i - 1]}\n\n{result[i]}"
                result.pop(i)
                merged_count += 1
                continue
            if i + 1 < len(result) and _word_count(result[i]) + _word_count(result[i + 1]) <= max_words:
                result[i + 1] = f"{result[i]}\n\n{result[i + 1]}"
                result.pop(i)
                merged_count += 1
                continue
        i += 1

    unmerged = [c for c in result if _word_count(c) < min_words]
    return result, merged_count, unmerged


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
    merged_small_count = 0
    unmerged_small_passages: list[dict[str, Any]] = []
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
            raw_chunks = chunk_section(section_body, max_words=max_words, overlap_words=overlap_words)
            if not raw_chunks:
                dropped_empty_chunks += 1
                continue
            merged_chunks, merged_here, _ = merge_small_chunks(
                raw_chunks, min_words=20, max_words=max_words
            )
            merged_small_count += merged_here

            for chunk_text in merged_chunks:
                if not chunk_text.strip():
                    dropped_empty_chunks += 1
                    continue
                passage = {
                    "id": f"{page_key}::{page_chunk_idx}",
                    "title": section_title,
                    "text": chunk_text,
                    "source_path": source_path,
                    "commit_hash": commit_hash,
                }
                passages.append(passage)
                if _word_count(chunk_text) < 20:
                    unmerged_small_passages.append(passage)
                page_chunk_idx += 1

        if page_chunk_idx > 0:
            active_pages += 1
        elif drop_empty_pages:
            dropped_empty_pages += 1

    word_counts = [_word_count(p["text"]) for p in passages]
    stats = {
        "total_md_files": len(md_files),
        "active_pages": active_pages,
        "dropped_empty_pages": dropped_empty_pages,
        "dropped_empty_chunks": dropped_empty_chunks,
        "merged_small_chunks": merged_small_count,
        "unmerged_small_chunks_count": len(unmerged_small_passages),
        "unmerged_small_chunks": unmerged_small_passages,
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

    sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()

    print("=== Corpus Stats ===")
    for k, v in stats.items():
        if k == "unmerged_small_chunks":
            continue
        print(f"{k}: {v}")
    print(f"corpus_sha256: {sha256}")

    if stats["unmerged_small_chunks"]:
        print("\n=== Unmerged Small Chunks (<20 words) ===")
        for p in stats["unmerged_small_chunks"]:
            print(f"- {p['id']} ({_word_count(p['text'])} words) | {p['title']} | {p['text']!r}")

    if args.print_sample > 0 and passages:
        rng = random.Random(int(config.get("seed", 42)))
        sample = rng.sample(passages, min(args.print_sample, len(passages)))
        print(f"\n=== {len(sample)} Random Chunks (seed={config.get('seed', 42)}) ===")
        for idx, p in enumerate(sample, 1):
            wc = _word_count(p["text"])
            print(f"\n--- Sample {idx} | id={p['id']} | words={wc} ---")
            print(f"title: {p['title']}")
            print(f"source_path: {p['source_path']}")
            print(f"commit_hash: {p['commit_hash']}")
            print(f"text:\n{p['text']}")


if __name__ == "__main__":
    main()
