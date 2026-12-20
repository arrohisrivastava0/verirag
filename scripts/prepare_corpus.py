"""Prepare multi-source documentation corpus and near-duplicate clusters for VeriRAG."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import statistics
from collections import defaultdict, deque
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
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
ADMONITION_OPEN_RE = re.compile(r"^([ \t]*)///\s*([A-Za-z0-9_-]+)(?:\s*\|\s*(.+?))?\s*$")
ADMONITION_CLOSE_RE = re.compile(r"^[ \t]*///\s*$")
BANG_ADMONITION_RE = re.compile(r'^([ \t]*)(?:!!!|\?\?\?\+?)\s+([A-Za-z0-9_-]+)(?:\s+"(.+?)")?\s*$')
MKDOCS_COLON_MACRO_RE = re.compile(r"^[ \t]*:::\s+\S+.*$")
OPTIONS_LINE_RE = re.compile(r"^[ \t]*options:\s*$")
FRONTMATTER_SINGLE_LINE_RE = re.compile(r"^[ \t]*---\s*(?:render_macros|include_yaml):.*?---\s*$")
RENDER_OR_INCLUDE_YAML_RE = re.compile(r"^[ \t]*(?:render_macros|include_yaml)\s*:.*$")
TAB_RE = re.compile(r'^([ \t]*)===\s+"(.+?)"\s*$')
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>\n]*>")
CONSOLE_TAG_RE = re.compile(r"</?(?:font|span|b|u)\b[^>]*>")
MACRO_RE = re.compile(r"\{\{[^}]+\}\}|\{%-?.*?-?%\}", re.DOTALL)
HR_LINE_RE = re.compile(r"^[ \t]*---+[ \t]*$")
ATTR_LIST_RE = re.compile(r"\s*\{\s*[#.][^}\n]+\}")
CODE_ANNOTATION_TRAIL_RE = re.compile(r"\s*#\s*\(\d+\)!\s*$")
STANDALONE_ANNOTATION_RE = re.compile(r"(?<!\S)\(\d+\)!(?!\S)")
ALNUM_WORD_RE = re.compile(r"[A-Za-z0-9]")
FENCE_OPEN_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")


def strip_yaml_frontmatter(text: str) -> str:
    """Remove YAML front matter between leading '---' lines at top of page."""
    lines = text.splitlines()
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx < len(lines) and lines[idx].strip() == "---":
        end = idx + 1
        while end < len(lines):
            if lines[end].strip() == "---":
                return "\n".join(lines[end + 1 :])
            end += 1
    return text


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


def _split_fences(text: str) -> list[tuple[bool, str]]:
    """Split text into alternating (is_fence, block_text) pairs, handling indented fences."""
    lines = text.splitlines()
    blocks: list[tuple[bool, str]] = []
    prose_buf: list[str] = []

    i = 0
    n = len(lines)
    while i < n:
        m = FENCE_OPEN_RE.match(lines[i])
        if not m:
            prose_buf.append(lines[i])
            i += 1
            continue

        open_indent, marker, info = m.groups()
        fence_char = marker[0]
        fence_len = len(marker)
        close_re = re.compile(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$")

        j = i + 1
        found_close = False
        while j < n:
            if close_re.match(lines[j]):
                found_close = True
                break
            j += 1

        if not found_close:
            prose_buf.append(lines[i])
            i += 1
            continue

        if prose_buf:
            blocks.append((False, "\n".join(prose_buf)))
            prose_buf = []

        # Strip brace attributes after language name on opening fence (e.g. ```python {title="..."})
        clean_info = re.sub(r"\s*\{[^}]*\}\s*$", "", info).strip()
        # Dedent body lines by up to len(open_indent)
        indent_len = len(open_indent)
        body_lines: list[str] = []
        for raw_ln in lines[i + 1 : j]:
            if indent_len > 0 and raw_ln.startswith(open_indent):
                ln = raw_ln[indent_len:]
            elif indent_len > 0:
                stripped = len(raw_ln) - len(raw_ln.lstrip(" \t"))
                ln = raw_ln[min(indent_len, stripped) :]
            else:
                ln = raw_ln

            had_marker = bool(CODE_ANNOTATION_TRAIL_RE.search(ln))
            ln = CODE_ANNOTATION_TRAIL_RE.sub("", ln)
            if STANDALONE_ANNOTATION_RE.search(ln):
                had_marker = True
                ln = STANDALONE_ANNOTATION_RE.sub("", ln).rstrip()
            if had_marker and not ln.strip():
                continue

            if clean_info == "console":
                ln = html.unescape(CONSOLE_TAG_RE.sub("", ln))

            body_lines.append(ln.rstrip())

        while body_lines and not body_lines[0].strip():
            body_lines.pop(0)
        while body_lines and not body_lines[-1].strip():
            body_lines.pop()

        if body_lines:
            fence_text = f"```{clean_info}\n" + "\n".join(body_lines) + "\n```"
            blocks.append((True, fence_text))

        i = j + 1

    if prose_buf:
        blocks.append((False, "\n".join(prose_buf)))

    return blocks


def _strip_markdown_links_and_xrefs(text: str) -> str:
    """Convert [text][ref], [text][], [text](url), ![alt](url), and strip []() outside inline code."""
    text = text.replace("![]()", "").replace("[]()", "")

    out: list[str] = []
    i = 0
    n = len(text)
    in_code = False

    def _read_bracket_span(start_idx: int) -> tuple[str, int] | None:
        """Read balanced [...] allowing inline backticks inside."""
        if start_idx >= n or text[start_idx] != "[":
            return None
        depth = 0
        backtick = False
        k = start_idx
        while k < n:
            ch = text[k]
            if ch == "`":
                backtick = not backtick
            elif not backtick:
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        return text[start_idx + 1 : k], k + 1
            elif ch == "\n":
                # Keep spans within single line unless short
                pass
            if ch == "\n" and k + 1 < n and text[k + 1] == "\n":
                return None
            k += 1
        return None

    def _read_paren_span(start_idx: int) -> int | None:
        if start_idx >= n or text[start_idx] != "(":
            return None
        depth = 0
        k = start_idx
        while k < n:
            ch = text[k]
            if ch == "\n" and k + 1 < n and text[k + 1] == "\n":
                return None
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return k + 1
            k += 1
        return None

    while i < n:
        ch = text[i]
        if ch == "`":
            in_code = not in_code
            out.append(ch)
            i += 1
            continue

        if not in_code:
            # Image ![alt](url) -> alt (or empty)
            if ch == "!" and i + 1 < n and text[i + 1] == "[":
                span = _read_bracket_span(i + 1)
                if span is not None:
                    alt_text, after_b = span
                    if after_b < n and text[after_b] == "(":
                        after_p = _read_paren_span(after_b)
                        if after_p is not None:
                            if alt_text.strip():
                                out.append(alt_text.strip())
                            i = after_p
                            continue

            # Link [text](url) or Cross-ref [text][ref] / [text][]
            if ch == "[":
                span = _read_bracket_span(i)
                if span is not None:
                    inner, after_b = span
                    if after_b < n and text[after_b] == "[":
                        ref_span = _read_bracket_span(after_b)
                        if ref_span is not None:
                            _, after_ref = ref_span
                            out.append(_strip_markdown_links_and_xrefs(inner))
                            i = after_ref
                            continue
                    elif after_b < n and text[after_b] == "(":
                        after_p = _read_paren_span(after_b)
                        if after_p is not None:
                            out.append(_strip_markdown_links_and_xrefs(inner))
                            i = after_p
                            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _clean_prose_segment(segment: str) -> str:
    """Clean mkdocstrings blocks, admonitions, tabs, HTML, macros, links, and entities."""
    segment = HTML_COMMENT_RE.sub("", segment)
    segment = MACRO_RE.sub("", segment)
    segment = ATTR_LIST_RE.sub("", segment)

    raw_lines = segment.splitlines()
    cleaned_lines: list[str] = []
    in_mkdocstrings = False

    i = 0
    while i < len(raw_lines):
        line = raw_lines[i]

        if FRONTMATTER_SINGLE_LINE_RE.match(line) or RENDER_OR_INCLUDE_YAML_RE.match(line):
            i += 1
            continue

        if MKDOCS_COLON_MACRO_RE.match(line) or OPTIONS_LINE_RE.match(line):
            in_mkdocstrings = True
            i += 1
            continue

        if in_mkdocstrings:
            if not line.strip():
                # Stay in mkdocstrings block only if next non-empty line is indented or 'options:'
                k = i + 1
                while k < len(raw_lines) and not raw_lines[k].strip():
                    k += 1
                if k < len(raw_lines) and (
                    raw_lines[k].startswith((" ", "\t")) or OPTIONS_LINE_RE.match(raw_lines[k])
                ):
                    i += 1
                    continue
                in_mkdocstrings = False
            elif line.startswith((" ", "\t")):
                i += 1
                continue
            else:
                in_mkdocstrings = False

        if ADMONITION_CLOSE_RE.match(line) or HR_LINE_RE.match(line):
            i += 1
            continue

        admon_match = ADMONITION_OPEN_RE.match(line)
        if admon_match:
            indent, kind, title = admon_match.groups()
            label = title.strip() if title else kind.strip().capitalize()
            cleaned_lines.append(f"{indent}{label}:")
            i += 1
            continue

        bang_admon = BANG_ADMONITION_RE.match(line)
        if bang_admon:
            indent, kind, title = bang_admon.groups()
            label = title.strip() if title else kind.strip().capitalize()
            cleaned_lines.append(f"{indent}{label}:")
            i += 1
            continue

        tab_match = TAB_RE.match(line)
        if tab_match:
            indent, label = tab_match.groups()
            cleaned_lines.append(f"{indent}{label.strip()}:")
            i += 1
            continue

        line = HTML_TAG_RE.sub("", line)
        line = CODE_ANNOTATION_TRAIL_RE.sub("", line)
        line = STANDALONE_ANNOTATION_RE.sub("", line)
        cleaned_lines.append(line)
        i += 1

    text = "\n".join(cleaned_lines)
    text = html.unescape(text).replace("\xa0", " ")
    text = _strip_markdown_links_and_xrefs(text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def clean_markdown(text: str, raw_dir: Path, keep_fenced_code_blocks: bool = True) -> str:
    """Strip front matter, resolve includes, and clean prose while preserving code formatting."""
    text = strip_yaml_frontmatter(text)
    text = resolve_includes(text, raw_dir)
    blocks = _split_fences(text)
    out: list[str] = []
    for is_fence, part in blocks:
        if is_fence:
            if keep_fenced_code_blocks:
                out.append(part)
        else:
            cleaned = _clean_prose_segment(part)
            if cleaned.strip():
                out.append(cleaned)
    joined = "\n\n".join(out)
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


def _real_content_word_count(text: str) -> int:
    """Count whitespace tokens with alphanumeric content, excluding fence markers."""
    count = 0
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            continue
        for tok in line.split():
            if ALNUM_WORD_RE.search(tok):
                count += 1
    return count


def _chunk_prose_words(text: str, max_words: int, overlap_words: int) -> list[str]:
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


def _is_toplevel_statement_start(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if line.startswith((" ", "\t")):
        return False
    if s[0] in (")", "]", "}", "."):
        return False
    if re.match(r"^(?:elif|else|except|finally)\b", s):
        return False
    return True


def _chunk_code_block_by_lines(fence_block: str, max_words: int, overlap_words: int) -> list[str]:
    """Split an oversized fenced code block at blank lines or top-level statements."""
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
        last_blank_boundary = -1
        last_stmt_boundary = -1

        while end < n:
            lw = _word_count(code_lines[end])
            if cur_words + lw > budget and end > start:
                break
            cur_words += lw
            end += 1
            if end < n:
                if not code_lines[end].strip():
                    last_blank_boundary = end + 1
                elif _is_toplevel_statement_start(code_lines[end]):
                    last_stmt_boundary = end

        if end < n:
            if last_blank_boundary > start:
                end = last_blank_boundary
            elif last_stmt_boundary > start:
                end = last_stmt_boundary

        slice_lines = list(code_lines[start:end])
        while slice_lines and not slice_lines[0].strip():
            slice_lines.pop(0)
        while slice_lines and not slice_lines[-1].strip():
            slice_lines.pop()

        if slice_lines:
            if len(slice_lines) == 1 and _word_count(slice_lines[0]) > budget:
                for sub in _chunk_prose_words(slice_lines[0], budget, min(overlap_words, budget // 2)):
                    chunks.append(f"{open_fence}\n{sub}\n{close_fence}")
            else:
                chunks.append(f"{open_fence}\n" + "\n".join(slice_lines) + f"\n{close_fence}")

        if end >= n:
            break

        ov_words = 0
        next_start = end
        while next_start > start + 1 and ov_words < overlap_words:
            cand = next_start - 1
            w = _word_count(code_lines[cand])
            if ov_words + w > overlap_words and next_start < end:
                break
            ov_words += w
            next_start = cand
        # Prefer starting the next overlap window at a clean blank-line or statement start if close
        while next_start < end and not code_lines[next_start].strip():
            next_start += 1
        start = next_start if next_start < end else end

    return chunks


def chunk_section(section_body: str, max_words: int, overlap_words: int) -> list[str]:
    """Chunk a section into <=max_words pieces, preserving code block formatting."""
    blocks = _split_fences(section_body)
    atomic_blocks: list[tuple[bool, str]] = []
    for is_code, part in blocks:
        if not part or not part.strip():
            continue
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
) -> tuple[list[str], int]:
    """Merge chunks under min_words into previous (preferred) or next chunk in same section."""
    if len(chunks) <= 1:
        return list(chunks), 0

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
    return result, merged_count


def build_near_dup_clusters(
    passages: list[dict[str, Any]], ngram_size: int = 5, threshold: float = 0.9
) -> tuple[dict[str, str], list[int]]:
    """Find connected components of passages with word n-gram Jaccard >= threshold."""
    shingles: list[set[tuple[str, ...]]] = []
    inv: dict[tuple[str, ...], list[int]] = defaultdict(list)

    for idx, p in enumerate(passages):
        words = p["text"].split()
        s = (
            {tuple(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)}
            if len(words) >= ngram_size
            else set()
        )
        shingles.append(s)
        for gram in s:
            inv[gram].append(idx)

    adj: dict[int, set[int]] = defaultdict(set)
    checked: set[tuple[int, int]] = set()
    for idxs in inv.values():
        if len(idxs) < 2:
            continue
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                i, j = idxs[a], idxs[b]
                if i > j:
                    i, j = j, i
                if (i, j) in checked:
                    continue
                checked.add((i, j))
                s1, s2 = shingles[i], shingles[j]
                if not s1 or not s2:
                    continue
                inter = len(s1 & s2)
                if inter / (len(s1) + len(s2) - inter) >= threshold:
                    adj[i].add(j)
                    adj[j].add(i)

    visited: set[int] = set()
    components: list[list[int]] = []
    for start in sorted(adj):
        if start in visited:
            continue
        comp: list[int] = []
        queue = deque([start])
        visited.add(start)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        if len(comp) >= 2:
            components.append(sorted(comp))

    components.sort(key=lambda c: (-len(c), passages[c[0]]["id"]))
    dup_clusters: dict[str, str] = {}
    cluster_sizes: list[int] = []
    for cid_num, comp in enumerate(components):
        cid = f"dup_{cid_num:03d}"
        cluster_sizes.append(len(comp))
        for idx in comp:
            dup_clusters[passages[idx]["id"]] = cid

    return dup_clusters, cluster_sizes


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def build_corpus(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    """Process all configured sources into passages and near-duplicate clusters."""
    chunk_cfg = config["chunking"]
    dedup_cfg = config.get("dedup", {})

    max_words = int(chunk_cfg["max_words"])
    overlap_words = int(chunk_cfg["overlap_words"])
    keep_fences = bool(chunk_cfg.get("keep_fenced_code_blocks", True))
    drop_empty_pages = bool(chunk_cfg.get("drop_empty_pages", True))

    passages: list[dict[str, Any]] = []
    per_source_chunks: dict[str, int] = defaultdict(int)
    per_source_short: dict[str, int] = defaultdict(int)
    per_source_pages: dict[str, int] = defaultdict(int)
    merged_small_count = 0
    dropped_under_3_words = 0

    for src in config["sources"]:
        source_name = src["name"]
        raw_dir = Path(src["raw_dir"])
        docs_dir = Path(src["docs_dir"])
        commit_hash = src["commit_hash"]
        exclude_dirs = set(src.get("exclude_dirs", []))
        exclude_files = set(src.get("exclude_files", []))

        for md_path in sorted(docs_dir.rglob("*.md")):
            rel_doc = md_path.relative_to(docs_dir).as_posix()
            rel_parts = Path(rel_doc).parts
            if rel_parts[0] in exclude_dirs or rel_doc in exclude_files:
                continue

            page_key = rel_doc[:-3] if rel_doc.endswith(".md") else rel_doc
            source_path = md_path.relative_to(raw_dir).as_posix()
            fallback_title = Path(page_key).name.replace("-", " ").replace("_", " ").title()

            raw_text = md_path.read_text(encoding="utf-8", errors="replace")
            cleaned = clean_markdown(raw_text, raw_dir=raw_dir, keep_fenced_code_blocks=keep_fences)
            if not cleaned.strip() and drop_empty_pages:
                continue

            sections = split_by_headings(cleaned, fallback_page_title=fallback_title)
            if not sections and drop_empty_pages:
                continue

            page_chunk_idx = 0
            for section_title, section_body in sections:
                raw_chunks = chunk_section(section_body, max_words=max_words, overlap_words=overlap_words)
                if not raw_chunks:
                    continue
                merged_chunks, merged_here = merge_small_chunks(
                    raw_chunks, min_words=20, max_words=max_words
                )
                merged_small_count += merged_here

                for chunk_text in merged_chunks:
                    if _real_content_word_count(chunk_text) < 3:
                        dropped_under_3_words += 1
                        continue
                    wc = _word_count(chunk_text)
                    is_short = wc < 20
                    passages.append(
                        {
                            "id": f"{source_name}/{page_key}::{page_chunk_idx}",
                            "source": source_name,
                            "title": section_title,
                            "text": chunk_text,
                            "source_path": source_path,
                            "commit_hash": commit_hash,
                            "short": is_short,
                            "in_cluster": False,
                        }
                    )
                    per_source_chunks[source_name] += 1
                    if is_short:
                        per_source_short[source_name] += 1
                    page_chunk_idx += 1

            if page_chunk_idx > 0:
                per_source_pages[source_name] += 1

    dup_clusters, cluster_sizes = build_near_dup_clusters(
        passages,
        ngram_size=int(dedup_cfg.get("ngram_size", 5)),
        threshold=float(dedup_cfg.get("similarity_threshold", 0.9)),
    )
    for p in passages:
        p["in_cluster"] = p["id"] in dup_clusters

    word_counts = sorted(_word_count(p["text"]) for p in passages)
    stats = {
        "total_chunks": len(passages),
        "per_source_pages": dict(per_source_pages),
        "per_source_chunks": dict(per_source_chunks),
        "per_source_short_under_20": dict(per_source_short),
        "merged_small_chunks": merged_small_count,
        "dropped_under_3_words": dropped_under_3_words,
        "p10": _percentile(word_counts, 10),
        "p50": _percentile(word_counts, 50),
        "p90": _percentile(word_counts, 90),
        "p99": _percentile(word_counts, 99),
        "cluster_count": len(cluster_sizes),
        "clustered_passages": len(dup_clusters),
        "largest_10_cluster_sizes": cluster_sizes[:10],
    }
    return passages, dup_clusters, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare multi-source VeriRAG corpus.")
    parser.add_argument("--config", default="configs/chunking.yaml", help="Path to chunking YAML config.")
    parser.add_argument("--report-samples", action="store_true", help="Print full verification report.")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    passages, dup_clusters, stats = build_corpus(config)

    corpus_path = Path(config["output"]["corpus_path"])
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    with corpus_path.open("w", encoding="utf-8") as f:
        for passage in passages:
            f.write(json.dumps(passage, ensure_ascii=False) + "\n")

    clusters_path = Path(config["output"]["dup_clusters_path"])
    clusters_path.parent.mkdir(parents=True, exist_ok=True)
    clusters_path.write_text(json.dumps(dup_clusters, indent=2) + "\n", encoding="utf-8")

    sha256 = hashlib.sha256(corpus_path.read_bytes()).hexdigest()

    print("=== Corpus Stats ===")
    for k, v in stats.items():
        print(f"{k}: {v}")
    print(f"corpus_sha256: {sha256}")

    if args.report_samples:
        by_size = sorted(passages, key=lambda p: (_word_count(p["text"]), p["id"]))
        print("\n=== 10 Smallest Chunks ===")
        for idx, p in enumerate(by_size[:10], 1):
            print(f"\n--- Smallest {idx} | id={p['id']} | words={_word_count(p['text'])} ---")
            print(f"title: {p['title']}")
            print(p["text"])

        rng = random.Random(int(config.get("seed", 42)))
        code_passages = [p for p in passages if "```" in p["text"]]
        prose_passages = [p for p in passages if "```" not in p["text"]]

        print(f"\n=== 10 Random Code Chunks (pool={len(code_passages)}, seed={config.get('seed', 42)}) ===")
        for idx, p in enumerate(rng.sample(code_passages, min(10, len(code_passages))), 1):
            print(f"\n--- Code {idx} | id={p['id']} | words={_word_count(p['text'])} ---")
            print(f"title: {p['title']}")
            print(p["text"])

        print(f"\n=== 10 Random Prose Chunks (pool={len(prose_passages)}, seed={config.get('seed', 42)}) ===")
        for idx, p in enumerate(rng.sample(prose_passages, min(10, len(prose_passages))), 1):
            print(f"\n--- Prose {idx} | id={p['id']} | words={_word_count(p['text'])} ---")
            print(f"title: {p['title']}")
            print(p["text"])


if __name__ == "__main__":
    main()
