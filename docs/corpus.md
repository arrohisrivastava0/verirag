# Corpus Provenance

- **Repository URL:** `https://github.com/tiangolo/fastapi`
- **Pinned Release Tag:** `0.168.3`
- **Commit Hash:** `be154114d8e42cb8700f6da5e674581ee45acca0`
- **Licence:** MIT License (full text copied to `data/raw/LICENSE`)
- **Date Downloaded:** `2026-12-20`
- **Corpus SHA-256 (`data/corpus.jsonl`):** `76776de851d0ecccf92a3cb23ea2823901f3b19378715837a1717ec68aa27715`

## Include / Exclude Rules

- **Included:**
  - `LICENSE` -> `data/raw/LICENSE`
  - `docs/en/docs/**/*.md` (158 English Markdown pages) -> `data/raw/docs/en/docs/`
  - `docs_src/**` files referenced by `{!...!}` or `{* ... *}` include directives in the included English Markdown pages (304 files) -> `data/raw/docs_src/`
- **Excluded:**
  - `docs/en/docs/release-notes.md`
  - All non-English translations (`docs/*/docs/` where language != `en`)
  - All non-Markdown assets under `docs/en/docs/` (images, CSS, JS, etc.)
  - Unreferenced `docs_src/` files
