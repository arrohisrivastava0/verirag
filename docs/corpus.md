# Corpus Provenance

- **Date Downloaded:** `2026-12-20`
- **Corpus SHA-256 (`data/corpus.jsonl`):** `264eec8c9d02aa653c1b2d3ba2848ada6b16ae032ae7b9bda68321c78fca6f5d`

## Source 1: FastAPI English Documentation

- **Repository URL:** `https://github.com/tiangolo/fastapi`
- **Pinned Release Tag:** `0.168.3`
- **Commit Hash:** `be154114d8e42cb8700f6da5e674581ee45acca0`
- **Licence:** MIT License (full text copied to `data/raw/LICENSE`)

### Include / Exclude Rules
- **Included:**
  - `LICENSE` -> `data/raw/LICENSE`
  - `docs/en/docs/**/*.md` (excluding excluded pages/dirs below; 121 active pages)
  - Referenced `docs_src/**` files included via `{!...!}` or `{* ... *}` directives -> `data/raw/docs_src/`
- **Excluded:**
  - `reference/**` (API reference stubs)
  - Non-technical / meta / fixture pages: `_llm-test.md`, `fastapi-people.md`, `help-fastapi.md`, `external-links.md`, `management.md`, `translations.md`, `contributing.md`, `about/index.md`, `agent-banner.md`, `learn/index.md`, `newsletter.md`, `resources/index.md`, `translation-banner.md`, `release-notes.md`
  - All non-English translations (`docs/*/docs/` where language != `en`) and non-Markdown assets

## Source 2: Pydantic Documentation

- **Repository URL:** `https://github.com/pydantic/pydantic`
- **Pinned Release Tag:** `v2.14.4`
- **Commit Hash:** `1642a816171707dd8c58da6fff8061a59348402c`
- **Licence:** MIT License (full text copied to `data/raw/pydantic/LICENSE`)

### Include / Exclude Rules
- **Included:**
  - `LICENSE` -> `data/raw/pydantic/LICENSE`
  - `docs/**/*.md` prose documentation pages (38 pages across root, `concepts/`, `errors/`, `examples/`, `internals/`)
- **Excluded:**
  - `api/**` (API reference pages)
  - `integrations/**` (third-party integration pages)
  - `contributing.md`, `pydantic_people.md`, `help_with_pydantic.md`, `enterprise-support.md`, `changelog.md`, `release-notes.md`
