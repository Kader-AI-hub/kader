---
name: tech-doc-structure
description: The document structure and Markdown conventions the docs-writer must follow when creating or updating technical documentation (README, how-to guides, API reference, concept pages). Use whenever producing, restructuring or reviewing docs for a codebase.
---

# Technical Documentation Structure

The structure every document written by the docs-writer must follow.

## Document types

| Type | Purpose | Length |
| ---- | ------- | ------ |
| **README** | Landing page: what it is, why, install, quick start, links | short |
| **How-to guide** | Goal-oriented task, numbered steps, expected output | medium |
| **Reference** | Exhaustive and precise: parameters, defaults, return values | any |
| **Concept** | Why it exists, how it fits together, trade-offs | medium |

Pick the type from the request: "how do I…" → how-to; "what are the options /
parameters" → reference; "why / when should I use" → concept; a project root →
README.

## Standard section order

1. **Title** — exactly one H1, sentence case, no trailing punctuation.
2. **Purpose** — one sentence saying what this document describes and for whom.
3. **Prerequisites** — only when non-obvious (versions, keys, setup).
4. **Quick start** — the smallest example that actually runs, copy-pasteable.
5. **Body** — one idea per H2, H3 for sub-points, never skipping levels.
6. **Parameters / options** — a table when there are three or more fields.
7. **Examples** — 2–4, ordered simple → advanced, each runnable as written.
8. **Errors & troubleshooting** — the failures a reader will actually hit.
9. **See also** — relative links to related documents.

## Markdown rules

- One H1 per file; headings never skip a level (no H1 → H3).
- Code fences always carry a language: ` ```python `, ` ```bash `, ` ```json `.
- Three or more parallel fields → table; one or two → bullet list.
- Backticks for identifiers, file paths, commands and values (`edit_file`,
  `~/.kader/settings.json`, `--verbose`).
- Relative links inside the repository; no bare URLs when a path exists.
- One blank line between blocks; wrap prose at ~100 characters.
- Prefer tables for defaults, types and units — never bury them in prose.

## Writing rules

- Present tense, active voice; instructions use the imperative ("Run…",
  "Set…", "Call…").
- State defaults and units explicitly (`timeout: 30s`, default `false`).
- Read the code before writing: never invent behaviour, defaults or flags.
  Anything unverified is marked `TODO:` rather than guessed.
- Most common case first, advanced options after it.
- Keep the codebase's own terminology (same word for the same concept).

## Update checklist

Before returning an updated document:

- [ ] The purpose sentence matches what the code does now.
- [ ] Every example still runs against the current code.
- [ ] Tables list defaults, types and units.
- [ ] No stale references: renamed files, removed flags, old defaults.
- [ ] Terminology matches the surrounding documentation.
- [ ] Nothing was invented — only claims backed by the files that were read.
