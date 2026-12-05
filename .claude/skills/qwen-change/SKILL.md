---
name: qwen-change
description: Use before and after any change to the Qwen prompt (extraction/branch_b/local_llm.py), the candidate generator, the claim validator, schemas, or anything else that changes what extract_article() produces.
---

# Changing the extraction (Qwen prompt, candidates, validator)

## Before
- Explain to the author in plain English what will change and why, and which file and lines. One small change at a time. Flag any decision that is his.
- Evidence for the change must come from train or dev articles, never test.

## While changing
- Keep the design rules: the LLM never converts numbers or invents IDs; Python does lakh/crore and ranges; never sum claims; keep conflicting reports; no fabricated confidence.
- Ollama call shape stays: `think=False` top-level, temperature 0, `num_gpu 0`, batches of 6, raise on a failed batch.
- Prompt examples: only from train-split articles; note which article each came from.

## Version bump (every change that alters output)
In `extraction_service.py`: bump `EXTRACTION_VERSION` (bN -> bN+1) for any pipeline/validator change, and `PROMPT_VERSION` (pN -> pN+1) for any prompt change. Add a one-line comment saying what changed.

## Tests
- Add or update a unit test in `tests/` for the new behaviour (FakeBackend / stand-in client, no real Qwen, no Atlas).
- Run: `venv\Scripts\python -m pytest tests -q` (always pass `tests`). All must pass; report the count.
- Optionally a real check on 1-3 train articles with real Qwen.

## Documentation
- CLAUDE.md section 6 (a dated line: version, what changed, why) and the test count in section 3.
- docs/runbook.md if a command or file format changed.
- Memory: work-plan-and-progress.md.

## Then
Measure on dev with a new `--name` (accuracy-check skill). Give the author one short commit command (commit-command skill).
