---
name: accuracy-check
description: Use whenever measuring, comparing or reporting the accuracy of XLM-R, Qwen or the hybrid on annotated articles (score_extraction.py, dev.spacy, test.spacy, data/eval/), or when a prompt/checker change needs to be evaluated.
---

# Accuracy check (score_extraction.py)

## Hard rules
- Develop and tune ONLY on dev: `--gold data/annotations/dev.spacy --name flood_dev...`.
- Run the test set (`data/annotations/test.spacy`) ONCE per chosen method, after the choice is made on dev. Never change prompts, rules or examples because of test results. Never take prompt examples from dev or test articles; only from train.
- Claude never annotates or judges the reference itself (circular). Gaps in the annotations are fixed only by the author (blind yes/no sheet, both models mixed, model names in a separate key file).

## Commands (PowerShell, project root, venv)
```
venv\Scripts\python score_extraction.py run   --gold data/annotations/dev.spacy --name flood_dev_<ver>   # slow: ~4 h for 41 articles, resumable
venv\Scripts\python score_extraction.py score --gold data/annotations/dev.spacy --name flood_dev_<ver>
```
- The Qwen cache refuses a version mismatch: after a change of EXTRACTION_VERSION / PROMPT_VERSION use a new `--name` (e.g. `flood_dev_b6`). Do not delete old caches; they are results.
- Run long jobs in the background; check progress by counting articles in `data/eval/<name>_qwen.json` (stdout is buffered).
- Trial first with `--limit 3` after any code change to the scorer or pipeline.
- The PC must stay awake; Qwen is local (no tokens).

## Reporting (always include)
- Table: per class P/R/F1 with support, micro and macro, for XLM-R, XLM-R + Qwen, hybrid.
- Which split (dev = preliminary, test = final), the versions (bX/pX, qwen3:8b), how many articles were partial.
- Caveats: XLM-R learned the annotator's style from 193 train articles and dev was used for its model selection; random split (same floods in train and test); unannotated real impacts count as "wrong" until the author's check corrects them.
- Look at the errors CSV before explaining a score: split "wrong" into wrong class vs not annotated, and cue sentences vs numbers. Quote real examples.
- Never claim an improvement without a held-out comparison. Short answer first, then details.

## After a run
Update the memory file work-plan-and-progress.md with the numbers, and give the author one short commit command for the new `data/eval/` files (see the commit-command skill).
