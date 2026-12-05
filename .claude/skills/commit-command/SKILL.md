---
name: commit-command
description: Use when the author asks for a commit command, or asks what to commit, push or gitignore in this repo.
---

# Giving the author a commit command

The author commits and pushes himself. Claude never runs `git commit` or `git push` unless explicitly asked.

## Steps
1. Run `git status --short` and `git diff --stat` and look at every changed or new file.
2. Leave out:
   - `.env`, credentials, `.claude/settings.local.json`, anything with secrets;
   - files a background run is still writing (e.g. a `data/eval/*_qwen.json` in progress);
   - models, `articles/`, `logs/`, `venv/`, scratch files.
   Say in one line what was left out and why.
3. If on `main`, stop and tell him first (work goes on `hybrid-local-llm`; never merge into main before end-to-end testing).
4. Give ONE combined PowerShell block, files named explicitly (no `git add .` / `-A`):
```powershell
git add <file1> <file2>
git commit -m "<short message, under ~60 chars>" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```
5. Message: short, plain, present tense ("Add dev accuracy results (b5/p5)"). Mention versions (bX/pX) when the extraction changed.
6. If he asks about gitignore: results in `data/eval/` and code/docs/tests are committed; large or private files are not.
