# Contributing to DGPT

## Ground rules

1. **Label every claim.** Use [Verified], [Finding], [Proposal], [Estimate], [Hypothesis] or [Open]. A design choice is never written as a fact.
2. **Cite primary sources** (paper, official config, model card, official repository). Record the URL, publication date and access date in `references/bibliography.md`. If a source could not be opened, say so.
3. **Numbers come from the calculator.** Parameter counts, FLOPs, memory and budgets are produced by `research/calculations/dgpt_calc.py` from `configs/`. Change the config, rerun, then update documents. Never hand-edit a number in a document without rerunning.
4. **Decisions are recorded.** Any architecture or training decision gets an entry in `docs/01_project_foundation/DGPT_DECISION_LOG.md` using `templates/decision_record_template.md`.
5. **Experiments are pre-registered.** Copy `templates/experiment_template.md` before running; fill in hypothesis, success and failure criteria first. Failed and diverged runs are recorded too.
6. **Never commit** datasets, checkpoints, weights, tokens or credentials (`.gitignore` enforces most of this; `scripts/validation/check_secrets.py` checks the rest).

## Before opening a pull request

```bash
python research/calculations/dgpt_calc.py --selftest
python scripts/validation/run_all_checks.py
```

Both must pass. Update `CHANGELOG.md`.

## Document structure

Technical documents follow: Purpose · Scope · Research basis · Technical explanation · Design recommendations · Alternatives considered · Risks and limitations · Open questions · References. Sections that do not apply may be omitted. Diagrams use Mermaid fenced blocks.

## Phase gates

No phase starts until the previous gate in `docs/01_project_foundation/DGPT_ROADMAP.md` passes and is approved by the project owner.
