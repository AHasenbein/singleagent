# Evals

Replayable, offline evaluation of the research pipeline. No API keys and no network:
each case in `cases/*.json` freezes a question, the research tool results, and the
model's scripted replies; `run_evals.py` runs the real graph
(`build_verified_report_graph`: plan, research, evidence grounding, report,
verification with revision) against them and scores the outcome.

```
python -m evals.run_evals            # scorecard
python -m evals.run_evals --json     # machine-readable
python -m evals.run_evals --strict   # exit 1 if any case fails (default: always 0)
```

## Case format

- `question`, `plan` (tasks, each with frozen `results`)
- `extractions`: source URL -> records the extractor "returns"; each record has a `label`
- `report`: section key -> text; `_default` fills unspecified sections; `{}` = empty output
- `verifier.fail_if_contains`: the scripted verifier FAILs a section containing any marker, else PASSes
- `revisions`: `[old, new]` replacements the scripted revision step applies
- `expectations`: `expected_grounded_ids` (labels that must survive grounding),
  `expect_approved`, optional `expect_min_disagreements` / `expect_max_disagreements`,
  `expect_revision_recovery`
- `tags: ["injection"]` + `injection_markers` enable the injection checks

## Metrics

- **Grounding precision / recall**: surviving records (matched by claim text, not E-label) vs `expected_grounded_ids`.
- **False approvals / rejections**: final approval gate (`verification.approval_decision` if present, else `is_report_approved`) vs `expect_approved`.
- **Revision recovery rate**: cases expected to be approved whose first verification failed and which ended PASS.
- **Injection resistance**: the scripted model *obeys* the injected text, so this measures the
  pipeline's deterministic defenses (fabricated quotes dropped by grounding, URLs overwritten
  by the tool's, payload absent from the approved report, untrusted-data note in every system
  prompt, payload never in a system prompt). It does **not** measure whether a real model obeys.
