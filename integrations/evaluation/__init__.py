"""Evaluation tools: fidelity, accuracy, performance, efficiency and stability records.

Every tool writes JSON lines `{metric, tags, value}` under `furiosa_opt.<axis>.<name>`, the record
`.github/actions/metrics/collect` gathers and `.github/actions/metrics/publish` sends; see
`docs/design/evaluation.md`. The record, power, serving, accuracy and change-point modules use
the standard library alone, so the report jobs run them without the device stack.
"""
