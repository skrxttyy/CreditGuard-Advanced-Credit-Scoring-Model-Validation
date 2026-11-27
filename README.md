# CreditGuard

Chronological credit-risk baseline comparison with held-out probability calibration and reliability bins.

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m creditguard
python -m unittest discover -s tests -v
```

`--data path.json` accepts the schema in `examples/input.json`.
`--output path.json` sets the report location (default: `results/report.json`).
Source: `creditguard/core.py`; checks: `tests/`; inputs: `examples/`.

Uses synthetic ordered rows by default; custom rows contain `time`, `features`, `label`. Calibration has its own partition. No repeated-borrower grouping, fairness assessment, regulatory validation, or real lending suitability claim.

The checked-in report is an executed demonstration, not a real-world benchmark.
Seed: 42 where randomness is used. Python 3.12.
