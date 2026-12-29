# Verification report

Local verification on macOS, 29 December 2026. Runtime: Python 3.14.6, pandas 3.0.3, scikit-learn 1.9.0, matplotlib 3.11.0 and pytest 9.0.3.

| Check | Result |
|---|---|
| Timestamp matching and data cleaning | Passed |
| Drive split, feature isolation and model pipeline | Passed |
| Alert metrics and validation cutoff selection | Passed |
| Complete pytest suite | 46 passed |
| Notebook execution | All 9 code cells executed without errors |
| Real-data regression | 16 source drives, 10,508 eligible points, fixed threshold and reproduced comparison |
| Dashboard | Comparison chart inspected. All 39 slider positions and reset checked with a simulated page in JavaScriptCore |

The updated page has not been tested end to end in a browser. Hosted Colab and GitHub Actions were not run.

## Reproduction

```bash
python -m pytest -q
python verify_experiment.py
```

The synthetic-data tests require no source archive. The real-data verification uses the original archive and confirms the selected cutoff, eligible point counts and test metrics.
