# Pre-training analysis — execution order

| Order | Notebook | Action |
|---:|---|---|
| 1 | Dataset Integrity Analysis | Run |
| 2 | MLAAD Scan MFCC Analysis | Verify and reuse completed cache/results |
| 3 | Dataset Sample Rate | Verify and reuse completed results |
| 4 | Feature Analysis PCA MFCC | Verify and reuse completed results |
| 5 | Dataset Feature Confounding Analysis | Run |
| 6 | Confounding Variable Analysis | Run dataset-level sections only |

## Cross-stage checkpoint

Run the applicable pre-training checks in `Reproducibility Audit` to verify dataset identity, frozen splits, configurations and preprocessing provenance before proceeding to post-training analysis. If the audit is not designed for partial execution, run it after the required artifacts exist.

## Execution constraints

- Do not rerun completed notebooks unless outputs are missing, incompatible or the methodology changed.
- Verify that `MLAAD Scan MFCC Analysis` is equivalent to the completed `MLAAD Scan MFCC Analysis cache` notebook.
- Preserve existing frozen splits, feature caches and trained models.
- These analyses can be performed retrospectively; record that they occurred after training. Investigate any material leakage or confounding before drawing conclusions.
- Order is provisional until actual notebook dependencies and required artifacts have been inspected. If Confounding Variable Analysis loads trained models, defer those sections to post-training.
