Post-training analysis — execution order
Begin after verifying the required pre-training analysis outputs and confirming that the trained model artifacts and frozen evaluation splits are available.
Order	Notebook	Action
1	Model Evaluation Analysis	Run
2	Feature Importance MFCC	Verify and reuse completed results
3	Stratified Subgroup Evaluation	Run
4	Counterfactual Sensitivity Analysis	Run


If Confounding Variable Analysis contains model-dependent sections, run them after Model Evaluation Analysis and before Stratified Subgroup Evaluation or Counterfactual Sensitivity Analysis, subject to dependencies.
Cross-stage checkpoint
Run the remaining Reproducibility Audit checks after post-training analysis to verify model artifacts, configurations, evaluation outputs and experimental provenance.
Execution constraints
- Reuse existing Feature Importance MFCC results only if the model, split and methodology match the intended comparison; rerun for any additional models where required.
- Use the saved models and the corresponding preprocessing statistics and frozen splits.
- Keep the held-out test set separate from model selection and tuning. Record any retrospective exploratory analysis as such.
- Do not retrain or overwrite existing models or caches as part of this workflow. Flag any findings that require a separate controlled retraining experiment.
- Order is provisional until actual notebook dependencies and required artifacts have been inspected.