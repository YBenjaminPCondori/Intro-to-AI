# MLAAD MFCC model variants

This project implements binary audio deepfake detection:

- `0 = bona_fide`
- `1 = synthetic/deepfake`

The MLP workflow has been refactored into a staged TensorFlow/Keras experiment sequence. The MLP data-preparation notebook owns corrected metadata parsing, dataset audit, the final frozen split, MFCC extraction, the single MLP feature cache, train-only scaling, and training-only class weights.

## MLP execution order

1. `Model Variants/Neural Networks/MLP/00_MLP_Data_Preparation.ipynb`
2. `Model Variants/Neural Networks/MLP/01_MLP_Baseline.ipynb`
3. `Model Variants/Neural Networks/MLP/02_MLP_Activation_Trial.ipynb`
4. `Model Variants/Neural Networks/MLP/03_MLP_Optimizer_Trial.ipynb`
5. `Model Variants/Neural Networks/MLP/04_MLP_Dropout_Regularisation_Trial.ipynb`
6. `Model Variants/Neural Networks/MLP/05_MLP_Architecture_Trial.ipynb`
7. `Model Variants/Neural Networks/MLP/06_MLP_LearningRate_BatchSize_Trial.ipynb`
8. `Model Variants/Neural Networks/MLP/07_MLP_Controlled_Trial_Comparison.ipynb`
9. `Model Variants/Neural Networks/MLP/08_MLP_Random_Search.ipynb`
10. `Model Variants/Neural Networks/MLP/09_MLP_Genetic_Algorithm.ipynb`
11. `Model Variants/Neural Networks/MLP/10_MLP_HPO_Comparison.ipynb`
12. `Model Variants/Neural Networks/MLP/11_MLP_Final_Selected_Model.ipynb`

## MLP artifact layout

- Cache: `outputs/mlp/cache/`
- Final split manifests: `outputs/mlp/manifests/`
- Configs and selected hyperparameters: `outputs/mlp/configs/`
- Trial tables: `outputs/mlp/tables/`
- Training histories: `outputs/mlp/histories/`
- Metrics: `outputs/mlp/metrics/`
- Figures: `outputs/mlp/figures/`
- Models: `outputs/mlp/models/`
- Archived pilot notebooks: `outputs/mlp/pilot_legacy/`

## Method policy

- MLP features are `40` MFCC coefficient means plus `40` standard deviations, giving an `80-D` vector.
- `StandardScaler` is fitted on training features only.
- Class weights are calculated from `y_train` only.
- Controlled trials vary one factor at a time and use validation macro-F1 as the primary selection metric.
- Random Search and Genetic Algorithm use the same evidence-informed domain and the same `40` unique-evaluation budget.
- Multi-seed confirmation uses `[42, 123, 2026]`.
- Only `11_MLP_Final_Selected_Model.ipynb` may compute held-out test performance.
- Refactor notebooks contain placeholders instead of fabricated results until the real runs are executed.

## Analysis notebooks

Within `Model Variants/Analysis/`:

- `MLAAD_Scan_MFCC_Analysis_cache.ipynb`, `Dataset_Sample_Rate.ipynb`, `Dataset_Bandwidth_Audit.ipynb`, `Feature_Analysis_PCA_MFCC.ipynb`, `Feature_Importance_MFCC.ipynb` — existing dataset and feature audits.
- `Confounding_Variable_Analysis.ipynb` — associates the binary label with candidate confounders (native sample rate, duration, language, TTS generator, source, file size, channels) on the frozen training split using Fisher/chi-square, Cramér's V, mutual and conditional mutual information, correlation/rank/KS tests and bootstrap CIs, with Benjamini-Hochberg correction and explicit perfect-separator flags. Outputs: `outputs/analysis/confounding/`.
- `Stratified_Subgroup_Evaluation.ipynb` — evaluates existing trained models (frozen weights, cached features) on the identical frozen validation recordings across language/TTS-generator/duration/sample-rate subgroups with Wilson CIs, detection-only metrics for single-class subgroups, and a Simpson's-paradox investigation (marginal vs CMH-conditional association; aggregate vs subgroup model rankings). Outputs: `outputs/analysis/stratified_evaluation/`.
- `Counterfactual_Sensitivity_Analysis.ipynb` — applies individual waveform interventions (amplitude, loudness, silence trim, noise, duration crop, optional MP3 compression) to validation clips, re-extracts features with each model's original pipeline and fitted normalisation, and reports paired probability deltas, flip rates (McNemar), macro-F1/recall deltas, paired effect sizes and distribution-shift flags. Bandwidth-matched testing is documented as out of scope. Outputs: `outputs/analysis/counterfactual_sensitivity/`.

Guardrails: no retraining or fine-tuning, no changes to frozen partitions, caches or model artifacts, no new preprocessing fits from validation/test data, training split for exploratory statistics, validation split for evaluation and sensitivity, no held-out test scoring, and missing artifacts are reported as pending rather than fabricated.

## RNN execution order

Run within `Model Variants/Recurrent Neural Networks/`:

1. `RNN_Data_Preparation.ipynb`
2. `RNN_Baseline.ipynb`
3. `RNN_Recurrent_Units_Trial.ipynb`
4. `RNN_Dense_Units_Trial.ipynb`
5. `RNN_Dropout_Regularisation_Trial.ipynb`
6. `RNN_Layer_Architecture_Trial.ipynb`
7. `RNN_LearningRate_BatchSize_Trial.ipynb`
8. `RNN_Controlled_Trial_Comparison.ipynb`
9. `RNN_Random_Search.ipynb`
10. `RNN_Genetic_Algorithm_HPO.ipynb`
11. `RNN_Final_Selected_Model.ipynb`

## BiLSTM execution order

Run within `Model Variants/Long Short Term Memory/` with the same eleven stages and `BiLSTM_` prefixes. `BiLSTM_Data_Preparation.ipynb` reuses the frozen CNN manifests, so both recurrent models and the CNN evaluate identical recordings.

## Recurrent artifact layout

- Frozen split manifests: `outputs/<model>/manifests/`
- MFCC sequence cache: `outputs/<model>/cache/<cache_id>/`
- Preparation summary: `outputs/<model>/configs/preparation_summary.json`
- Per-experiment artifacts: `outputs/<model>/runs/<run_id>/{tables,configs,histories,metrics,figures,models}/`

The run id fingerprints the cache id and the training protocol, so a changed protocol starts a new run directory and earlier runs are preserved untouched. Controlled trials write `NN_*_results.csv` tables and `NN_selected_config.json` handoffs; notebook 07 adds `07_controlled_comparison.csv` and `07_screened_hpo_search_space.json`; notebook 08 writes `08_random_search_trials.csv` with `08_random_search_best.json`; notebook 09 writes `09_genetic_algorithm_trials.csv`, `09_genetic_algorithm_generations.csv`, `09_hpo_comparison.csv` and `09_genetic_algorithm_best.json`; notebook 10 writes `10_final_candidate_comparison.csv` and `10_final_selected_config.json`. Trial CSVs are appended after every evaluation, so rerunning a notebook resumes an interrupted search without retraining completed configurations.

## Recurrent method policy

- Both pipelines consume the same `(clips, frames, coefficients)` MFCC cache layout and the same frozen splits as the CNN.
- The RNN pipeline stays on SimpleRNN layers; the BiLSTM pipeline on bidirectional LSTM layers with half the units per direction.
- Controlled stages vary one factor at a time (recurrent units, dense units, dropout/recurrent dropout/L2, layer stack, learning rate then batch size) and select on validation macro-F1, breaking ties on validation loss and then smaller capacity.
- `recurrent_dropout > 0` disables cuDNN-accelerated recurrent kernels; the dropout notebook records the runtime cost per candidate.
- Random search and the genetic algorithm share the screened search space, validation macro-F1 fitness and a `40` unique-evaluation budget; duplicate configurations are never retrained, and wall-clock search time is recorded separately from training time.
- Only `*_Final_Selected_Model.ipynb` may compute held-out test performance, and only after enabling `RUN_FINAL_TEST_EVALUATION`; selection compares baseline, controlled, random-search and genetic-algorithm candidates on validation evidence only.
