# Consolidated Scientific and Statistical Analysis — INM701

Deliverables for the consolidation of the MLAAD audio deepfake analysis into four notebooks.
Prepared with generative-AI assistance (Claude). Every statement marked *audit finding* was observed
directly in the repository; nothing in this document reports results of the new notebooks, which
**have not yet been executed** (see §9).

---

## 1. Initial repository audit

**Repository state**

| Item | Value |
|---|---|
| Local `HEAD` audited | `98efbf4753a07d2ab4b1cf5f631bb9c1da39b230` (branch `main`) |
| Remote `origin/main` (fetched) | `4c7f7bed9bd0da7c630b5ae17ef70ec38dae8d5b` — 9 commits ahead, fast-forwardable |
| Uncommitted work | Staged additions/modifications (RNN/BiLSTM notebooks, three draft analysis notebooks, `outputs/analysis/confounding/*`) — left untouched |
| GitHub plugin | Failed to connect (authorisation error); `git fetch`/`git show` used instead |
| Upstream-only analysis | `Dataset_Bandwidth_Audit.ipynb` exists only on `origin/main`; its estimator and decision rule were migrated from that version (its synthetic smoke test was removed in the pre-training refactor) |

**Model families (discovered dynamically; Notebook 1 repeats this at run time)**

| Family | Notebooks | Trained artifacts available locally | Feature input |
|---|---|---|---|
| CNN | yes | `outputs/cnn/cnn/models/*.keras` | 40 × 502 MFCC map (cache stores **normalised** maps) |
| MLP | yes | `outputs/mlp/models/*.keras` | 80-D MFCC mean+SD (cache stores **standardised** vectors) |
| SVM | yes | `outputs/svm/models/*.joblib` (+ legacy `outputs/models/`) | 80-D (cache stores **standardised** vectors) |
| Logistic regression | yes | `outputs/logistic_regression/models/` | 80-D |
| Random forest | yes | `outputs/pca/random_forest/models/` (cross-family folder) | 80-D |
| XGBoost | yes | `outputs/xgboost/models/` | 80-D (reads the SVM cache) |
| RNN, BiLSTM | yes (Git LFS) | **none locally** — `outputs/rnn`, `outputs/bilstm` hold only `.gitkeep` | 502 × 40 sequence |

**Audit findings that shape the analysis**

1. *Perfect class separation by native sampling rate* — every bona fide recording is 16 kHz, every synthetic recording 22.05 kHz (`shared/sample_rate_audit`, `mlp/tables/manifest_with_audio_info.csv`). Bandwidth is therefore an available shortcut, and the causal contribution of synthesis artefacts is unidentifiable without bandwidth control.
2. *7,199 vs 8,947 synthetic recordings* — the historical sample-rate scan covers 11,196 recordings; the frozen manifests cover 12,944. By language folder the gap is exactly **en 1,457 + es 291 = 1,748**. The bona fide folder layout also changed between scans (`genuine_audio/genuine_audio/…` → `genuine_audio/…`).
3. *Bona fide language metadata* — all 3,997 bona fide recordings are labelled `en`, but their paths are `en/<code>/…` with second-level codes such as `de` (e.g. `en/de/Die_Kanzlerin_direkt_…`).
4. *Recurrent models use a different population* — `RNN_Data_Preparation.ipynb` creates its own stratified split from whatever audio is present; its recorded output is 2,798/5,039, 599/1,080, 600/1,080 = 11,196 recordings, under a different Drive folder (`Introduction-to-Artificial-Intelligence`).
5. *Cached features are already scaled* — the SVM and MLP caches are train-standardised and the CNN cache is normalised; the draft `Counterfactual_Sensitivity_Analysis.ipynb` re-applied the scaler (double scaling) and min–max-rescaled SVC decision scores per batch. Both are corrected in Notebook 3.
6. *Shared training set inferred* — SVM, LR, RF, XGBoost and PCA scalers are byte-identical (`sha256 09bc01a5…`, `n_samples_seen_ = 9060`).
7. *Stale/duplicated artifacts* — `mlp/cache/scaler.joblib` differs from the final MLP scaler; `outputs/models/svm_standard_scaler.joblib` (legacy pilot) differs from the final one; CNN `models/cnn_mfcc_standardisation_stats.npz` differs from `cache/mfcc_normalisation_stats.npz`; two different test-metric files exist per neural family (e.g. CNN 0.9871 vs 0.9949 accuracy).
8. *Historical permutation importance* used `svm_c_trial_best_validation_model.joblib` (C = 10 trial winner), not the final selected SVM.
9. *Repository inconsistency (not modified)* — the staged index deletes `BiLSTM_Data_Preparation.ipynb` and adds an identical copy of `RNN_Data_Preparation.ipynb` in the LSTM folder.
10. *Environment* — models were pickled with scikit-learn 1.6.1; the local environment has 1.7.2 and TF/Keras 2.10 (cannot load Keras-3 `.keras` files); librosa, soundfile and xgboost are absent locally. Colab is the intended execution environment.
11. *No saved per-recording predictions* for most families, so Notebook 3 regenerates them from frozen models and caches and checks them against the recorded metrics.
12. *Draft notebooks never executed* — `Confounding_Variable_Analysis`, `Counterfactual_Sensitivity_Analysis` and `Stratified_Subgroup_Evaluation` contain no outputs (confounding tables exist on disk from an earlier run).

## 2. Migration matrix (existing → consolidated)

| Existing notebook | Functionality | Consolidated location | Migration verification (Notebook 2 §9 / Notebook 3 §10) |
|---|---|---|---|
| `Dataset_Sample_Rate.ipynb` | path scan, metadata parsing, `soundfile.info`, rate/duration/channel tables, rate recommendation | NB1 §2–3 (registry, header audit), NB2 §2–3 | 16 kHz / 22.05 kHz counts vs historical tables |
| `Dataset_Bandwidth_Audit.ipynb` (origin/main) | >8 kHz estimator, pre-registered decision rule, scan reconciliation, documented digests | now its own refactored notebook (estimator in `analysis_common.band_fraction`), NB1 §1 (reconciliation), NB1 §7 (digests) | estimator equal to the original to 1e-12 (static equivalence test) |
| `Feature_Analysis_PCA_MFCC.ipynb` | train-only scaling, PCA, explained variance, validation scatter, test-shape check | NB2 §5 | explained-variance ratios, 46 PCs for 95 %, component directions vs `pca_model.joblib` |
| `Feature_Importance_MFCC.ipynb` | correlation matrix, |r| ≥ 0.9 pairs; permutation importance | NB2 §4/§6 (correlation, redundancy); **NB3 §10** (permutation importance) | pair count and correlation matrix; historical permutation importance re-run exactly |
| `MLAAD_Scan_MFCC_Analysis_cache.ipynb` | scan, class balance, quality checks, duration checks, MFCC preview, example split | NB1 §2–3 and §6 (cache shapes), NB2 §2 | superseded by registry/header audit |
| `Confounding_Variable_Analysis.ipynb` (draft) | association tests, CMI, CMH, perfect separators | NB2 §7 (extended: bootstrap V, Miller–Madow MI, positivity) | MI(label; language/generator) vs historical outputs |
| `Stratified_Subgroup_Evaluation.ipynb` (draft) | subgroup metrics incl. single-class handling, Simpson check | NB3 §5–6 | — (never executed) |
| `Counterfactual_Sensitivity_Analysis.ipynb` (draft) | interventions, fidelity check, paired statistics | NB3 §11 (corrected) and §12 | — (never executed) |

**Retirement status.** No original notebook has been removed. Section 4 of the brief allows retirement only after migration verification succeeds, and verification needs the new notebooks to be executed. The three draft notebooks are also not yet in git history (staged only), so deleting them would lose them. After a successful run, retire each notebook whose rows in `migration_verification.csv` read `match`. Retire it with `git rm` in a commit that cites that table.

## 3. Consolidated notebooks

`Training/Model Variants/Analysis/`

1. `Dataset_Integrity_Analysis.ipynb`
2. `Dataset_Feature_Confounding_Analysis.ipynb`
3. `Model_Evaluation_Analysis.ipynb`
4. `Reproducibility_Audit.ipynb`

Each notebook shares the same infrastructure. Imports, path resolution, provenance and artifact validation sit in Section 0. Outputs are written non-destructively: a differing earlier version is archived, never overwritten. Every investigation runs through `run_investigation`, which records `executed`, `pending_execution` or `failed`. Long loops use row-level checkpoints, and a human-verification register is exported. There is no smoke mode or reduced-data mode.

## 4. Execution sequence

1. **Colab:** mount Drive. Set `INTRO_AI_COMMIT_SHA` to the commit being analysed, and `INTRO_AI_EXTRA_OUTPUT_ROOTS` if the RNN/BiLSTM outputs live in another Drive folder.
2. Run `Dataset_Integrity_Analysis` → produces the canonical registry.
3. Run `Dataset_Feature_Confounding_Analysis` (requires 2).
4. Run `Model_Evaluation_Analysis` (requires 2; uses 3 if present). The evidence-grading function in §12.3 must be implemented first (see §8, item ME-BANDWIDTH-EVIDENCE).
5. Run `Reproducibility_Audit` (uses 2–4 when present).

Optional environment variables: `INTRO_AI_PROJECT_ROOT`, `MLAAD_SYNTHETIC_AUDIO_DIR`, `MLAAD_BONA_FIDE_AUDIO_DIR`, `INTRO_AI_NOTEBOOK_ROOT`, `INTRO_AI_FORCE_RERUN=1` (discard checkpoints) and `INTRO_AI_STRICT=1` (stop at the first failure).

## 5. Input dependency register

| Input | Used by | If unavailable |
|---|---|---|
| Frozen manifests `outputs/*/manifests/*_manifest.csv` | NB1 §2–7 | NB1 pending → NB2/NB3 pending |
| Manifest-like audit tables (`scan/`, `mlp/tables/`, `shared/sample_rate_audit/`) | NB1 §2–3 | fewer reconciliation sources |
| Feature caches `X_*.npy`, `y_*.npy`, `*_metadata.csv`, `feature_config.json` | NB1 §4b, §6; NB2 §1–6; NB3 §3+ | dependent sections pending |
| Fitted scalers / `mfcc_normalisation_stats.npz` | NB1 §4d, §6; NB2; NB3 | contract unresolved → model pending |
| Trained models (`.keras`, `.joblib`) | NB3 | family pending |
| Raw audio on Drive (`Data/MLAAD_10pct/fake`, `Data/genuine_audio`) | NB1 §3b/4a; NB2 §3a; NB3 §11–12 | audio sections pending |
| Packages: librosa, soundfile, scipy.signal (audio); tensorflow (Keras models); xgboost (XGBoost pickle); joblib, scikit-learn | as above | section pending with the package named |
| `outputs/rnn/*`, `outputs/bilstm/*` (Drive only) | NB1 §5, NB3 | recurrent families pending; cross-family comparisons restricted |
| Training notebooks (Git LFS for RNN/BiLSTM) | NB1 §1, NB4 §1, §4–5 | reported as unauditable |

## 6. Expected output artifact register

Under `outputs/analysis/<notebook>/{tables,figures,metrics,config,logs,checkpoints}/`:

- **dataset_integrity**:
  - `artifact_inventory`, `model_family_registry`, `dependency_register`
  - `count_reconciliation_sources`, `count_generator_completeness`, `reported_count_check`
  - `metadata_validation_checks`, `proposed_metadata_corrections`, `generator_name_ambiguity`
  - `audio_header_audit` (audio), `duplicate_audio_groups` (audio), `near_duplicate_candidates`
  - `source_overlap_across_splits`, `generator_overlap_across_splits`, `preprocessing_leakage_checks`, `leakage_classification`
  - `cross_family_partition_overlap`, `cross_family_contamination`, `scaler_identity`
  - `cache_array_statistics`, `cache_alignment_checks`, `fitted_artifact_consistency`, `documented_checksum_verification`
  - **`canonical_recording_registry`**
  - five Markdown reports and the human-verification register
- **dataset_feature_confounding**:
  - `exploration_*`
  - `bandwidth_per_recording`, `bandwidth_decision.json` (audio)
  - `cepstral_proxy_per_recording`
  - `mfcc_feature_effects_train`, `mfcc_redundancy_clusters`
  - `pca_explained_variance`, `pca_component_separation`
  - `feature_target_relationships_train`
  - `confounding_associations_train`, `confounding_conditional_mi`, `confounding_cmh`, `confounding_positivity`
  - `confounder_frame_all_splits`
  - `migration_verification`
  - reports
- **model_evaluation**:
  - `predictions/<family>_<split>.csv`
  - `model_registry`, `model_contract_checks`, `metric_reproduction`
  - `overall_performance`, `subgroup_performance`
  - `simpson_*`
  - `model_comparison_pairs`, `model_ranking_uncertainty`
  - `calibration_*`, `roc_pr_summary`, `roc_delong_pairs`, `threshold_sensitivity`
  - `permutation_importance_*`
  - `counterfactual_*` (audio), `bandwidth_*` (audio)
  - `bandwidth_evidence_grades`, `bandwidth_retraining_recommendation.json`
  - `generalisation_limitations`, `future_experiment_requirements`
  - reports
- **reproducibility**:
  - `notebook_parameter_extraction`, `parameter_consistency`, `partition_identifier_consistency`, `protocol_checks`
  - `hpo_search_summary`, `hpo_fairness_checks`, `hpo_comparison_recomputed`
  - `multi_seed_summary`, `multi_seed_completeness`
  - `current_environment`, `artifact_recorded_versions`, `missing_environment_information`
  - `artifact_provenance`, `recorded_metric_files`, `output_structure_consistency`
  - `outstanding_work_register`, `consolidated_human_verification_register`
  - report

Every notebook also writes `metrics/execution_status.json` and `config/run_configuration.json`. The run configuration records the commit SHA, date, manifest hashes, model hashes, seeds, statistical parameters, missing dependencies and human-verification status.

## 7. Statistical methodology justification

| Question | Method | Why |
|---|---|---|
| Proportion uncertainty (recall, FPR, flip rate) | Wilson score interval | correct coverage near 0/1 where Wald fails |
| Metric uncertainty | class-stratified percentile bootstrap **and** cluster bootstrap | recordings share speakers/chapters/generators; cluster resampling respects dependence |
| Paired classifier comparison | exact McNemar (+ mid-p), paired bootstrap Δ, paired permutation test | same recordings → paired; exact tests valid with few discordant pairs |
| AUC comparison | DeLong (fast algorithm) | accounts for correlation of ROC curves on shared data |
| Multiplicity | Holm (FWER) for confirmatory pairwise tests; Benjamini–Hochberg (FDR) for screening families | matches inferential goal |
| Practical significance | ROPE ±0.5 percentage points, fixed a priori | separates trivial from meaningful differences at n ≈ 2,000 |
| Numeric confounders | point-biserial r (Fisher-z CI), Spearman, Mann–Whitney, KS, AUC (Hanley–McNeil), Hedges' g | parametric and rank-based views; effect sizes over p-values |
| Categorical confounders | χ² / Fisher exact (2 × 2), bias-corrected Cramér's V (bootstrap CI), MI with Miller–Madow correction and permutation p | small expected counts and bias of plug-in estimators |
| Conditional dependence | conditional MI, CMH with Mantel–Haenszel OR, positivity table | exposes when conditioning is impossible (perfect separation) |
| Calibration | reliability diagrams, ECE (equal width/mass, top-label), Brier + Murphy decomposition, NLL | only for valid probabilities; decision scores excluded |
| Simpson's paradox | stratum differences, direct standardisation, pre-stated reversal rule | avoids manufacturing reversals; notes collapsibility of paired accuracy |
| Bandwidth dependence | controlled low-pass inference with negative control (8 kHz = identity for 16 kHz audio), shared-band control, validity gates, predefined grades | separates shortcut, distribution shift and information removal |

## 8. Human-verification register (items created at run time)

| ID | Topic |
|---|---|
| DI-COUNT-7199-8947 | cause of the count discrepancy |
| DI-META-BONAFIDE-LANGUAGE | bona fide language labels (proposed corrections) |
| DI-META-GENERATOR-ALIASES | generator naming ambiguity |
| DI-META-SOURCE-CORPUS | provenance of the bona fide corpus |
| DI-LEAK-* | identical audio, near-duplicates, speaker proxy, shared utterances, leakage classification |
| DI-PARTITION-* | inferred partitions, cross-family contamination, recurrent partitions |
| DI-CACHE-STALE-ARTIFACTS | stale scalers / statistics |
| DFC-BANDWIDTH-SHORTCUT, DFC-CONFOUND-* | shortcut availability, perfect separators, causality, duration/padding |
| ME-CONTRACT-MISMATCH, ME-REPRODUCTION-*, ME-TEST-EXPOSURE-* | model contracts and recorded metrics |
| ME-SIMPSON, ME-PRACTICAL-SIGNIFICANCE, ME-COUNTERFACTUAL-VALIDITY | interpretation |
| **ME-BANDWIDTH-EVIDENCE** | evidence grades and retraining decision. The grading function (`grade_bandwidth_evidence`, NB3 §12.3) is deliberately left for the student to implement from the predefined criteria table. |
| RA-* | unauditable notebooks, parameter inconsistencies, premature test use, HPO budgets, missing multi-seed evidence, version mismatches, stale test metrics |

Each entry records evidence, alternative explanations and a verification procedure, and stays `unresolved` until a person signs it off.

## 9. Implementation and execution status

| Notebook | Implemented | Executed | Notes |
|---|---|---|---|
| Dataset_Integrity_Analysis | yes | **no** | runnable without audio except §3b/4a |
| Dataset_Feature_Confounding_Analysis | yes | **no** | §3a needs audio; §3b cepstral proxy runs from the CNN cache |
| Model_Evaluation_Analysis | yes, except the §12.3 grading ladder (student TODO) | **no** | Keras models need TF/Keras ≥ 2.13 (Colab); §11–12 need audio |
| Reproducibility_Audit | yes | **no** | static analysis; runs anywhere |

The notebooks were written but **not executed** in this session (at the user's request). Static checks passed: all four files parse as valid notebook JSON, and every code cell parses as valid Python (`ast.parse`, 0 syntax errors). Runtime behaviour (missing names, data-dependent errors) is still unverified until the first Colab run. No existing notebook, manifest, cache, model or training pipeline was modified.

## 10. Outstanding model-side improvements

1. **Bandwidth-controlled retraining.** Resample all audio to 16 kHz (or low-pass both classes below 8 kHz), refit the scalers, and retrain each family on the same partitions and seeds. Priority is set by the NB3 §12 grades.
2. **Generator-disjoint evaluation.** Use a leave-generator-out split grouped by `tts_generator`.
3. **Speaker/source-disjoint evaluation.** Use a grouped split by validated source work or speaker.
4. **Harmonise the recurrent families onto the frozen 12,944-recording partitions.**
5. **Multi-seed confirmation for every stochastic family.** Today only CNN and MLP have confirmation tables.
6. **Pin dependency versions** (scikit-learn 1.6.1 as recorded, Keras version from `.keras` metadata) and **save per-recording predictions** from every final model.
7. **Archive stale artifacts** (pilot-split scalers, superseded test metrics) under a clearly labelled legacy folder.
8. **Restore a family-specific `BiLSTM_Data_Preparation.ipynb`** if it was replaced unintentionally.

## 11. Recommended academic report modifications

- State the dataset population precisely: 12,944 recordings, 3,997 bona fide and 8,947 synthetic. Explain the 7,199 historical count using NB1 evidence.
- Add a *Threats to validity* section covering:
  - sampling-rate/bandwidth perfect separation
  - random (non-grouped) splitting, so speaker/source and generator overlap
  - prior pilot test exposure and repeated test evaluations
  - the different population used by the recurrent models
- Report every headline metric with cluster-bootstrap CIs. Compare models only on shared held-out recordings with McNemar/permutation tests, Holm correction and a stated ROPE.
- Replace or qualify claims that models detect "synthesis artefacts" with the NB3 §12 evidence grade for each model.
- Include calibration only for probabilistic models, and distinguish average precision from PR-AUC.
- Describe language results with the verified bona fide language labels, or state the limitation.
- Add an AI-assistance statement consistent with the university's generative-AI policy, and identify the generated code you reviewed.

## 12. Final repository change summary (this session)

Added, all untracked and uncommitted:

- `Training/Model Variants/Analysis/Dataset_Integrity_Analysis.ipynb`
- `Training/Model Variants/Analysis/Dataset_Feature_Confounding_Analysis.ipynb`
- `Training/Model Variants/Analysis/Model_Evaluation_Analysis.ipynb`
- `Training/Model Variants/Analysis/Reproducibility_Audit.ipynb`
- `Training/Model Variants/Analysis/ANALYSIS_CONSOLIDATION.md` (this file)

Not changed: training notebooks, manifests, caches, models, existing outputs, existing analysis notebooks, and the git index or history.

### Adjustments applied from the steering instruction

1. Permutation feature importance moved from the pre-training notebook to `Model_Evaluation_Analysis.ipynb` §10. PCA, MFCC distributions, correlation, redundancy and confounding stay in Notebook 2.
2. A controlled bandwidth-sensitivity experiment was added in NB3 §12. It uses:
   - frozen models on identical validation recordings
   - low-pass filtering of both classes at 8, 7, 6, 5 and 4 kHz, with the original pipeline and fitted parameters
   - baseline reproduction and spectral-attenuation verification, plus MFCC before/after comparison
   - paired McNemar, Wilcoxon and bootstrap CIs, and synthetic → bona fide direction tests
   - cut-off sensitivity curves
   - a shared-band control and a built-in negative control
3. Predefined evidence grades (Strong / Moderate / Limited / Inconclusive) with four validity gates, plus an automated retraining-priority recommendation. No retraining is initiated.
4. The scope is unchanged: four notebooks, no additional notebooks, no changes to model notebooks, partitions, models or caches.

---

## 13. Pre-training refactor (supersedes the pre-training parts of §2–§9)

Scope: the four pre-training notebooks in `Training/Analysis/Pre-Training/` plus the new shared module `Training/Analysis/analysis_common.py`. Post-training and cross-stage notebooks were deliberately left unchanged. Historical notebooks with saved outputs (`Dataset_Sample_Rate`, `Feature_Analysis_PCA_MFCC`, `MLAAD_Scan_MFCC_Analysis_cache`) were also left unchanged so that their recorded results are kept.

| Notebook | Original LOC | Refactored LOC | Reduction | Model-agnostic? | Functionality preserved? | Validation status |
|---|---|---|---|---|---|---|
| Dataset_Integrity_Analysis | 1,486 | 532 | 64 % | yes | yes; model-artifact inventory moved to the cross-stage audit (not yet refactored) | static only |
| Dataset_Bandwidth_Audit | 232 | 77 | 67 % | yes (CNN run dependency removed) | yes, except the synthetic smoke test, removed on request | static only |
| Dataset_Feature_Confounding_Analysis | 1,275 | 249 | 80 % | yes | yes; association tests moved to Confounding_Variable_Analysis, permutation importance moved earlier to Model_Evaluation_Analysis | static only |
| Confounding_Variable_Analysis | 574 | 103 | 82 % | yes | yes; documented defects corrected | static only |
| `analysis_common.py` (new) | 0 | 485 | — | yes | — | static + 28 equivalence tests |
| **Total** | **3,567** | **1,446** | **59 %** | | | |

LOC = non-blank, non-comment code lines; Markdown, metadata and outputs are excluded.

| Other measure | Before | After |
|---|---|---|
| Functions | 165 | 80 |
| Code cells | 52 | 21 |
| Duplicated function definitions | 44 | 0 |
| Distinct external dependencies | 9 | 9 (seaborn removed, statsmodels added for CMH) |
| Static artifact-write sites | 160 | 50 (PNG only; one Markdown report per notebook) |

**Execution order:**
1. `Dataset_Integrity_Analysis`
2. `Dataset_Bandwidth_Audit` and `Dataset_Feature_Confounding_Analysis`, which can run concurrently
3. `Confounding_Variable_Analysis`

None of the refactored notebooks has been executed. All four need a full run on Colab, with `statsmodels` available for the CMH test.
