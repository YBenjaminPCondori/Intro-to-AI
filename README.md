# INM701 Introduction to AI - MLAAD audio deepfake detection

This repository contains a notebook-based experiment suite for distinguishing genuine speech from synthetic speech using MFCC audio features.

The core models are a Support Vector Machine (SVM), a Multi-Layer Perceptron (MLP), a Convolutional Neural Network (CNN), a Simple Recurrent Neural Network (RNN), and a Bidirectional LSTM (BiLSTM). Logistic Regression, Random Forest, and XGBoost provide additional baselines. Dataset auditing, sample-rate inspection, PCA, and feature-importance notebooks support the analysis.

The task is binary classification: `0 = bona_fide` and `1 = synthetic/deepfake`. Language and text-to-speech generator metadata support subgroup analysis.

## Repository layout

```text
Intro-to-AI/
├── Data/
│   └── Dataset_Link.TXT
├── Training/
│   ├── Download Dataset Script.ipynb
│   ├── README.md
│   └── Model Variants/
│       ├── Analysis/
│       ├── Support Vector Machine/
│       ├── Neural Networks/
│       │   ├── MLP/
│       │   └── CNN/
│       ├── Recurrent Neural Networks/
│       ├── Long Short Term Memory/
│       ├── Regression/Logistic_Regression/
│       ├── Decision Trees/Random_Forest/
│       └── Boost/XGBoost/
└── outputs/
```

The audio dataset is downloaded separately. Files under `outputs/` are tracked with Git LFS; use `git lfs install` and `git lfs pull` after cloning to retrieve their contents.

## Google Colab layout

The notebooks default to:

```text
/content/drive/MyDrive/Colab Notebooks/Education/INM701/
├── Data/
│   ├── MLAAD_10pct/
│   │   └── fake/
│   └── genuine_audio/
├── Model Variants/                  # copy from Training/Model Variants
└── outputs/                         # generated artifacts or existing outputs
```

Set `INTRO_AI_PROJECT_ROOT` before running the SVM, MLP, or CNN configuration cells if your project folder differs. Several analysis and additional-baseline notebooks use a literal `PROJECT_ROOT` path; edit their configuration cells directly.

For SVM and CNN preparation, `MLAAD_SYNTHETIC_AUDIO_DIR` and `MLAAD_BONA_FIDE_AUDIO_DIR` can override the audio locations. Keep all notebooks pointed at the same project and output folders. Local path auto-detection can resolve the project root to `Training/`, while the checked-in `Data/` and `outputs/` folders sit at repository root.

## Dataset preparation

The dataset reference is [mueller91/MLAAD](https://huggingface.co/datasets/mueller91/MLAAD).

`Training/Download Dataset Script.ipynb` downloads approximately 10% of synthetic WAV recordings independently within each language, using seed 42. It also saves the selected file paths and downloads associated metadata.

Install `huggingface_hub` and `tqdm`, authenticate as described in the notebook, and change its default destination, `~/datasets/MLAAD_10pct`, to your intended data folder.

The downloader selects synthetic speech only. Supply the bona-fide recordings separately and configure their path before running binary classification.

## Run settings

There is no shared `smoke` / `final` mode switch.

- For a quick data check, set `MAX_FILES_PER_CLASS` to a small value, such as 40, in a notebook that exposes it.
- For all available recordings, use `MAX_FILES_PER_CLASS = None`.
- SVM and CNN preparation use `RUN_FULL_SVM_DATA_PREPARATION` and `RUN_FULL_CNN_DATA_PREPARATION` to control cache construction.
- MLP and CNN final notebooks use `RUN_FINAL_TEST_EVALUATION` to control held-out test evaluation. The RNN and BiLSTM final notebooks use the same switch.

Use a separate project/output folder for reduced-data experiments so their manifests and caches do not replace the final experiment artifacts. Do not report quick-check scores as final results.

## Recommended order

All paths below are relative to `Training/Model Variants/`. Use the filenames present in the repository; numbered titles inside some notebooks describe stages rather than their filenames.

1. Download and organise synthetic and bona-fide audio.
2. Run `Analysis/MLAAD_Scan_MFCC_Analysis_cache.ipynb` and `Analysis/Dataset_Sample_Rate.ipynb` to inspect the data. For scientific-validity checks, run `Analysis/Confounding_Variable_Analysis.ipynb` (label vs dataset confounders on the frozen training split), `Analysis/Stratified_Subgroup_Evaluation.ipynb` (per-subgroup metrics of existing trained models on the frozen validation split, including a Simpson's-paradox investigation) and `Analysis/Counterfactual_Sensitivity_Analysis.ipynb` (paired interventions on validation recordings with frozen models). Their outputs go to `outputs/analysis/{confounding,stratified_evaluation,counterfactual_sensitivity}/`. These notebooks never retrain models and never score the held-out test split.
3. Optionally run `Analysis/Feature_Analysis_PCA_MFCC.ipynb` and `Analysis/Feature_Importance_MFCC.ipynb`.
4. Prepare the model-specific caches and frozen split manifests.
5. Run each model's baseline, controlled trials, comparison, and final selected model.

For SVM, use this sequence within `Support Vector Machine/`:

1. `SupportVectorMachine_Data_Preparation.ipynb`
2. `SupportVectorMachine_Baseline.ipynb`
3. The `C`, `Kernel`, `Gamma`, and `Class_Weight` trial notebooks
4. `SupportVectorMachine_Trial_Comparison.ipynb`
5. `SupportVectorMachine_Final_Selected_Model.ipynb`

For MLP and CNN, run the baseline, individual controlled trials, `Controlled_Trial_Comparison`, `Random_Search`, `Genetic_Algorithm`, `HPO_Comparison`, and `Final_Selected_Model` notebooks in that order. CNN begins with `CNN_Data_Preparation.ipynb`.

For RNN and BiLSTM, run the eleven notebooks per pipeline in this order within `Recurrent Neural Networks/` and `Long Short Term Memory/` respectively:

1. `*_Data_Preparation.ipynb`
2. `*_Baseline.ipynb`
3. `*_Recurrent_Units_Trial.ipynb`
4. `*_Dense_Units_Trial.ipynb`
5. `*_Dropout_Regularisation_Trial.ipynb`
6. `*_Layer_Architecture_Trial.ipynb`
7. `*_LearningRate_BatchSize_Trial.ipynb`
8. `*_Controlled_Trial_Comparison.ipynb`
9. `*_Random_Search.ipynb`
10. `*_Genetic_Algorithm_HPO.ipynb`
11. `*_Final_Selected_Model.ipynb`

The RNN pipeline is based on SimpleRNN layers; the BiLSTM pipeline on bidirectional LSTM layers. Each pipeline writes to its own `outputs/rnn/` or `outputs/bilstm/` tree: `manifests/`, `cache/<cache_id>/`, `configs/`, and `runs/<run_id>/{tables,configs,histories,metrics,figures,models}/` for every experiment, so interrupted runs resume from their incremental trial CSVs without overwriting earlier results.

**Current MLP dependency:** the MLP notebooks require an existing `outputs/mlp/cache/`, split manifests, and `configs/class_weights.json`. The MLP data-preparation notebook referenced by `Training/README.md` is not currently committed. Retrieve the existing artifacts through Git LFS to run the downstream MLP workflow; rebuilding it from raw audio requires restoring that preparation notebook. The analysis notebook does not create this cache.

The additional baselines have their own baseline, trial, comparison, and final-selected-model notebooks within their respective folders.

## Reproducibility and leakage controls

- Default seed: 42.
- SVM and CNN preparation use a 70% training, 15% validation, and 15% test split when creating new manifests.
- Their preferred path reuses the frozen MLP manifests so models can use identical recordings.
- The fallback split is label-stratified and checks for overlapping file paths. It does not establish speaker-, source-recording-, or generator-disjoint evaluation.
- SVM scaling and CNN per-coefficient normalisation are fitted on training data only.
- The MLP workflow loads previously scaled features and training-derived class weights.
- MLP and CNN controlled trials use validation macro-F1 for selection and validation loss for early stopping.
- MLP and CNN HPO comparison includes confirmation seeds `[42, 123, 2026]`.
- MLP and CNN reserve held-out test evaluation for their final-selected-model notebooks.
- RNN and BiLSTM controlled trials hold all other settings constant per stage and select on validation macro-F1, breaking ties on validation loss and then smaller capacity.
- RNN and BiLSTM random search and genetic-algorithm HPO share one screened search space (built by `*_Controlled_Trial_Comparison.ipynb` from the controlled results), the same validation macro-F1 fitness and the same 40-unique-evaluation budget; the GA notebook records wall-clock search time separately from per-model training time and compares both optimisers.
- RNN and BiLSTM reserve held-out test evaluation for their final-selected-model notebooks, which select across baseline, controlled-trial, random-search and genetic-algorithm candidates on validation evidence only.

Additional baselines create their own splits and can compute test metrics in their baseline notebooks. Check manifest equivalence before comparing models, and keep model selection based on validation evidence.

## Feature pipeline

The inspected preparation and baseline notebooks load mono audio at 22,050 Hz, retain the first five seconds or zero-pad shorter recordings, and apply peak normalisation.

MFCC extraction uses librosa with 40 coefficients, a 1,024-point FFT, approximately 25 ms windows, and 10 ms hops.

SVM, MLP, and the additional statistical baselines use 80-dimensional vectors: 40 coefficient means plus 40 standard deviations. CNN preparation preserves coefficient-by-time MFCC maps, normalises each coefficient using training statistics, and stores memory-mapped arrays.

PCA is an optional feature-inspection workflow.

## Libraries

- NumPy and pandas: arrays, metadata, and experiment tables
- librosa and SoundFile: audio loading, inspection, and MFCC extraction
- scikit-learn: statistical models, preprocessing, PCA, splitting, and evaluation
- TensorFlow/Keras: MLP and CNN training
- XGBoost: its named additional baseline
- Matplotlib and seaborn: figures
- joblib: fitted estimators and scalers
- huggingface_hub and tqdm: dataset downloading and progress reporting

Several notebooks install missing packages automatically. MLP and CNN notebooks include commented installation commands that may need to be run manually.

## Outputs

Notebooks write under `PROJECT_ROOT/outputs/<model>/`, with analysis outputs in their own subfolders:

- `cache/`: feature arrays, labels, metadata, and preprocessing artifacts
- `manifests/`: frozen split assignments and split configuration
- `configs/`: class weights and selected hyperparameters
- `tables/`: trial results, comparisons, and audit tables
- `histories/`: neural-network training histories
- `metrics/`: metric JSON files and subgroup evaluations
- `figures/`: confusion matrices and experiment plots
- `models/`: fitted estimators or Keras models
- `analysis/`: confounding, stratified-subgroup and counterfactual-sensitivity analyses under `outputs/analysis/<analysis>/{tables,figures,metrics,config,logs}/`

Available subfolders vary by workflow. MLP final evaluation writes `outputs/mlp/metrics/11_mlp_test_metrics.json`; CNN writes `outputs/cnn/metrics/11_cnn_test_metrics.json`; SVM writes `outputs/svm/tables/svm_final_test_metrics.csv`.

Some committed outputs are stored in older nested locations. Resolve outputs from the active notebook's `PROJECT_ROOT` and configuration rather than assuming every historical artifact uses the current layout.

The RNN and BiLSTM pipelines keep `manifests/`, `cache/<cache_id>/` and `configs/preparation_summary.json` at the top of `outputs/rnn/` and `outputs/bilstm/`, while every experiment writes numbered artifacts under `runs/<run_id>/`. Previously executed runs stay in their own `runs/<run_id>/` directories and are listed read-only by the comparison and final notebooks.
