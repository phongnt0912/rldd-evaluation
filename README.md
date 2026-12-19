# When Frame Filtering Leaks Labels

Participant-level evaluation of driver drowsiness on the [UTA Real-Life Drowsiness Dataset](https://sites.google.com/view/utarldd/home). The study uses participants 1–48, excludes low vigilance, and scores all 339,972 eligible Alert and Drowsy frames. The five study folds differ from the official dataset folds.

## What can be verified

| Available inputs | Analysis |
| --- | --- |
| This repository alone | Check the 48 participant assignments, run synthetic tests and inspect aggregate tables |
| Original frame feature CSV | Reconstruct the seed-42 selection bias and the two rule scores |
| Participant AUC CSV | Recompute the signed-rank tests and Holm adjustments |
| Feature CSV and five prediction archives | Rebuild all five-fold scores, confusion counts and sensitivity results without a GPU |
| Recordings or aligned face crops | Rebuild inputs or train new models in a separate environment |

The eight CSVs under `tables/` were computed from archived predictions and frame features. The release excludes recordings, crops, per-frame measurements, individual results, and model predictions. Obtain recordings from the dataset creators under their terms. Contact the corresponding author for study-specific inputs. This package covers the five-fold experiment and the single-split rule audit. It does not reproduce the earlier MobileNetV2 gates or the single-split MLP runs.

## Check the study protocol

Use Python 3.12. Run commands from the repository root in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python rldd.py
```

`participant_ids.csv` lists the subset. `splits/folds.csv` records the seed-42 split plus fit, calibration and test membership in each fold. The experiment sorted unpadded string IDs, permuted them with NumPy seed 42 and assigned them cyclically to folds 0–4. Eight other participants per fold were selected for calibration. Each participant is held out exactly once.

## Evaluate archived results

```sh
python rldd.py --csv dataset-video/preprocessed_rldd/rldd_features.csv
python evaluate.py --participants results/tcg_hybrid_v10/results/v10_per_participant_auc.csv --out runs/paired
python evaluate.py --csv dataset-video/preprocessed_rldd/rldd_features.csv --predictions results/tcg_hybrid_v10/v10 --out runs/evaluation
```

The last two commands are independent. The prediction directory must contain `fold0_preds.npz` through `fold4_preds.npz` with the original test indices and model scores. The notebook `tcg-hybrid-v10.ipynb` provides the same evaluation interactively. Keep the CSV in the original row order.

- The historical filter uses the true state and applies training quantiles before calculating temporal features. It is confined to the selection audit. The binary rule detects any EAR below 0.21 in the last 360 retained frames. It scores 0.9906 on 52,054 filtered frames and 0.5324 on all 71,706 eligible test frames.
- The five-fold analysis computes features within each video before filtering fit and calibration rows. Test rows remain intact. PERCLOS is a continuous rolling fraction. The main table uses raw PERCLOS and learned scores with EMA weight 0.8 on the prior value. Smoothing restarts at video boundaries and gaps exceeding 20 original frames.
- Each participant contributes one ROC-AUC per score. Two-sided paired Wilcoxon tests use SciPy defaults. Holm adjustment is applied separately to 14 comparisons against raw PERCLOS and 14 against raw LogReg. Each family includes the seven other methods with and without smoothing. The extra comparison of smoothed Hybrid-Calib and smoothed LogReg is unadjusted and stored separately.

## Optional video preprocessing

Use a separate virtual environment for MediaPipe. Supply the original mirror with numeric participant directories and the [Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task). The notebook `process-video.ipynb` runs the same script.

```sh
python -m pip install -r requirements-video.txt
python preprocess.py --videos data/uta-reallife-drowsiness-dataset --model dataset-video/face_landmarker.task --out runs/preprocessed
```

The reconstructed configuration reads up to 600 seconds per recording, including the two M4V files for participant 46 and both Drowsy segments for participant 32. The archive contains 145 videos and 511,361 grayscale crops of 96 × 96 pixels. Decoding and landmark detection can vary by environment. Allow space for an intermediate array and compressed output. Always use the CSV and face archive from the same run.

## Optional training

Install the training dependencies in a separate environment. A GPU is recommended for the neural models. The following command reproduces the sampling policy used for the reported results.

```sh
python -m pip install -r requirements-train.txt
python train.py --csv runs/preprocessed/rldd_features.csv --faces runs/preprocessed/faces.npz --sampling archived
python evaluate.py --csv runs/preprocessed/rldd_features.csv --predictions runs/archived --out runs/archived-evaluation
```

**MLP sampling.** The original implementation accidentally duplicated the majority class. The `archived` setting preserves that behavior. Use `--sampling minority` for a separate experiment with balanced classes. Its predictions go to `runs/minority`. Both modes require an unused prediction directory. Report a new run separately because training can vary by hardware and library version.

**Balanced MLP check.** `mlp_resampling.py` retrains only the MLP in the five study folds, once with each sampling setting, using the same seeds. It needs scikit-learn and runs on a CPU in a few minutes per fold. Pass the archived predictions to compare all three versions.

```sh
python mlp_resampling.py --csv dataset-video/preprocessed_rldd/rldd_features.csv --archive results/tcg_hybrid_v10/v10
```

Predictions go to `runs/mlp_resampling/archived` and `runs/mlp_resampling/minority`. Existing prediction files are reused. `tables/mlp_resampling.csv` and `tables/mlp_resampling_paired.csv` hold the reported results. With EMA, balanced sampling changed the mean participant ROC-AUC from 0.769 to 0.771 (paired difference 0.002, 95% CI −0.010 to 0.015, Wilcoxon p = 0.373). The archived model scored 0.768.

The cleaned evaluation was checked against the archived five-fold outputs. Full video extraction and retraining of the other models have not been repeated with the refactored scripts. The MLP check reproduced its stored predictions exactly on the original machine. Keep notebook outputs cleared before sharing.
