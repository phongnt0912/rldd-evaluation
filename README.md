# RLDD evaluation utilities

These independent Python implementations illustrate three steps in a participant-level evaluation of driver drowsiness. They cover participant partitions, an eye aspect ratio (EAR) proxy for PERCLOS, and paired comparisons of participant ROC-AUC scores.

**Scope.** The code was written from the method description. Original fold membership, calibration assignments, participant scores, training code, and recordings are not included. A new random partition cannot recover the reported folds. The tests use synthetic data, and the code has not been used to reproduce the reported results.

Use Python 3.10 or later. Only the standard library is required.

## Participants and partitions

The analysis uses IDs 1 through 48 from a subset of [UTA-RLDD](https://sites.google.com/view/utarldd/home). The full dataset has 60 participants. The file `participant_ids.csv` lists the subset without assigning any test fold.

To validate a historical CSV containing columns `participant_id,test_fold`, run

    python rldd.py folds --manifest assignments.csv

Each participant must appear once. Test folds are numbered 1 through 5 with sizes 10, 10, 10, 9, and 9 in any order. For each test fold, the remaining IDs form the development pool. Fitting and calibration require a further participant-level split within this pool.

For a new sensitivity run, choose and record a seed. For example,

    python rldd.py folds --new-seed 12345

This command generates an illustrative assignment. The seed and assignment in this example have no historical significance.

## Eye closure score

    python rldd.py perclos frames.csv --window 360 --threshold 0.21

Supply one row per eligible sampled frame, in chronological order within each video. Sample input follows.

    participant_id,video_id,frame_index,ear
    1,example_a,0,0.20
    1,example_a,5,0.21
    1,example_b,0,0.25

The output scores for these rows are 1.0, 0.5, and 0.0. For each participant and video, the code counts the fraction of the most recent 360 eligible frames with EAR strictly below 0.21, including the current frame. The denominator grows from one to 360 as frames arrive. The window spans about 60 seconds at six sampled frames per second. Gaps do not create extra observations. Assign separate video IDs to separate sequences.

Use all sampled frames with detected faces in the binary task before any label-dependent selection. The script does not read state labels, estimate landmarks, resample videos, or apply smoothing.

## Paired comparisons

    python rldd.py stats scores.csv

Supply one row per participant, using unrounded out-of-fold ROC-AUC values. The column names are

    participant_id,PERCLOS,LogReg,Hybrid-Calib,LightGBM,Hybrid-Calib-All,MLP,TCN,EyeCNN

Differences are model minus reference. The output reports model wins, ties, the mean paired difference, the smaller rank sum, and raw and adjusted two-sided p-values. Each reference (PERCLOS and LogReg) defines a separate family of seven comparisons for Holm adjustment.

This implementation drops zero differences, assigns mean ranks to tied absolute differences, and computes the exact conditional distribution over random signs. It returns p = 1 if all differences are zero. Software using an asymptotic approximation, different tie handling, or different input precision can give different p-values. Check the original analysis settings before comparing results.

## Tests

    python -m unittest -v

The tests check participant coverage, session boundaries, a partial and full sliding window, strict thresholding, paired comparisons, and Holm adjustment. A small exhaustive sign enumeration checks the signed-rank calculation with tied observations.
