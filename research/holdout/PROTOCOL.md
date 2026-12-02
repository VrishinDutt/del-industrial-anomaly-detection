# DEL held-out valve evaluation — 30 November 2026

Locked before fetching the evaluation ground truth. Use the DCASE 2020 additional
normal training and evaluation archives for valve IDs 01, 03, 05. These IDs are
disjoint from the four development valves. Their own normal training clips are
available. This tests replication across valves with asset-specific training,
not zero-shot transfer or independence across field sites.

Per ID use first 200 sorted normal training clips; every fourth for calibration
and the other 150 for fit. Use the completed gain audit's RMS matching to 0.05
and same 62 × 320 features, training-only standardization, MLP architecture,
seeds 11/29/47 and PCA-16 comparator. Compare mean and top-seven from each
fitted model and fix threshold at fifth highest normal calibration score.
Use all available official test clips (unshifted); freeze model scores to disk
before retrieving labels. Report mean recall and false alarm rate per ID,
AP, ROC AUC, and retrospective recall at FPR <=5%. Report all valves, whether
the ranking advantage repeats, and whether top-seven improves mean recall
without raising mean false alarm rate on every held-out valve. No retuning.
Inspect exact decoded PCM duplicates and WAV overlap with the known
development manifest, without using labels to change the split.
