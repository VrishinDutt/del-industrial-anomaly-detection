# DEL Valve AAT recording-gain audit

Open `START-HERE.html` directly on this Mac. No server, installation, ZIP, download, or extraction is needed to read it. Charts, result tables and controls work offline. Supporting CSVs and scripts are alongside it.

This audit reuses development valves 00, 02, 04 and 06. It is not a fresh validation set, unseen-valve transfer, noise/SNR test or field demonstration.

Run from the project root:

```sh
./gain-audit/run.sh
```

The wrapper reuses `v2/.venv/bin/python` and `v2/data`. It first checks all selected paths. If audio is missing, it runs the existing `DEL-Valve-v2/fetch_audio.py` into `gain-audit/audio-cache` and verifies the recovered WAV hashes against the original manifest. Set `DEL_GAIN_AUDIO=/path/to/data` to select another existing cache. It never changes the old evidence or creates a deliverable archive.

Individual steps:

```sh
v2/.venv/bin/python gain-audit/run_audit.py
v2/.venv/bin/python gain-audit/verify.py
v2/.venv/bin/python gain-audit/build_report.py
v2/.venv/bin/python gain-audit/browser_qa.py
open gain-audit/START-HERE.html
```

The 32 models and keyed feature arrays are saved in `models/` and `cache/`. A matching completed key resumes; no fit is loaded from the previous v2 studies. Original raw features use the existing v2 content-addressed cache after checking WAV hashes. RMS features and simulated-gain features are computed from decoded float waveforms before STFT/log-Mel extraction. Trusted local joblib files are needed only for recomputation, never for viewing the HTML.

For a completed run, verify saved evidence and finish the tables without fitting or downloading:

```sh
v2/.venv/bin/python -B gain-audit/verify.py
v2/.venv/bin/python -B gain-audit/complete_tables.py
v2/.venv/bin/python gain-audit/browser_qa.py
open gain-audit/START-HERE.html
```

The completed report includes all 32 per-valve/pipeline/model/scoring AP comparisons across the three gains, and 32 corresponding frozen-threshold false-alarm count comparisons. Exact tables are `per_valve_gain_table.csv` and `per_valve_false_alarm_table.csv`. AE counts represent 300 decisions on the same 100 clips per valve; PCA counts represent 100 decisions. `resume_v2_comparison.csv` compares current original-gain raw metrics directly with both saved v2 references. `resume_tables_verification.json` records table checks, unchanged model checkpoints and the protected restored held-out HTML hash. The separate threshold-stability experiment is outside this audit.

## Scope and settings

Use `DEL-Valve-v2/PROTOCOL.md` and its `original` split: 150 normal fit + 50 normal calibration clips per valve, first 200 sorted training files, every fourth clip calibrates. All 879 official test clips are reused at -6, 0 and +6 dB. Seeds 11, 29 and 47; 320→96→16→96→320 AE; 30 epochs; PCA rank 16. All 24 AE fits hit the epoch cap and emit a convergence warning. Fit StandardScaler/model separately for each valve and pipeline. Whole-clip mean and top-seven mean share each model's block errors, with separate calibration thresholds. Threshold = fifth-highest normal calibration score; strict greater-than alerts (4/50). No test-gain recalibration.

RMS matching applies to each complete clip independently at target 0.05, after simulated gain and before log-Mel extraction. RMS accumulation uses float64; signal and scale are float32 to preserve the v2 feature/model precision. No clipping, writing back to integer WAV, or requantisation is performed. Positive uniform gain leaves normalized waveforms mathematically unchanged; small numerical score differences remain.

## Results and reproduction differences

On this Mac, AE macro AP at original gain is **0.589644 → 0.700532 raw** and **0.596011 → 0.706744 RMS matched**. Raw top-seven false alarms at -6 / 0 / +6 dB are **36.083% / 11.500% / 44.333%**, versus the supplied 36.3% / 11.6% / 44.5%. RMS top-seven false alarms stay at **12.000%**; none of its alert decisions change across gains.

The saved `DEL-Valve-v2` results were generated on Linux/x86-64 (Python 3.12.14), whereas the existing `v2/` results and this run are Mac/arm64 (Python 3.12.16). NumPy, SciPy and scikit-learn versions match. This audit reproduces the saved Mac core raw AP/AUC/confusion counts, and preserves the small differences from Linux explicitly. Both references use the same WAV hashes and fit/calibration roles. PCA agrees across both; AE has small score/threshold/decision changes. CPU/BLAS numerics are a supported explanation, not a causally isolated finding. The prior shifted-gain score files were not available in the inspected project, so those differences cannot be matched clip by clip.

The separate `v2/` study has `primary05` and `pilot08` threshold rules. This audit uses `pilot08`, matching `DEL-Valve-v2/PROTOCOL.md` and the requested original-gain false alarm check. Do not compare against `primary05` rates without stating the different calibration rule.

## Evidence map

- `wav_manifest.csv`: 1,679 selected files, roles, labels, container/PCM hashes.
- `metrics.csv`: 192 per-run rows; `predictions.csv`: 42,192 clip decisions; `calibration_scores.csv`: 3,200 scores and 64 thresholds.
- `per_valve.csv`, `macro.csv`: seed means then equal-valve macro summaries. AP is never pooled across valve score scales. False alarm denominators are 100 unique normal test clips per valve; seeds reuse the same clips.
- `amplitude_audit.csv`: decoded/processed RMS, peaks, beyond-unit samples and raw-feature-cache reuse.
- `errors/*.npz`: 62 reconstruction errors for every calibration/test clip, with filenames/labels; `models/*.json`: fit-only provenance, settings, warnings and loss curves.
- `previous_audit_checks.csv`: supplied rounded checks, deltas and exact stated-rounding agreement. The 0.0015 descriptive tolerance is separate and is not a statistical acceptance test.
- `v2_reproduction.csv`, `v2_prediction_comparison.csv`, `linux_decision_differences.csv`: both saved references and all matched Linux prediction differences.
- `rms_invariance.csv`, `feature_checks.csv`, `verification.json`: independent metrics/counts/order-statistic checks, 32 feature spot checks, and RMS invariance.
- `environment.json`, `run_summary.json`: environment, command inputs, source hashes and unchanged-original evidence check.
- `browser_qa.json`, `qa/`: actual offline rendering, control and layout checks; screenshots.

The report's benchmark source link is optional for reading; no external resources load automatically. Source audio comes from DCASE 2020 Task 2 / MIMII, DOI 10.5281/zenodo.3678171, under CC BY-NC-SA 4.0. Original full-archive and duplicate-check evidence remains in v2.
