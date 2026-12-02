# DEL Valve AAT — v2 follow-up

Open START-HERE.html in any browser. It needs no Python, network or accompanying files.
Valve_Walkthrough.ipynb includes executed examples and the real clip plot. The embedded
outputs were generated in a fresh Python process. The sandbox blocked Jupyter sockets,
so a live Jupyter or Colab smoke test remains open.

## What we learned

The original ID 00 pilot reproduced exactly. On IDs 02, 04 and 06, the alternative
improved the average precision on all three IDs but did not
meet the frozen operating criterion across all IDs. At a retrospective 5% false alarm
cap, macro recall rose from 7.0% to 11.6%, and valve 06 slightly regressed. At thresholds
frozen from calibration, macro recall rose from 16.7% to 25.4% and false alarm rate
fell from 17.6% to 13.7%. These are macro averages, not guarantees for individual valves.

PCA also gained average precision on each follow-up ID. The dense model does not get
sole credit for the scoring gain. The alternative under contiguous calibration
caught fewer anomalies on valve 06. Keep the partition and per-valve trade-offs visible.

Raw loudness is strongly associated with the benchmark labels on ID 00 and ID 02,
but in opposite directions. This identifies a shortcut risk, not a finding that the
model used it. Compare gain-controlled audio on a fresh evaluation before claiming the
model identifies brief physical faults or is robust to noise. IDs 00, 02, 04 and 06 have
now been evaluated and are development evidence for any further changes.

## Reproduce

Run from this folder with Python 3.12, curl and a virtual environment.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python fetch_audio.py audio-cache
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_study.py audio-cache/data results
    python verify.py
    python make_report.py

The public source is DCASE 2020 Task 2 v1.0, DOI 10.5281/zenodo.3678171.
The publisher lists MD5 34d2672f55bb041589ef79c10dc89934 for the complete valve ZIP.
This run verified range responses, ZIP-entry CRC and per-WAV hashes, not that full-file
checksum. The same filenames can occur under official train and test directories.
All selected container and decoded PCM hashes were unique. The split manifest uses
partition-qualified paths. Session IDs, controlled SNR and near-duplicates remain open.

The 65,040-parameter ReLU MLP uses Adam, learning rate 0.001, batch size 128, and
30 epochs on one CPU BLAS thread. All AE fits reached the fixed cap and emitted
a convergence warning. Timings are fit-only. Peak memory, GPU and Colab are unmeasured.
PCA uses the same scaled block features with 16 components. No post-test tuning was run.
