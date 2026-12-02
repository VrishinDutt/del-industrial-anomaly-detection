"""Run the DEL acoustic pilot with the official DCASE 2020 development split."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SAMPLE_RATE = 16000
FFT_SIZE = 1024
MELS = 64
CONTEXT = 5
SEEDS = (11, 29, 47)


def mel_filters():
    def mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    edges = 700 * (10 ** (np.linspace(mel(0), mel(8000), MELS + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(FFT_SIZE, 1 / SAMPLE_RATE)
    ramp_up = (bins - edges[:-2, None]) / np.diff(edges)[:-1, None]
    ramp_down = (edges[2:, None] - bins) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(ramp_up, ramp_down)).astype(np.float32)


def load_clips(paths):
    filters = mel_filters()
    clips = []
    for path in paths:
        rate, signal = wavfile.read(path)
        if rate != SAMPLE_RATE or signal.shape != (160000,) or signal.dtype != np.int16:
            raise ValueError(f'Unexpected WAV format in {path}')
        _, _, spectrum = stft(signal.astype(np.float32) / 32768, fs=rate,
                              nperseg=FFT_SIZE, noverlap=512, boundary=None, padded=False)
        frames = np.log(np.maximum(filters @ (abs(spectrum) ** 2), 1e-10)).T
        usable = len(frames) // CONTEXT * CONTEXT
        clips.append(frames[:usable].reshape(-1, CONTEXT * MELS))
    return np.stack(clips)


def epoch_features(clips, scaler):
    return scaler.transform(clips.reshape(-1, CONTEXT * MELS))


def score(model, scaler, clips):
    features = epoch_features(clips, scaler)
    error = ((model.predict(features) - features) ** 2).mean(1).reshape(clips.shape[:2])
    k = int(np.ceil(error.shape[1] * .1))
    return {'mean': error.mean(1), 'top10': np.partition(error, -k, axis=1)[:, -k:].mean(1)}


def run(root, out):
    training = sorted((root / 'valve/train').glob('normal_id_00_*.wav'))[:200]
    normal = sorted((root / 'valve/test').glob('normal_id_00_*.wav'))
    anomaly = sorted((root / 'valve/test').glob('anomaly_id_00_*.wav'))
    if tuple(map(len, (training, normal, anomaly))) != (200, 100, 119):
        raise ValueError('Expected 200 official training WAVs and the full ID 00 test set (100 normal, 119 anomaly).')
    fit = [p for i, p in enumerate(training) if i % 4 != 0]
    cal = [p for i, p in enumerate(training) if i % 4 == 0]
    test = normal + anomaly
    labels = np.r_[np.zeros(len(normal), dtype=int), np.ones(len(anomaly), dtype=int)]
    manifest = []
    digests = set()
    for role, paths in [('fit', fit), ('calibration', cal), ('test', test)]:
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in digests:
                raise ValueError(f'Duplicate WAV bytes: {path}')
            digests.add(digest)
            manifest.append({'role': role, 'file': str(path.relative_to(root)), 'sha256': digest})
    out.mkdir(parents=True, exist_ok=True)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    fit_x, cal_x, test_x = map(load_clips, (fit, cal, test))
    scaler = StandardScaler().fit(fit_x.reshape(-1, CONTEXT * MELS))
    x = epoch_features(fit_x, scaler)
    rows, predictions = [], []
    for seed in SEEDS:
        t0 = time.perf_counter()
        model = MLPRegressor(hidden_layer_sizes=(96, 16, 96), activation='relu', solver='adam',
                             batch_size=128, learning_rate_init=.001, max_iter=30,
                             tol=0, n_iter_no_change=30, random_state=seed)
        model.fit(x, x)
        elapsed = time.perf_counter() - t0
        parameters = sum(a.size for a in model.coefs_ + model.intercepts_)
        validation = score(model, scaler, cal_x)
        test_scores = score(model, scaler, test_x)
        for method, values in test_scores.items():
            threshold = float(np.sort(validation[method])[-5])
            alerts = values > threshold
            row = dict(seed=seed, method=method, average_precision=average_precision_score(labels, values),
                       roc_auc=roc_auc_score(labels, values),
                       false_positives=int(alerts[:len(normal)].sum()),
                       true_positives=int(alerts[len(normal):].sum()),
                       threshold=threshold, calibration_alerts=int((validation[method] > threshold).sum()),
                       parameters=parameters, fit_seconds=elapsed, epochs=model.n_iter_,
                       first_loss=model.loss_curve_[0], last_loss=model.loss_curve_[-1])
            rows.append(row)
            print(json.dumps(row), flush=True)
            predictions.extend(dict(seed=seed, method=method, file=p.name, label=int(label),
                                    score=float(value), alert=int(alert))
                               for p, label, value, alert in zip(test, labels, values, alerts))
    for filename, records in [('metrics.csv', rows), ('scores.csv', predictions)]:
        with (out / filename).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='Directory containing valve/train and valve/test.')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
