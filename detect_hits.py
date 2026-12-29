"""Hit times from audio, as cross_validate.py detected them in Feb 2026. Writes output/hits.json."""
import json
import os

import librosa
import numpy as np

SR, HOP = 22050, 512


def onsets(y):
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    return librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, backtrack=False, units='time', delta=0.05, wait=3)


def detect(path='mysterious_audio.wav'):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y = y[:int((len(y) / SR - 10.0) * SR)]  # last 10 s are credits
    merged = []
    for t in sorted({round(float(t), 3) for x in (librosa.effects.hpss(y, margin=(1.0, 2.0))[1], y) for t in onsets(x)}):
        if merged and t - merged[-1] < 0.03:
            merged[-1] = (merged[-1] + t) / 2
        else:
            merged.append(t)
    return merged


if __name__ == '__main__':
    os.makedirs('output', exist_ok=True)
    json.dump(detect(), open('output/hits.json', 'w'))
