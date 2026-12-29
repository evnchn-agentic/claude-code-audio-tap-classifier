"""Hit times from audio. Writes output/hits.json on the video's clock (see VIDEO_LEAD)."""
import json
import os

import librosa
import numpy as np

SR, HOP = 22050, 512
VIDEO_LEAD = 0.13  # s: block flashes in the truth come this much before their sound. Belongs to this video, not to the detector
QUIET_DB = 10.0  # drop onsets whose treble is this far below the song's median onset


def onsets(y):
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    return librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, backtrack=False, units='time', delta=0.05, wait=3)


def treble_db(y, times):
    """Level above 2 kHz around each onset."""
    power = np.abs(librosa.stft(y, n_fft=1024, hop_length=128)) ** 2
    treble = power[librosa.fft_frequencies(sr=SR, n_fft=1024) >= 2000].sum(axis=0)
    frames = (np.asarray(times) * SR / 128).astype(int)
    return np.array([10 * np.log10(treble[max(0, i - 4):i + 6].mean() + 1e-9) for i in frames])


def detect(path='mysterious_audio.wav'):
    """Hit times in seconds on the audio's own clock."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    y = y[:int((len(y) / SR - 10.0) * SR)]  # last 10 s are credits
    merged = []
    for t in sorted({round(float(t), 3) for x in (librosa.effects.hpss(y, margin=(1.0, 2.0))[1], y) for t in onsets(x)}):
        if merged and t - merged[-1] < 0.03:
            merged[-1] = (merged[-1] + t) / 2
        else:
            merged.append(t)
    if not merged:
        return merged
    level = treble_db(y, merged)
    return [t for t, db in zip(merged, level) if db > np.median(level) - QUIET_DB]


if __name__ == '__main__':
    os.makedirs('output', exist_ok=True)
    json.dump([t - VIDEO_LEAD for t in detect() if t >= VIDEO_LEAD], open('output/hits.json', 'w'))
