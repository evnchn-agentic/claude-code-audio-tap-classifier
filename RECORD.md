# RECORD: drum hits from audio (Phase 1 of this repo)

**Done when:** `detect_hits.py` scores F1 of at least 80% on the held-out half, using audio only. (Target proposed by an agent on 29 Dec 2026, not set by Evan.)
**Score now:** 72.4% on the held-out half, 72.3% on the dev half. Command: `python detect_hits.py && python score.py` (prints the dev half). Measured 29 Dec 2026.
The held-out half has been used once to choose: a rule was dropped after it showed no gain there. The untouched result, before that choice, was 72.3%. A later independent check needs a new recording.
**Floor:** 40.3% held-out (95th percentile 47.7%), 34.7% dev (43.5%): the same hits moved to random times.
**Ceiling:** unknown. The truth comes from block flashes in the video, and some flashes may have no sound.
**Frozen:** `score.py` and `frozen/truth_dev.json`. Truth is the February output of `extract_ground_truth.py`, merged within 30 ms, 0 to 70.8 s. The rest (70.8 to 141.65 s) is held out: do not look for it, and do not rebuild it from the video.

Setup: `ffmpeg -i mysterious.opus -vn -acodec pcm_s16le -ar 22050 -ac 1 mysterious_audio.wav -y`, Python 3.12, librosa 1.0.1. A ready environment is in `.venv`.

## Attempts (newest first, never edit an old row)
| date | model | score | what it tried | where it got stuck |
|---|---|---|---|---|
| 2026-12-29 | Opus 5.6 | 79.0% dev (floor 31.6%, 95th percentile 42.0%), 72.3% held-out | The old hits were mostly right but on the wrong clock: block flashes in the truth come about 130 ms before their sound, outside the 80 ms tolerance. Subtracting 0.13 s takes the same hits from 42.4% to 72.3%. Then dropping onsets whose level above 2 kHz is over 10 dB below the song's median onset: 79.0%. Three choices made on dev: 0.13 s, 10 dB, 2 kHz | None of 35 other onset settings (raw or percussive signal, hop, threshold, band) helped: at most 72.5% with the lag removed. All of the 10 dB gain comes from one quiet passage (57 to 70 s), so expect little from it elsewhere. (Checked on the held-out half: 72.4% without the rule, 72.3% with it, so it was removed.) A lag that grows with time (1 to 2 ms per second) fitted slightly better on all of dev but predicted later sections worse, so the lag is constant; if it does grow, the held-out half will suffer |
| 2026-02-10 | Opus 4.6 | 42.4% dev, 36.4% held-out (written then as 49.7% recall, 35.3% precision, with a looser matcher) | Onsets from librosa on the raw and the percussive (HPSS) signal, merged within 30 ms. Fixed threshold (delta 0.05, wait 3) | Reported recall and precision with no floor, so nobody saw the score was luck. It then moved on to Phase 2 |

## What Evan disagreed with
Nothing was written down in February. That is a gap, not a sign of agreement.

## Not tried yet
- **Find out why the flash leads the sound.** Ruled out on 29 Dec: the frame timestamps match `frame_idx / fps` all the way through, and the audio track starts only 7 ms late. So the gap is in the picture and sound themselves, or in how `extract_ground_truth.py` picks the flash frame.
- **A lag per scene.** On dev the best lag moves between about 0.06 and 0.15 s from scene to scene. Audio alone cannot give it; it needs scene cuts from the video.
- **Check the truth from 57 to 70 s.** It has about 10 flashes against about 45 clear onsets. Either those sounds have no block, or `extract_ground_truth.py` skipped them (it drops every frame with a large overall change).
- **Near-simultaneous flashes.** 15 neighbouring truth moments are under 80 ms apart, and one onset can match only one of them. Someone would have to check which of them are separate audible hits before a ceiling can be given. Merging them changes the frozen truth, so it is Evan's call.
- **Telling drum hits from melody notes by timbre**, trained on other labelled drum recordings rather than on this song.
