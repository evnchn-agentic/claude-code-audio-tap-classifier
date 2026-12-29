"""The detector must beat luck by a wide margin. Fails if VIDEO_LEAD is dropped. Run: python test_score.py"""
import json

import detect_hits
import score

spec = json.load(open('frozen/truth_dev.json'))
f1, _, _, _, floor, p95 = score.score([t - detect_hits.VIDEO_LEAD for t in detect_hits.detect('mysterious.opus')], spec)
assert f1 > p95 + 0.2, f'F1 {f1:.1%} is too close to luck ({floor:.1%}, 95th percentile {p95:.1%})'
print(f'ok: F1 {f1:.1%}, luck {floor:.1%}')
