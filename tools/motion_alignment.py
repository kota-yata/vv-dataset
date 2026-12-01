"""Compare synchronized and time-shifted player locations against the ball.

Uses the released per-frame landmarks. Quantiles summarize the offset draws
within a clip, rather than uncertainty across matches.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def measure(players, ball):
    nearest = np.nanmin(np.linalg.norm(players - ball[:, None], axis=2), axis=1)
    if not np.isfinite(nearest).all():
        raise ValueError('A sampled frame lacks any usable player centers')
    return np.array([np.mean(nearest), np.mean(nearest <= 2.)])


def analyze(path):
    with gzip.open(path,'rt') as f:
        motion = [json.loads(line) for line in f]
    n = len(motion)
    assert [r['frame'] for r in motion] == list(range(n))
    ids = sorted({p['id'] for r in motion for p in r['players']})
    pos = np.full((n,len(ids),2), np.nan)
    ball = np.full((n,2), np.nan)
    for i, r in enumerate(motion):
        if r['ball_m'] is not None:
            ball[i] = r['ball_m'][:2]
        for p in r['players']:
            hips = p['landmarks_m'][11:13]
            if all(v is not None for v in hips):
                pos[i,ids.index(p['id'])] = np.mean(hips,axis=0)[:2]
    valid = np.isfinite(ball).all(axis=1)
    actual = measure(pos[valid],ball[valid])
    rng = np.random.default_rng(2027)
    t = np.arange(n)[:, None]
    samples = []
    for _ in range(1000):
        offsets = rng.integers(n, size=len(ids))
        shifted = pos[(t+offsets)%n,np.arange(len(ids))]
        samples.append(measure(shifted[valid],ball[valid]))
    counts = np.isfinite(pos[:,:,0]).sum(axis=1)
    return dict(frames=n,ball_frames=int(valid.sum()),track_ids=ids,
                minimum_players_across_native_frames=int(counts.min()),
                seed=2027,draws=len(samples),
                method='Independent per-player uniform circular integer time shifts, including missing hips; ball remains fixed. Horizontal distances to midpoint of two valid hips, on ball-valid frames, including interpolated samples.',
                metric_order=['mean_nearest_pelvis_horizontal_distance_m','fraction_with_a_pelvis_within_2m'],
                synchronized=actual.tolist(),
                shifted_quantiles={str(q):np.quantile(samples,q,axis=0).tolist() for q in (.025,.5,.975)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path, default=Path('results/motion_alignment.json'))
    args = parser.parse_args()
    reports = {seq:analyze(args.data/seq/'motion.jsonl.gz') for seq in ('gz','dg','long360')}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps({seq:r['synchronized'] for seq,r in reports.items()}))


if __name__=='__main__':
    main()
