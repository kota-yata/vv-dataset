"""Measure horizontal ball-to-player proximity before and after temporal shifts.

Run from any directory with Python >=3.10 and NumPy. Adjacent frames are
correlated; quantiles below describe offset combinations and are not confidence
intervals for games. No ball-possession or viewer annotations are used.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def load_xy(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return rows, np.array([[float(r['x_m']), float(r['y_m'])] for r in rows])


def metrics(players, ball):
    nearest = np.linalg.norm(players-ball[:, None],axis=2).min(axis=1)
    return np.array([np.mean(nearest), np.mean(nearest<=2.)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ball',type=Path,default=HERE/'gz_ball_view_targets.csv')
    parser.add_argument('--players',type=Path,default=HERE/'gz_player_centers.csv')
    parser.add_argument('--output',type=Path,default=Path('results/motion_alignment.json'))
    args = parser.parse_args()
    ball_rows, ball = load_xy(args.ball)
    player_rows, positions = load_xy(args.players)
    n = len(ball)
    ids = sorted({int(r['track_id']) for r in player_rows})
    assert [int(r['frame']) for r in ball_rows] == list(range(n))
    keys = [(int(r['frame']),int(r['track_id'])) for r in player_rows]
    assert keys == [(i,tid) for i in range(n) for tid in ids]
    positions = positions.reshape(n,len(ids),2)
    observed = metrics(positions,ball)
    rng = np.random.default_rng(2027)
    time = np.arange(n)[:,None]
    shifts = np.stack([metrics(positions[(time+rng.integers(n,size=len(ids)))%n,np.arange(len(ids))], ball)
                       for _ in range(1000)])
    result = dict(frames=n,track_ids=ids,seed=2027,draws=len(shifts),
                  method='Independent per-player uniform circular integer time offsets; ball trajectory remains fixed. Horizontal distances between centers, including airborne ball samples.',
                  metric_order=['mean_nearest_pelvis_horizontal_distance_m','fraction_with_a_pelvis_within_2m'],
                  synchronized=observed.tolist(),
                  shifted_quantiles={str(q):np.quantile(shifts,q,axis=0).tolist() for q in (.025,.5,.975)})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
