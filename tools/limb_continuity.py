"""Measure frame-to-frame changes in the length of eight limb segments."""
import argparse
import gzip
import json
from collections import defaultdict
from math import dist
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEGMENTS = {
    'upper_arm': ('shoulder', 'elbow'),
    'forearm': ('elbow', 'wrist'),
    'thigh': ('hip', 'knee'),
    'shin': ('knee', 'ankle'),
}
JOINTS = ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
          'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
          'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee',
          'right_knee', 'left_ankle', 'right_ankle')


def lengths(player, left, right):
    indices = (JOINTS.index(left), JOINTS.index(right))
    if any(player['provenance'][i] != 'observed' for i in indices):
        return None
    measured = dist(*(player['landmarks_m'][i] for i in indices))
    fitted = player['fitted_m']
    fit_length = dist(fitted[left], fitted[right]) if left in fitted and right in fitted else None
    return measured, fit_length


def statistics(observations):
    values = [o['delta_m'] for o in observations]
    if not values:
        return {'n': 0}
    return {'n': len(values), 'above_0.10_m': sum(v > .10 for v in values),
            'p50_m': float(np.median(values)), 'p95_m': float(np.quantile(values, .95)),
            'p99_m': float(np.quantile(values, .99)), 'max_m': max(values)}


def analyze(path):
    by_segment = defaultdict(list)
    fitted_changes = []
    example = []
    prior = {}
    prev_frame = None
    with gzip.open(path, 'rt') as stream:
        for row in map(json.loads, stream):
            frame = row['frame']
            current = {}
            for player in row['players']:
                track = player['id']
                for side in ('left', 'right'):
                    for part, (a, b) in SEGMENTS.items():
                        segment = f'{side}_{part}'
                        key = (track, segment)
                        pair = lengths(player, f'{side}_{a}', f'{side}_{b}')
                        if pair is None:
                            continue
                        current[key] = pair
                        if path.parent.name == 'dg' and track == 2 and segment == 'right_forearm' and frame in (160, 161, 162):
                            example.append(dict(frame=frame, observed_m=pair[0], fitted_m=pair[1]))
                        if key not in prior or frame != prev_frame + 1:
                            continue
                        old = prior[key]
                        by_segment[segment].append(dict(track=track, end_frame=frame,
                            segment=segment, previous_m=old[0], current_m=pair[0], delta_m=abs(pair[0]-old[0])))
                        if old[1] is not None and pair[1] is not None:
                            fitted_changes.append(dict(delta_m=abs(pair[1]-old[1])))
            prev_frame, prior = frame, current
    all_obs = [x for rows in by_segment.values() for x in rows]
    return dict(observed=statistics(all_obs),
                fitted_on_eligible_observed_pairs=statistics(fitted_changes),
                by_segment={s:statistics(rows) for s, rows in sorted(by_segment.items())},
                flagged=sorted((x for x in all_obs if x['delta_m'] > .10),
                               key=lambda x: (-x['delta_m'],x['end_frame'],x['track'])),
                **({'dg_track_2_right_forearm':example} if example else {}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path, default=ROOT/'results/limb_continuity.json')
    args = parser.parse_args()
    result = {s:analyze(args.data/s/'motion.jsonl.gz') for s in ('gz','dg','long360')}
    args.output.write_text(json.dumps(result, indent=2)+'\n')
