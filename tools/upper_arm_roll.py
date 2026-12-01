"""Measure upper-arm sample rotation across adjacent complete native poses (NumPy)."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from generate_surface import complete, projected, unit

ROOT = Path(__file__).resolve().parents[1]


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1., 1.))))


def analyze(path):
    previous = {}
    adjacent, slow_axes, observed_slow_axes = 0, 0, 0
    events = []
    with gzip.open(path, 'rt') as stream:
        for index, frame in enumerate(map(json.loads, stream)):
            assert frame['frame'] == index
            current = {}
            for person in frame['players']:
                if not complete(person):
                    continue
                j = np.asarray(person['landmarks_m'])
                torso_up = unit(j[5:7].mean(axis=0) - j[11:13].mean(axis=0))
                shoulder_guide = projected(torso_up, j[5] - j[6])
                for side, label in enumerate(('left', 'right')):
                    shoulder, elbow = 5 + side, 7 + side
                    axis = unit(j[elbow] - j[shoulder])
                    diameter = projected(axis, shoulder_guide)
                    observed = all(person['provenance'][k] == 'observed' for k in (shoulder, elbow))
                    key = person['id'], label
                    current[key] = axis, diameter, observed
                    if key not in previous:
                        continue
                    adjacent += 1
                    old_axis, old_diameter, was_observed = previous[key]
                    axis_angle = angle_deg(axis, old_axis)
                    if axis_angle >= 20.:
                        continue
                    slow_axes += 1
                    measured = observed and was_observed
                    observed_slow_axes += int(measured)
                    swing = angle_deg(diameter, old_diameter)
                    if swing > 90.:
                        events.append(dict(frame_from=index-1, frame_to=index, track_id=key[0],
                                           side=label, axis_deg=round(axis_angle, 4),
                                           diameter_deg=round(swing, 4), observed_endpoints=measured))
            previous = current
    return dict(adjacent_arm_transitions=adjacent, axis_under_20_deg=slow_axes,
                events=len(events), observed_endpoints_axis_under_20_deg=observed_slow_axes,
                observed_endpoint_events=sum(e['observed_endpoints'] for e in events), details=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path, default=ROOT/'results/upper_arm_roll.json')
    args = parser.parse_args()
    report = dict(
        definition='One transition per side and track in adjacent 25 Hz timestamps with complete native poses. An event requires shoulder-to-elbow axis change <20 degrees and directed first-ring sample diameter change >90 degrees in world coordinates.',
        diameter='The angle-zero tube basis in generate_surface.py gives the diameter oriented from first-ring sample 12 to sample 0: (3308 to 3296) on the left arm and (6340 to 6328) on the right. Circular tube cross-sections do not identify physical skin orientation.',
        provenance='Observed-endpoint subset requires shoulder and elbow marked observed in both timestamps. Other landmarks driving the torso guide may be interpolated.',
        sequences={seq: analyze(args.data/seq/'motion.jsonl.gz') for seq in ('gz','dg','long360')})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
