"""Summarize released court trajectories. Run from the repository root."""
import gzip
import json
from collections import Counter
from pathlib import Path
import numpy as np


def profile(sequence):
    label = sequence['sequence']
    with gzip.open(Path('data') / label.lower() / 'motion.jsonl.gz', 'rt') as stream:
        frames = [json.loads(line) for line in stream]
    balls = np.asarray([f['ball_m'] for f in frames if f['ball_m'] is not None])
    counts = Counter()
    present = complete = 0
    for frame in frames:
        present += len(frame['players'])
        for player in frame['players']:
            counts.update(player['provenance'])
            complete += all(j is not None for j in player['landmarks_m'])
    return dict(sequence=label, frames=len(frames), balls=len(balls),
                ball_horizontal_diameter_m=float(np.linalg.norm(balls[:,None,:2]-balls[None,:,:2],axis=2).max()),
                nominal_player_frames=10*len(frames), listed_player_frames=present,
                player_frames_with_all_17_landmarks=complete, status_counts=counts)


if __name__ == '__main__':
    profiles = [profile(s) for s in json.loads(Path('data/sequences.json').read_text())]
    print(json.dumps(profiles, indent=2))
