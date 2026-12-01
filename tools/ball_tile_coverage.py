"""Measure the native ball samples delivered by five-frame-old ball-following requests."""
import argparse
import csv
import gzip
import json
from collections import deque
from pathlib import Path

import numpy as np

from generate_surface import HEADER, VERTEX
from tile_workload import CELL_WIDTHS_M, DELAY, FPS, ID_EXTENT, ID_OFFSET, in_frustum

ROOT = Path(__file__).resolve().parents[1]


def measure(sequence, surfaces, motion):
    manifest = json.loads((surfaces/'frames.json').read_bytes())
    if manifest['voxel_mm'] != 0 or manifest['fps'] != FPS:
        raise ValueError('Expected unthinned native data at 25 Hz')
    rows = []
    history = deque(maxlen=DELAY)
    with gzip.open(motion, 'rt') as stream:
        for frame, info in zip(map(json.loads, stream), manifest['frames'], strict=True):
            index = frame['frame']
            assert index == info['frame']
            if frame['ball_m'] is None:
                history.clear()
                continue
            path = surfaces/f'frame_{index:06d}.ply'
            with path.open('rb') as f:
                header = HEADER.format(count=info['points']).encode()
                if f.read(len(header)) != header:
                    raise ValueError(f'Unexpected native PLY layout: {path}')
                cloud = np.fromfile(f, VERTEX)
            assert len(cloud) == info['points']
            visible = cloud[in_frustum(cloud['position'], np.asarray(frame['ball_m']))]
            ball = visible['track_id'] == 0
            targets = int(ball.sum())
            requests = {}
            for size in CELL_WIDTHS_M:
                cells = np.floor(visible['position']/size).astype(np.int32) + ID_OFFSET
                tile_ids = np.ravel_multi_index(cells.T, (ID_EXTENT,)*3)
                requests[size] = np.unique(tile_ids)
                if len(history) == DELAY:
                    covered = np.isin(tile_ids, history[0][size])
                    rows.append(dict(sequence=sequence, frame=index, tile_m=size,
                                     all_in_frustum=len(visible), all_delivered=int(covered.sum()),
                                     ball_in_frustum=targets, ball_delivered=int(covered[ball].sum())))
            history.append(requests)
    return rows


def summarize(rows):
    data = {}
    for size in CELL_WIDTHS_M:
        selected = [r for r in rows if r['tile_m'] == size]
        ball = sum(r['ball_in_frustum'] for r in selected)
        covered = sum(r['ball_delivered'] for r in selected)
        all_points = sum(r['all_in_frustum'] for r in selected)
        delivered = sum(r['all_delivered'] for r in selected)
        data[size] = dict(frames=len(selected), all_in_frustum=all_points, all_delivered=delivered,
                          all_recall=delivered/all_points, ball_in_frustum=ball, ball_delivered=covered,
                          ball_recall=covered/ball, full_ball_loss_frames=sum(
                              r['ball_in_frustum'] > 0 and r['ball_delivered'] == 0 for r in selected),
                          partial_ball_loss_frames=sum(
                              0 < r['ball_delivered'] < r['ball_in_frustum'] for r in selected))
    return data


def check_against_published(rows, baseline):
    with baseline.open() as f:
        published = {(r['sequence'], int(r['frame']), int(r['tile_m'])):
                     (int(r['in_frustum_points']), int(r['stale_covered_points']))
                     for r in csv.DictReader(f) if r['view'] == 'ball' and r['stale_covered_points']}
    measured = {(r['sequence'], r['frame'], r['tile_m']):
                (r['all_in_frustum'], r['all_delivered']) for r in rows}
    if measured != published:
        raise ValueError('All-point counts disagree with the published per-frame workload')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('surfaces', type=Path, help='Directory with unpacked native gz, dg and long360 subfolders')
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    parser.add_argument('--baseline', type=Path, default=ROOT/'results/procedural_workload_frames.csv')
    args = parser.parse_args()
    rows, scenes = [], {}
    for seq in ('gz','dg','long360'):
        scene = measure(seq, args.surfaces/seq, args.data/seq/'motion.jsonl.gz')
        rows.extend(scene)
        scenes[seq] = summarize(scene)
    check_against_published(rows, args.baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'ball_tile_coverage_frames.csv').open('w') as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    report = dict(fps=FPS, delay_frames=DELAY, tile_widths_m=CELL_WIDTHS_M,
                  method='Current native points inside the ball-following frustum are covered when their tile contained any in-frustum point five timestamps earlier. Require six consecutive valid ball targets. Ball samples use track_id 0. Recall pools sample counts. Full ball loss requires an in-frustum ball and zero covered ball samples.',
                  verification='Per-frame counts for all objects and all three tile widths match procedural_workload_frames.csv.',
                  sequences=scenes)
    (args.output/'ball_tile_coverage.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
