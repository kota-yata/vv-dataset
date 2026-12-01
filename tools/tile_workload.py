"""Evaluate per-frame GZ tile selection from an input sequence of XYZRGB PLYs.

Requires Python >=3.10 and NumPy. The sidecar lists the ball directions' aim
points in the PLY world frame. Geometry remains at native precision and rate.
"""
import argparse
import csv
import json
import math
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import zlib

import numpy as np

FPS = 25
CELL_WIDTHS_M = (1, 2, 4)
EYE_M = np.array([14., -12., 3.])
FIXED_TARGET_M = np.array([14., 2., 1.3])
VIEWS = ('fixed', 'ball')
HORIZONTAL_FOV_DEG = 45.
DELAY = 5
POINT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                  ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
# Stable integer identifiers for cells with indices -64 through 63 on each axis.
ID_OFFSET = 64
ID_EXTENT = 2 * ID_OFFSET


def read_points(path):
    with path.open('rb') as f:
        header = []
        while True:
            line = f.readline(1024)
            if not line or len(header) > 100:
                raise ValueError(f'Invalid PLY header: {path}')
            header.append(line.strip().decode('ascii'))
            if header[-1] == 'end_header':
                break
        required = ['property float x', 'property float y', 'property float z',
                    'property uchar red', 'property uchar green', 'property uchar blue']
        props = [v for v in header if v.startswith('property ')]
        annotated = props == required + ['property ushort track_id', 'property ushort sample_id']
        if header[:2] != ['ply', 'format binary_little_endian 1.0'] or not (props == required or annotated):
            raise ValueError(f'Unexpected PLY encoding: {path}')
        count, = [int(v.split()[-1]) for v in header if v.startswith('element vertex ')]
        if annotated:
            # The workload transports geometry and colors. Identifiers remain annotation side data.
            records = np.fromfile(f, dtype=np.dtype(POINT.descr + [('track_id','<u2'),('sample_id','<u2')]))
            points = np.empty(len(records),dtype=POINT)
            for name in POINT.names:
                points[name] = records[name]
        else:
            points = np.fromfile(f, dtype=POINT)
        if len(points) != count:
            raise ValueError(f'Incorrect vertex count: {path}')
        return points


def in_frustum(xyz, target):
    forward = target - EYE_M
    forward /= np.linalg.norm(forward)
    right = np.cross([0., 0., 1.], forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    delta = xyz - EYE_M
    depth = np.einsum('ij,j->i', delta, forward)
    half_width = depth * math.tan(math.radians(HORIZONTAL_FOV_DEG / 2))
    return ((depth > 0) & (np.abs(np.einsum('ij,j->i', delta, right)) <= half_width)
            & (np.abs(np.einsum('ij,j->i', delta, up)) <= half_width * 9/16))


def process_frame(args):
    path, ball, *options = args
    widths = options[0] if options else CELL_WIDTHS_M
    pts = read_points(path)
    xyz = np.column_stack([pts[n] for n in ('x', 'y', 'z')])
    masks = [in_frustum(xyz, target) for target in (FIXED_TARGET_M, ball)]
    frame = {}
    for size in widths:
        ijk = np.floor(xyz / size).astype(np.int32) + ID_OFFSET
        ids = np.ravel_multi_index(ijk.T, (ID_EXTENT,)*3).astype(np.int32)
        order = np.argsort(ids, kind='stable')
        sorted_ids = ids[order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1]
        ends = np.r_[starts[1:], len(pts)]
        payload = memoryview(np.ascontiguousarray(pts[order])).cast('B')
        sizes = [len(zlib.compress(payload[i*POINT.itemsize:j*POINT.itemsize], level=1))
                 for i, j in zip(starts, ends)]
        visible = [np.add.reduceat(m[order], starts, dtype=np.int64) for m in masks]
        frame[size] = {int(k): (b, int(n0), int(n1)) for k, b, n0, n1 in
                       zip(sorted_ids[starts], sizes, visible[0], visible[1])}
        assert all(sum(v[j+1] for v in frame[size].values()) == int(mask.sum()) for j, mask in enumerate(masks))
    return frame


def evaluate(frames, valid=None, delay_frames=DELAY):
    if delay_frames < 0:
        raise ValueError('delay_frames must be non-negative')
    rows = []
    summaries = []
    for size in frames[0]:
        for view_index, view in enumerate(VIEWS, 1):
            history = {}
            selected = []
            for i, frame in enumerate(frames):
                if valid is not None and not valid[i]:
                    continue
                tiles = frame[size]
                required = {k for k, v in tiles.items() if v[view_index]}
                history[i] = required
                can_delay = i >= delay_frames and all(k in history for k in range(i-delay_frames, i))
                candidates = history[i-delay_frames] if can_delay else set()
                stale = candidates.intersection(tiles)
                current_points = sum(v[view_index] for v in tiles.values())
                previous = history.get(i-1, required)
                union = required | previous
                row = dict(frame=i, t_s=i/FPS, view=view, tile_m=size,
                           occupied=len(tiles), requested=len(required),
                           oracle_bytes=sum(tiles[t][0] for t in required),
                           full_bytes=sum(v[0] for v in tiles.values()),
                           in_frustum_points=current_points,
                           stale_covered_points=sum(tiles[t][view_index] for t in stale) if can_delay else '',
                           stale_bytes=sum(tiles[t][0] for t in stale) if can_delay else '',
                           jaccard_distance=(len(required ^ previous)/len(union) if union else 0.) if i-1 in history else '')
                rows.append(row)
                selected.append(row)
            delayed = [r for r in selected if r['stale_bytes'] != '']
            transitions = [r['jaccard_distance'] for r in selected if r['jaccard_distance'] != '']
            visible = sum(r['in_frustum_points'] for r in delayed)
            summaries.append(dict(view=view,tile_m=size,
                                  full_mbps=sum(r['full_bytes'] for r in selected)*8*FPS/len(selected)/1e6,
                                  oracle_mbps=sum(r['oracle_bytes'] for r in selected)*8*FPS/len(selected)/1e6,
                                  delayed_mbps=sum(r['stale_bytes'] for r in delayed)*8*FPS/len(delayed)/1e6 if delayed else None,
                                  mean_frame_jaccard_distance=float(np.mean(transitions)) if transitions else None,
                                  delayed_point_recall=sum(r['stale_covered_points'] for r in delayed)/visible if visible else None,
                                  mean_tiles_requested=float(np.mean([r['requested'] for r in selected])),
                                  oracle_frames=len(selected), delayed_frames=len(delayed), adjacent_frame_pairs=len(transitions)))
    return rows,summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pointclouds', type=Path, help='directory with frame_000000.ply ... frame_000249.ply')
    parser.add_argument('--ball',type=Path,default=Path(__file__).with_name('gz_ball_view_targets.csv'))
    parser.add_argument('--output',type=Path,default=Path('results'))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--delay-frames',type=int,default=DELAY,help='request age in frames at 25 Hz')
    args = parser.parse_args()
    if args.delay_frames < 0:
        parser.error('--delay-frames must be non-negative')
    points = [args.pointclouds/f'frame_{i:06d}.ply' for i in range(250)]
    with args.ball.open() as f:
        targets = list(csv.DictReader(f))
    assert [int(r['frame']) for r in targets] == list(range(250))
    jobs = [(p,np.array([float(r[k]) for k in ('x_m','y_m','z_m')])) for p,r in zip(points,targets)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        frames = []
        for i, frame in enumerate(pool.map(process_frame,jobs)):
            frames.append(frame)
            if (i+1) % 25 == 0:
                print(f'Encoded {i+1}/{len(jobs)} frames',flush=True)
    rows,summaries = evaluate(frames, delay_frames=args.delay_frames)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'tile_workload_frames.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    report = dict(sequence='GZ',frames=len(frames),fps=FPS,tile_edges_m=CELL_WIDTHS_M,
                  tile_origin_m=[0,0,0],tile_id_encoding='floor(component / edge), world-space',
                  position_m=EYE_M.tolist(),fixed_look_at_m=FIXED_TARGET_M.tolist(),
                  ball_look_at='tools/gz_ball_view_targets.csv, current frame, no smoothing',
                  hfov_deg=HORIZONTAL_FOV_DEG,aspect_ratio='16:9',delay_frames=args.delay_frames,
                  compressor='zlib stream DEFLATE level 1, independent frame/tile',
                  coded_bytes='native 15-byte XYZRGB records in stable original order; no request, PLY, index or transport headers',
                  recall=f'sum currently in-frustum points in requested tiles / sum currently in-frustum points, starting at frame {args.delay_frames}; no depth occlusion',
                  churn='mean consecutive nonempty requested-set Jaccard distance over 249 transitions',
                  python=platform.python_version(),numpy=np.__version__,zlib=zlib.ZLIB_RUNTIME_VERSION,summary=summaries)
    (args.output/'tile_workload_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    main()
