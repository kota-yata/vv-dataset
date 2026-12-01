"""Benchmark the three released analytic surface streams using native XYZRGB.

Download and unpack each clip under SURFACES/gz, SURFACES/dg, SURFACES/long360
or generate those directories with generate_surface.py. Requires NumPy.

Use the paired outputs for comparing views. All metrics in those outputs are
sampled at the same timestamps in both views. Missing ball targets are omitted,
and 200-ms stale requests require six consecutive valid frames.
"""
import argparse
import csv
import gzip
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import zlib

import numpy as np
from tile_workload import CELL_WIDTHS_M, DELAY, EYE_M, FIXED_TARGET_M, FPS, HORIZONTAL_FOV_DEG, evaluate, process_frame

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('surfaces',type=Path)
    parser.add_argument('--layer',choices=['native','optical'],default='native')
    parser.add_argument('--tile-widths',type=int,nargs='+',choices=CELL_WIDTHS_M,default=list(CELL_WIDTHS_M))
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--output',type=Path,default=Path('results'))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--delay-frames',type=int,default=DELAY,help='request age in frames at 25 Hz')
    args=parser.parse_args()
    if args.delay_frames < 0:
        parser.error('--delay-frames must be non-negative')
    reports={}
    frame_rows=[]
    for seq in ('gz','dg','long360'):
        with gzip.open(args.data/seq/'motion.jsonl.gz','rt') as f:
            motion=[json.loads(line) for line in f]
        assert [r['frame'] for r in motion] == list(range(len(motion)))
        available=[r['ball_m'] is not None for r in motion]
        # Supply a harmless target for frames where only fixed-camera results are used.
        paths=[args.surfaces/seq/(f'frame_{i:06d}.ply' if args.layer=='native' else f'frame_{i:06d}/hull_30views_5mm.ply') for i in range(len(motion))]
        jobs=[(paths[i], np.array(r['ball_m']) if available[i] else FIXED_TARGET_M, args.tile_widths)
              for i,r in enumerate(motion)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tiles=list(pool.map(process_frame,jobs))
        rows,paired=evaluate(tiles,available,args.delay_frames)
        _,unpaired=evaluate(tiles,delay_frames=args.delay_frames)
        reports[seq]=dict(frames=len(motion),valid_ball_frames=sum(available),paired=paired,
                          fixed_all_frames=[r for r in unpaired if r['view']=='fixed'])
        frame_rows.extend([dict(sequence=seq,**r) for r in rows])
        print(seq, len(motion), 'frames processed',flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    prefix='procedural_workload' if args.layer=='native' else 'optical_workload'
    with (args.output/(prefix+'_frames.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=frame_rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(frame_rows)
    metadata=dict(fps=FPS,tile_edges_m=args.tile_widths,tile_origin_m=[0,0,0],
                  position_m=EYE_M.tolist(),fixed_look_at_m=FIXED_TARGET_M.tolist(),
                  ball_look_at='published ball_m (including flagged interpolation); omit null targets',
                  hfov_deg=HORIZONTAL_FOV_DEG,aspect_ratio='16:9',delay_frames=args.delay_frames,
                  code='zlib level 1, independent frame/tile; 15 bytes per XYZRGB vertex before compression; native PLY order; no headers except zlib stream; IDs excluded',
                  recall=f'pooled in-frustum points in occupied tiles requested at t-{args.delay_frames}; requires {args.delay_frames+1} consecutive valid frames',
                  churn='mean Jaccard distance of adjacent requested sets on consecutive valid frame pairs',
                  python=platform.python_version(),numpy=np.__version__,zlib=zlib.ZLIB_RUNTIME_VERSION)
    (args.output/(prefix+'_summary.json')).write_text(json.dumps(dict(config=metadata,sequences=reports),indent=2)+'\n')


if __name__=='__main__':
    main()
