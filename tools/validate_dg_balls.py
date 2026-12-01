"""Refit the v1.3 DG ball corrections directly from their source-image measurements."""
import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from ball_audit import fit
from reproject_motion import project


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def verify(folder):
    cameras = {r['camera_id']: r for r in json.loads((folder / 'source_cameras.json').read_text())['records']}
    fixes = load(folder / 'v1_3_ball_refinements.jsonl.gz')
    audits = load(folder / 'ball_image_fit_audit.jsonl.gz')
    motion = load(folder / 'motion.jsonl.gz')
    if {r['frame'] for r in audits} != {r['frame'] for r in motion if r['ball_m'] is not None}:
        raise ValueError('DG image audit and public ball-valid frame sets differ')
    distances = []
    for row in audits:
        obs = row['inlier_centers']
        def residual(x):
            return np.concatenate([project([x], cameras[v])[0] - [u, w] for v,u,w in obs])

        estimate = least_squares(residual, fit(obs, cameras)).x
        distance = float(np.linalg.norm(estimate - row['image_fit_xyz_m']))
        if distance > 1e-5:
            raise ValueError(f"Image fit mismatch at frame {row['frame']}")
        if len(obs) < 6 or np.linalg.norm(residual(estimate).reshape(-1,2), axis=1).max() >= 4.0001:
            raise ValueError(f"Insufficient image agreement at frame {row['frame']}")
        if row['applied']:
            frame = motion[row['frame']]
            if frame['ball_provenance'] != 'observed' or frame['ball_m'] != row['image_fit_xyz_m']:
                raise ValueError(f"Published position/provenance mismatch at frame {row['frame']}")
        distances.append(distance)
    observed = [r for r in audits if r['prior_status'] == 'observed']
    strata = {'all': audits, 'v1_2_observed': observed, 'every_tenth_observed_by_rank': observed[::10],
              'v1_2_interpolated': [r for r in audits if r['prior_status'] == 'interpolated'],
              'v1_3_refits': [r for r in audits if r['applied']]}
    report = {}
    for name, group in strata.items():
        displacement = [np.linalg.norm(np.subtract(r['image_fit_xyz_m'],r['old_xyz_m'])) for r in group]
        center_error = [r['median_fit_px'] for r in group]
        report[name] = dict(frames=len(group), frame_ids=[r['frame'] for r in group],
                            inlier_views=sum(len(r['inlier_centers']) for r in group),
                            displacement_m_p50_p90_max=np.quantile(displacement,[.5,.9,1]).tolist(),
                            median_inlier_px_p50_p90=np.quantile(center_error,[.5,.9]).tolist())
    return cameras, fixes, report, max(distances)


def write_overlay(cameras, fixes, source, output):
    selected = {r['frame']: r for r in fixes if r['frame'] in (19,172,190,191)}
    views = (0,8,16,24)
    tiles = {i: [] for i in selected}
    for camera in views:
        clips = list(source.rglob(f'{camera}.mp4'))
        if not clips:
            raise ValueError(f'Missing original DG camera file {camera}.mp4')
        cap = cv2.VideoCapture(str(clips[0]))
        c = cameras[camera]
        for i, row in selected.items():
            old, new = project([row['initial_xyz_m'], row['refit_xyz_m']], c)
            mid = np.rint((old + new) / 2).astype(int)
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode DG camera {camera} frame {i}')
            rad = 49
            x,y = mid
            image = cv2.copyMakeBorder(image, rad, rad, rad, rad, cv2.BORDER_CONSTANT)
            crop = cv2.resize(image[y:y+2*rad+1,x:x+2*rad+1], (198,198), interpolation=cv2.INTER_NEAREST)
            for uv, color in [(old,(255,0,255)),(new,(0,255,0))]:
                center = np.rint(2*(uv-mid+rad)+.5).astype(int)
                cv2.circle(crop,tuple(center),4,color,1)
                for a,b in [((-15,0),(-8,0)),((8,0),(15,0)),((0,-15),(0,-8)),((0,8),(0,15))]:
                    cv2.line(crop,tuple(center+a),tuple(center+b),color,1)
            tile = cv2.copyMakeBorder(crop,0,20,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
            cv2.putText(tile, f'DG frame {i} cam {camera}', (3,213), cv2.FONT_HERSHEY_SIMPLEX,
                        .43, (5,5,5), 1, cv2.LINE_AA)
            tiles[i].append(tile)
        cap.release()
    if not cv2.imwrite(str(output), np.vstack([np.hstack(tiles[i]) for i in sorted(tiles)])):
        raise RuntimeError(f'Could not write {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/dg')
    parser.add_argument('--source-videos', type=Path, help='Optional extracted original DG camera videos')
    parser.add_argument('--overlay', type=Path, default=Path('dg-revision.jpg'))
    parser.add_argument('--summary', type=Path, help='Write image audit summary as JSON')
    args = parser.parse_args()
    cams, fixes, report, maximum = verify(args.data)
    if args.summary:
        args.summary.write_text(json.dumps(report, indent=2)+'\n')
    print(f"{report['all']['frames']} image estimates checked, {len(fixes)} applied, maximum repeat-fit deviation {maximum:.3g} m.")
    if args.source_videos:
        write_overlay(cams, fixes, args.source_videos, args.overlay)


if __name__ == '__main__':
    main()
