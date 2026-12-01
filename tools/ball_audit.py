"""Check released basketball estimates against source-image centers and temporal controls.

Optional contact sheets reproject the recorded candidates into original source videos.
The split-camera distances measure the stability of a selected candidate. A spurious
orange object can be geometrically consistent across many cameras.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from motion_alignment import measure
from reproject_motion import project


ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = ('gz', 'dg', 'long360')


def read_rows(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def description(v):
    return {k: float(np.quantile(v, q)) for k, q in [('min', 0), ('median', .5), ('p90', .9), ('max', 1)]}


def fit(observations, cameras):
    rows = []
    for camera, u, v in observations:
        calibration = cameras[camera]
        image_point = np.array([[[u, v]]], dtype=np.float64)
        x, y = cv2.undistortPoints(image_point, np.array(calibration['K']),
                                   np.array(calibration['distortion']))[0, 0]
        projection = np.column_stack((calibration['camera_from_world'], calibration['translation_m']))
        rows.extend((x * projection[2] - projection[0], y * projection[2] - projection[1]))
    _, _, vh = np.linalg.svd(np.array(rows), full_matrices=False)
    return vh[-1, :3] / vh[-1, 3]


def compare_motion(frames, revisions, refits):
    n = len(frames)
    ids = sorted({p['id'] for row in frames for p in row['players']})
    positions = np.full((n, len(ids), 2), np.nan)
    ball = np.full((n, 2), np.nan)
    for i, row in enumerate(frames):
        if row['ball_m'] is not None:
            ball[i] = row['ball_m'][:2]
        for player in row['players']:
            hips = player['landmarks_m'][11:13]
            if all(h is not None for h in hips):
                positions[i, ids.index(player['id'])] = np.mean(hips, axis=0)[:2]
    observed = np.array([r['ball_provenance'] == 'observed' for r in frames])
    valid = np.isfinite(ball[:, 0])
    v12 = ball.copy()
    v12_observed = observed.copy()
    for row in refits:
        v12[row['frame']] = row['initial_xyz_m'][:2]
        v12_observed[row['frame']] = row['status'] == 'observed'
    previous = v12.copy()
    for row in revisions:
        previous[row['frame']] = row['prior_xyz_m'][:2]
    output = {}
    for name, target, mask in [('v1_0_all', previous, np.isfinite(previous[:, 0])),
                              ('v1_2_all', v12, np.isfinite(v12[:, 0])), ('v1_2_observed_only', v12, v12_observed),
                              ('v1_3_all', ball, valid), ('v1_3_observed_only', ball, observed)]:
        # One common cyclic shift preserves relative player timing and the instantaneous formation.
        controls = np.array([measure(np.roll(positions, offset, axis=0)[mask], target[mask])
                             for offset in range(n)])
        output[name] = dict(n=int(mask.sum()), synchronized=measure(positions[mask], target[mask]).tolist(),
                            common_shift_median=np.median(controls, axis=0).tolist())
    return output


def hide_observed_intervals(motion):
    """Hide one to three consecutive centers inside fully observed native intervals."""
    xyz = np.array([row['ball_m'] if row['ball_provenance'] == 'observed' else [np.nan]*3
                    for row in motion])
    report = {}
    for gap in (1, 2, 3):
        errors = []
        for first in range(len(xyz) - gap - 1):
            window = xyz[first:first+gap+2]
            if not np.isfinite(window).all():
                continue
            predicted = np.linspace(window[0], window[-1], gap+2)[1:-1]
            errors.extend(np.linalg.norm(predicted - window[1:-1], axis=1))
        report[gap] = dict(windows=len(errors)//gap, evaluated_centers=len(errors),
                           Euclidean_error_m=description(errors))
    return report


def analyze(data, decisions, revisions, sequence):
    folder = data / sequence
    cameras = {v['camera_id']: v for v in json.loads((folder / 'source_cameras.json').read_text())['records']}
    motion = read_rows(folder / 'motion.jsonl.gz')
    candidates = read_rows(folder / 'ball_source_observations.jsonl.gz')
    correction_file = folder / 'v1_3_ball_refinements.jsonl.gz'
    refits = read_rows(correction_file) if correction_file.exists() else []
    effective = {r['frame']: r for r in candidates}
    for row in refits:
        frame = row['frame']
        if motion[frame]['ball_provenance'] != 'observed' or motion[frame]['ball_m'] != row['refit_xyz_m']:
            raise ValueError('Motion is inconsistent with the v1.3 source refit')
        effective[frame] = dict(frame=frame, candidate_m=row['refit_xyz_m'], image_centers=row['inlier_centers'])
    candidates = list(effective.values())
    rejected = {r['frame'] for r in decisions if r['sequence'] == sequence and r['decision'] == 'shoe'}
    changes = [r for r in revisions if r['sequence'] == sequence]
    for change in changes:
        frame = motion[change['frame']]
        if frame['ball_provenance'] != 'missing' or frame['ball_m'] is not None:
            raise ValueError('Motion is inconsistent with the v1.2 correction table')
    supports, residuals, splits = [], [], []
    rejected_rows = []
    for r in candidates:
        obs = sorted(r['image_centers'])
        uv_error = [float(np.linalg.norm(project([r['candidate_m']], cameras[camera])[0] - [u, v]))
                    for camera, u, v in obs]
        split = float(np.linalg.norm(fit(obs[::2], cameras) - fit(obs[1::2], cameras)))
        if r['frame'] in rejected:
            rejected_rows.append(dict(frame=r['frame'], cameras=len(obs), median_inlier_px=float(np.median(uv_error)),
                                      split_m=split))
            continue
        residuals.append(float(np.median(uv_error)))
        supports.append(len(obs))
        splits.append(split)
    labels = Counter(r['decision'] for r in decisions if r['sequence'] == sequence)
    return dict(verified_frames=len(supports), support_cameras=description(supports),
                per_frame_median_inlier_px=description(residuals), disjoint_view_fits_distance_m=description(splits),
                targeted_visual_audit=dict(labels), rejected_candidate_fits=rejected_rows,
                revised_frames=[r['frame'] for r in changes],
                interpolation_withheld_windows=hide_observed_intervals(motion),
                v1_3_source_refits=len(refits), proximity=compare_motion(motion, changes, refits))


def contact_sheets(data, decisions, video_dir, output):
    """Expects directories gz/, dg/, long360/ holding camera MP4s as in the upstream archives."""
    for sequence in SEQUENCES:
        clips = sorted(video_dir.joinpath(sequence).rglob('*.mp4'))
        cameras = json.loads((data / sequence / 'source_cameras.json').read_text())['records']
        selection = [r for r in decisions if r['sequence'] == sequence]
        cells = {r['frame']: [] for r in selection}
        for camera in (0, 10, 20, 30):
            matches = [p for p in clips if p.stem in (str(camera), f'view_{camera:03d}')]
            if not matches:
                raise ValueError(f'No source video found for {sequence} camera {camera}')
            cap = cv2.VideoCapture(str(matches[0]))
            calibration = cameras[camera]
            for r in selection:
                number = r['frame']
                x, y = np.rint(project([r['reviewed_xyz_m']], calibration)[0]).astype(int)
                tile = np.full((205, 181, 3), 236, dtype=np.uint8)
                if 0 <= x < calibration['width'] and 0 <= y < calibration['height']:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, number)
                    ok, rgb = cap.read()
                    if not ok:
                        raise ValueError(f'Could not decode {sequence} camera {camera} frame {number}')
                    radius = 65 if calibration['width'] == 1920 else 100
                    rgb = cv2.copyMakeBorder(rgb, radius, radius, radius, radius, cv2.BORDER_CONSTANT)
                    tile[:181] = cv2.resize(rgb[y:y+2*radius+1, x:x+2*radius+1], (181, 181))
                    for a, b in [((90,0),(90,12)),((90,168),(90,180)),((0,90),(12,90)),((168,90),(180,90))]:
                        cv2.line(tile, a, b, (0,230,0), 1)
                cv2.putText(tile, f'{sequence} t{number} c{camera}', (3,197),
                            cv2.FONT_HERSHEY_SIMPLEX, .44, (5,5,5), 1, cv2.LINE_AA)
                cells[number].append(tile)
            cap.release()
        if sequence == 'long360':
            examples = [18, 19, 288, 289]
            image = np.vstack([np.hstack(cells[i]) for i in examples])
            if not cv2.imwrite(str(output / 'long360-revision.jpg'), image):
                raise RuntimeError('Could not write Long360 correction image')
        for first in range(0,len(selection),6):
            sheet = np.vstack([np.hstack(cells[r['frame']]) for r in selection[first:first+6]])
            destination = output / f'{sequence}-{first//6+1}.jpg'
            if not cv2.imwrite(str(destination), sheet):
                raise RuntimeError(f'Cannot write {destination}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'data')
    p.add_argument('--decisions', type=Path, default=ROOT/'results/ball_audit/source_image_review.json')
    p.add_argument('--output', type=Path, default=ROOT/'results/ball_audit')
    p.add_argument('--original-videos', type=Path, help='Optionally produce source-image overlays')
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    decisions = json.loads(args.decisions.read_text())
    revisions = json.loads(args.decisions.with_name('v1_2_corrections.json').read_text())
    results = {s: analyze(args.data, decisions, revisions, s) for s in SEQUENCES}
    (args.output/'summary.json').write_text(json.dumps(results, indent=2)+'\n')
    if args.original_videos:
        contact_sheets(args.data, decisions, args.original_videos, args.output)


if __name__ == '__main__':
    main()
