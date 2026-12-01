"""Recompute the GZ avatar RGB visual-hull statistics from published numeric records."""
from pathlib import Path
from statistics import mean, median
import json

RESULTS = Path(__file__).resolve().parents[1] / 'results' / 'gz_visual_hull'


def load(name):
    return json.loads((RESULTS / name).read_text())


def summarize():
    counts = load('frame_counts.json')
    balls = load('airborne_ball_comparison.json')['frames']
    silhouettes = load('heldout_silhouette_comparison.json')['frames']
    per_rig = {}
    for label,key in [('previous','previous_frames'),('courtside','frames')]:
        frames = counts[key]
        sizes = [f['point_count'] for f in frames]
        errors = [r[label]['median_abs_radial_error_mm'] for r in balls if r[label]['points'] > 0]
        iou = {level: mean(row[label][level] for row in silhouettes)
               for level in ('12','20','28')}
        per_rig[label] = {
            'frames': len(sizes),
            'points_per_frame_min_max': [min(sizes), max(sizes)],
            'total_points': sum(sizes),
            'fraction_fallback_gray': sum(r['uncolored_points'] for r in frames)/sum(sizes),
            'matched_ball_frames': len(errors),
            'median_absolute_ball_surface_residual_mm': median(errors),
            'heldout_silhouette_test_frames': len(silhouettes),
            'heldout_iou_by_threshold': iou,
        }
    return per_rig


if __name__ == '__main__':
    print(json.dumps(summarize(), indent=2))
