# GZ RGB visual-hull diagnostics

The files here report measurements made on the 250-frame RGB visual-hull reconstruction of the GZ avatar replay. Its PLY grid pitch was 5 mm, the cameras had 2048 × 1080 RGB output, and each surface was inferred from calibrated foreground silhouettes. This separate experiment has 1.12–1.33 million points per frame. The three native analytic sequences in the public release have different geometry, point counts and colors. The diagnostics can be inspected independently of the avatar assets.

- `frame_counts.json` reports per-frame surface and color counts for the low-goal camera layout. Amounts are counts of points, not 3D error measurements.
- `airborne_ball_comparison.json` compares two 30-camera rigs on frames with ball-center height at least 3 m. It measures the median absolute radial error of points within 0.24 m of the reference center against a 0.12 m sphere.
- `heldout_silhouette_comparison.json` compares rendered point footprints against an estimated foreground silhouette in an unused game camera; three 8-bit thresholds are reported on 25 timestamps. This measures 2D agreement in the synthetic experiment.
- In both comparisons `previous` is the courtside rig before specific goal avoidance. `courtside` is the adjusted rig with the baselines' cameras placed below and beside the basket supports.
- The associated archive-independent [frame CSV](../tile_workload_frames.csv) and [summary](../tile_workload_summary.json) report tile workload measurements on the low-goal reconstruction. The native analytic release has its own [publicly reproducible workload](../procedural_workload_summary.json).

### Recalculate the published statistics

From the repository root, run `python3 tools/summarize_hull.py` (Python standard library). It prints the range and total of frame sizes; the sum of fallback-gray points divided by the sum of all points; the median over the per-frame ball residual medians; and the arithmetic mean of frame silhouette IoUs for each threshold. `frame_counts.json` contains both layouts under `frames` (low-goal) and `previous_frames` (standard courtside).
