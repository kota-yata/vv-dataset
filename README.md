# MPSVV · Court-scale basketball point cloud video

[Dataset page](https://kota-yata.github.io/vv-dataset/) · [Data terms and credits](LICENSE-Data.md) · [Code license](LICENSE-Code.txt)

MPSVV reconstructs coordinated player and ball motion from three VRU Basketball multiview sequences. The court frame remains fixed across time. The camera rigs have 30 calibrated virtual views per sequence, with mounts 2.5 m beyond the boundaries.

| Sequence | Frames | Duration | Frames with a ball center |
| --- | ---: | ---: | ---: |
| GZ | 250 | 10 s | 250 |
| DG | 250 | 10 s | 117 |
| Long360 | 700 | 28 s | 517 |

## Download the current version

Version 1.3 contains 1,200 timestamps in two aligned point cloud representations and 36,000 RGB images. The native surfaces carry persistent track and sample IDs. The 30-view, 5 mm visual hulls contain XYZ and RGB. GZ, DG and Long360 run at 25 Hz for 10, 10 and 28 seconds. For downloads grouped by layer, sequence and frame range, see the [dataset page](https://kota-yata.github.io/vv-dataset/#sequences) and [machine-readable catalogue](data/downloads-v1.3.json).

The downloader verifies each compressed archive's SHA-256 and extracts it beneath `dataset/surfaces/` or `dataset/optical/`. It requires Python 3 and tar with Zstandard support (on Linux install `zstd`). From the repository root:

```sh
python3 tools/download_dataset.py dataset --list
python3 tools/download_dataset.py dataset --sequences gz --layers native
python3 tools/download_dataset.py dataset --sequences long360 --layers points rgb --frame 18
python3 tools/download_dataset.py dataset
```

The last command downloads every primary archive. The [3 MB GZ example](data/rgb-hull/README.md#try-one-timestamp) includes all 30 inputs and the reconstructed PLY for a single timestamp.

The [v1.3 release](https://github.com/kota-yata/vv-dataset/releases/tag/v1.3) revises 30 DG ball centers using the source camera images. Of these timestamps, 18 had previous observations and 12 had previously been interpolated. DG now has 112 observed centers, five interpolations and 133 missing centers. The revised native samples, 30 RGB views and 5 mm surfaces are included in the current downloads. [Source-image evidence](results/ball_audit/README.md).

Existing v1.2 users can apply the [DG native patch](https://github.com/kota-yata/vv-dataset/releases/download/v1.3/dg-native-30-frame-patch.tar.zst) and [DG RGB/visual-hull patch](https://github.com/kota-yata/vv-dataset/releases/download/v1.3/dg-rgb-hull-30-frame-patch.tar.zst) in their respective extraction roots. For example, run `tar -xf dg-native-30-frame-patch.tar.zst -C dataset/surfaces` and `tar -xf dg-rgb-hull-30-frame-patch.tar.zst -C dataset/optical`. Without earlier downloads, use the versioned downloader above.

The earlier [v1.2 release](https://github.com/kota-yata/vv-dataset/releases/tag/v1.2) supersedes four Long360 ball positions. Source-camera inspection identified red footwear at three original projected centers (frames 18, 19 and 289); one interpolated neighbor (frame 17) depended on a rejected observation. The corrected native, RGB, and image-derived point clouds retain the player surfaces and omit the ball at those times. [Image evidence and annotation protocol](results/ball_audit/README.md).

If you already downloaded v1.0 native and v1.1 optical data, apply the [native patch](https://github.com/kota-yata/vv-dataset/releases/download/v1.2/long360-native-four-frame-patch.tar.zst) in your native extraction directory, and the [RGB/visual-hull patch](https://github.com/kota-yata/vv-dataset/releases/download/v1.2/long360-rgb-hull-four-frame-patch.tar.zst) in your optical extraction directory. Both archives include their updated per-frame checksums. New downloads from the current page include the corrections directly. The earlier [native](https://github.com/kota-yata/vv-dataset/releases/tag/v1.0) and [optical](https://github.com/kota-yata/vv-dataset/releases/tag/v1.1) versions remain available.

## Motion and calibration

Each `data/{gz,dg,long360}/motion.jsonl.gz` is standard gzip-compressed UTF-8 JSON Lines. Each line is one native 25-Hz timestamp. The world frame is left-handed with z up; x runs along the 28 m court and y spans −7.5 to +7.5 m. Positions in the motion files use **metres**. Camera extrinsic translations in `cameras.json` use **centimetres**. For a point in metres, multiply coordinates by 100 before applying the inverse of the stored camera-to-world transform. Camera axes are right, down and forward.

- `frame` is zero-based. `seconds` is time relative to sequence start.
- `ball_m` contains [x,y,z] or null. `ball_provenance` retains the reconstruction source category.
- `players[].id` is a sequence-local track. `landmarks_m` contains 17 estimated joints, preserving missing coordinates as null. `provenance` identifies observed, recovered, interpolated or missing entries. Joint order and observed category counts appear in [sequences.json](data/sequences.json).
- `fitted_m` holds named forward-kinematic limb joint coordinates on the fitted display rig in metres for valid poses. These positions can differ from the landmarks due to rig proportions and animation processing. An empty object denotes an unavailable pose.
- Each sequence has [camera intrinsics and extrinsics](data/gz/cameras.json), an SVG rig layout, and checks of frustum coverage and possible fixture intersections.

### Read a timestamp

Requires Python 3, with no external packages. From a clone of this repository:

```python
import gzip
import json
with gzip.open("data/gz/motion.jsonl.gz", "rt") as frames:
    first = json.loads(next(frames))
print(first["frame"], first["ball_m"], [p["id"] for p in first["players"]])
```

## Native analytic point clouds

Download the `procedural-*` archives from the [current download table](https://kota-yata.github.io/vv-dataset/#sequences). These unthinned, colored surfaces are generated by deterministic sampling of analytic body components attached to the 17 landmarks. The renderer omits players with incomplete landmarks and omits the ball at timestamps with no valid center. The procedural colors and shirt numbers encode local identities; they do not reproduce real appearances or team assignments. Surfaces include occluded sides and overlap between adjacent body components. They are a reference representation of reconstructed motion.

Watch the native-rate videos for [GZ](https://kota-yata.github.io/vv-dataset/media/gz-surface.mp4), [DG](https://kota-yata.github.io/vv-dataset/media/dg-surface.mp4), and [Long360](https://kota-yata.github.io/vv-dataset/media/long360-surface.mp4). The free-standing point clouds contain the dynamic players and ball. The preview adds a court diagram and shadows for spatial context.

Each binary little-endian PLY stores float32 x/y/z in metres, uint8 RGB, uint16 track_id, and uint16 sample_id. Track 0 denotes the ball; an athlete retains a local track identifier across the clip. Within a track, the sampling scheme gives each surface element a corresponding sample ID across visible frames. An extracted sequence includes a manifest (`frames.json`) with per-frame counts, sizes, local IDs, and SHA-256.

Install NumPy in Python 3.10+ to reproduce the surfaces. The following example makes the native and 5 mm thinned versions of the first GZ frame:

```sh
python3 -m pip install numpy
python3 tools/generate_surface.py data/gz/motion.jsonl.gz out/gz-native --frames 0:1
python3 tools/generate_surface.py data/gz/motion.jsonl.gz out/gz-5mm --voxel-mm 5 --frames 0:1
python3 tools/check_sequence.py out/gz-native
```

Omit `--frames` for all frames. The optional cubic filter uses one fixed world origin and selects the sample closest to each occupied cell's center. For archive verification, extract all parts of one sequence into the same directory, then run `python3 tools/check_sequence.py PATH/TO/FRAMES --manifest PATH/TO/frames.json`. The downloadable PLYs preserve the native samples.

## Reproducible experiments

Install NumPy and extract the three native archives under `surfaces/`, obtaining `surfaces/{gz,dg,long360}/frame_000000.ply`. The compressed archives use Zstandard. On macOS use `tar -xf`; on Linux with GNU tar and zstd installed use `tar --zstd -xf`. [Release sizes and SHA-256 digests](data/procedural/assets.json) are available before download.

```sh
mkdir -p surfaces
tar --zstd -xf procedural-gz.tar.zst -C surfaces
tar --zstd -xf procedural-dg.tar.zst -C surfaces
tar --zstd -xf procedural-long360.tar.zst -C surfaces
python3 tools/check_sequence.py surfaces/gz --manifest data/procedural/gz-frames.json
python3 tools/scene_profiles.py
python3 tools/motion_alignment.py
python3 tools/procedural_workload.py surfaces
```

[Per-frame tile selection measurements](results/procedural_workload_frames.csv) and [summaries with experimental settings](results/procedural_workload_summary.json) use one stationary virtual camera looking toward either a fixed target or the available ball centers. Compare fixed and ball-following requests on matched timestamps, with the same tile size, frustum and payload codec. The workloads are scripted viewpoints. [Held-out projection diagnostics](results/source_reprojection.json) compare joint reprojections with image-only detections from excluded real cameras.

The separate 30-camera GZ avatar replay has [per-frame RGB visual-hull diagnostics](results/gz_visual_hull/README.md). Recompute its point-count, color, silhouette and airborne-ball summaries using `python3 tools/summarize_hull.py`. These optical measurements accompany the analytic benchmark as a separate representation.

A subsampled reprojection audit of the released landmarks is also reproducible. Run `python3 -m pip install numpy scipy` then `python3 tools/reproject_motion.py`. For every fifth timestamp, it uses the four initially excluded source-camera calibrations and candidate 2D detections under `data/<sequence>/source_cameras.json` and `validation_detections.jsonl.gz`. The [report](results/released_landmark_reprojection.json) breaks down image-space residuals by landmark provenance and reports unmatched candidates. Automatic detections and calibration estimates are references for this check; they carry their own errors.

Core evaluations are available for both geometry layers. Run `python3 tools/procedural_workload.py dataset/optical --layer optical --tile-widths 2` to reproduce the [5 mm optical workload](results/optical_workload_summary.json). Run `python3 tools/ball_audit.py --help` for the [multiview ball checks](results/ball_audit/README.md). The [RGB reconstruction guide](data/rgb-hull/README.md) describes the camera-count experiment and the [published aggregate](results/rgb_hull_summary.json).


## Source motion and identity evidence

The [source-motion examples](data/source_motion/README.md) recover the initial multiview pose fits at the first synchronized timestamp of each play. Each example supplies the camera observations, geometry and court transform. The [source inference and triangulation programs](tools/source_motion/) also run on the original videos when paired with the specified model downloads. The public motion stream includes subsequent identity repairs and completion of short gaps.

The [identity audit](results/identity_audit/README.md) examines nine close player encounters and two reappearances in the original images. It records sequence-local track mappings and reports unmatched source-view counts by camera. The [ball motion screen](results/ball_audit/motion_screen.md) provides a complementary check on large changes in estimated ball velocity. To vary the age of tile requests in the workload, pass `--delay-frames N` to `tools/procedural_workload.py`; each frame corresponds to 40 ms.

### Sensitivity of sample correspondence and viewport coverage

A native sample ID is persistent within a track and identifies a location in the surface parameterization. When the upper-arm axis approaches the generator's orientation guide, a sample can rotate about the limb without equivalent motion of the shoulder and elbow. For example, Long360 track 6 frames 637–638 contain a 129° directed diameter rotation while the upper-arm axis turns 9.2°. Across the three plays, three of 22,959 complete upper-arm transitions with axis turns below 20° have a diameter turn above 90°. All three occur in Long360. Thus the labels provide exact generator correspondence and support packet-recovery tests; they do not measure clothing or physical scene flow. [Script](tools/upper_arm_roll.py) · [counts](results/upper_arm_roll.json)

For 2 m tiles the fixed view is empty in 27 of 517 Long360 ball-valid frames; the ball-following view is never empty there. Restricting both policies to the same 490 nonempty views gives 81.92 and 133.13 Mbit/s, respectively. The comparison uses the v1.3 native per-frame workload table. [Script](tools/viewport_coverage.py) · [coverage, valid frame ranges and rates](results/viewport_coverage.json)

### Coverage of the ball and continuity of measured limbs

A tile request can recover most visible points and still lose the object the viewer is following. At 2 m tiles with a 200 ms delay, GZ delivers 95.30% of all in-frustum points and 76.73% of the ball points; no ball samples arrive in 42 of 245 eligible frames. On Long360 the corresponding ball loss occurs in 105 of 422 eligible frames. The supplemental tables cover 1, 2 and 4 m tiles for all three clips and reproduce the aggregate released counts frame by frame. [Code](tools/ball_tile_coverage.py) · [Summary](results/ball_tile_coverage.json) · [Frame table](results/ball_tile_coverage_frames.csv)

A directly observed landmark has multiview support and can still be assigned incorrectly. For eight upper/lower arm and leg segments combined, adjacent segment lengths change by more than 10 cm in 56/19,059 GZ, 61/16,708 DG and 31/53,140 Long360 observations when both endpoints are directly observed in both frames. DG track 2's measured right forearm changes from 0.264 m to 0.603 m to 0.263 m at frames 160–162. The fitted animation rig gives 0.288 m at each of those times. Analyses based on raw point trajectories should report how they handle these discontinuities. [Code](tools/limb_continuity.py) · [Results and frame identifiers](results/limb_continuity.json)
