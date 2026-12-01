# Calibrated RGB capture and 5 mm visual hulls

Each of the three plays is available at 25 Hz as native analytic samples, synchronous virtual-camera images, and color point clouds reconstructed from the images. The [v1.1 release](https://github.com/kota-yata/vv-dataset/releases/tag/v1.1) contains 36,000 RGB PNGs and 1,200 corresponding 30-view reconstructions. The [native samples](../procedural/README.md) are the rendering reference for this experiment.

## Try one timestamp

Clone this repository, then run the commands below from its root. The example contains GZ at 5.00 s, its 30 RGB images, reconstructed PLY and capture receipt. It requires Python 3.10 or newer, NumPy, Pillow, SciPy, a C++17 compiler, and tar with Zstandard support. On macOS, `tar -xf` also detects Zstandard archives.

```sh
python3 -m pip install numpy pillow scipy
curl -fL -O https://github.com/kota-yata/vv-dataset/releases/download/v1.1/gz-frame-000125-example.tar.zst
mkdir -p optical
tar --zstd -xf gz-frame-000125-example.tar.zst -C optical
python3 tools/rgb_hull.py build --library /tmp/mpsvv_rgb_hull.so
python3 tools/rgb_hull.py carve --sequence gz --frame 125 --output optical --library /tmp/mpsvv_rgb_hull.so --cameras 30
python3 - <<'PY'
import hashlib, json
from pathlib import Path
p = Path('optical/gz/frame_000125')
h = hashlib.sha256((p / 'hull_30views_5mm.ply').read_bytes()).hexdigest()
assert h == json.loads((p / 'complete.json').read_text())['sha256']
print(h)
PY
```

## Files and calibration

Choose any frame range from the [download table](https://kota-yata.github.io/vv-dataset/#rgb). For each range, the `rgb` archive contains 30 lossless PNG views per timestamp, and the `points` archive contains one PLY per timestamp. Extract both under the same root to obtain:

```text
gz/frame_000125/rgb/camera_00.png
...
gz/frame_000125/rgb/camera_29.png
gz/frame_000125/hull_30views_5mm.ply
```

Each pixel in each PNG has three 8-bit color channels. The PLY vertex layout is little-endian float32 x/y/z in metres followed by uint8 red/green/blue, 15 bytes per vertex. Identity and sample correspondence are available in the native analytic PLY. The two representations share world coordinates and timestamps.

The virtual camera transforms and pinhole intrinsics are in `data/<sequence>/cameras.json`. Multiply the first and second rows of the reference intrinsic matrix by the ratio between the output and stored reference width and height respectively (1024/2048 and 540/1080). The extrinsic translation is in centimetres and the 3D data are in metres. The script converts the translation to metres and inverts the camera-to-world rigid transform. Camera IDs are zero-based indices in the calibration table.

The [archive manifest](assets.json) gives byte sizes and SHA-256 checksums. Inclusive frame ranges appear in archive names; the manifest's numeric `stop` is exclusive. The per-file indexes for [GZ](gz-files.csv.gz), [DG](dg-files.csv.gz), and [Long360](long360-files.csv.gz) report path, byte count, SHA-256 and PLY vertex count. The small [frame-receipts archive](https://github.com/kota-yata/vv-dataset/releases/download/v1.1/frame-receipts.tar.zst) supplies the calibration, native-reference, RGB and output digests recorded by the capture process.

## Capture and reconstruction

The capture renders triangulated analytic bodies with perspective-correct color interpolation, two-sided triangles, a depth buffer, and a black background. Clothing and ball colors belong to the procedural model. The views contain moving people and the available ball. The camera rigs follow the published court-relative layouts. This controlled capture uses unlit vertex color and excludes static court fixtures.

The carving program accepts RGB, camera calibration, metric bounds and voxel pitch. A nonzero RGB channel marks foreground. At 5 mm leaf resolution a candidate must project inside at least three views and into a foreground pixel in every view in whose image it lands. The program emits occupied voxels facing at least one unoccupied six-connected neighbor. Color comes from a foreground view that passes the estimated hull depth check (within 10 mm); neutral RGB 128 marks samples with no eligible color. Silhouettes can retain invisible concavities and merge touching or occluding bodies. The 5 mm pitch is the grid sampling interval. It does not give a 5 mm accuracy bound.

## Reproduce the camera-count check

The [held-out validation archive](https://github.com/kota-yata/vv-dataset/releases/download/v1.1/heldout-validation.tar.zst) contains the 14-view and 28-view PLYs and JSON scores at 13 timestamps (three quarter-interval samples per play plus four neighbors of the GZ midpoint). Cameras 04 and 26 are excluded from carving in both configurations. Scores use the calibrated output projections measured against foreground pixels in the excluded RGB views. The aggregate across nine prespecified frames uses the three quarter-interval samples per sequence. The extra GZ frames are available for a short consecutive example.

To score GZ frame 125 against its native reference, also extract [procedural-gz.tar.zst](https://github.com/kota-yata/vv-dataset/releases/download/v1.0/procedural-gz.tar.zst) into `surfaces/` and run:

```sh
python3 tools/rgb_hull.py carve --sequence gz --frame 125 --cameras 14 28 --output optical
python3 tools/rgb_hull.py audit --sequence gz --frame 125 --cameras 14 28 --output optical --surfaces surfaces
```

Extract the frame receipts and held-out validation archive into `optical/`, then run `python3 tools/summarize_rgb_hulls.py optical` to reproduce the [published summary](../../results/rgb_hull_summary.json). To render the complete corpus afresh from all three extracted native archives, use `python3 tools/capture_release.py --surfaces surfaces --output optical-fresh --library /tmp/mpsvv_rgb_hull.so`.

The release includes [data terms and source attribution](../../LICENSE-Data.md) and the [code license](../../LICENSE-Code.txt).
