# Recovering the initial body fits

The game recordings come from [VRU Basketball, at the source revision used by this release](https://huggingface.co/datasets/BestWJH/VRU_Basketball/tree/8592b0ddd27938e2c12dbd592fca2ecca54dec38). These examples cover the initial multiview body reconstruction before player selection, identity repairs or gap completion. The public motion streams incorporate those later decisions and are the input to both distributed surface representations.

## Reproduce the first synchronized timestamp

For each of GZ, DG and Long360 we include every camera's frame-zero 2D detector outputs, the original camera geometry, the court similarity transform and the pose-inference settings. Four cameras are held out of the initial geometry fit in every case. From the repository root:

```sh
python3 -m pip install numpy scipy opencv-python
mkdir -p out/gz-observations
gzip -dc data/source_motion/gz/frame0.jsonl.gz > out/gz-observations/all.jsonl
python3 tools/source_motion/reconstruct_multiview.py --frames 1 \
    --observations out/gz-observations --cameras data/source_motion/gz/geometry.json \
    --court-config data/source_motion/gz/court.json --output out/gz-initial
```

Substitute `dg` or `long360` for the other clips. The expected outputs before nonplayer filtering are 13, 12 and 13 people respectively. In the release check, all valid XYZ joints at this timestamp agreed to one micrometre with the corresponding archived initial fits. `joints_metric_m` in this intermediate format uses right-handed coordinates. For the public left-handed court frame, negate its y coordinate. The field `joints_world_cm` already uses the reflected frame in centimetres.

## From original camera videos

The original detector and triangulation implementations are under `tools/source_motion/`. `models.json` points to two official OpenMMLab ONNX exports with their SHA-256. Extract the named networks into a separate model directory as `rtmdet-m_person.onnx` and `rtmpose-m_body7.onnx`. `pose_settings.json` for each sequence gives the software versions, model digests, threshold, stride and cropped court volume from that run.

Use Python with NumPy, SciPy, OpenCV, ONNX Runtime and rtmlib. Under `SOURCE_VIDEOS`, place the camera-numbered MP4s in `train/` and `test/`. The four held-out ids are 0, 10, 20 and 30. Use the distributed source timestamps and resolutions, including normalized frame ordering for DG and Long360. For example, run the following commands with your video and model paths:

```sh
python3 tools/source_motion/estimate_poses.py --videos "$SOURCE_VIDEOS" \
    --model-dir "$MODEL_DIR" --provider cpu --workers 1 --frame-limit 250 \
    --cameras data/source_motion/gz/geometry.json --court-config data/source_motion/gz/court.json \
    --output out/gz-observations-full
python3 tools/source_motion/reconstruct_multiview.py --frames 250 \
    --observations out/gz-observations-full --cameras data/source_motion/gz/geometry.json \
    --court-config data/source_motion/gz/court.json --output out/gz-initial-full
```

Set the frame count to 700 for Long360. Detector outputs may differ across inference providers. The initial script forms per-timestamp multiview hypotheses, rejects ambiguous fits, and then assigns temporal IDs. It includes nonplayers. The release documents source-image review, final track selection and handling of gaps separately. The ball follows its own color/appearance and multiview checks, including the image-based revisions described in [the ball audit](../../results/ball_audit/README.md).
