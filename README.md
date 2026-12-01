# MPSVV · Court-scale basketball point cloud video

[Dataset page](https://kota-yata.github.io/vv-dataset/) · [Data terms and credits](LICENSE-Data.md) · [Code license](LICENSE-Code.txt)

MPSVV reconstructs coordinated player and ball motion from three VRU Basketball multiview sequences. The court frame remains fixed across time. The camera rigs have 30 calibrated virtual views per sequence, with mounts 2.5 m beyond the boundaries.

| Sequence | Frames | Duration | Frames with a ball center |
| --- | ---: | ---: | ---: |
| GZ | 250 | 10 s | 250 |
| DG | 250 | 10 s | 117 |
| Long360 | 700 | 28 s | 521 |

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
