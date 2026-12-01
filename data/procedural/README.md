# Procedural surface point clouds

The public surface representation uses original analytically sampled geometry driven by the released VRU-derived landmarks. The three sequences share metric court coordinates and the 25 Hz frame clock with their motion files. Each archive contains lossless native PLYs, a frame manifest, these format notes and the attribution record.

| Sequence | Frames | Complete player-frames | Frames with a ball | Total native points |
| --- | ---: | ---: | ---: | ---: |
| GZ | 250 | 2,500 / 2,500 | 250 | 23,784,000 |
| DG | 250 | 2,316 / 2,500 | 117 | 21,857,472 |
| Long360 | 700 | 6,876 / 7,000 | 517 | 65,153,472 |

## Geometry and provenance

A player appears whenever all 17 input coordinates are available, including bounded gap interpolations identified in the motion file. Each pose places tapered, elliptical torso and limb surfaces between the estimated joints. Ellipsoids represent the head, hands, knees, shoulders and shoes, with smaller primitives for the neck, nose and socks. Rings and Fibonacci sphere samples use a fixed order. Each player's median distance between shoulder joints, limited to 0.30–0.50 m, sets the width scale across the sequence. Limbs attach directly to the coordinates, so errors in landmark estimates can produce abrupt changes. Adjacent parts overlap. The full parametric surface includes back-facing samples. Its appearance and correspondence are properties of this rendering model. Uniform colors alternate across sorted track IDs for display and the chest digits show the track ID. The sphere has a 0.12 m radius and a procedural orange seam pattern. The ball has no measured rotational motion. Vertex positions use the motion file's court-frame metres. The generator reads only the positions, identities and clock needed from the public motion file. Its geometry and colors are independent of avatar meshes, textures and fitted rigs.

The motion and procedural geometry are distributed under CC BY 4.0. Attribution and source revision are given in the license record. The generator is covered by the repository's code license.

## File format

Each frame is a binary little-endian PLY file. Per-vertex properties in order are x, y, z (float32 metres), red, green, blue (uint8), track_id and sample_id (uint16). The last two fields are optional for a viewer. Player track IDs are local to a sequence. Track zero is the ball. The pair of IDs gives stable correspondence within an object across available timestamps. Each complete actor has sample IDs 0–9359 and each available ball has sample IDs 0–1535. Missing actors contribute no records. `frames.json` records each frame's native index and time, included tracks, ball presence, point count, byte count, and SHA-256.

## Generate files

After cloning the repository, install Python 3.10 or newer and NumPy. The release was produced with NumPy as recorded in the asset manifest. Paths below are relative to the repository root.

```sh
python3 -m pip install numpy
python3 tools/generate_surface.py data/gz/motion.jsonl.gz gz-surface
python3 tools/generate_surface.py data/gz/motion.jsonl.gz gz-5mm --voxel-mm 5
python3 tools/generate_surface.py data/dg/motion.jsonl.gz dg-frame --frames 125:126
```

The optional thinning uses cubic cells anchored at the court-frame origin and floor division, including for negative coordinates. The sample closest to each cell center is retained with its original coordinates, color and IDs. Ties are resolved by the original ordinal. The global test can discard samples belonging to touching objects in the same cell. With the default pitch zero every native sample is retained. Thinning changes sampling density, while reconstruction errors in the landmarks persist.
