# Player identity through close encounters and reappearances

MPSVV uses sequence-local player labels. Identity affects native per-track sample correspondence. The independent camera reprojection statistic matches people at each timestamp and cannot detect a swap of two track IDs.

## Temporal check on the released motion

We enumerated frames with two available hip joints and computed horizontal distances between hip midpoints. In each clip we selected the two smallest encounters involving distinct pairs and at least 25 frames apart, plus the closest encounter between athletes in the same source jersey color. Candidates must have both tracks listed at endpoints eight frames before/after the test time. We also selected the longest internal gap with missing hip midpoint in each clip that had such a gap. We examined crops of two source cameras per event at the selected endpoints and encounter timestamp. Camera selection favors a large torso and separation from other people in image space. Targets can remain occluded. The programs keep the chosen timestamps, views and distances in [selected_events.json](selected_events.json).

| Clip | Six closest selected encounters | Additional same-jersey encounter | Longest internal gap |
| --- | --- | --- | --- |
| [GZ panels](gz.jpg) | Tracks 6/8 at 120; 1/3 at 95 | 3/4 at 37 | Every track has a hip midpoint throughout |
| [DG panels](dg.jpg) | Tracks 3/11 at 237; 2/5 at 100 | 2/14 at 156 | Track 6, 193 to 215 (21 missing frames) |
| [Long360 panels](long360.jpg) | Tracks 7/13 at 211; 6/10 at 112 | 8/13 at 576 | Track 1, 230 to 262 (31 missing frames) |

Across the six closest encounters (0.38–0.48 m) the paired tracks were on opposite teams and retained their jersey colors. At the three additional same-jersey encounters (0.57–0.87 m) the visible numbers, clothing and movement are consistent with the assigned labels before and after the encounter. DG white jerseys 20 and 13 remain distinct at frames 148 and 164 around the raw tracklet-label correction; Long360 white 9 and white 14 appear in both endpoint views. The two reappearance pairs have consistent uniform appearance; the first Long360 endpoint is partly hidden by an official, limiting independent number-based identification. These are targeted checks. Other timestamps can contain unobserved switches. The release does not supply a ground-truth ID switch rate.

Source images are from AVS-VRU, distributed by BestWJH under CC BY 4.0. The panels are cropped, scaled and labeled. Source jersey assignments concern these diagnostics. Synthetic shirt numbers and colors in the rendered dataset encode local display identities. To reproduce event selection, run `python3 tools/identity_audit.py data out/identity` with NumPy and SciPy installed. To regenerate crops, install OpenCV and Pillow and add `--videos SOURCE`, where each of `SOURCE/gz`, `SOURCE/dg` and `SOURCE/long360` contains the respective camera-numbered MP4 files, optionally inside subdirectories.

## Upstream tracking and manual edits

The initial Hungarian assignment minimizes world-space pelvis distance plus 0.8 times the absolute change in mean shirt RGB brightness divided by 255. The assignment uses the most recent observation within 10 frames and accepts pelvis displacements below 1.2 m. New observations without a match receive new tracklet labels. The saved per-scene triangulation settings are in the files named `*-tracking-input.json`.

- [GZ](gz-identity-map.json) retains ten reviewed tracks. Multiple source views at six timestamps were used to exclude officials and staff; the original inspection also examined pelvis continuity across 250 frames.
- [DG](dg-identity-map.json) consolidates 21 frame-bounded raw-to-final tracklet segments. Raw IDs 2 and 14 change which white jersey they follow around frames 161–163. The final labels follow the players across the crossing and redundant detections are excluded. [Original image review](dg-upstream-crossing.jpg)
- [Long360](long360-identity-map.json) consolidates 13 segments. Three nonoverlapping tracklet joins associate raw labels 14 with 1, 15 with 8 and 17 with 13. A check of multiple original views distinguished two players obscuring one another in camera 20 at frame 234. [Original image review](long360-upstream-overlap.jpg)

## Unmatched detector associations

[Released landmark reprojection statistics](../released_landmark_reprojection.json) include a `by_camera` breakdown. Of 188, 324 and 1,117 unmatched projected person–view–frames in GZ, DG and Long360, respectively, 91, 96 and 1,110 had all four projected torso joints inside the image bounds. Being in bounds neither establishes visibility nor explains the failure to match. Reproduce the counts with `python3 tools/reproject_motion.py` from the repository root.
