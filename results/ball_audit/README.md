# Ball evidence, error cases and temporal sensitivity

The three released tracks use one estimated ball center in metres per timestamp. Geometrically consistent image features can still identify the wrong object. This directory records a source-image audit and the changes made in v1.2 and v1.3.

## DG source-image review in v1.3

We checked **all 100 previously observed DG ball centers and all 17 interpolated centers** in original DG frames. The [frame-by-frame review](dg_v1_3_review.json) links to contact sheets from source cameras 0, 8, 16, 24 and 32, wherever the old projection falls on screen. Some views are obstructed by athletes or fixtures. We also estimated an image-based center at every one of these 117 timestamps using the 34 available calibrations. These 117 estimates use 2,982 inlier image positions in total. [Image-fit results](dg_v1_3_summary.json).

We searched source-image neighborhoods around the old projection. YOLOv10s sports-ball bounding-box centers from the nearby crop helped initialize the search when they were available. We located circular edges near the expected projected ball radius and rejected detections inconsistent with a common 3D point. We visually checked the resulting multiview overlay, including the hand/ball boundary in the dribble at 172–181. For frame 20 the ball was partly hidden behind the player's leg. We used the visible ball contour in ten cameras. The final centers minimize squared image-space errors across their inliers. All applied fits use at least ten cameras, a 4-pixel inlier threshold and a maximum ray separation of at least 20 degrees.

We updated estimates displaced by at least 0.08 m in this check and remeasured the contiguous hand-biased dribble at 172–183 and the affected short interpolation at frame 17. We preserved existing estimates elsewhere. No previously missing frame gained a ball. Of the 30 revised centers, 18 were previously labeled observed and 12 were interpolated. All 30 now have direct source-image measurements, leaving 112 observed and five interpolated DG centers. Frame 190 moved 0.480 m and the previously interpolated frame 191 moved 0.267 m. [Original and corrected centers in four views](dg-revision.jpg) (magenta is v1.2, green is v1.3). Source images are cropped, scaled and annotated adaptations of the same CC BY 4.0 VRU Basketball footage credited below.

The [117 image-center fits](../../data/dg/ball_image_fit_audit.jsonl.gz) include original pixel measurements and the old 3D positions. The [30 applied corrections](../../data/dg/v1_3_ball_refinements.jsonl.gz) also give per-frame angular coverage, displacement and the distances between disjoint camera fits. The old-to-image-fit median and 90th-percentile displacements were 0.026 and 0.093 m on the 100 previously observed centers, and 0.108 and 0.277 m on the 17 previously interpolated centers. This examines agreement with an alternative position estimate from the same source imagery. No surveyed 3D ball center was available. Select every tenth previously observed frame by rank to obtain an additional selection independent of displacement.

To refit all 117 estimates from the pixel measurements and reproduce the summaries, run the following command from the repository root after installing the dependencies below.

```sh
python3 tools/validate_dg_balls.py --summary /tmp/dg-summary.json
```

Add `--source-videos /path/to/extracted/Basketball_dg --overlay /tmp/dg-revision.jpg` to draw the correction overlay from the original videos.

## Long360 source-image review in v1.2

We selected the five observed frames nearest to support-count ranks 0%, 25%, 50%, 75% and 100% in each original sequence (ties ordered by frame ID). We also selected the first, middle and last interpolated frame in time. A targeted pass checked DG frame 186 and Long360 frames 18, 19, 288 and 289. Together these are 29 distinct timestamps. We looked at source crops centered at the projected v1.0 position in cameras 0, 10, 20 and 30 whenever the projection was on screen. A frame was labeled from multiple views when individual views contained an occluded ball. The reviewer was aware of the candidate location. These purposively chosen frames do not provide an unbiased error rate.

In 26 cases at least one crop showed a ball at or near the projection. At Long360 18, 19 and 289, multiple views show shoes at the projection. Long360 288 shows the ball itself. [Source-image decisions and reviewed world coordinates](source_image_review.json). The green tick marks around each panel indicate the horizontal and vertical coordinates of the old center. [Four-camera Long360 evidence](long360-revision.jpg).

v1.2 removes the three false centers from the motion and cloud sequences. The interpolation at Long360 17 used rejected endpoint 18. Both resulting gaps exceed the three-frame limit, so frames 17, 18, 19 and 289 are missing. It is legitimate for the ball to be partially occluded or close to the floor. DG 186, for example, shows a genuine bounce. [Machine-readable corrections with previous coordinates](v1_2_corrections.json).

The source-image panels are cropped, scaled, annotated extracts from *VRU Basketball*, AVS-VRU, distributed by BestWJH under CC BY 4.0. See the [original data and research citations](../../LICENSE-Data.md) and [pinned source archive](https://huggingface.co/datasets/BestWJH/VRU_Basketball/tree/8592b0ddd27938e2c12dbd592fca2ecca54dec38). Source image copyright remains with its creators.

## Observation rules

GZ fits compact moving color components measured within the same timestamp. The accepted component median hue was 3–14.5 with saturation at least 90 (OpenCV 8-bit HSV). At least six geometric inliers were required within 4 image pixels and a pair of rays had to span at least 15°. DG and Long360 use moving components with median hue 3–17, saturation at least 90 and value at least 65. A YOLOv10s sports-ball response (score at least 0.1) near the component in each of two views was required, alongside the same six-inlier and angle requirements. The pixel threshold scaled with image width to 8 pixels at UHD. For all three sequences, interior gaps of up to three native frames are filled by linear interpolation between observed endpoints, with all other gaps left missing.

The three `data/<sequence>/ball_source_observations.jsonl.gz` files retain the original accepted image centers, including the three subsequently rejected candidates. Each row records the original 3D candidate in release axes, the frame index, the input measurements `[camera ID,u,v]` in original distorted image pixels, and appearance-model confirmations where applicable. The diagnostics cover selected features, without an independent physical 3D reference.

## Reproduce

From the repository root, install dependencies and run the audit.

```sh
python3 -m pip install numpy scipy opencv-python
python3 tools/ball_audit.py
```

This regenerates [summary.json](summary.json). Its camera-split check sorts accepted inliers by camera ID and refits two disjoint, interleaved subsets using DLT and undistorted image centers. The output records the Euclidean distance between these two 3D fits. It also projects the released candidate into all inlier views and computes one median pixel residual per timestamp. For DG this check merges the v1.3 image measurements with the original retained observations. Both measures test internal agreement. The same orange shoe can agree in every view.

The interpolation sensitivity check hides 1, 2 or 3 consecutive centers from every contiguous window with observed endpoints and targets. It compares the straight-line interpolation with the hidden observations in metres. Windows overlap and represent ball-visible intervals. An actual occlusion may have different motion. The proximity control uses horizontal distances between the ball and the nearest pelvis. It circularly shifts all player tracks together by every possible offset, keeping their positions relative to each other at each timestamp. Two values per control are reported in order: mean distance in metres and fraction within 2 m. All-valid and observed-only ball subsets are reported separately.

To recreate all source-image contact sheets, extract the corresponding VRU archives into `/path/to/videos/gz`, `/path/to/videos/dg` and `/path/to/videos/long360`, preserving their internal camera-video names. Then run the following command.

```sh
python3 tools/ball_audit.py --original-videos /path/to/videos --output /tmp/mpsvv-ball-audit
```
