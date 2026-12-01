# Ball motion changes in GZ and Long360

For each observed center with two neighboring observations no more than four frames away on either side, we rank Euclidean distance from the linear interpolation of its neighbors. This is a screening statistic, not a physical error estimate. Genuine bounces, contacts with a player, or a collision with the basket can change ball velocity quickly.

The nine highest values per scene ranged from 0.12 to 0.28 m (GZ) and 0.18 to 0.24 m (Long360). The synchronized source images show a basketball at the candidate in at least one available view for all 18 selected timestamps. Individual views sometimes occlude the ball. The secondary check does not bound the accuracy of other frames or certify each selected center to a particular metric tolerance.

The panels use released calibrations to center a crop at the estimated ball location in four source views (0, 10, 20 and 30). Empty cells are outside the image. Source images are credited to AVS-VRU and BestWJH under CC BY 4.0; these panels crop, resize and label them. [GZ](gz-turns.jpg) · [Long360](long360-turns.jpg) · [Ranked frames](motion_screen.json)

Run `python3 tools/ball_motion_screen.py data out/audit` from the repository root. Add `--videos SOURCE` to regenerate the panels with OpenCV and Pillow. Under SOURCE, each clip directory contains the original camera-numbered MP4 files, directly or in subdirectories. The public ball audit also covers DG and other selection criteria.
