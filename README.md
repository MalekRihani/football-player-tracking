# Football Player Tracking ⚽🎥

Computer-vision pipeline that **detects and tracks players and the ball** in football match footage, **assigns each player to a team** from shirt colours, and produces an annotated video, **position heatmaps** and summary statistics.

**Stack:** Python · YOLOv8 (Ultralytics) · ByteTrack · OpenCV · Scikit-learn (K-Means) · Matplotlib

## Pipeline
1. **Detection** — YOLOv8 detects `person` and `sports ball` objects in every frame.
2. **Tracking** — ByteTrack links detections over time so each player keeps a stable ID.
3. **Team assignment** (`team_classifier.py`) — the mean colour of each player's upper-body crop is collected; after a warm-up, K-Means (k=2) separates the two kits, and each track gets its team by majority vote over frames (robust to occlusions and lighting changes).
4. **Outputs** (`outputs/`):
   - `tracked.mp4` — players marked with team-coloured ellipses and track IDs, ball circled
   - `heatmaps.png` — where each team's players were on screen
   - `stats.json` — frames processed, number of player tracks, ball detections

## Run it
```bash
pip install -r requirements.txt
python track.py --video match.mp4 --out outputs
```
YOLOv8 weights are downloaded automatically on first run. Free broadcast clips are available, for example, in the *DFL – Bundesliga Data Shootout* dataset on Kaggle.

## Limitations & next steps
- Positions are in **image coordinates**: adding a pitch **homography** (keypoint detection of pitch lines) would give real distances, speeds and tactical maps.
- The COCO-pretrained model sometimes misses the small, fast ball and does not distinguish referees: **fine-tuning YOLOv8** on a football dataset (players / goalkeepers / referees / ball) would fix both.
- Ball possession per team could be computed from the nearest player to the ball.
