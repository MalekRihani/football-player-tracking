"""Detect and track football players and the ball in a match video.

Pipeline: YOLOv8 detection -> ByteTrack multi-object tracking -> team assignment
by shirt colour -> annotated video + position heatmaps + summary statistics.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from team_classifier import TeamClassifier, shirt_color

PERSON, BALL = 0, 32  # COCO class ids


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True, help="input match video")
    p.add_argument("--out", default="outputs", help="output folder")
    p.add_argument("--model", default="yolov8n.pt", help="YOLOv8 weights")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--max-frames", type=int, default=None)
    return p.parse_args()


def draw_heatmaps(points: dict[int, list], size: tuple[int, int], path: Path):
    w, h = size
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for team, ax in enumerate(axes):
        pts = np.array(points.get(team, []))
        if len(pts):
            ax.hist2d(pts[:, 0], pts[:, 1], bins=[32, 18], range=[[0, w], [0, h]], cmap="hot")
        ax.set_xlim(0, w); ax.set_ylim(h, 0)
        ax.set_title(f"Team {team + 1} — positions"); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    args = parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    writer = cv2.VideoWriter(str(out / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    model = YOLO(args.model)
    teams = TeamClassifier()
    positions = defaultdict(list)          # team -> list of (x, y) foot positions
    ball_frames, frames = 0, 0
    tracks_seen = set()

    results = model.track(source=args.video, stream=True, persist=True, tracker="bytetrack.yaml",
                          classes=[PERSON, BALL], conf=args.conf, verbose=False)
    for res in results:
        frame = res.orig_img.copy()
        frames += 1
        boxes = res.boxes
        if boxes is not None and boxes.id is not None:
            for box, cls, tid in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(),
                                     boxes.id.cpu().numpy().astype(int)):
                x1, y1, x2, y2 = map(int, box)
                if int(cls) == BALL:
                    ball_frames += 1
                    cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 8, (0, 255, 255), 2)
                    continue
                tracks_seen.add(int(tid))
                team = teams.update(int(tid), shirt_color(res.orig_img, box))
                color = teams.team_colors()[team] if team is not None else (200, 200, 200)
                if team is not None:
                    positions[team].append(((x1 + x2) / 2, y2))
                cv2.ellipse(frame, ((x1 + x2) // 2, y2), (max(10, (x2 - x1) // 2), 6), 0, -45, 235, color, 2)
                cv2.putText(frame, f"#{tid}", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        writer.write(frame)
        if args.max_frames and frames >= args.max_frames:
            break
    writer.release()

    draw_heatmaps(positions, (w, h), out / "heatmaps.png")
    stats = {
        "frames": frames,
        "player_tracks": len(tracks_seen),
        "team_samples": {f"team_{t + 1}": len(p) for t, p in sorted(positions.items())},
        "ball_detected_in_frames": ball_frames,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
