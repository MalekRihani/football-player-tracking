"""Assign players to two teams by clustering their shirt colours (K-Means)."""
from collections import Counter, defaultdict

import numpy as np
from sklearn.cluster import KMeans


def shirt_color(frame: np.ndarray, box) -> np.ndarray | None:
    """Mean colour (BGR) of the central part of the upper body."""
    x1, y1, x2, y2 = map(int, box)
    h, w = y2 - y1, x2 - x1
    if h < 20 or w < 8:
        return None
    crop = frame[y1 + int(0.15 * h): y1 + int(0.5 * h), x1 + int(0.25 * w): x2 - int(0.25 * w)]
    if crop.size == 0:
        return None
    return crop.reshape(-1, 3).mean(axis=0)


class TeamClassifier:
    """Collects shirt colours, fits 2 clusters, then labels each track by majority vote."""

    def __init__(self, warmup_samples: int = 60):
        self.warmup_samples = warmup_samples
        self.samples: list[np.ndarray] = []
        self.kmeans: KMeans | None = None
        self.votes: dict[int, Counter] = defaultdict(Counter)

    def update(self, track_id: int, color: np.ndarray | None) -> int | None:
        if color is None:
            return self.team_of(track_id)
        if self.kmeans is None:
            self.samples.append(color)
            if len(self.samples) >= self.warmup_samples:
                self.kmeans = KMeans(n_clusters=2, n_init=10, random_state=0).fit(np.array(self.samples))
            return None
        team = int(self.kmeans.predict(color.reshape(1, -1))[0])
        self.votes[track_id][team] += 1
        return self.team_of(track_id)

    def team_of(self, track_id: int) -> int | None:
        votes = self.votes.get(track_id)
        return votes.most_common(1)[0][0] if votes else None

    def team_colors(self) -> list[tuple[int, int, int]]:
        if self.kmeans is None:
            return [(255, 255, 255), (255, 255, 255)]
        return [tuple(int(c) for c in center) for center in self.kmeans.cluster_centers_]
