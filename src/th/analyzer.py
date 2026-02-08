"""Video frame analysis engine.

Extracts frames from a video and scores them based on multiple criteria
to identify the best candidates for YouTube thumbnails.

Scoring criteria:
  - Face detection: frames with prominent faces score higher
  - Color vibrancy: high saturation, colorful frames score higher
  - Sharpness: crisp, in-focus frames score higher
  - Contrast: frames with good dynamic range score higher
  - Brightness: well-lit frames (not too dark/bright) score higher
  - Composition: rule-of-thirds alignment scores higher
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class FrameScore:
    """Analysis result for a single frame."""

    frame_index: int
    timestamp_sec: float
    face_score: float = 0.0
    vibrancy_score: float = 0.0
    sharpness_score: float = 0.0
    contrast_score: float = 0.0
    brightness_score: float = 0.0
    composition_score: float = 0.0
    total_score: float = 0.0
    frame: Optional[np.ndarray] = field(default=None, repr=False)

    # Weights for each criterion (tuned for YouTube thumbnails)
    WEIGHTS = {
        "face": 0.30,
        "vibrancy": 0.20,
        "sharpness": 0.20,
        "contrast": 0.10,
        "brightness": 0.10,
        "composition": 0.10,
    }

    def compute_total(self) -> float:
        w = self.WEIGHTS
        self.total_score = (
            w["face"] * self.face_score
            + w["vibrancy"] * self.vibrancy_score
            + w["sharpness"] * self.sharpness_score
            + w["contrast"] * self.contrast_score
            + w["brightness"] * self.brightness_score
            + w["composition"] * self.composition_score
        )
        return self.total_score


class VideoAnalyzer:
    """Analyzes video frames and returns scored candidates."""

    def __init__(self, video_path: str | Path, sample_count: int = 60):
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {self.video_path}")

        self.sample_count = sample_count
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_profileface.xml"
        )

    def analyze(self, top_n: int = 5) -> List[FrameScore]:
        """Run full analysis pipeline and return top N scored frames."""
        frames = self._extract_frames()
        scored = [self._score_frame(idx, ts, frame) for idx, ts, frame in frames]

        # Sort descending by total score
        scored.sort(key=lambda s: s.total_score, reverse=True)

        # Deduplicate: ensure selected thumbnails are at least 2 seconds apart
        selected: List[FrameScore] = []
        for s in scored:
            if all(abs(s.timestamp_sec - sel.timestamp_sec) >= 2.0 for sel in selected):
                selected.append(s)
            if len(selected) >= top_n:
                break

        return selected

    def _extract_frames(self) -> list:
        """Extract evenly-spaced sample frames from the video."""
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        if total_frames <= 0:
            raise RuntimeError("Cannot read frame count from video.")

        # Determine sample interval
        interval = max(1, total_frames // self.sample_count)
        sample_indices = list(range(0, total_frames, interval))

        # Cap to prevent excessive sampling
        if len(sample_indices) > self.sample_count * 2:
            sample_indices = sample_indices[: self.sample_count * 2]

        frames = []
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                timestamp = idx / fps
                frames.append((idx, timestamp, frame))

        cap.release()
        return frames

    def _score_frame(self, idx: int, timestamp: float, frame: np.ndarray) -> FrameScore:
        """Score a single frame across all criteria."""
        fs = FrameScore(frame_index=idx, timestamp_sec=timestamp, frame=frame)

        fs.face_score = self._score_faces(frame)
        fs.vibrancy_score = self._score_vibrancy(frame)
        fs.sharpness_score = self._score_sharpness(frame)
        fs.contrast_score = self._score_contrast(frame)
        fs.brightness_score = self._score_brightness(frame)
        fs.composition_score = self._score_composition(frame)
        fs.compute_total()

        return fs

    # ------------------------------------------------------------------
    # Individual scoring functions (each returns 0.0 ~ 100.0)
    # ------------------------------------------------------------------

    def _score_faces(self, frame: np.ndarray) -> float:
        """Detect faces and score based on presence, size, and position."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        frame_area = h * w

        # Try frontal then profile
        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(int(w * 0.05), int(h * 0.05))
        )
        if len(faces) == 0:
            faces = self._profile_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(int(w * 0.05), int(h * 0.05))
            )

        if len(faces) == 0:
            return 0.0

        # Score based on: face count, largest face size ratio, center proximity
        best_score = 0.0
        for fx, fy, fw, fh in faces:
            # Size score: larger faces → better (YouTube thumbnails love close-ups)
            size_ratio = (fw * fh) / frame_area
            size_score = min(size_ratio * 500, 60.0)  # up to 60

            # Center proximity score: faces near center → better
            face_cx = fx + fw / 2
            face_cy = fy + fh / 2
            dx = abs(face_cx - w / 2) / (w / 2)
            dy = abs(face_cy - h / 2) / (h / 2)
            center_score = (1.0 - (dx + dy) / 2) * 40.0  # up to 40

            score = size_score + center_score
            best_score = max(best_score, score)

        # Bonus for multiple faces (reaction content)
        multi_bonus = min(len(faces) - 1, 3) * 5.0

        return min(best_score + multi_bonus, 100.0)

    def _score_vibrancy(self, frame: np.ndarray) -> float:
        """Score color vibrancy via saturation in HSV space."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1].astype(np.float64)

        mean_sat = np.mean(saturation)
        std_sat = np.std(saturation)

        # High mean saturation + some variance = vibrant
        sat_score = (mean_sat / 255.0) * 70.0
        var_score = min((std_sat / 80.0) * 30.0, 30.0)

        return min(sat_score + var_score, 100.0)

    def _score_sharpness(self, frame: np.ndarray) -> float:
        """Score sharpness using Laplacian variance."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Typical range: 0 (blurry) to 2000+ (very sharp)
        # Normalize: anything above 500 is considered excellent
        score = min((laplacian_var / 500.0) * 100.0, 100.0)
        return score

    def _score_contrast(self, frame: np.ndarray) -> float:
        """Score contrast using standard deviation of luminance."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
        std_dev = np.std(gray)

        # Good contrast: std_dev around 50-80
        # Low contrast: < 20, Washed out: might still be high
        score = min((std_dev / 64.0) * 100.0, 100.0)
        return score

    def _score_brightness(self, frame: np.ndarray) -> float:
        """Score brightness — prefer well-lit but not overexposed frames."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
        mean_brightness = np.mean(gray)

        # Ideal brightness is around 120-160 (on 0-255 scale)
        # Use a bell curve centered at 140
        ideal = 140.0
        sigma = 60.0
        score = math.exp(-((mean_brightness - ideal) ** 2) / (2 * sigma**2)) * 100.0
        return score

    def _score_composition(self, frame: np.ndarray) -> float:
        """Score composition based on edge energy at rule-of-thirds lines."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        h, w = edges.shape

        # Rule-of-thirds lines
        thirds_x = [w // 3, 2 * w // 3]
        thirds_y = [h // 3, 2 * h // 3]

        margin_x = max(w // 20, 5)
        margin_y = max(h // 20, 5)

        # Measure edge density near rule-of-thirds lines
        roi_energy = 0.0
        total_pixels = 0

        for tx in thirds_x:
            roi = edges[:, max(0, tx - margin_x) : min(w, tx + margin_x)]
            roi_energy += np.sum(roi > 0)
            total_pixels += roi.size

        for ty in thirds_y:
            roi = edges[max(0, ty - margin_y) : min(h, ty + margin_y), :]
            roi_energy += np.sum(roi > 0)
            total_pixels += roi.size

        if total_pixels == 0:
            return 50.0

        # Edge density ratio near thirds lines
        density = roi_energy / total_pixels
        score = min(density * 400.0, 100.0)
        return score
