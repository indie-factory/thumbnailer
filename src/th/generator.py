"""Thumbnail generation module.

Takes scored frames from the analyzer and produces thumbnail images
at the requested size and format.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

from .analyzer import FrameScore


class ThumbnailGenerator:
    """Generates thumbnail files from scored frames."""

    def __init__(
        self,
        size: Tuple[int, int],
        extension: str = "png",
        output_dir: str | Path | None = None,
    ):
        self.width, self.height = size
        self.extension = extension.lower().lstrip(".")
        if self.extension not in ("png", "jpg", "jpeg", "webp"):
            raise ValueError(f"Unsupported format: {self.extension}")

        self.output_dir = Path(output_dir) if output_dir else Path.cwd()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        scored_frames: List[FrameScore],
        video_name: str = "video",
    ) -> List[Path]:
        """Generate thumbnail files and return their paths."""
        output_paths: List[Path] = []

        for rank, fs in enumerate(scored_frames, start=1):
            if fs.frame is None:
                continue

            thumbnail = self._create_thumbnail(fs.frame)

            filename = f"{video_name}_thumb_{rank:02d}.{self.extension}"
            output_path = self.output_dir / filename

            save_kwargs = {}
            if self.extension in ("jpg", "jpeg"):
                save_kwargs["quality"] = 95
            elif self.extension == "png":
                save_kwargs["compress_level"] = 6
            elif self.extension == "webp":
                save_kwargs["quality"] = 95

            thumbnail.save(output_path, **save_kwargs)
            output_paths.append(output_path)

        return output_paths

    def _create_thumbnail(self, frame: np.ndarray) -> Image.Image:
        """Resize frame to target dimensions with smart cropping."""
        h, w = frame.shape[:2]
        target_ratio = self.width / self.height
        source_ratio = w / h

        if abs(source_ratio - target_ratio) < 0.01:
            # Same aspect ratio — just resize
            resized = cv2.resize(
                frame, (self.width, self.height), interpolation=cv2.INTER_LANCZOS4
            )
        elif source_ratio > target_ratio:
            # Source is wider — crop width
            new_w = int(h * target_ratio)
            x_offset = (w - new_w) // 2
            cropped = frame[:, x_offset : x_offset + new_w]
            resized = cv2.resize(
                cropped, (self.width, self.height), interpolation=cv2.INTER_LANCZOS4
            )
        else:
            # Source is taller — crop height
            new_h = int(w / target_ratio)
            y_offset = (h - new_h) // 2
            cropped = frame[y_offset : y_offset + new_h, :]
            resized = cv2.resize(
                cropped, (self.width, self.height), interpolation=cv2.INTER_LANCZOS4
            )

        # Convert BGR (OpenCV) → RGB (Pillow)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
