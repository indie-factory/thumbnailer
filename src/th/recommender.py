"""Recommendation engine for thumbnail text overlays and YouTube titles.

Analyzes the visual profile of top-scored frames (dominant colors, face
presence, brightness mood, vibrancy level, sharpness, scene complexity)
and generates contextual suggestions following proven YouTube patterns.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .analyzer import FrameScore


# ---------------------------------------------------------------------------
# Visual profile data
# ---------------------------------------------------------------------------

@dataclass
class VisualProfile:
    """Aggregated visual characteristics of the best frames."""

    has_faces: bool = False
    face_count_avg: float = 0.0
    dominant_colors: List[str] = None          # e.g. ["red", "blue"]
    dominant_color_rgb: Tuple[int, ...] = None # raw RGB of #1 color
    mood: str = "neutral"                      # bright / dark / vibrant / neutral
    energy: str = "medium"                     # high / medium / low
    avg_total_score: float = 0.0
    best_score: float = 0.0
    scene_tags: List[str] = None               # inferred tags

    def __post_init__(self):
        if self.dominant_colors is None:
            self.dominant_colors = []
        if self.scene_tags is None:
            self.scene_tags = []


# ---------------------------------------------------------------------------
# Color mapping
# ---------------------------------------------------------------------------

_COLOR_RANGES: Dict[str, Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = {
    # name: ((h_lo, h_hi), (s_lo, s_hi), (v_lo, v_hi))  — HSV scale 0-179, 0-255, 0-255
    "red":     ((0, 10),    (100, 255), (80, 255)),
    "orange":  ((10, 25),   (100, 255), (80, 255)),
    "yellow":  ((25, 35),   (100, 255), (80, 255)),
    "green":   ((35, 80),   (60, 255),  (60, 255)),
    "cyan":    ((80, 100),  (60, 255),  (60, 255)),
    "blue":    ((100, 130), (60, 255),  (60, 255)),
    "purple":  ((130, 160), (60, 255),  (60, 255)),
    "pink":    ((160, 175), (60, 255),  (80, 255)),
}


def _detect_dominant_colors(frame: np.ndarray, top_n: int = 3) -> List[str]:
    """Return names of the top-N dominant color families in a frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    counts: Dict[str, int] = {name: 0 for name in _COLOR_RANGES}

    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    for name, ((h_lo, h_hi), (s_lo, s_hi), (v_lo, v_hi)) in _COLOR_RANGES.items():
        mask = (
            (h >= h_lo) & (h <= h_hi) &
            (s >= s_lo) & (s <= s_hi) &
            (v >= v_lo) & (v <= v_hi)
        )
        counts[name] = int(np.sum(mask))

    sorted_colors = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    return [name for name, cnt in sorted_colors[:top_n] if cnt > 0]


def _get_dominant_rgb(frame: np.ndarray) -> Tuple[int, int, int]:
    """Return the single most dominant RGB color via k-means."""
    small = cv2.resize(frame, (64, 64))
    pixels = small.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, centers = cv2.kmeans(pixels, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    # Pick the brightest cluster center
    brightest = max(centers, key=lambda c: sum(c))
    b, g, r = [int(x) for x in brightest]
    return (r, g, b)


# ---------------------------------------------------------------------------
# Profile builder
# ---------------------------------------------------------------------------

def build_visual_profile(scored_frames: List[FrameScore]) -> VisualProfile:
    """Build a VisualProfile from the list of scored frames."""
    profile = VisualProfile()

    if not scored_frames:
        return profile

    # Aggregate scores
    profile.best_score = scored_frames[0].total_score
    profile.avg_total_score = sum(f.total_score for f in scored_frames) / len(scored_frames)

    # Face analysis
    face_scores = [f.face_score for f in scored_frames]
    profile.has_faces = any(s > 10.0 for s in face_scores)
    profile.face_count_avg = sum(1 for s in face_scores if s > 10.0) / len(scored_frames)

    # Use the best frame for color analysis
    best_frame = scored_frames[0].frame
    if best_frame is not None:
        profile.dominant_colors = _detect_dominant_colors(best_frame)
        profile.dominant_rgb = _get_dominant_rgb(best_frame)

    # Mood from brightness & vibrancy averages
    avg_bright = sum(f.brightness_score for f in scored_frames) / len(scored_frames)
    avg_vibrant = sum(f.vibrancy_score for f in scored_frames) / len(scored_frames)

    if avg_vibrant >= 60:
        profile.mood = "vibrant"
    elif avg_bright >= 70:
        profile.mood = "bright"
    elif avg_bright <= 30:
        profile.mood = "dark"
    else:
        profile.mood = "neutral"

    # Energy from sharpness + contrast
    avg_sharp = sum(f.sharpness_score for f in scored_frames) / len(scored_frames)
    avg_contrast = sum(f.contrast_score for f in scored_frames) / len(scored_frames)
    energy_val = (avg_sharp + avg_contrast) / 2
    if energy_val >= 65:
        profile.energy = "high"
    elif energy_val <= 35:
        profile.energy = "low"
    else:
        profile.energy = "medium"

    # Infer scene tags
    tags: List[str] = []
    if profile.has_faces:
        tags.append("people")
    if profile.mood == "vibrant":
        tags.append("colorful")
    if profile.mood == "dark":
        tags.append("cinematic")
    if profile.energy == "high":
        tags.append("dynamic")
    if avg_sharp >= 70:
        tags.append("detailed")
    if "red" in profile.dominant_colors or "orange" in profile.dominant_colors:
        tags.append("warm")
    if "blue" in profile.dominant_colors or "cyan" in profile.dominant_colors:
        tags.append("cool")
    profile.scene_tags = tags

    return profile


# ---------------------------------------------------------------------------
# Recommendation pools (categorised by visual traits)
# ---------------------------------------------------------------------------

# Thumbnail overlay TEXT suggestions — short, punchy, high-CTR
_TEXT_POOLS: Dict[str, List[str]] = {
    "people": [
        "WATCH THIS", "NO WAY!", "I TRIED IT", "HONEST REVIEW",
        "REAL TALK", "YOU WON'T BELIEVE", "THE TRUTH", "MY REACTION",
        "FACE REVEAL", "EXPOSED",
    ],
    "colorful": [
        "SO SATISFYING", "AMAZING!", "WOW", "INCREDIBLE",
        "MUST SEE", "MIND BLOWN", "UNREAL", "INSANE RESULTS",
        "NEXT LEVEL", "GAME CHANGER",
    ],
    "cinematic": [
        "THE UNTOLD STORY", "REVEALED", "DARK TRUTH", "BEHIND THE SCENES",
        "SECRETS", "HIDDEN", "THEY LIED", "WHAT HAPPENED",
        "MYSTERY", "BREAKDOWN",
    ],
    "dynamic": [
        "ULTIMATE GUIDE", "TOP 10", "BEST EVER", "RANKED",
        "DON'T MISS THIS", "SHOCKING", "EPIC", "HUGE UPDATE",
        "BREAKING", "JUST DROPPED",
    ],
    "warm": [
        "FIRE!", "HOT TAKE", "RED ALERT", "SPICY",
        "HEATED", "BLAZING", "ON FIRE", "WARNING",
        "DANGER ZONE", "EXPLOSIVE",
    ],
    "cool": [
        "CHILL VIBES", "SMOOTH", "DEEP DIVE", "ICE COLD",
        "CRYSTAL CLEAR", "COOL TRICK", "FROZEN", "FRESH",
        "SLEEK", "FLOW STATE",
    ],
    "default": [
        "WATCH THIS", "YOU NEED THIS", "GAME CHANGER", "THE REAL DEAL",
        "FULL BREAKDOWN", "EVERYTHING YOU NEED", "STEP BY STEP",
        "COMPLETE GUIDE", "WHAT I LEARNED", "THE ANSWER",
    ],
}

# YouTube TITLE templates — {video} is replaced with video filename stem
_TITLE_POOLS: Dict[str, List[str]] = {
    "people": [
        "I Finally Tried {video} — Here's What Happened",
        "Reacting to {video} for the First Time",
        "The Truth About {video} Nobody Tells You",
        "{video}: My Honest Experience",
        "I Tested {video} So You Don't Have To",
        "Why Everyone Is Talking About {video}",
        "{video} Changed Everything For Me",
        "Watching {video} — I Was NOT Ready",
        "We Need to Talk About {video}",
        "What {video} Taught Me About Life",
    ],
    "colorful": [
        "This Is the Most Satisfying {video} Ever",
        "{video} — The Results Were INSANE",
        "How {video} Blew My Mind",
        "You've Never Seen {video} Like This Before",
        "{video}: The Ultimate Visual Experience",
        "Why {video} Went Viral Overnight",
        "{video} Is More Beautiful Than You Think",
        "I Can't Stop Watching {video}",
        "The Art Behind {video} — A Visual Breakdown",
        "{video}: Prepare to Be Amazed",
    ],
    "cinematic": [
        "The Untold Story of {video}",
        "{video}: What They Don't Want You to Know",
        "Inside {video} — A Full Breakdown",
        "The Dark Side of {video}",
        "{video} Explained — Everything You Missed",
        "How {video} Changed the Game Forever",
        "The Hidden Details in {video}",
        "Deconstructing {video}: Frame by Frame",
        "Why {video} Hits Different at Night",
        "{video}: The Story Behind the Story",
    ],
    "dynamic": [
        "The Ultimate {video} Guide (2025)",
        "Top 10 Things You Missed in {video}",
        "{video} Ranked — Best to Worst",
        "Everything New in {video} — Full Breakdown",
        "{video}: The Complete Beginner's Guide",
        "I Ranked Every Part of {video}",
        "{video} — The Only Guide You'll Ever Need",
        "What's NEW in {video} — Massive Update",
        "{video}: Tips the Pros Don't Share",
        "How to Master {video} in 10 Minutes",
    ],
    "default": [
        "{video} — Everything You Need to Know",
        "Why {video} Is Bigger Than You Think",
        "The Complete Guide to {video} (2025)",
        "I Spent 100 Hours on {video} — Here's What I Found",
        "{video}: The Definitive Breakdown",
        "How {video} Actually Works",
        "What Nobody Tells You About {video}",
        "{video} Review — Is It Worth It?",
        "The Science Behind {video}",
        "Why You Should Care About {video}",
    ],
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def recommend_texts(profile: VisualProfile, count: int = 10) -> List[str]:
    """Generate thumbnail overlay text suggestions based on visual profile."""
    pool: List[str] = []
    for tag in profile.scene_tags:
        pool.extend(_TEXT_POOLS.get(tag, []))
    pool.extend(_TEXT_POOLS["default"])

    # Deduplicate while preserving order
    seen = set()
    unique: List[str] = []
    for t in pool:
        if t not in seen:
            seen.add(t)
            unique.append(t)

    # If we have more than needed, pick a balanced mix
    if len(unique) > count:
        # Prioritise tag-specific items first, then fill from default
        tagged = [t for t in unique if t not in _TEXT_POOLS["default"]]
        defaults = [t for t in unique if t in _TEXT_POOLS["default"]]
        result = tagged[:count]
        if len(result) < count:
            result.extend(defaults[: count - len(result)])
        return result[:count]

    return unique[:count]


def recommend_titles(
    profile: VisualProfile,
    video_name: str = "This Video",
    count: int = 10,
) -> List[str]:
    """Generate YouTube title suggestions based on visual profile."""
    pool: List[str] = []
    for tag in profile.scene_tags:
        pool.extend(_TITLE_POOLS.get(tag, []))
    pool.extend(_TITLE_POOLS["default"])

    seen = set()
    unique: List[str] = []
    for t in pool:
        if t not in seen:
            seen.add(t)
            unique.append(t)

    # Clean up video name for insertion
    clean_name = video_name.replace("_", " ").replace("-", " ").title()

    if len(unique) > count:
        tagged = [t for t in unique if t not in _TITLE_POOLS["default"]]
        defaults = [t for t in unique if t in _TITLE_POOLS["default"]]
        result = tagged[:count]
        if len(result) < count:
            result.extend(defaults[: count - len(result)])
        unique = result[:count]

    return [t.format(video=clean_name) for t in unique]
