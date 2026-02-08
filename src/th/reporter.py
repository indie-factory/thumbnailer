"""Score report module.

Prints a formatted analysis report to the terminal showing
how each thumbnail candidate scored across all criteria.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

from .analyzer import FrameScore


# ANSI color codes
class _C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    RED = "\033[31m"
    MAGENTA = "\033[35m"
    WHITE = "\033[97m"
    BG_DARK = "\033[48;5;236m"


def _supports_color() -> bool:
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _bar(value: float, width: int = 20) -> str:
    """Render a horizontal bar chart segment."""
    filled = int(value / 100.0 * width)
    empty = width - filled

    if value >= 70:
        color = _C.GREEN
    elif value >= 40:
        color = _C.YELLOW
    else:
        color = _C.RED

    if _supports_color():
        return f"{color}{'█' * filled}{_C.DIM}{'░' * empty}{_C.RESET}"
    else:
        return f"{'█' * filled}{'░' * empty}"


def _fmt_time(seconds: float) -> str:
    """Format seconds as MM:SS."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def print_report(
    scored_frames: List[FrameScore],
    output_paths: List[Path],
    video_path: Path,
) -> None:
    """Print the analysis report to stdout."""
    color = _supports_color()

    def c(code: str, text: str) -> str:
        return f"{code}{text}{_C.RESET}" if color else text

    # Header
    print()
    print(c(_C.BOLD + _C.CYAN, "  ╔══════════════════════════════════════════════════════════════╗"))
    print(c(_C.BOLD + _C.CYAN, "  ║") + c(_C.BOLD + _C.WHITE, "          th — Thumbnail Analysis Report                    ") + c(_C.BOLD + _C.CYAN, "║"))
    print(c(_C.BOLD + _C.CYAN, "  ╚══════════════════════════════════════════════════════════════╝"))
    print()
    print(f"  {c(_C.DIM, 'Video:')} {video_path.name}")
    print(f"  {c(_C.DIM, 'Candidates:')} {len(scored_frames)}")
    print()

    # Column headers
    labels = ["Face", "Vibrancy", "Sharp", "Contrast", "Bright", "Compose"]
    weights = FrameScore.WEIGHTS
    weight_vals = [weights["face"], weights["vibrancy"], weights["sharpness"],
                   weights["contrast"], weights["brightness"], weights["composition"]]

    print(c(_C.DIM, "  ─" * 32))

    for rank, (fs, path) in enumerate(zip(scored_frames, output_paths), start=1):
        # Rank header
        grade = _grade(fs.total_score)
        print(
            f"  {c(_C.BOLD + _C.CYAN, f'#{rank}')}  "
            f"{c(_C.DIM, 'time')} {c(_C.WHITE, _fmt_time(fs.timestamp_sec))}  "
            f"{c(_C.DIM, 'score')} {c(_C.BOLD + _C.WHITE, f'{fs.total_score:.1f}')}/100  "
            f"{c(_C.BOLD, grade)}"
        )
        print()

        scores = [
            fs.face_score, fs.vibrancy_score, fs.sharpness_score,
            fs.contrast_score, fs.brightness_score, fs.composition_score,
        ]

        for label, score, w in zip(labels, scores, weight_vals):
            w_pct = int(w * 100)
            print(
                f"    {label:<10s} {_bar(score)} {score:5.1f}  "
                f"{c(_C.DIM, f'(x{w_pct}%)')}"
            )

        print(f"    {c(_C.DIM, 'saved →')} {path.name}")
        print(c(_C.DIM, "  ─" * 32))

    # Best pick
    best = scored_frames[0]
    best_path = output_paths[0]
    print()
    print(
        f"  {c(_C.BOLD + _C.GREEN, '★ Best pick:')} {best_path.name} "
        f"({c(_C.BOLD, f'{best.total_score:.1f}')}/100 at {_fmt_time(best.timestamp_sec)})"
    )
    print()


def _grade(score: float) -> str:
    """Return a letter grade for the score."""
    if score >= 80:
        return f"{_C.GREEN}A{_C.RESET}" if _supports_color() else "A"
    elif score >= 65:
        return f"{_C.GREEN}B{_C.RESET}" if _supports_color() else "B"
    elif score >= 50:
        return f"{_C.YELLOW}C{_C.RESET}" if _supports_color() else "C"
    elif score >= 35:
        return f"{_C.YELLOW}D{_C.RESET}" if _supports_color() else "D"
    else:
        return f"{_C.RED}F{_C.RESET}" if _supports_color() else "F"
