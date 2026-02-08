"""CLI entry point for th — YouTube thumbnail generator."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import __version__
from .analyzer import VideoAnalyzer
from .generator import ThumbnailGenerator
from .markdown_report import generate_analysis_md
from .recommender import build_visual_profile, recommend_texts, recommend_titles
from .reporter import print_report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="th",
        description="Analyze a video and generate YouTube algorithm-friendly thumbnails.",
        epilog="Example: th -p video.mp4 -s 1280 720 -c 5 -e png",
    )
    parser.add_argument(
        "-p", "--path",
        required=True,
        type=str,
        help="Path to the video file to analyze",
    )
    parser.add_argument(
        "-s", "--size",
        nargs=2,
        type=int,
        default=[1280, 720],
        metavar=("WIDTH", "HEIGHT"),
        help="Thumbnail size in pixels (default: 1280 720)",
    )
    parser.add_argument(
        "-c", "--count",
        type=int,
        default=5,
        help="Number of thumbnails to generate (default: 5)",
    )
    parser.add_argument(
        "-e", "--ext",
        type=str,
        default="png",
        choices=["png", "jpg", "jpeg", "webp"],
        help="Thumbnail image format (default: png)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output directory (default: current directory)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=60,
        help="Number of frames to sample from the video (default: 60)",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress the score report",
    )
    parser.add_argument(
        "-v", "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    video_path = Path(args.path).expanduser().resolve()
    if not video_path.exists():
        print(f"Error: video not found: {video_path}", file=sys.stderr)
        return 1

    output_dir = Path(args.output) if args.output else video_path.parent
    size = (args.size[0], args.size[1])

    # --- Spinner-style progress ---
    print()
    print(f"  \033[1m\033[36mth\033[0m v{__version__}")
    print(f"  Analyzing: {video_path.name}")
    print(f"  Output:    {size[0]}x{size[1]} {args.ext} × {args.count}")
    print()

    # Step 1: Analyze
    t0 = time.time()
    sys.stdout.write("  ⏳ Analyzing video frames...")
    sys.stdout.flush()

    try:
        analyzer = VideoAnalyzer(str(video_path), sample_count=args.samples)
        top_frames = analyzer.analyze(top_n=args.count)
    except Exception as e:
        print(f"\n  Error during analysis: {e}", file=sys.stderr)
        return 1

    t_analyze = time.time() - t0
    print(f"\r  ✅ Analyzed {args.samples} frames in {t_analyze:.1f}s       ")

    if not top_frames:
        print("  No suitable frames found.", file=sys.stderr)
        return 1

    # Step 2: Generate thumbnails
    sys.stdout.write("  ⏳ Generating thumbnails...")
    sys.stdout.flush()

    try:
        generator = ThumbnailGenerator(
            size=size,
            extension=args.ext,
            output_dir=output_dir,
        )
        video_stem = video_path.stem
        output_paths = generator.generate(top_frames, video_name=video_stem)
    except Exception as e:
        print(f"\n  Error generating thumbnails: {e}", file=sys.stderr)
        return 1

    t_total = time.time() - t0
    print(f"\r  ✅ Generated {len(output_paths)} thumbnails in {t_total:.1f}s    ")

    # Step 3: Report
    if not args.quiet:
        print_report(top_frames, output_paths, video_path)

    # Step 4: Build visual profile & generate Analysis.md
    sys.stdout.write("  ⏳ Generating Analysis.md...")
    sys.stdout.flush()

    try:
        profile = build_visual_profile(top_frames)
        text_suggestions = recommend_texts(profile, count=10)
        title_suggestions = recommend_titles(
            profile, video_name=video_path.stem, count=10
        )
        md_path = generate_analysis_md(
            scored_frames=top_frames,
            output_paths=output_paths,
            video_path=video_path,
            profile=profile,
            text_suggestions=text_suggestions,
            title_suggestions=title_suggestions,
            output_dir=output_dir,
        )
    except Exception as e:
        print(f"\n  Error generating Analysis.md: {e}", file=sys.stderr)
        return 1

    t_final = time.time() - t0
    print(f"\r  ✅ Analysis.md saved in {t_final:.1f}s               ")
    print(f"     → {md_path.name}")
    print()

    return 0
