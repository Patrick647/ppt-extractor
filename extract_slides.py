#!/usr/bin/env python3
"""
PPT Slide Extractor - Extract slides from recorded presentation videos.

Output: one PDF per video (image-only by default, or searchable with --ocr).

Usage:
    python extract_slides.py video.mp4
    python extract_slides.py video.mp4 -o output/
    python extract_slides.py ./videos/ -o output/        # batch
    python extract_slides.py video.mp4 --crop 100,50,1280,720
    python extract_slides.py video.mp4 --ocr
"""

import shutil
import sys
import tempfile
from pathlib import Path

import click

from slide_detector import detect_slides, save_slides

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm", ".m4v"}


def find_videos(input_path: Path) -> list[Path]:
    """Find all video files from an input path (file or directory)."""
    if input_path.is_file():
        return [input_path]
    elif input_path.is_dir():
        videos = sorted(
            p for p in input_path.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not videos:
            click.echo(f"No video files found in {input_path}")
        return videos
    else:
        click.echo(f"Input path does not exist: {input_path}")
        return []


def parse_crop(crop_str: str | None) -> tuple[int, int, int, int] | None:
    """Parse crop string 'x,y,w,h' into a tuple."""
    if not crop_str:
        return None
    try:
        parts = [int(x.strip()) for x in crop_str.split(",")]
        if len(parts) != 4:
            raise ValueError
        return tuple(parts)
    except ValueError:
        click.echo(f"Invalid crop format: '{crop_str}'. Expected: x,y,w,h")
        sys.exit(1)


def process_video(
    video_path: Path,
    output_dir: Path,
    threshold: float,
    sample_rate: float,
    crop: tuple[int, int, int, int] | None,
    skip_ocr: bool,
    ocr_model=None,
):
    """Process a single video file into a searchable PDF."""
    video_name = video_path.stem
    pdf_output = output_dir / f"{video_name}.pdf"

    click.echo(f"\n{'='*60}")
    click.echo(f"Video: {video_path.name}")
    click.echo(f"{'='*60}")

    # Step 1: Detect slides
    slides = detect_slides(
        str(video_path),
        sample_rate=sample_rate,
        threshold=threshold,
        crop=crop,
    )

    if not slides:
        click.echo("  No slides detected. Skipping.")
        return

    # Step 2: Save slide images to a temp directory
    tmp_dir = tempfile.mkdtemp(prefix="ppt_slides_")
    try:
        image_paths = save_slides(slides, tmp_dir)

        if skip_ocr:
            from pdf_builder import build_image_only_pdf

            build_image_only_pdf(image_paths, str(pdf_output))
        else:
            from ocr_engine import batch_extract

            model, tokenizer = ocr_model
            slides_with_text = batch_extract(model, tokenizer, image_paths)

            from pdf_builder import build_searchable_pdf

            build_searchable_pdf(slides_with_text, str(pdf_output))

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    click.echo(f"  Done! -> {pdf_output}")


@click.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "-o",
    "--output",
    default="./output",
    help="Output directory (default: ./output)",
)
@click.option(
    "--threshold",
    default=None,
    type=float,
    help="Histogram correlation threshold (default: auto-detect from video content)",
)
@click.option(
    "--sample-rate",
    default=2.0,
    type=float,
    help="Frames to sample per second (default: 2.0)",
)
@click.option(
    "--crop",
    default=None,
    type=str,
    help="Crop region for PPT area: x,y,w,h (e.g., 100,50,1280,720)",
)
@click.option(
    "--ocr",
    is_flag=True,
    default=False,
    help="Enable OCR to generate searchable PDF (slower, requires DeepSeek OCR 2)",
)
def main(input_path, output, threshold, sample_rate, crop, ocr):
    """Extract PPT slides from recorded presentation videos.

    INPUT_PATH can be a single video file or a directory containing videos.
    Output: one PDF per video (image-only by default, searchable with --ocr).
    """
    input_p = Path(input_path)
    output_p = Path(output)
    output_p.mkdir(parents=True, exist_ok=True)

    videos = find_videos(input_p)
    if not videos:
        sys.exit(1)

    crop_tuple = parse_crop(crop)

    click.echo(f"Found {len(videos)} video(s) to process")
    click.echo(f"Output directory: {output_p.resolve()}")
    if crop_tuple:
        click.echo(f"Crop region: {crop_tuple}")
    if ocr:
        click.echo("OCR enabled — generating searchable PDF")

    # Load OCR model once for all videos
    ocr_model = None
    if ocr:
        from ocr_engine import load_model

        ocr_model = load_model()

    for video in videos:
        process_video(
            video_path=video,
            output_dir=output_p,
            threshold=threshold,
            sample_rate=sample_rate,
            crop=crop_tuple,
            skip_ocr=not ocr,
            ocr_model=ocr_model,
        )

    click.echo(f"\nAll done! {len(videos)} video(s) processed -> {output_p.resolve()}")


if __name__ == "__main__":
    main()
