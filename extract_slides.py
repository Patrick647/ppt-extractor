#!/usr/bin/env python3
"""
PPT Slide Extractor - Extract slides from recorded presentation videos.

Usage:
    python extract_slides.py video.mp4
    python extract_slides.py video.mp4 -o output/
    python extract_slides.py ./videos/ -o output/        # batch
    python extract_slides.py video.mp4 --crop 100,50,1280,720
    python extract_slides.py video.mp4 --no-ocr --threshold 0.80
"""

import sys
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
    output_base: Path,
    threshold: float,
    sample_rate: float,
    crop: tuple[int, int, int, int] | None,
    skip_ocr: bool,
    skip_pdf: bool,
):
    """Process a single video file."""
    video_name = video_path.stem
    video_output = output_base / video_name
    slides_dir = video_output / "slides"
    text_dir = video_output / "text"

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

    # Step 2: Save slide images
    image_paths = save_slides(slides, str(slides_dir))

    # Step 3: Generate PDF
    if not skip_pdf:
        from pdf_builder import build_pdf

        pdf_path = str(video_output / "slides.pdf")
        build_pdf(image_paths, pdf_path)

    # Step 4: OCR
    if not skip_ocr:
        from ocr_engine import batch_extract

        batch_extract(image_paths, str(text_dir))

    click.echo(f"  Done! Output: {video_output}")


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
    default=0.85,
    type=float,
    help="SSIM threshold for slide change detection (default: 0.85, lower = more sensitive)",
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
    "--no-ocr",
    is_flag=True,
    default=False,
    help="Skip OCR text extraction",
)
@click.option(
    "--no-pdf",
    is_flag=True,
    default=False,
    help="Skip PDF generation",
)
def main(input_path, output, threshold, sample_rate, crop, no_ocr, no_pdf):
    """Extract PPT slides from recorded presentation videos.

    INPUT_PATH can be a single video file or a directory containing videos.
    """
    input_p = Path(input_path)
    output_p = Path(output)

    videos = find_videos(input_p)
    if not videos:
        sys.exit(1)

    crop_tuple = parse_crop(crop)

    click.echo(f"Found {len(videos)} video(s) to process")
    click.echo(f"Output directory: {output_p.resolve()}")
    if crop_tuple:
        click.echo(f"Crop region: {crop_tuple}")

    for video in videos:
        process_video(
            video_path=video,
            output_base=output_p,
            threshold=threshold,
            sample_rate=sample_rate,
            crop=crop_tuple,
            skip_ocr=no_ocr,
            skip_pdf=no_pdf,
        )

    click.echo(f"\nAll done! {len(videos)} video(s) processed.")


if __name__ == "__main__":
    main()
