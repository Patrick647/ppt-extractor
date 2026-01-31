import os
import tempfile
from pathlib import Path

from PIL import Image
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas


# Register a CID font that supports Chinese characters
pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

# Image compression settings
MAX_WIDTH = 1920
JPEG_QUALITY = 85
PAGE_WIDTH_PT = 720  # 10 inches at 72 dpi


def _prepare_image(img_path: str) -> tuple[str, float, float, bool]:
    """
    Compress an image to JPEG and compute page dimensions.

    Returns:
        (jpeg_path, page_width_pt, page_height_pt, is_temp_file)
    """
    img = Image.open(img_path)
    w, h = img.size

    # Downscale if wider than MAX_WIDTH
    if w > MAX_WIDTH:
        ratio = MAX_WIDTH / w
        w, h = MAX_WIDTH, int(h * ratio)
        img = img.resize((w, h), Image.LANCZOS)

    # Convert to RGB (drop alpha channel if present) and save as JPEG
    if img.mode != "RGB":
        img = img.convert("RGB")

    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    img.save(tmp.name, "JPEG", quality=JPEG_QUALITY)
    tmp.close()

    # Page size: fixed width, proportional height
    scale = PAGE_WIDTH_PT / w
    page_w = PAGE_WIDTH_PT
    page_h = h * scale

    return tmp.name, page_w, page_h, True


def build_searchable_pdf(
    slides_with_text: list[tuple[str, str]],
    output_path: str,
) -> str:
    """
    Build a searchable PDF: each page has the slide image with an invisible
    text layer on top (for search / copy-paste).

    Args:
        slides_with_text: List of (image_path, ocr_text) tuples.
        output_path: Path for the output PDF file.

    Returns:
        Path to the created PDF file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    c = canvas.Canvas(str(out))
    temp_files = []

    for img_path, text in slides_with_text:
        jpeg_path, page_w, page_h, is_temp = _prepare_image(img_path)
        if is_temp:
            temp_files.append(jpeg_path)

        c.setPageSize((page_w, page_h))
        c.drawImage(jpeg_path, 0, 0, width=page_w, height=page_h)

        # Overlay invisible text layer for searchability
        if text:
            c.setFont("STSong-Light", 12)
            c.setFillAlpha(0)
            text_obj = c.beginText(36, page_h - 36)
            text_obj.setTextRenderMode(3)
            for line in text.splitlines():
                if line.strip():
                    text_obj.textLine(line)
            c.drawText(text_obj)

        c.showPage()

    c.save()

    # Clean up temp JPEG files
    for f in temp_files:
        os.unlink(f)

    print(f"  PDF saved: {output_path} ({len(slides_with_text)} pages)")
    return str(out)


def build_image_only_pdf(
    image_paths: list[str],
    output_path: str,
) -> str:
    """
    Build a simple image-only PDF (no OCR text layer).

    Args:
        image_paths: List of slide image paths (in order).
        output_path: Path for the output PDF file.

    Returns:
        Path to the created PDF file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    c = canvas.Canvas(str(out))
    temp_files = []

    for img_path in image_paths:
        jpeg_path, page_w, page_h, is_temp = _prepare_image(img_path)
        if is_temp:
            temp_files.append(jpeg_path)

        c.setPageSize((page_w, page_h))
        c.drawImage(jpeg_path, 0, 0, width=page_w, height=page_h)
        c.showPage()

    c.save()

    # Clean up temp JPEG files
    for f in temp_files:
        os.unlink(f)

    print(f"  PDF saved: {output_path} ({len(image_paths)} pages)")
    return str(out)
