from pathlib import Path


def _get_ocr_instance():
    """Lazy-load PaddleOCR to avoid slow import at startup."""
    from paddleocr import PaddleOCR

    return PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)


def extract_text(image_path: str, ocr=None) -> str:
    """
    Extract text from a single slide image using PaddleOCR.

    Args:
        image_path: Path to the slide image.
        ocr: Optional pre-initialized PaddleOCR instance.

    Returns:
        Extracted text as a string.
    """
    if ocr is None:
        ocr = _get_ocr_instance()

    result = ocr.ocr(image_path, cls=True)

    lines = []
    if result and result[0]:
        for line in result[0]:
            text = line[1][0]
            lines.append(text)

    return "\n".join(lines)


def batch_extract(
    image_paths: list[str],
    text_output_dir: str,
) -> str:
    """
    Extract text from multiple slide images and save results.

    Args:
        image_paths: List of slide image paths (must be sorted in order).
        text_output_dir: Directory to save individual and combined text files.

    Returns:
        Path to the combined text file.
    """
    output_path = Path(text_output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    ocr = _get_ocr_instance()
    all_texts = []

    print(f"  Running OCR on {len(image_paths)} slides...")

    for i, img_path in enumerate(image_paths, 1):
        text = extract_text(img_path, ocr=ocr)

        # Save individual text file
        txt_filename = Path(img_path).stem + ".txt"
        txt_path = output_path / txt_filename
        txt_path.write_text(text, encoding="utf-8")

        all_texts.append(f"--- Slide {i} ---\n{text}\n")
        print(f"    [{i}/{len(image_paths)}] {Path(img_path).name} -> {len(text)} chars")

    # Save combined text file
    combined_path = output_path / "slides_text.txt"
    combined_path.write_text("\n".join(all_texts), encoding="utf-8")

    print(f"  OCR results saved to {text_output_dir}")
    return str(combined_path)
