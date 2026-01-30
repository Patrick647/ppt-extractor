from pathlib import Path

import img2pdf


def build_pdf(image_paths: list[str], output_path: str) -> str:
    """
    Combine slide images into a single PDF file.

    Args:
        image_paths: List of slide image paths (in order).
        output_path: Path for the output PDF file.

    Returns:
        Path to the created PDF file.
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "wb") as f:
        f.write(img2pdf.convert(image_paths))

    print(f"  PDF saved: {output_path} ({len(image_paths)} pages)")
    return str(output)
