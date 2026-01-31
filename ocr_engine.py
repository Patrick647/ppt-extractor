import torch
from pathlib import Path


def load_model():
    """Load DeepSeek OCR 2 model via transformers. Call once, reuse for all slides."""
    from transformers import AutoModel, AutoTokenizer

    model_name = "deepseek-ai/DeepSeek-OCR-2"

    print("  Loading DeepSeek OCR 2 model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # Determine device and dtype
    # Note: MPS has bugs with MoE scatter/gather ops, so we use CPU on macOS
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
        attn_impl = "flash_attention_2"
    else:
        device = "cpu"
        dtype = torch.float32
        attn_impl = "eager"

    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_safetensors=True,
        _attn_implementation=attn_impl,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model = model.to(device).eval()

    print(f"  Model loaded on {device} ({dtype}).")
    return model, tokenizer


def extract_text(model, tokenizer, image_path: str) -> str:
    """
    Extract text from a single slide image using DeepSeek OCR 2.

    Args:
        model: Pre-loaded DeepSeek OCR 2 model.
        tokenizer: Pre-loaded tokenizer.
        image_path: Path to the slide image.

    Returns:
        Extracted text as a string.
    """
    result = model.infer(
        tokenizer,
        prompt="<image>\nFree OCR.",
        image_file=image_path,
        base_size=1024,
        image_size=768,
        eval_mode=True,
    )
    return result.strip() if result else ""


def batch_extract(
    model,
    tokenizer,
    image_paths: list[str],
) -> list[tuple[str, str]]:
    """
    Extract text from multiple slide images.

    Args:
        model: Pre-loaded DeepSeek OCR 2 model.
        tokenizer: Pre-loaded tokenizer.
        image_paths: List of slide image paths (sorted in order).

    Returns:
        List of (image_path, ocr_text) tuples.
    """
    results = []
    total = len(image_paths)
    print(f"  Running OCR on {total} slides...")

    for i, img_path in enumerate(image_paths, 1):
        text = extract_text(model, tokenizer, img_path)
        results.append((img_path, text))
        print(f"    [{i}/{total}] {Path(img_path).name} -> {len(text)} chars")

    return results
