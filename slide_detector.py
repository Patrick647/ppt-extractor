import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from pathlib import Path
from tqdm import tqdm


def _compute_phash(gray_frame, hash_size=16):
    """Compute perceptual hash for a grayscale frame."""
    resized = cv2.resize(gray_frame, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()


def _phash_distance(hash1, hash2):
    """Hamming distance between two perceptual hashes."""
    return np.count_nonzero(hash1 != hash2)


def detect_slides(
    video_path: str,
    sample_rate: float = 2.0,
    threshold: float = 0.85,
    crop: tuple[int, int, int, int] | None = None,
    phash_threshold: int = 10,
    stable_frames: int = 3,
) -> list[np.ndarray]:
    """
    Detect unique slides from a video file.

    Args:
        video_path: Path to the video file.
        sample_rate: Frames to sample per second (default 2).
        threshold: SSIM threshold below which a slide change is detected (default 0.85).
        crop: Optional (x, y, w, h) tuple to crop the PPT region.
        phash_threshold: Max hamming distance for two slides to be considered duplicates.
        stable_frames: Number of consecutive similar frames to confirm a stable slide.

    Returns:
        List of slide images (BGR numpy arrays).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(fps / sample_rate))

    video_name = Path(video_path).stem
    print(f"Processing: {video_name}")
    print(f"  Video FPS: {fps:.1f}, Total frames: {total_frames}")
    print(f"  Sampling every {frame_interval} frames ({sample_rate} fps)")

    prev_gray = None
    candidate_slides = []  # (frame_index, full_frame, crop_gray)
    change_points = []

    total_samples = total_frames // frame_interval
    pbar = tqdm(total=total_samples, desc="  Scanning frames", unit="frame")

    frame_idx = 0
    sample_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval != 0:
            frame_idx += 1
            continue

        sample_count += 1
        pbar.update(1)

        # Apply crop if specified
        if crop:
            x, y, w, h = crop
            analysis_region = frame[y : y + h, x : x + w]
        else:
            analysis_region = frame

        gray = cv2.cvtColor(analysis_region, cv2.COLOR_BGR2GRAY)

        if prev_gray is None:
            # First frame is always a slide
            candidate_slides.append((frame_idx, frame.copy(), gray.copy()))
            prev_gray = gray.copy()
            frame_idx += 1
            continue

        # Resize for SSIM if dimensions don't match (shouldn't happen but safety)
        if gray.shape != prev_gray.shape:
            prev_gray = cv2.resize(prev_gray, (gray.shape[1], gray.shape[0]))

        score = ssim(prev_gray, gray)

        if score < threshold:
            change_points.append(frame_idx)
            candidate_slides.append((frame_idx, frame.copy(), gray.copy()))

        prev_gray = gray.copy()
        frame_idx += 1

    pbar.close()
    cap.release()

    print(f"  Detected {len(candidate_slides)} slide change points")

    # Deduplicate using perceptual hash
    if len(candidate_slides) == 0:
        return []

    unique_slides = []
    unique_hashes = []

    for idx, full_frame, gray_frame in candidate_slides:
        phash = _compute_phash(gray_frame)

        is_duplicate = False
        for existing_hash in unique_hashes:
            if _phash_distance(phash, existing_hash) < phash_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            unique_slides.append(full_frame)
            unique_hashes.append(phash)

    print(f"  After dedup: {len(unique_slides)} unique slides")
    return unique_slides


def save_slides(slides: list[np.ndarray], output_dir: str) -> list[str]:
    """
    Save slide images to disk.

    Args:
        slides: List of slide images (BGR numpy arrays).
        output_dir: Directory to save images.

    Returns:
        List of saved file paths.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for i, slide in enumerate(slides, 1):
        filename = f"slide_{i:03d}.png"
        filepath = output_path / filename
        cv2.imwrite(str(filepath), slide)
        saved_paths.append(str(filepath))

    print(f"  Saved {len(saved_paths)} slides to {output_dir}")
    return saved_paths
