import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Resolution to downscale frames for comparison (width)
COMPARE_WIDTH = 640


def _compute_phash(gray_frame, hash_size=16):
    """Compute perceptual hash for a grayscale frame."""
    resized = cv2.resize(gray_frame, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()


def _phash_distance(hash1, hash2):
    """Hamming distance between two perceptual hashes."""
    return np.count_nonzero(hash1 != hash2)


def _downscale(frame, target_width=COMPARE_WIDTH):
    """Downscale frame for fast comparison, preserving aspect ratio."""
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    scale = target_width / w
    return cv2.resize(frame, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def _calc_hist(gray):
    """Calculate normalized grayscale histogram."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    cv2.normalize(hist, hist)
    return hist


def _edge_density(gray_frame):
    """Compute ratio of edge pixels using Canny. Clean slides have higher density."""
    edges = cv2.Canny(gray_frame, 50, 150)
    return np.count_nonzero(edges) / edges.size


def _crop_region(frame, crop):
    """Extract crop region from a frame."""
    if crop:
        x, y, w, h = crop
        return frame[y : y + h, x : x + w]
    return frame


def detect_slides(
    video_path: str,
    sample_rate: float = 1.0,
    threshold: float | None = None,
    crop: tuple[int, int, int, int] | None = None,
    phash_threshold: int = 30,
    min_edge_density: float = 0.02,
) -> list[np.ndarray]:
    """
    Detect unique slides from a video file.

    Two-pass architecture for speed:
      Pass 1: Sequential grab() to collect histograms (no random seeks).
      Analysis: Auto-threshold + stability check using in-memory histogram array.
      Pass 2: Seek only to confirmed candidate frames to fetch full-res images.

    Args:
        video_path: Path to the video file.
        sample_rate: Frames to sample per second (default 1).
        threshold: Histogram correlation threshold. None = auto-detect.
        crop: Optional (x, y, w, h) tuple to crop the PPT region.
        phash_threshold: Max hamming distance for two slides to be considered duplicates.
        min_edge_density: Minimum Canny edge density to keep a slide (filters occlusion).

    Returns:
        List of slide images (BGR numpy arrays).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(fps / sample_rate))
    total_samples = total_frames // frame_interval

    video_name = Path(video_path).stem
    print(f"Processing: {video_name}")
    print(f"  Video FPS: {fps:.1f}, Total frames: {total_frames}, Duration: {total_frames/fps:.0f}s")
    print(f"  Sampling every {frame_interval} frames ({sample_rate} fps), ~{total_samples} samples")

    # === Pass 1: Sequential read — collect histograms ===
    hists = []
    sample_frame_nums = []

    next_sample_idx = 0
    next_sample_frame = 0
    pbar = tqdm(total=total_samples, desc="  Scanning", unit="f")

    for frame_no in range(total_frames):
        ret = cap.grab()
        if not ret:
            break

        if frame_no == next_sample_frame:
            ret, frame = cap.retrieve()
            if not ret:
                break

            region = _crop_region(frame, crop)
            small = _downscale(region)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hist = _calc_hist(gray)

            hists.append(hist)
            sample_frame_nums.append(frame_no)
            pbar.update(1)

            next_sample_idx += 1
            next_sample_frame = next_sample_idx * frame_interval
            if next_sample_idx >= total_samples:
                break

    pbar.close()
    n_samples = len(hists)
    print(f"  Collected {n_samples} histograms")

    if n_samples == 0:
        cap.release()
        return []

    # === Analysis: auto-threshold + candidate detection + stability check ===

    # Compute all consecutive correlations
    corrs = np.empty(n_samples - 1)
    for i in range(n_samples - 1):
        corrs[i] = cv2.compareHist(hists[i], hists[i + 1], cv2.HISTCMP_CORREL)

    # Auto-threshold from first 200 correlations
    if threshold is None:
        probe = corrs[:200] if len(corrs) >= 200 else corrs
        threshold = float(np.percentile(probe, 3))
        threshold = max(0.80, min(0.98, threshold))
        print(f"  Auto threshold: {threshold:.4f}")
    else:
        print(f"  Threshold: {threshold:.4f}")

    # Stability offset: how many sample steps correspond to ~1 second
    stability_offset = max(1, round(fps / (frame_interval)))

    # Find confirmed candidates
    confirmed_sample_indices = [0]  # first frame is always a candidate

    for i in range(len(corrs)):
        if corrs[i] >= threshold:
            continue

        candidate_idx = i + 1
        candidate_hist = hists[candidate_idx]
        prev_hist = hists[i]

        # Stability check: future frames should stay closer to candidate than to prev
        stable = True
        for mult in (1, 2):
            future_idx = candidate_idx + stability_offset * mult
            if future_idx >= n_samples:
                break
            future_hist = hists[future_idx]
            corr_with_prev = cv2.compareHist(prev_hist, future_hist, cv2.HISTCMP_CORREL)
            corr_with_cand = cv2.compareHist(candidate_hist, future_hist, cv2.HISTCMP_CORREL)
            if corr_with_prev > corr_with_cand:
                stable = False
                break

        if stable:
            confirmed_sample_indices.append(candidate_idx)

    print(f"  Confirmed {len(confirmed_sample_indices)} slide candidates")

    if not confirmed_sample_indices:
        cap.release()
        return []

    # === Pass 2: Seek only to confirmed frames for full-resolution images ===
    candidate_slides = []
    for s_idx in confirmed_sample_indices:
        frame_num = sample_frame_nums[s_idx]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if ret:
            candidate_slides.append(frame)

    cap.release()
    print(f"  Fetched {len(candidate_slides)} full-resolution frames")

    # === Deduplicate using perceptual hash on the CROP region ===
    unique_slides = []
    unique_hashes = []

    for full_frame in candidate_slides:
        region = _crop_region(full_frame, crop)
        gray = cv2.cvtColor(_downscale(region), cv2.COLOR_BGR2GRAY)
        phash = _compute_phash(gray)

        is_duplicate = False
        for existing_hash in unique_hashes:
            if _phash_distance(phash, existing_hash) < phash_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            unique_slides.append(full_frame)
            unique_hashes.append(phash)

    print(f"  After dedup: {len(unique_slides)} unique slides")

    # === Edge density filtering — remove occluded / blurry / blank frames ===
    filtered_slides = []
    for slide in unique_slides:
        region = _crop_region(slide, crop)
        gray = cv2.cvtColor(_downscale(region), cv2.COLOR_BGR2GRAY)
        density = _edge_density(gray)
        if density >= min_edge_density:
            filtered_slides.append(slide)

    removed = len(unique_slides) - len(filtered_slides)
    if removed:
        print(f"  Edge filter removed {removed} low-quality frames")
    print(f"  Final: {len(filtered_slides)} slides")

    return filtered_slides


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
