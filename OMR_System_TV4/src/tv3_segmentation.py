"""Module TV3: Segmentation & Bubble Mark Recognition (Code from Scratch + OpenCV Baseline)
Author: Thanh Vien 3 (Coordinated by TV4)
Course: Digital Image Processing (INT13146) - PTIT

Algorithms implemented from scratch using NumPy:
1. Otsu Thresholding from scratch (maximizing between-class variance sigma_B^2).
2. Adaptive Mean Thresholding from scratch (with Integral Image O(1) window sum).
3. Binary Morphological Operations (Erosion, Dilation, Opening, Closing) via sliding windows.
4. Inner-Circular Mask Bubble Fill Ratio analysis with erasure/multiple-mark resolution.
"""

from __future__ import annotations
from typing import Dict, List, Tuple, Any
import numpy as np
import cv2


def otsu_threshold_scratch(image_gray: np.ndarray) -> Tuple[int, np.ndarray]:
    """Compute optimal global threshold using Otsu's method from scratch (maximizing sigma_B^2).

    Returns:
        (optimal_threshold_T, inverted_binary_image) where dark marks become 255 and light paper becomes 0.
    """
    hist = np.bincount(image_gray.ravel(), minlength=256).astype(np.float64)
    total = float(image_gray.size)
    if total == 0:
        return 127, np.zeros_like(image_gray)

    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256, dtype=np.float64))
    mu_total = mu[-1]

    # Between-class variance: sigma_B^2(t) = (mu_T * omega(t) - mu(t))^2 / (omega(t) * (1 - omega(t)))
    denom = omega * (1.0 - omega)
    valid = denom > 1e-10
    sigma_b_sq = np.zeros(256, dtype=np.float64)
    sigma_b_sq[valid] = ((mu_total * omega[valid] - mu[valid]) ** 2) / denom[valid]

    # If multiple thresholds achieve the exact maximum (plateau), average them per Otsu (1979)
    max_var = float(np.max(sigma_b_sq))
    max_indices = np.where(np.isclose(sigma_b_sq, max_var, rtol=1e-12, atol=1e-12))[0]
    opt_t = int(np.round(np.mean(max_indices)))

    # Inverted binary: pixels <= opt_t (dark marks) -> 255, background -> 0
    binary_inv = np.where(image_gray <= opt_t, 255, 0).astype(np.uint8)
    return opt_t, binary_inv


def adaptive_mean_threshold_scratch(
    image_gray: np.ndarray,
    block_size: int = 31,
    c_offset: float = 15.0
) -> np.ndarray:
    """Adaptive Mean Thresholding from scratch using Integral Image (Summed-Area Table).

    Returns:
        Inverted binary image (255 for dark marks, 0 for paper background).
    """
    if block_size % 2 == 0:
        block_size += 1
    pad = block_size // 2
    # Use 'edge' (BORDER_REPLICATE) padding to match OpenCV's adaptiveThreshold behavior
    padded = np.pad(image_gray.astype(np.float64), pad, mode="edge")

    # Build Integral Image with 1-row/1-col zero prefix
    integral = np.pad(np.cumsum(np.cumsum(padded, axis=0), axis=1), ((1, 0), (1, 0)), mode="constant")
    h, w = image_gray.shape
    k = block_size

    # Sum over k x k window for each (y, x) in O(1)
    win_sum = (
        integral[k:k + h, k:k + w]
        - integral[0:h, k:k + w]
        - integral[k:k + h, 0:w]
        + integral[0:h, 0:w]
    )
    local_mean = np.floor(win_sum / float(k * k) + 0.5)
    # Match OpenCV THRESH_BINARY_INV boundary rule: <= (local_mean - C) maps to 255
    binary_inv = np.where(image_gray.astype(np.float64) <= (local_mean - c_offset), 255, 0).astype(np.uint8)
    return binary_inv


def erode_scratch(binary_img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Binary Erosion from scratch using sliding window minimum (with 'edge' border replication)."""
    pad = kernel_size // 2
    padded = np.pad(binary_img, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
    return np.min(windows, axis=(2, 3)).astype(np.uint8)


def dilate_scratch(binary_img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Binary Dilation from scratch using sliding window maximum (with 'edge' border replication)."""
    pad = kernel_size // 2
    padded = np.pad(binary_img, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
    return np.max(windows, axis=(2, 3)).astype(np.uint8)


def morphology_open_scratch(binary_img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Morphological Opening (Erosion followed by Dilation) to remove thin printed lines/noise."""
    return dilate_scratch(erode_scratch(binary_img, kernel_size), kernel_size)


def morphology_close_scratch(binary_img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Morphological Closing (Dilation followed by Erosion) to fill small gaps inside pencil marks."""
    return erode_scratch(dilate_scratch(binary_img, kernel_size), kernel_size)


def connected_components_2pass_scratch(binary_img: np.ndarray) -> Tuple[int, np.ndarray]:
    """Two-Pass Connected Component Labeling (CCL) with Disjoint-Set Union-Find (NumPy scratch).

    Mathematical principle:
      - Pass 1: Raster scan with 4-connectivity (top & left neighbors). Assign preliminary labels
        and record label equivalence classes in a Union-Find data structure.
      - Pass 2: Second scan resolving each preliminary label to its canonical root label.
      - Relabel canonical components sequentially from 1 to N_components.

    Returns:
        (num_labels, label_matrix) where background is 0 and components are labeled 1..num_labels.
    """
    h, w = binary_img.shape
    labels = np.zeros((h, w), dtype=np.int32)
    next_label = 1

    # Disjoint-Set (Union-Find) parent array
    max_possible_labels = (h * w) // 2 + 2
    parent = np.arange(max_possible_labels, dtype=np.int32)

    def find_root(i: int) -> int:
        root = i
        while parent[root] != root:
            root = parent[root]
        # Path compression
        curr = i
        while curr != root:
            nxt = parent[curr]
            parent[curr] = root
            curr = nxt
        return root

    def union_labels(i: int, j: int) -> None:
        root_i = find_root(i)
        root_j = find_root(j)
        if root_i != root_j:
            parent[root_j] = root_i

    # Pass 1: Assign initial labels and record equivalences
    for y in range(h):
        for x in range(w):
            if binary_img[y, x] == 0:
                continue

            left = labels[y, x - 1] if x > 0 else 0
            up = labels[y - 1, x] if y > 0 else 0

            if left == 0 and up == 0:
                labels[y, x] = next_label
                next_label += 1
            elif left != 0 and up == 0:
                labels[y, x] = left
            elif left == 0 and up != 0:
                labels[y, x] = up
            else:
                labels[y, x] = left
                if left != up:
                    union_labels(left, up)

    # Pass 2: Canonical root resolution & consecutive re-labeling
    canonical_map: Dict[int, int] = {}
    current_canonical_idx = 1
    final_labels = np.zeros((h, w), dtype=np.int32)

    for y in range(h):
        for x in range(w):
            val = labels[y, x]
            if val == 0:
                continue
            root = find_root(val)
            if root not in canonical_map:
                canonical_map[root] = current_canonical_idx
                current_canonical_idx += 1
            final_labels[y, x] = canonical_map[root]

    num_labels = len(canonical_map)
    return num_labels, final_labels


def extract_bubble_answers(
    warped_gray: np.ndarray,
    total_questions: int = 20,
    fill_threshold: float = 0.38,
    use_scratch: bool = True
) -> Tuple[Dict[int, str], Dict[int, Dict[str, float]], np.ndarray]:
    """Recognize marked bubble answers from rectified grayscale sheet.

    Key accuracy features:
      - Uses Adaptive Mean Thresholding + Morphological Opening to eliminate uneven lighting
        and strip away thin printed option letters (A, B, C, D).
      - Uses an Inner Circular Mask (radius R - 3) to exclude the printed bubble border ring,
        so empty bubbles have Fill Ratio ~0.00-0.05 and filled bubbles have Fill Ratio ~0.80-0.98.

    Returns:
        tuple: (student_answers_dict, fill_ratios_dict, binary_cleaned_vis_bgr)
    """
    h, w = warped_gray.shape
    options = ["A", "B", "C", "D"]
    student_answers: Dict[int, str] = {}
    fill_ratios_all: Dict[int, Dict[str, float]] = {}

    # Step 1: Binarization & Morphological Opening (removes thin printed letters/outlines)
    if use_scratch:
        binary_adaptive = adaptive_mean_threshold_scratch(warped_gray, block_size=51, c_offset=42.0)
        binary = morphology_open_scratch(binary_adaptive, kernel_size=3)
    else:
        binary_adaptive = cv2.adaptiveThreshold(
            warped_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 42
        )
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary_adaptive, cv2.MORPH_OPEN, kernel)

    vis_img = cv2.cvtColor(warped_gray, cv2.COLOR_GRAY2BGR)

    # Grid geometry (supports arbitrary question counts split into 2 columns)
    questions_per_col = (total_questions + 1) // 2
    start_y = int(h * 0.16)
    end_y = int(h * 0.89)
    col1_x = int(w * 0.13)
    col2_x = int(w * 0.57)
    row_height = (end_y - start_y) / float(questions_per_col)
    bubble_radius = int(min(w, h) * 0.018)
    inner_radius = max(bubble_radius - 3, 4)

    # Precompute circular mask of size (2*inner_radius + 1, 2*inner_radius + 1)
    yy, xx = np.ogrid[-inner_radius:inner_radius + 1, -inner_radius:inner_radius + 1]
    circle_mask = (xx ** 2 + yy ** 2) <= (inner_radius ** 2)
    mask_area = float(np.sum(circle_mask))

    for q in range(1, total_questions + 1):
        if q <= questions_per_col:
            row_idx = q - 1
            base_x = col1_x
        else:
            row_idx = q - 1 - questions_per_col
            base_x = col2_x

        center_y = int(start_y + (row_idx + 0.5) * row_height)
        q_ratios: Dict[str, float] = {}

        for opt_idx, opt in enumerate(options):
            center_x = int(base_x + (opt_idx + 1) * (bubble_radius * 2.8))

            y1 = center_y - inner_radius
            y2 = center_y + inner_radius + 1
            x1 = center_x - inner_radius
            x2 = center_x + inner_radius + 1

            if y1 >= 0 and y2 <= h and x1 >= 0 and x2 <= w:
                roi_patch = binary[y1:y2, x1:x2]
                filled_pixels = float(np.sum((roi_patch == 255) & circle_mask))
                fill_ratio = filled_pixels / mask_area
            else:
                # Boundary fallback
                y1c, y2c = max(0, y1), min(h, y2)
                x1c, x2c = max(0, x1), min(w, x2)
                roi_patch = binary[y1c:y2c, x1c:x2c]
                fill_ratio = float(np.sum(roi_patch == 255)) / float(max(roi_patch.size, 1))

            q_ratios[opt] = round(fill_ratio, 3)

        fill_ratios_all[q] = q_ratios

        # Classify answer directly based on fill_threshold:
        #   - 0 bubbles >= fill_threshold -> BLANK
        #   - 1 bubble  >= fill_threshold -> Valid single choice (erased smudges < fill_threshold are ignored)
        #   - >=2 bubbles >= fill_threshold -> MULTIPLE (violation)
        candidates = [opt for opt, ratio in q_ratios.items() if ratio >= fill_threshold]
        if len(candidates) == 0:
            student_answers[q] = "BLANK"
        elif len(candidates) == 1:
            student_answers[q] = candidates[0]
        else:
            student_answers[q] = "MULTIPLE"

    return student_answers, fill_ratios_all, vis_img
