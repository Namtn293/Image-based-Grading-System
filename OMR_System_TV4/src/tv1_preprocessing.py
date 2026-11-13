"""Module TV1: Preprocessing & Sheet Boundary Detection (Code from Scratch + OpenCV Baseline)
Author: Thanh Vien 1 (Coordinated by TV4)
Course: Digital Image Processing (INT13146) - PTIT

Algorithms implemented from scratch using NumPy:
1. Grayscale conversion using Luminance formula: Y = 0.299R + 0.587G + 0.114B.
2. 2D Gaussian Kernel generation and vectorized 2D Spatial Convolution.
3. Canny Edge Detector from scratch (Sobel Gradients, NMS, Double Thresholding, Hysteresis).
4. Sheet quadrilateral corner detection.
"""

from __future__ import annotations
from typing import Tuple
import numpy as np
import cv2


def rgb_to_gray_scratch(image_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB image to Grayscale from scratch using ITU-R BT.601 Luminance:
    Y = 0.299*R + 0.587*G + 0.114*B.
    """
    if image_rgb.ndim == 2:
        return image_rgb.copy()
    if image_rgb.ndim == 3 and image_rgb.shape[2] == 1:
        return image_rgb[:, :, 0].copy()
    if image_rgb.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB image, got shape {image_rgb.shape}")

    r = image_rgb[:, :, 0].astype(np.float64)
    g = image_rgb[:, :, 1].astype(np.float64)
    b = image_rgb[:, :, 2].astype(np.float64)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def gaussian_kernel_2d_scratch(kernel_size: int = 5, sigma: float = 1.4) -> np.ndarray:
    """Generate normalized 2D Gaussian kernel of size k x k."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if sigma <= 0:
        sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8

    r = kernel_size // 2
    ax = np.arange(-r, r + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel /= np.sum(kernel)
    return kernel


def convolve2d_scratch(image: np.ndarray, kernel: np.ndarray, padding_mode: str = "reflect") -> np.ndarray:
    """Vectorized 2D spatial convolution using NumPy sliding_window_view and einsum."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(image.astype(np.float64), ((pad_h, pad_h), (pad_w, pad_w)), mode=padding_mode)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    # Flip kernel for true mathematical convolution
    k_flipped = np.flip(kernel)
    out = np.einsum("ijkl,kl->ij", windows, k_flipped)
    return out


def gaussian_blur_scratch(image: np.ndarray, kernel_size: int = 5, sigma: float = 1.4) -> np.ndarray:
    """Apply 2D Gaussian Blur from scratch."""
    kernel = gaussian_kernel_2d_scratch(kernel_size, sigma)
    conv = convolve2d_scratch(image, kernel, padding_mode="reflect")
    return np.clip(np.round(conv), 0, 255).astype(np.uint8)


def canny_edge_scratch(
    image_gray: np.ndarray,
    low_thresh: float = 40.0,
    high_thresh: float = 120.0
) -> np.ndarray:
    """4-stage Canny Edge Detector implemented from scratch using NumPy."""
    # 1. Gaussian smoothing
    blurred = gaussian_blur_scratch(image_gray, kernel_size=5, sigma=1.4)

    # 2. Sobel gradients Gx, Gy
    # Note: Since convolve2d_scratch flips the kernel by 180 deg for true mathematical convolution,
    # we define the convolution kernels so that Gx = I(x+1) - I(x-1) and Gy = I(y+1) - I(y-1).
    kx = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float64)
    ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64)
    gx = convolve2d_scratch(blurred, kx)
    gy = convolve2d_scratch(blurred, ky)

    mag = np.hypot(gx, gy)
    angle = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0

    # 3. Vectorized Non-Maximum Suppression (NMS) along gradient direction
    # In image coordinates (x right, y down):
    #   - 0 deg:   gradient is horizontal (left <-> right)
    #   - 45 deg:  gx and gy have same sign -> gradient points top-left <-> bottom-right
    #   - 90 deg:  gradient is vertical (top <-> bottom)
    #   - 135 deg: gx and gy have opposite sign -> gradient points top-right <-> bottom-left
    h, w = mag.shape
    nms = np.zeros_like(mag)
    m_pad = np.pad(mag, 1, mode="constant")

    d0 = (angle < 22.5) | (angle >= 157.5)
    d45 = (angle >= 22.5) & (angle < 67.5)
    d90 = (angle >= 67.5) & (angle < 112.5)
    d135 = (angle >= 112.5) & (angle < 157.5)

    n1 = np.zeros_like(mag)
    n2 = np.zeros_like(mag)

    # 0 deg: left (y, x-1) & right (y, x+1)
    n1[d0] = m_pad[1:-1, :-2][d0]
    n2[d0] = m_pad[1:-1, 2:][d0]
    # 45 deg: top-left (y-1, x-1) & bottom-right (y+1, x+1)
    n1[d45] = m_pad[:-2, :-2][d45]
    n2[d45] = m_pad[2:, 2:][d45]
    # 90 deg: top (y-1, x) & bottom (y+1, x)
    n1[d90] = m_pad[:-2, 1:-1][d90]
    n2[d90] = m_pad[2:, 1:-1][d90]
    # 135 deg: top-right (y-1, x+1) & bottom-left (y+1, x-1)
    n1[d135] = m_pad[:-2, 2:][d135]
    n2[d135] = m_pad[2:, :-2][d135]

    # OpenCV Canny NMS tie-breaker: strict > against top/left neighbor, >= against bottom/right neighbor
    keep = (mag > n1) & (mag >= n2)
    nms[keep] = mag[keep]

    # 4. Double thresholding & Full Iterative Hysteresis Propagation
    strong = nms >= high_thresh
    weak = (nms >= low_thresh) & (~strong)

    # Iteratively propagate strong edges to 8-connected weak edges until convergence
    if np.any(weak) and np.any(strong):
        while True:
            strong_pad = np.pad(strong, 1, mode="constant")
            sw_views = np.lib.stride_tricks.sliding_window_view(strong_pad, (3, 3))
            has_strong_neighbor = np.any(sw_views, axis=(2, 3))
            newly_promoted = weak & has_strong_neighbor
            if not np.any(newly_promoted):
                break
            strong = strong | newly_promoted
            weak = weak & (~newly_promoted)

    edges = np.where(strong, 255, 0).astype(np.uint8)
    return edges


def hough_lines_scratch(
    edge_image: np.ndarray,
    rho_res: float = 1.0,
    theta_res: float = np.pi / 180.0,
    threshold: int = 80
) -> List[Tuple[float, float, int]]:
    """Standard Hough Transform (SHT) for straight line detection implemented from scratch.

    Mathematical principle:
      Each edge pixel (x, y) votes in polar parameter space (rho, theta):
          rho = x * cos(theta) + y * sin(theta),   theta in [0, pi)
      Local maxima in accumulator A(rho, theta) >= threshold correspond to dominant lines.

    Returns:
        List of (rho, theta_rad, votes) sorted by votes descending.
    """
    h, w = edge_image.shape
    diag_len = int(np.ceil(np.hypot(h, w)))
    rhos = np.arange(-diag_len, diag_len + 1, rho_res, dtype=np.float64)
    thetas = np.arange(0.0, np.pi, theta_res, dtype=np.float64)

    num_rhos = len(rhos)
    num_thetas = len(thetas)
    accumulator = np.zeros((num_rhos, num_thetas), dtype=np.int32)

    ys, xs = np.nonzero(edge_image)
    if len(xs) == 0:
        return []

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # Vectorized voting: rho_vals shape = (N_edge_pixels, num_thetas)
    rho_vals = np.outer(xs, cos_t) + np.outer(ys, sin_t)
    rho_indices = np.round((rho_vals + diag_len) / rho_res).astype(np.int32)
    rho_indices = np.clip(rho_indices, 0, num_rhos - 1)

    for t_idx in range(num_thetas):
        np.add.at(accumulator[:, t_idx], rho_indices[:, t_idx], 1)

    r_idx, t_idx = np.where(accumulator >= threshold)
    lines = [
        (float(rhos[r]), float(thetas[t]), int(accumulator[r, t]))
        for r, t in zip(r_idx, t_idx)
    ]
    lines.sort(key=lambda item: item[2], reverse=True)
    return lines


def detect_sheet_corners(image_bgr: np.ndarray, use_scratch: bool = True) -> np.ndarray:
    """Detect the 4 boundary corners of the OMR answer sheet.

    Handles both:
      1. Photo with dark desk/table background (adaptive relative contrast + edge/quad detection).
      2. Direct cropped or scanned sheet (outer image bounds).

    Returns:
        np.ndarray of shape (4, 2) representing corners in (x, y) coordinates.
    """
    h, w = image_bgr.shape[:2]
    if image_bgr.ndim == 3:
        gray = rgb_to_gray_scratch(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)) if use_scratch else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr.copy()

    # Measure relative contrast between outer border and center of image
    border_pixels = np.concatenate([
        gray[:10, :].ravel(),
        gray[-10:, :].ravel(),
        gray[:, :10].ravel(),
        gray[:, -10:].ravel()
    ])
    center_pixels = gray[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)].ravel()
    relative_diff = float(np.mean(center_pixels)) - float(np.mean(border_pixels))

    # If center paper is notably brighter than surrounding border (> 25 levels),
    # there is a desk/table background, so find the paper quadrilateral corners.
    if relative_diff > 25.0:
        if use_scratch:
            # Run Canny Edge Detector from scratch (which uses Gaussian Blur + Sobel + NMS + Hysteresis)
            edges = canny_edge_scratch(gray, low_thresh=35.0, high_thresh=110.0)
            ys, xs = np.where(edges > 0)
            if ys.size < 100:
                paper_thresh = 0.5 * (float(np.mean(center_pixels)) + float(np.mean(border_pixels)))
                ys, xs = np.where(gray > paper_thresh)
            if ys.size > 0:
                coords = np.column_stack((xs, ys)).astype(np.float32)
                # Extremal edge points in (x+y) and (y-x) locate the 4 corners of the quadrilateral sheet
                s = coords[:, 0] + coords[:, 1]
                d = coords[:, 1] - coords[:, 0]
                tl = coords[np.argmin(s)]
                br = coords[np.argmax(s)]
                tr = coords[np.argmin(d)]
                bl = coords[np.argmax(d)]
                return np.array([tl, tr, br, bl], dtype=np.float32)
        else:
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edged = cv2.Canny(blurred, 30, 120)
            contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                for c in sorted(contours, key=cv2.contourArea, reverse=True):
                    peri = cv2.arcLength(c, True)
                    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                    if len(approx) == 4 and cv2.contourArea(c) > 0.25 * (w * h):
                        return approx.reshape(4, 2).astype(np.float32)

    # Otherwise, image is already the full paper sheet
    return np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float32)
