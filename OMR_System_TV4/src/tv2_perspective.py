"""Module TV2: Perspective Rectification & Marker Registration (Code from Scratch + OpenCV Baseline)
Author: Thanh Vien 2 (Coordinated by TV4)
Course: Digital Image Processing (INT13146) - PTIT

Algorithms implemented from scratch using NumPy:
1. 4-Corner normalization (Top-Left, Top-Right, Bottom-Right, Bottom-Left).
2. Homography Matrix 3x3 computation via SVD (solving Ah = 0).
3. Inverse Perspective Warping with Bilinear Interpolation from scratch.
4. Normalized Cross-Correlation (NCC) Template Matching from scratch.
"""

from __future__ import annotations
from typing import Tuple
import numpy as np
import cv2


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 quadrilateral vertices into: [Top-Left, Top-Right, Bottom-Right, Bottom-Left].

    Uses y-sort (top pair vs bottom pair) followed by x-sort (left vs right),
    which guarantees all 4 distinct vertices are preserved without duplicate selection
    even under significant perspective tilt or rotation.
    """
    pts_arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    # Sort points by y-coordinate (top to bottom)
    y_sorted = pts_arr[np.argsort(pts_arr[:, 1])]

    top_two = y_sorted[:2]
    bottom_two = y_sorted[2:]

    # Sort top two by x-coordinate -> Top-Left, Top-Right
    tl, tr = top_two[np.argsort(top_two[:, 0])]
    # Sort bottom two by x-coordinate -> Bottom-Left, Bottom-Right
    bl, br = bottom_two[np.argsort(bottom_two[:, 0])]

    return np.array([tl, tr, br, bl], dtype=np.float32)


def _normalize_points_hartley(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hartley Isotropic Coordinate Normalization for numerically stable DLT Homography.

    Shifts centroid to origin (0, 0) and scales average distance to sqrt(2).
    """
    pts_f = pts.astype(np.float64)
    centroid = np.mean(pts_f, axis=0)
    shifted = pts_f - centroid
    mean_dist = float(np.mean(np.hypot(shifted[:, 0], shifted[:, 1])))
    scale = np.sqrt(2.0) / max(mean_dist, 1e-12)

    T = np.array([
        [scale, 0.0, -scale * centroid[0]],
        [0.0, scale, -scale * centroid[1]],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    pts_hom = np.column_stack([pts_f, np.ones(len(pts_f), dtype=np.float64)])
    pts_norm = (T @ pts_hom.T).T[:, :2]
    return pts_norm, T


def solve_homography_svd_scratch(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Compute 3x3 Homography matrix H from 4 point correspondences using Normalized DLT + SVD (Ah = 0)."""
    src_norm, T_src = _normalize_points_hartley(src_pts)
    dst_norm, T_dst = _normalize_points_hartley(dst_pts)

    A = np.zeros((8, 9), dtype=np.float64)
    for i in range(4):
        x, y = float(src_norm[i, 0]), float(src_norm[i, 1])
        xp, yp = float(dst_norm[i, 0]), float(dst_norm[i, 1])
        A[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, xp * x, xp * y, xp]
        A[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, yp * x, yp * y, yp]

    _, _, vt = np.linalg.svd(A)
    H_tilde = vt[-1].reshape(3, 3)

    # Denormalize: H = T_dst^{-1} @ H_tilde @ T_src
    H = np.linalg.inv(T_dst) @ H_tilde @ T_src
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def warp_perspective_bilinear_scratch(
    image: np.ndarray,
    H: np.ndarray,
    target_width: int = 800,
    target_height: int = 1000
) -> np.ndarray:
    """Inverse Perspective Warping with Bilinear Interpolation implemented from scratch in NumPy."""
    src_h, src_w = image.shape[:2]
    H_inv = np.linalg.inv(H)

    # Create grid of destination coordinates (x', y', 1)
    xs = np.arange(target_width, dtype=np.float64)
    ys = np.arange(target_height, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)

    ones = np.ones_like(xx)
    dst_coords = np.stack([xx, yy, ones], axis=-1)  # (target_height, target_width, 3)

    # Map back to source coordinates via H_inv: src = H_inv @ dst
    src_hom = np.einsum("ij,hwj->hwi", H_inv, dst_coords)
    w_coord = np.where(np.abs(src_hom[:, :, 2]) > 1e-12, src_hom[:, :, 2], 1e-12)
    src_x = src_hom[:, :, 0] / w_coord
    src_y = src_hom[:, :, 1] / w_coord

    # Clamp coordinates to exact valid image bounds [0, src_w - 1] and [0, src_h - 1]
    src_x_clamped = np.clip(src_x, 0.0, float(src_w - 1))
    src_y_clamped = np.clip(src_y, 0.0, float(src_h - 1))

    x0 = np.floor(src_x_clamped).astype(np.int32)
    y0 = np.floor(src_y_clamped).astype(np.int32)
    x1 = np.minimum(x0 + 1, src_w - 1)
    y1 = np.minimum(y0 + 1, src_h - 1)

    alpha = src_x_clamped - x0
    beta = src_y_clamped - y0

    if image.ndim == 2:
        i00 = image[y0, x0].astype(np.float64)
        i10 = image[y0, x1].astype(np.float64)
        i01 = image[y1, x0].astype(np.float64)
        i11 = image[y1, x1].astype(np.float64)

        warped = (
            (1.0 - alpha) * (1.0 - beta) * i00
            + alpha * (1.0 - beta) * i10
            + (1.0 - alpha) * beta * i01
            + alpha * beta * i11
        )
    else:
        alpha = alpha[:, :, None]
        beta = beta[:, :, None]
        i00 = image[y0, x0].astype(np.float64)
        i10 = image[y0, x1].astype(np.float64)
        i01 = image[y1, x0].astype(np.float64)
        i11 = image[y1, x1].astype(np.float64)

        warped = (
            (1.0 - alpha) * (1.0 - beta) * i00
            + alpha * (1.0 - beta) * i10
            + (1.0 - alpha) * beta * i01
            + alpha * beta * i11
        )

    return np.clip(np.round(warped), 0, 255).astype(np.uint8)


def match_template_ncc_scratch(image_gray: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Normalized Cross-Correlation (NCC) template matching from scratch using NumPy."""
    th, tw = template.shape[:2]
    t_float = template.astype(np.float64)
    t_zero = t_float - np.mean(t_float)
    t_norm = np.sqrt(np.sum(t_zero ** 2))
    if t_norm < 1e-8:
        return np.zeros((image_gray.shape[0] - th + 1, image_gray.shape[1] - tw + 1), dtype=np.float32)

    windows = np.lib.stride_tricks.sliding_window_view(image_gray.astype(np.float64), (th, tw))
    w_mean = np.mean(windows, axis=(2, 3), keepdims=True)
    w_zero = windows - w_mean
    w_norm = np.sqrt(np.sum(w_zero ** 2, axis=(2, 3)))

    numerator = np.einsum("ijkl,kl->ij", w_zero, t_zero)
    denom = np.maximum(w_norm * t_norm, 1e-8)
    ncc = (numerator / denom).astype(np.float32)
    return ncc


def warp_perspective_sheet(
    image: np.ndarray,
    corners: np.ndarray,
    target_width: int = 800,
    target_height: int = 1000,
    use_scratch: bool = True
) -> np.ndarray:
    """Warp quadrilateral region to standard rectangular dimensions."""
    rect = order_corners(corners)
    dst = np.array([
        [0, 0],
        [target_width - 1, 0],
        [target_width - 1, target_height - 1],
        [0, target_height - 1]
    ], dtype=np.float32)

    if use_scratch:
        H = solve_homography_svd_scratch(rect, dst)
        return warp_perspective_bilinear_scratch(image, H, target_width, target_height)
    else:
        matrix = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(image, matrix, (target_width, target_height))
