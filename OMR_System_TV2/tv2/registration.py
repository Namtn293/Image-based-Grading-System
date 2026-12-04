"""Định vị Marker đặc biệt bằng NCC và chuẩn hóa hướng phiếu về 0°."""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DEFAULT_COLOR_ORDER
from .template_matching import _box_sum, _integral, match_template_ncc

# Góc xoay thuận chiều kim đồng hồ của phiếu, suy ra từ vị trí Anchor Marker (chuẩn ở TR)
ANGLE_BY_ANCHOR_CORNER: Dict[str, int] = {"TR": 0, "BR": 90, "BL": 180, "TL": 270}


def to_gray(img: np.ndarray, color_order: str = DEFAULT_COLOR_ORDER) -> np.ndarray:
    """Chuyển ảnh màu sang mức xám BT.601 (float64); ảnh 2D được trả nguyên."""
    img = np.asarray(img)
    if img.ndim == 2:
        return img
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"Ảnh màu phải có shape (H, W, >=3), nhận được {img.shape}")
    order = color_order.lower()
    if order == "bgr":
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
    elif order == "rgb":
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
    else:
        raise ValueError("color_order chỉ nhận 'bgr' hoặc 'rgb'.")
    return 0.299 * r.astype(np.float64) + 0.587 * g + 0.114 * b


def detect_markers_and_correct_rotation(
    warped_img: np.ndarray,
    anchor_template: np.ndarray,
    search_margin_ratio: float = 0.25,
    color_order: str = DEFAULT_COLOR_ORDER,
) -> Tuple[np.ndarray, int, List[Tuple[str, float]]]:
    """
    Xác định vị trí Marker đặc biệt (Anchor Marker) ở 4 góc để tự động
    nhận biết góc xoay của phiếu thi (0°, 90°, 180°, 270°) và xoay phiếu về 0°.

    Giả định thiết kế phiếu chuẩn:
    - Anchor Marker đặt ở góc Top-Right (TR) khi phiếu ở hướng 0°;
      3 góc còn lại dùng marker khác mẫu, nếu không thì không thể phân biệt hướng.
    - np.rot90 với k > 0 xoay NGƯỢC chiều kim đồng hồ:
      + Anchor ở TR --> 0°                       --> giữ nguyên.
      + Anchor ở BR --> phiếu xoay 90° thuận     --> np.rot90(k=1).
      + Anchor ở BL --> phiếu xoay 180°          --> np.rot90(k=2).
      + Anchor ở TL --> phiếu xoay 270° thuận    --> np.rot90(k=3).

    Args:
        warped_img: Ảnh phiếu đã nắn thẳng (mức xám hoặc màu).
        anchor_template: Mẫu Marker đặc biệt (mức xám 2D).
        search_margin_ratio: Tỷ lệ cạnh ảnh dùng làm vùng quét ở mỗi góc (mặc định 25%).
        color_order: Thứ tự kênh khi warped_img là ảnh màu ('bgr' | 'rgb').

    Returns:
        corrected_img: Ảnh đã xoay về hướng 0°.
        detected_angle: Góc xoay phát hiện được (0, 90, 180, 270).
        corner_scores: Điểm NCC cực đại tại 4 góc [TL, TR, BR, BL].
    """
    anchor = np.asarray(anchor_template)
    if anchor.ndim != 2:
        raise ValueError("anchor_template phải là ảnh mức xám 2D.")

    gray = to_gray(warped_img, color_order)
    h, w = gray.shape[:2]
    mh = int(h * search_margin_ratio)
    mw = int(w * search_margin_ratio)

    rois = {
        "TL": gray[0:mh, 0:mw],
        "TR": gray[0:mh, w - mw:w],
        "BR": gray[h - mh:h, w - mw:w],
        "BL": gray[h - mh:h, 0:mw],
    }

    scores: Dict[str, float] = {}
    for corner, roi in rois.items():
        if roi.shape[0] >= anchor.shape[0] and roi.shape[1] >= anchor.shape[1]:
            scores[corner] = float(np.max(match_template_ncc(roi, anchor)))
        else:
            scores[corner] = -1.0

    angle = ANGLE_BY_ANCHOR_CORNER[max(scores, key=scores.get)]
    k_fix = angle // 90
    corrected = np.rot90(warped_img, k=k_fix).copy() if k_fix else np.array(warped_img, copy=True)
    return corrected, angle, list(scores.items())


def corners_for_angle(ordered: np.ndarray, angle: int) -> np.ndarray:
    """Gán lại 4 đỉnh trên ảnh gốc cho đúng vị trí [TL, TR, BR, BL] của phiếu ở hướng 0°.

    Phiếu xoay thuận chiều kim đồng hồ `angle` độ thì đỉnh TL thật nằm ở vị trí
    thứ (angle / 90) theo chiều kim đồng hồ -> dịch vòng mảng đỉnh đi -(angle / 90).
    """
    if angle not in (0, 90, 180, 270):
        raise ValueError(f"Góc xoay chỉ nhận 0/90/180/270, nhận được {angle}")
    return np.roll(ordered, -(angle // 90), axis=0)


def _make_solid_marker_template(inner_size: int) -> np.ndarray:
    """Mẫu ô vuông đen đặc có viền trắng bao quanh (quiet zone) để tính NCC."""
    inner = max(5, int(round(inner_size)))
    pad = max(2, int(round(inner * 0.22)))
    tmpl = np.full((inner + 2 * pad, inner + 2 * pad), 245, dtype=np.uint8)
    tmpl[pad:pad + inner, pad:pad + inner] = 0
    return tmpl


def _make_anchor_marker_template(inner_size: int) -> np.ndarray:
    """Mẫu Anchor Marker đồng tâm (đen - trắng - đen) có viền trắng bao quanh."""
    inner = max(7, int(round(inner_size)))
    pad = max(2, int(round(inner * 0.15)))
    tmpl = np.full((inner + 2 * pad, inner + 2 * pad), 245, dtype=np.uint8)
    core = np.zeros((inner, inner), dtype=np.uint8)
    m = max(1, int(round(inner * 0.20)))
    c = max(m + 1, int(round(inner * 0.36)))
    if c * 2 < inner:
        core[m:inner - m, m:inner - m] = 245
        core[c:inner - c, c:inner - c] = 0
    tmpl[pad:pad + inner, pad:pad + inner] = core
    return tmpl


def _downsample_2x(gray: np.ndarray) -> np.ndarray:
    """Thu nhỏ 2x bằng trung bình khối 2x2 thuần NumPy để tăng tốc quét NCC."""
    h2 = gray.shape[0] // 2
    w2 = gray.shape[1] // 2
    if h2 < 8 or w2 < 8:
        return gray
    return gray[:2 * h2, :2 * w2].astype(np.float64).reshape(h2, 2, w2, 2).mean(axis=(1, 3))


def verify_corner_markers(
    warped_img: np.ndarray,
    use_scratch: bool = True,
    score_threshold: float = 0.65,
    min_patch_std: float = 25.0,
    scales: Sequence[float] = (0.7, 1.0, 1.4),
    roi_x_ratio: float = 0.16,
    roi_y_ratio: float = 0.16,
    color_order: str = DEFAULT_COLOR_ORDER,
) -> Tuple[int, Dict[str, float]]:
    """Xác thực ảnh đã nắn thẳng có thực sự chứa Marker định vị ở 4 góc phiếu hay không.

    Quét 4 vùng góc (TL, TR, BR, BL) bằng NCC đa tỉ lệ với 2 mẫu Marker:
      - Ô vuông đen đặc có viền trắng (3 góc thường).
      - Anchor đồng tâm đen-trắng-đen có viền trắng (góc TR).

    Để tránh dương tính giả trên vùng nền phẳng/vân gỗ nhạt (NCC bất biến theo độ tương phản),
    mọi cửa sổ có độ lệch chuẩn < ``min_patch_std`` đều bị loại trước khi lấy cực đại.

    Args:
        warped_img: Ảnh phiếu đã nắn thử (2D xám hoặc 3D màu).
        use_scratch: True = dùng ``match_template_ncc`` (NumPy scratch);
                     False = dùng ``cv2.matchTemplate(TM_CCOEFF_NORMED)``.
        score_threshold: Ngưỡng điểm NCC để kết luận một góc có Marker (mặc định 0.60).
        min_patch_std: Độ lệch chuẩn tối thiểu của cửa sổ ảnh để tránh khớp nhầm nền phẳng.
        scales: Các hệ số tỉ lệ kích thước Marker (so với 3.75% cạnh ngắn ảnh).
        roi_x_ratio: Tỷ lệ chiều rộng ảnh dùng làm vùng quét ở mỗi góc.
        roi_y_ratio: Tỷ lệ chiều cao ảnh dùng làm vùng quét ở mỗi góc.
        color_order: Thứ tự kênh nếu ``warped_img`` là ảnh màu ('bgr' | 'rgb').

    Returns:
        (found_count, scores_per_corner):
          - ``found_count``: Số góc (0..4) đạt điểm NCC >= ``score_threshold``.
          - ``scores_per_corner``: Dict ``{"TL": s1, "TR": s2, "BR": s3, "BL": s4}``.
    """
    gray = to_gray(warped_img, color_order)
    h, w = gray.shape[:2]
    if h < 40 or w < 40:
        return 0, {"TL": -1.0, "TR": -1.0, "BR": -1.0, "BL": -1.0}

    # Kích thước Marker chuẩn trên phiếu 800x1000 là 30px = 3.75% cạnh ngắn (800)
    base_marker = max(8.0, min(h, w) * 0.0375)

    # Thu nhỏ 2x khi ảnh đủ lớn để quét đa tỉ lệ nhanh (< 15 ms) mà vẫn giữ cấu trúc Marker
    if min(h, w) >= 500:
        work = _downsample_2x(gray)
        base_marker *= 0.5
    else:
        work = gray.astype(np.float64)

    wh, ww = work.shape[:2]
    mh = max(16, int(round(wh * roi_y_ratio)))
    mw = max(16, int(round(ww * roi_x_ratio)))
    mh = min(mh, wh)
    mw = min(mw, ww)

    rois = {
        "TL": work[0:mh, 0:mw],
        "TR": work[0:mh, ww - mw:ww],
        "BR": work[wh - mh:wh, ww - mw:ww],
        "BL": work[wh - mh:wh, 0:mw],
    }

    templates: List[np.ndarray] = []
    for sc in scales:
        sz = max(5, int(round(base_marker * float(sc))))
        templates.append(_make_solid_marker_template(sz))
        templates.append(_make_anchor_marker_template(sz))

    cv2_mod = None
    if not use_scratch:
        import cv2 as cv2_mod  # lazy import: gói tv2 không import cv2 khi chạy Scratch

    scores: Dict[str, float] = {}
    for corner, roi in rois.items():
        best_score = -1.0
        roi_f = roi.astype(np.float64)
        roi_u8 = np.clip(np.round(roi_f), 0, 255).astype(np.uint8) if cv2_mod is not None else None
        int_s = _integral(roi_f)
        int_sq = _integral(roi_f * roi_f)

        for tmpl in templates:
            th, tw = tmpl.shape[:2]
            if roi.shape[0] < th or roi.shape[1] < tw:
                continue
            if cv2_mod is None:
                ncc_map = match_template_ncc(roi_f, tmpl)
            else:
                ncc_map = cv2_mod.matchTemplate(roi_u8, tmpl, cv2_mod.TM_CCOEFF_NORMED)

            # Loại bỏ các cửa sổ có độ tương phản thấp (nền phẳng, vân gỗ nhạt)
            n_px = float(th * tw)
            w_sum = _box_sum(int_s, th, tw)
            w_sq = _box_sum(int_sq, th, tw)
            w_var = np.maximum((w_sq - (w_sum * w_sum) / n_px) / n_px, 0.0)
            valid = w_var >= (min_patch_std * min_patch_std)
            if not np.any(valid):
                continue

            peak = float(np.max(ncc_map[valid]))
            if peak > best_score:
                best_score = peak

        scores[corner] = round(best_score, 4)

    found_count = sum(1 for sc in scores.values() if sc >= score_threshold)
    return found_count, scores
