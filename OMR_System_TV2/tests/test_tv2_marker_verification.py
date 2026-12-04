"""Unit tests cho verify_corner_markers (xác thực Marker 4 góc bằng NCC đa tỉ lệ)."""

import numpy as np
import pytest

from tv2 import verify_corner_markers


def _make_sheet_with_markers(h: int = 1000, w: int = 800, erase: tuple = ()) -> np.ndarray:
    """Tạo ảnh phiếu giả lập có 4 Marker góc (3 ô đen đặc + 1 Anchor đồng tâm ở TR)."""
    img = np.full((h, w), 245, dtype=np.uint8)
    # Khung viền fiducial
    img[62:65, 36:764] = 20
    img[940:943, 36:764] = 20
    img[62:943, 36:39] = 20
    img[62:943, 762:765] = 20

    if "TL" not in erase:
        img[70:100, 44:74] = 0
    if "TR" not in erase:
        img[70:100, 726:756] = 0
        img[76:94, 732:750] = 245
        img[81:89, 737:745] = 0
    if "BR" not in erase:
        img[904:934, 726:756] = 0
    if "BL" not in erase:
        img[904:934, 44:74] = 0
    return img


@pytest.mark.parametrize("use_scratch", [True, False])
def test_verify_all_four_markers(use_scratch: bool):
    sheet = _make_sheet_with_markers()
    cnt, scores = verify_corner_markers(sheet, use_scratch=use_scratch)
    assert cnt == 4, f"Expected 4/4 markers, got {cnt}: {scores}"
    assert all(s >= 0.75 for s in scores.values())


def test_verify_one_and_two_erased_markers():
    sheet_3 = _make_sheet_with_markers(erase=("BL",))
    cnt3, _ = verify_corner_markers(sheet_3, use_scratch=True)
    assert cnt3 == 3

    sheet_2 = _make_sheet_with_markers(erase=("TL", "BR"))
    cnt2, _ = verify_corner_markers(sheet_2, use_scratch=True)
    assert cnt2 == 2


def test_verify_rejects_blank_desk():
    rng = np.random.default_rng(123)
    desk = np.clip(95 + rng.normal(0, 10, (800, 1000)), 0, 255).astype(np.uint8)
    cnt, scores = verify_corner_markers(desk, use_scratch=True)
    assert cnt == 0, f"Expected 0/4 on blank desk, got {cnt}: {scores}"
