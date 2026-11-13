"""Integration tests for End-to-End OMR Pipeline across all 4 realistic scenarios.
Course: Digital Image Processing (INT13146) - PTIT
"""

import os
import unittest
import cv2
import numpy as np

from src.pipeline_coordinator import OMRPipeline
from src.tv1_preprocessing import gaussian_blur_scratch, canny_edge_scratch
from src.tv2_perspective import solve_homography_svd_scratch, warp_perspective_bilinear_scratch
from src.tv3_segmentation import otsu_threshold_scratch, adaptive_mean_threshold_scratch, morphology_open_scratch


class TestPipelineIntegration(unittest.TestCase):

    def setUp(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.key_path = os.path.join(base_dir, "data", "answer_key.csv")
        self.sheet_path = os.path.join(base_dir, "data", "sample_sheet.png")
        self.samples_dir = os.path.join(base_dir, "data", "samples")

    def test_pipeline_execution_scratch_mode(self):
        """Test complete pipeline execution in 100% Scratch NumPy mode."""
        pipeline = OMRPipeline(self.key_path)
        img = cv2.imread(self.sheet_path)
        self.assertIsNotNone(img)

        result = pipeline.process_sheet(
            image_bgr=img,
            student_id="B21DCCN001",
            use_scratch_mode=True,
            apply_enhancement=True
        )

        grading = result["grading_result"]
        self.assertEqual(grading["student_id"], "B21DCCN001")
        self.assertEqual(grading["total_questions"], 20)
        self.assertEqual(grading["correct_count"], 17)
        self.assertEqual(grading["incorrect_count"], 2)
        self.assertEqual(grading["blank_count"], 1)
        self.assertEqual(grading["multiple_count"], 0)
        self.assertEqual(grading["score_10"], 8.5)

        # Verify empty bubbles have near-zero fill ratio and filled bubbles have high fill ratio
        q1_ratios = result["fill_ratios"][1]
        self.assertGreater(q1_ratios["A"], 0.75)
        self.assertLess(q1_ratios["B"], 0.10)
        self.assertLess(q1_ratios["C"], 0.10)
        self.assertLess(q1_ratios["D"], 0.10)

    def test_pipeline_all_5_scenarios_scratch_vs_opencv(self):
        """Verify all 5 scenarios (DS-01..DS-05) match expected scores in Scratch and OpenCV modes."""
        pipeline = OMRPipeline(self.key_path)
        expected_outcomes = {
            "01_B21DCCN001_Chuan.png": (8.5, 17, 2, 1, 0),
            "02_B21DCCN002_Nghieng_BanToi.png": (9.0, 18, 2, 0, 0),
            "03_B21DCCN003_ThieuSang_NhieuHat.png": (8.0, 16, 3, 1, 0),
            "04_B21DCCN004_ToSaiQuyChe_TayXoa.png": (7.5, 15, 1, 2, 2),
            "05_B21DCCN005_BongDo_ChieuSangKhongDeu.png": (9.5, 19, 1, 0, 0),
        }

        for fname, (exp_score, exp_cor, exp_wrong, exp_blank, exp_mult) in expected_outcomes.items():
            fpath = os.path.join(self.samples_dir, fname)
            self.assertTrue(os.path.exists(fpath), f"Missing sample file: {fpath}")
            img = cv2.imread(fpath)

            res_scratch = pipeline.process_sheet(img, fname.split("_")[1], use_scratch_mode=True, apply_enhancement=True)
            res_opencv = pipeline.process_sheet(img, fname.split("_")[1], use_scratch_mode=False, apply_enhancement=True)

            gs = res_scratch["grading_result"]
            gc = res_opencv["grading_result"]

            self.assertEqual(gs["score_10"], exp_score, f"Scratch score mismatch on {fname}")
            self.assertEqual(gs["correct_count"], exp_cor)
            self.assertEqual(gs["incorrect_count"], exp_wrong)
            self.assertEqual(gs["blank_count"], exp_blank)
            self.assertEqual(gs["multiple_count"], exp_mult)

            # Verify Scratch and OpenCV produce identical grading results
            self.assertEqual(gs["score_10"], gc["score_10"], f"Scratch vs OpenCV mismatch on {fname}")

    def test_scratch_building_blocks(self):
        """Unit test scratch implementations in TV1, TV2, TV3."""
        np.random.seed(42)
        gray = np.random.randint(30, 220, size=(80, 100), dtype=np.uint8)

        # TV1 Gaussian & Canny
        blur = gaussian_blur_scratch(gray, kernel_size=5, sigma=1.4)
        self.assertEqual(blur.shape, gray.shape)
        edges = canny_edge_scratch(gray, 40, 120)
        self.assertEqual(edges.shape, gray.shape)

        # TV2 Homography SVD & Bilinear Warping
        src = np.array([[10, 10], [90, 12], [88, 70], [12, 72]], dtype=np.float32)
        dst = np.array([[0, 0], [99, 0], [99, 79], [0, 79]], dtype=np.float32)
        H = solve_homography_svd_scratch(src, dst)
        self.assertEqual(H.shape, (3, 3))
        warped = warp_perspective_bilinear_scratch(gray, H, target_width=100, target_height=80)
        self.assertEqual(warped.shape, (80, 100))

        # TV3 Otsu, Adaptive Threshold & Morphology
        t_val, bin_otsu = otsu_threshold_scratch(gray)
        self.assertTrue(0 <= t_val <= 255)
        self.assertEqual(bin_otsu.shape, gray.shape)
        bin_adap = adaptive_mean_threshold_scratch(gray, block_size=15, c_offset=10.0)
        opened = morphology_open_scratch(bin_adap, kernel_size=3)
        self.assertEqual(opened.shape, gray.shape)


if __name__ == "__main__":
    unittest.main()
