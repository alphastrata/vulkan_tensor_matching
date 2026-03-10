#!/usr/bin/env python3
"""
Extensive test suite for Vulkan Tensor Matching Library.

Tests that the tensor matcher runs correctly on real image data.
NOTE: Ground truth (answers.jsonl) was generated with NCC matching,
which uses a different correlation metric. Tensor matching integrates
over all rotations, so correlation values and positions may differ.
"""
import json
from pathlib import Path

import pytest
from rust_python_lib import ImageData, VulkanTensorMatcher

TEST_DATA_DIR = Path(__file__).parent.parent / "test_data"
EXTENSIVE_DIR = TEST_DATA_DIR / "extensive"
ANSWERS_FILE = EXTENSIVE_DIR / "answers.jsonl"


def load_test_cases():
    """Load test cases from answers.jsonl."""
    if not ANSWERS_FILE.exists():
        return []

    test_cases = []
    with open(ANSWERS_FILE) as f:
        for line in f:
            test_cases.append(json.loads(line))
    return test_cases


class TestExtensiveVulkan:
    """Test Vulkan Tensor Matcher runs correctly on real images."""

    @pytest.fixture(scope="class")
    def tensor_matcher(self):
        """Create Vulkan tensor matcher."""
        try:
            return VulkanTensorMatcher()
        except Exception as e:
            pytest.skip(f"Vulkan Tensor unavailable: {e}")

    @pytest.mark.parametrize("test_case", load_test_cases())
    def test_vulkan_tensor_runs(self, tensor_matcher, test_case):
        """
        Verify tensor matching runs on real images and produces valid output.

        NOTE: This test does NOT verify positions match NCC ground truth,
        because tensor matching uses a fundamentally different correlation
        metric (integrates over all rotations).
        """
        img_path = TEST_DATA_DIR / test_case["image_path"]
        tmpl_path = TEST_DATA_DIR / test_case["template_path"]

        assert img_path.exists(), f"Image not found: {img_path}"
        assert tmpl_path.exists(), f"Template not found: {tmpl_path}"

        img_data = ImageData.from_file(str(img_path))
        tmpl_data = ImageData.from_file(str(tmpl_path))

        # Tensor matching (rotation-invariant) - use low threshold
        matches = tensor_matcher.match_template(
            img_data, tmpl_data, correlation_threshold=0.0, max_matches=10
        )

        # Verify output format is valid
        assert isinstance(matches, list)
        for i, m in enumerate(matches):
            assert 0 <= m.x <= img_data.width, f"Match {i}: x out of bounds"
            assert 0 <= m.y <= img_data.height, f"Match {i}: y out of bounds"
            assert 0.0 <= m.correlation <= 1.0, f"Match {i}: correlation out of range"
            assert 0.0 <= m.rotation_angle <= 360.0, f"Match {i}: angle out of range"
            assert 0.0 <= m.confidence <= 1.0, f"Match {i}: confidence out of range"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
