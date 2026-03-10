#!/usr/bin/env python3
"""
Tests for vulkan_tensor_matching Python bindings.

Tests the Vulkan GPU implementation and ImageData functionality.

NOTE: Tensor matching requires meaningful gradient structure over the
integration domain. Synthetic micro-patterns (<20px) are not supported.
"""

from pathlib import Path

import pytest

from rust_python_lib import ImageData, VulkanTensorMatcher

TEST_ASSETS_DIR = Path(__file__).parent.parent / "test_data"


class TestVulkanGPU:
    """Vulkan GPU-accelerated template matching tests."""

    @pytest.fixture
    def matcher(self):
        """Create Vulkan tensor matcher."""
        return VulkanTensorMatcher()

    def test_vulkan_initialization(self, matcher):
        """Test that Vulkan matcher can be created."""
        assert matcher is not None

    def test_vulkan_lenna_matching(self, matcher):
        """Test Vulkan matching on Lenna image."""
        img_path = TEST_ASSETS_DIR / "lenna.png"
        tmpl_path = TEST_ASSETS_DIR / "templates" / "test1.png"

        if not img_path.exists() or not tmpl_path.exists():
            pytest.skip("Test images not found")

        img_data = ImageData.from_file(str(img_path))
        tmpl_data = ImageData.from_file(str(tmpl_path))

        # Vulkan matching (use 0.0 threshold and filter in Python - shader threshold has scaling issues)
        matches = matcher.match_template(
            img_data, tmpl_data, correlation_threshold=0.0, max_matches=10
        )

        # Validate results - should find matches with correlations > 0.1
        assert isinstance(matches, list)
        assert len(matches) > 0, "No matches found on Lenna image"
        
        # Filter for meaningful matches (correlation > 0.1)
        good_matches = [m for m in matches if m.correlation > 0.1]
        assert len(good_matches) > 0, f"No matches with correlation > 0.1 (found {len(matches)} total)"
        
        for match in good_matches:
            assert 0 <= match.x <= img_data.width
            assert 0 <= match.y <= img_data.height
            assert 0.0 <= match.correlation <= 1.0


class TestImageData:
    """Basic ImageData functionality tests."""

    def test_load_from_file(self):
        """Test loading image from file."""
        img_path = TEST_ASSETS_DIR / "lenna.png"
        if not img_path.exists():
            pytest.skip("Lenna not found")

        img = ImageData.from_file(str(img_path))
        assert img.width > 0
        assert img.height > 0
        assert len(img.data) == img.width * img.height

    def test_creation_validation(self):
        """Test ImageData validates dimensions."""
        with pytest.raises(ValueError):
            ImageData(data=[0.0, 0.5], width=2, height=2, channels=1)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
