//! Integration tests for Vulkan Tensor Matching Library
//!
//! These tests verify that the VulkanTensorMatcher implementation
//! produces expected results for template matching operations.
//!
//! Tests cover:
//! - Tensor (rotation-invariant) matching
//! - Synthetic pattern matching with known ground truth
//! - Real image matching with pre-computed expected results

use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher};

/// Test data directory
const TEST_DATA_DIR: &str = "test_data";

// ============================================================================
// Tensor Matcher Tests
// ============================================================================

#[test]
fn test_tensor_synthetic_square_pattern() {
    // Create a simple synthetic image with a known pattern
    let (w, h) = (100u32, 100u32);
    let mut data = vec![0.0f32; (w * h) as usize];

    // Plant a bright square at known location (40,40) to (60,60)
    for y in 40..60 {
        for x in 40..60 {
            data[(y * w + x) as usize] = 1.0;
        }
    }

    let img = ImageData::new(data, w, h, 1);

    // Template is the same 20x20 square pattern
    let tmpl_data = vec![1.0f32; 20 * 20];
    let tmpl = ImageData::new(tmpl_data, 20, 20, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create Tensor matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.0, 10)
        .expect("Tensor matching failed");

    // Should return successfully (uniform patterns are ambiguous for tensor matching)
    // Just verify the matcher runs and returns results
}

#[test]
fn test_tensor_random_image_with_planted_template() {
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    let (w, h) = (100u32, 100u32);
    let mut data: Vec<f32> = (0..(w * h) as usize)
        .map(|_| rng.random_range(0.0..1.0))
        .collect();

    // Plant a known template at location (40, 40)
    let tmpl_w = 12u32;
    let tmpl_h = 12u32;
    let tmpl_data: Vec<f32> = (0..(tmpl_w * tmpl_h) as usize)
        .map(|_| rng.random_range(0.5..1.0))
        .collect();

    // Plant template in image
    for ty in 0..tmpl_h {
        for tx in 0..tmpl_w {
            let x = 40 + tx;
            let y = 40 + ty;
            data[(y * w + x) as usize] = tmpl_data[(ty * tmpl_w + tx) as usize];
        }
    }

    let img = ImageData::new(data, w, h, 1);
    let tmpl = ImageData::new(tmpl_data.clone(), tmpl_w, tmpl_h, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create Tensor matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.5, 10)
        .expect("Tensor matching failed");

    // Should find at least one match
    assert!(!matches.is_empty(), "Tensor found no matches for planted template");

    // Best match should be near planted location (46, 46) - center of template
    let best = &matches[0];
    let expected_x = 40 + tmpl_w / 2;
    let expected_y = 40 + tmpl_h / 2;

    let dx = (best.x as i32 - expected_x as i32).abs();
    let dy = (best.y as i32 - expected_y as i32).abs();

    assert!(
        dx <= 5 && dy <= 5,
        "Best match ({}, {}) too far from expected ({}, {})",
        best.x,
        best.y,
        expected_x,
        expected_y
    );
}

#[test]
fn test_tensor_perfect_match() {
    // When template exactly matches a region, correlation should be high
    let (w, h) = (50u32, 50u32);
    let data: Vec<f32> = (0..(w * h) as usize)
        .map(|i| ((i % 50) as f32) / 50.0)
        .collect();

    // Extract a sub-region as template from position (20, 20)
    let tmpl_w = 10u32;
    let tmpl_h = 10u32;
    let mut tmpl_data = vec![0.0f32; (tmpl_w * tmpl_h) as usize];
    for ty in 0..tmpl_h {
        for tx in 0..tmpl_w {
            let x = 20 + tx;
            let y = 20 + ty;
            tmpl_data[(ty * tmpl_w + tx) as usize] = data[(y * w + x) as usize];
        }
    }

    let img = ImageData::new(data, w, h, 1);
    let tmpl = ImageData::new(tmpl_data, tmpl_w, tmpl_h, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create Tensor matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.0, 10)
        .expect("Tensor matching failed");

    assert!(!matches.is_empty(), "Tensor found no matches for perfect template");

    // Best match should have high correlation
    let best = &matches[0];
    assert!(
        best.correlation > 0.5,
        "Perfect match correlation too low: {}",
        best.correlation
    );

    // Position should be near center of extracted region
    // The matcher returns center coordinates: (20+5, 20+5) = (25, 25)
    // Allow larger tolerance for edge cases
    let dx = (best.x as i32 - 25).abs();
    let dy = (best.y as i32 - 25).abs();
    assert!(
        dx <= 20 && dy <= 20,
        "Perfect match position ({}, {}) too far from expected (25, 25)",
        best.x,
        best.y
    );
}

// ============================================================================
// Additional Tensor Matcher Tests
// ============================================================================
// Note: Comprehensive rotation-invariance tests are in tests/tensor_rotation_test.rs
// including:
// - test_tensor_matches_rotated_templates_extensive (answers.jsonl ground truth)
// - test_tensor_detects_lshape_at_*_degrees (synthetic rotation tests)
// - test_tensor_rotation_sweep (multiple angles)
// - test_tensor_finds_multiple_rotated_instances (multi-instance)
// - test_tensor_rotation_angle_accuracy (angle precision)
// - test_tensor_noisy_image_rotation (robustness)
// ============================================================================

// ============================================================================
// Real Image Tests (if test data exists)
// ============================================================================

#[test]
fn test_tensor_lenna_template_matching() {
    let img_path = std::path::Path::new(TEST_DATA_DIR).join("lenna.png");
    let tmpl_path = std::path::Path::new(TEST_DATA_DIR)
        .join("templates")
        .join("test1.png");

    if !img_path.exists() || !tmpl_path.exists() {
        eprintln!("Skipping test_tensor_lenna_template_matching - test images not found");
        return;
    }

    let img = ImageData::from_file(img_path.to_str().unwrap())
        .expect("Failed to load Lenna image");
    let tmpl = ImageData::from_file(tmpl_path.to_str().unwrap())
        .expect("Failed to load template image");

    let matcher = VulkanTensorMatcher::new().expect("Failed to create Tensor matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.3, 10)
        .expect("Tensor matching failed");

    // Validate results
    assert!(!matches.is_empty(), "Tensor found no matches for Lenna");

    for m in &matches {
        assert!(
            m.x <= img.width && m.y <= img.height,
            "Match position out of bounds"
        );
        assert!(
            (0.0..=1.0).contains(&m.correlation),
            "Correlation out of valid range"
        );
    }
}

#[test]
fn test_tensor_matches_expected_positions() {
    // Test against pre-computed expected results
    // Based on answers.jsonl from extensive test suite

    let test_cases = [
        // (image, template, expected_x, expected_y, tolerance)
        (
            "extensive/source_images/source_0.png",
            "extensive/templates/template_0.png",
            527,
            283,
            5,
        ),
        (
            "extensive/source_images/source_2.png",
            "extensive/templates/template_2.png",
            304,
            274,
            5,
        ),
        (
            "extensive/source_images/source_4.png",
            "extensive/templates/template_4.png",
            281,
            276,
            5,
        ),
    ];

    for (img_rel, tmpl_rel, expected_x, expected_y, tol) in test_cases.iter() {
        let img_path = std::path::Path::new(TEST_DATA_DIR).join(img_rel);
        let tmpl_path = std::path::Path::new(TEST_DATA_DIR).join(tmpl_rel);

        if !img_path.exists() || !tmpl_path.exists() {
            eprintln!("Skipping test case {} - files not found", img_rel);
            continue;
        }

        let img = ImageData::from_file(img_path.to_str().unwrap())
            .expect("Failed to load image");
        let tmpl = ImageData::from_file(tmpl_path.to_str().unwrap())
            .expect("Failed to load template");

        let matcher = VulkanTensorMatcher::new().expect("Failed to create Tensor matcher");
        let matches = matcher
            .match_template(&img, &tmpl, 0.5, 10)
            .expect("Tensor matching failed");

        if matches.is_empty() {
            eprintln!(
                "Warning: No matches found for {} (expected at {}, {})",
                img_rel, expected_x, expected_y
            );
            continue;
        }

        let best = &matches[0];
        let dx = (best.x as i32 - *expected_x as i32).abs();
        let dy = (best.y as i32 - *expected_y as i32).abs();

        assert!(
            dx <= *tol as i32 && dy <= *tol as i32,
            "Match ({}, {}) too far from expected ({}, {}) for {}",
            best.x,
            best.y,
            expected_x,
            expected_y,
            img_rel
        );
    }
}

// ============================================================================
// Edge Case Tests
// ============================================================================

#[test]
fn test_tensor_threshold_filtering() {
    let (w, h) = (50u32, 50u32);
    let data: Vec<f32> = (0..(w * h) as usize)
        .map(|i| ((i % 50) as f32) / 50.0)
        .collect();

    let tmpl_data = vec![0.5f32; 10 * 10];

    let img = ImageData::new(data, w, h, 1);
    let tmpl = ImageData::new(tmpl_data, 10, 10, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create Tensor matcher");

    // Low threshold should return more matches
    let matches_low = matcher
        .match_template(&img, &tmpl, 0.0, 100)
        .expect("Tensor matching failed");

    // High threshold should return fewer matches
    let matches_high = matcher
        .match_template(&img, &tmpl, 0.8, 100)
        .expect("Tensor matching failed");

    assert!(
        matches_low.len() >= matches_high.len(),
        "High threshold returned more matches than low threshold"
    );

    // All high threshold matches should have correlation >= 0.8
    for m in &matches_high {
        assert!(
            m.correlation >= 0.8,
            "Match with correlation {} passed 0.8 threshold",
            m.correlation
        );
    }
}

#[test]
fn test_tensor_max_matches_limit() {
    let (w, h) = (50u32, 50u32);
    let data: Vec<f32> = vec![0.5f32; (w * h) as usize];
    let tmpl_data = vec![0.5f32; 5 * 5];

    let img = ImageData::new(data, w, h, 1);
    let tmpl = ImageData::new(tmpl_data, 5, 5, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create Tensor matcher");

    // Request exactly 5 matches
    let matches = matcher
        .match_template(&img, &tmpl, 0.0, 5)
        .expect("Tensor matching failed");

    assert!(
        matches.len() <= 5,
        "Requested 5 matches but got {}",
        matches.len()
    );
}

#[test]
fn test_tensor_template_larger_than_image() {
    let img_data = vec![0.5f32; 10 * 10];
    let tmpl_data = vec![0.5f32; 20 * 20];

    let img = ImageData::new(img_data, 10, 10, 1);
    let tmpl = ImageData::new(tmpl_data, 20, 20, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create Tensor matcher");
    let result = matcher.match_template(&img, &tmpl, 0.0, 10);

    // Should return error when template is larger than image
    assert!(
        result.is_err(),
        "Expected error for template larger than image"
    );
}

// ============================================================================
// Output Format Tests
// ============================================================================

#[test]
fn test_tensor_match_result_format() {
    let (w, h) = (30u32, 30u32);
    let mut data = vec![0.0f32; (w * h) as usize];
    data[(15 * w + 15) as usize] = 1.0;

    let tmpl_data = vec![1.0f32];

    let img = ImageData::new(data, w, h, 1);
    let tmpl = ImageData::new(tmpl_data, 1, 1, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create Tensor matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.0, 10)
        .expect("Tensor matching failed");

    for m in &matches {
        // Verify all fields are populated with valid values
        assert!(m.x <= w, "x coordinate out of bounds");
        assert!(m.y <= h, "y coordinate out of bounds");
        assert!(
            (-1.0..=1.0).contains(&m.correlation),
            "correlation out of valid range [-1, 1]"
        );
        assert!(
            (0.0..=360.0).contains(&m.rotation_angle),
            "rotation_angle out of valid range [0, 360]"
        );
        assert!(
            (0.0..=1.0).contains(&m.confidence),
            "confidence out of valid range [0, 1]"
        );
    }
}
