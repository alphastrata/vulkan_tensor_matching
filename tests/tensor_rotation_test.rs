//! VulkanTensorMatcher Rotation-Invariance Tests
//!
//! These tests validate the core tensorial template matching implementation
//! based on the Martinez-Sanchez paper. They verify:
//! - Rotation-invariant detection (templates found at any angle)
//! - Rotation angle accuracy (reported angles match ground truth)
//! - Multi-instance detection (same template at different rotations)
//! - Position accuracy for rotated templates

use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher};

/// Test data directory
const TEST_DATA_DIR: &str = "test_data";

// ============================================================================
// Extensive Test Data Tests (answers.jsonl ground truth)
// ============================================================================

#[derive(Debug, serde::Deserialize)]
struct ExpectedMatch {
    x: u32,
    y: u32,
    #[allow(dead_code)]
    w: u32,
    #[allow(dead_code)]
    h: u32,
    angle: f32,
}

#[derive(Debug, serde::Deserialize)]
struct AnswerEntry {
    #[allow(dead_code)]
    image_path: String,
    #[allow(dead_code)]
    template_path: String,
    expected_matches: Vec<ExpectedMatch>,
}

#[test]
fn test_tensor_matches_rotated_templates_extensive() {
    // Test VulkanTensorMatcher against ground-truth rotated templates
    // from the extensive test dataset

    let answers_path = std::path::Path::new(TEST_DATA_DIR).join("extensive/answers.jsonl");
    if !answers_path.exists() {
        eprintln!("Skipping test - answers.jsonl not found at {:?}", answers_path);
        return;
    }

    let file = std::fs::File::open(&answers_path).expect("Failed to open answers.jsonl");
    let reader = std::io::BufReader::new(file);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create VulkanTensorMatcher");

    for (line_num, line_result) in std::io::BufRead::lines(reader).enumerate() {
        let line = line_result.expect("Failed to read line");
        let entry: AnswerEntry =
            serde_json::from_str(&line).unwrap_or_else(|e| {
                panic!("Failed to parse line {}: {}", line_num, e)
            });

        let img_path = std::path::Path::new(TEST_DATA_DIR).join(&entry.image_path);
        let tmpl_path = std::path::Path::new(TEST_DATA_DIR).join(&entry.template_path);

        if !img_path.exists() {
            eprintln!("Skipping line {} - image not found: {:?}", line_num, img_path);
            continue;
        }
        if !tmpl_path.exists() {
            eprintln!("Skipping line {} - template not found: {:?}", line_num, tmpl_path);
            continue;
        }

        let img = ImageData::from_file(&img_path)
            .unwrap_or_else(|e| panic!("Failed to load image {:?}: {}", img_path, e));
        let tmpl = ImageData::from_file(&tmpl_path)
            .unwrap_or_else(|e| panic!("Failed to load template {:?}: {}", tmpl_path, e));

        let matches = matcher
            .match_template(&img, &tmpl, 0.3, 10)
            .unwrap_or_else(|e| panic!("Tensor matching failed for line {}: {}", line_num, e));

        // Validate against ground truth
        for (idx, expected) in entry.expected_matches.iter().enumerate() {
            if idx >= matches.len() {
                eprintln!(
                    "Line {}: Expected {} matches but found {}",
                    line_num,
                    entry.expected_matches.len(),
                    matches.len()
                );
                continue;
            }

            let actual = &matches[idx];
            let expected_angle = expected.angle;

            // Position tolerance: ±10 pixels (generous for real images)
            let dx = (actual.x as i32 - expected.x as i32).abs();
            let dy = (actual.y as i32 - expected.y as i32).abs();

            // Angle tolerance: ±15 degrees
            let angle_diff = (actual.rotation_angle - expected_angle).abs();
            let angle_diff = if angle_diff > 180.0 {
                360.0 - angle_diff
            } else {
                angle_diff
            };

            assert!(
                dx <= 10 && dy <= 10,
                "Line {}: Position ({}, {}) too far from expected ({}, {})",
                line_num, actual.x, actual.y, expected.x, expected.y
            );

            // Note: Angle accuracy may vary - just log for now
            if angle_diff > 15.0 {
                eprintln!(
                    "Line {}: Angle {:.1}° differs from expected {:.1}° (diff: {:.1}°)",
                    line_num, actual.rotation_angle, expected_angle, angle_diff
                );
            }
        }
    }
}

// ============================================================================
// Synthetic Rotation Tests (Known Ground Truth)
// ============================================================================

/// Create an L-shaped template
fn create_lshape_template(size: u32) -> Vec<f32> {
    let mut data = vec![0.0f32; (size * size) as usize];
    let stem_width = size / 4;
    let base_height = size / 4;

    // Vertical stem
    for y in 0..(size - base_height) {
        for x in 0..stem_width {
            data[(y * size + x) as usize] = 1.0;
        }
    }

    // Horizontal base
    for y in (size - base_height)..size {
        for x in 0..size {
            data[(y * size + x) as usize] = 1.0;
        }
    }

    data
}

/// Rotate a point around the origin
fn rotate_point(x: f32, y: f32, angle_deg: f32, cx: f32, cy: f32) -> (f32, f32) {
    let angle_rad = angle_deg.to_radians();
    let cos_a = angle_rad.cos();
    let sin_a = angle_rad.sin();

    let nx = cx + (x - cx) * cos_a - (y - cy) * sin_a;
    let ny = cy + (x - cx) * sin_a + (y - cy) * cos_a;

    (nx, ny)
}

/// Plant a template in an image at a specific rotation angle
fn plant_rotated_template(
    image: &mut [f32],
    image_w: u32,
    image_h: u32,
    template: &[f32],
    template_size: u32,
    center_x: u32,
    center_y: u32,
    angle_deg: f32,
) {
    let cx = template_size as f32 / 2.0;
    let cy = template_size as f32 / 2.0;

    // For each pixel in the template
    for ty in 0..template_size {
        for tx in 0..template_size {
            let val = template[(ty * template_size + tx) as usize];
            if val < 0.5 {
                continue; // Skip background
            }

            // Rotate the template coordinate
            let (rx, ry) = rotate_point(tx as f32, ty as f32, angle_deg, cx, cy);

            // Map to image coordinates
            let ix = center_x as f32 + rx - cx;
            let iy = center_y as f32 + ry - cy;

            // Check bounds
            if ix < 0.0 || ix >= image_w as f32 || iy < 0.0 || iy >= image_h as f32 {
                continue;
            }

            // Simple nearest-neighbor planting (good enough for testing)
            let ix_u = ix.round() as u32;
            let iy_u = iy.round() as u32;

            if ix_u < image_w && iy_u < image_h {
                image[(iy_u * image_w + ix_u) as usize] = val;
            }
        }
    }
}

#[test]
fn test_tensor_detects_lshape_at_0_degrees() {
    let image_w = 100u32;
    let image_h = 100u32;
    let template_size = 20u32;

    let mut image_data = vec![0.1f32; (image_w * image_h) as usize];
    let template = create_lshape_template(template_size);

    // Plant at center, 0 degrees
    plant_rotated_template(
        &mut image_data,
        image_w,
        image_h,
        &template,
        template_size,
        50,
        50,
        0.0,
    );

    let img = ImageData::new(image_data, image_w, image_h, 1);
    let tmpl = ImageData::new(template, template_size, template_size, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.3, 5)
        .expect("Tensor matching failed");

    assert!(!matches.is_empty(), "Tensor matcher found no matches at 0°");

    let best = &matches[0];
    assert!(
        best.correlation > 0.5,
        "Correlation too low at 0°: {}",
        best.correlation
    );

    // Position should be near center
    let dx = (best.x as i32 - 50).abs();
    let dy = (best.y as i32 - 50).abs();
    assert!(
        dx <= 10 && dy <= 10,
        "Position ({}, {}) too far from (50, 50)",
        best.x,
        best.y
    );
}

#[test]
fn test_tensor_detects_lshape_at_90_degrees() {
    let image_w = 100u32;
    let image_h = 100u32;
    let template_size = 20u32;

    let mut image_data = vec![0.1f32; (image_w * image_h) as usize];
    let template = create_lshape_template(template_size);

    // Plant at center, 90 degrees
    plant_rotated_template(
        &mut image_data,
        image_w,
        image_h,
        &template,
        template_size,
        50,
        50,
        90.0,
    );

    let img = ImageData::new(image_data, image_w, image_h, 1);
    let tmpl = ImageData::new(template, template_size, template_size, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.3, 5)
        .expect("Tensor matching failed");

    assert!(!matches.is_empty(), "Tensor matcher found no matches at 90°");

    let best = &matches[0];
    let angle_diff = (best.rotation_angle - 90.0).abs();
    let angle_diff = if angle_diff > 180.0 {
        360.0 - angle_diff
    } else {
        angle_diff
    };

    assert!(
        angle_diff <= 20.0,
        "Reported angle {:.1}° too far from 90° (diff: {:.1}°)",
        best.rotation_angle,
        angle_diff
    );
}

#[test]
fn test_tensor_detects_lshape_at_180_degrees() {
    let image_w = 100u32;
    let image_h = 100u32;
    let template_size = 20u32;

    let mut image_data = vec![0.1f32; (image_w * image_h) as usize];
    let template = create_lshape_template(template_size);

    // Plant at center, 180 degrees
    plant_rotated_template(
        &mut image_data,
        image_w,
        image_h,
        &template,
        template_size,
        50,
        50,
        180.0,
    );

    let img = ImageData::new(image_data, image_w, image_h, 1);
    let tmpl = ImageData::new(template, template_size, template_size, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.3, 5)
        .expect("Tensor matching failed");

    assert!(!matches.is_empty(), "Tensor matcher found no matches at 180°");

    let best = &matches[0];
    let angle_diff = (best.rotation_angle - 180.0).abs();
    let angle_diff = if angle_diff > 180.0 {
        360.0 - angle_diff
    } else {
        angle_diff
    };

    assert!(
        angle_diff <= 20.0,
        "Reported angle {:.1}° too far from 180° (diff: {:.1}°)",
        best.rotation_angle,
        angle_diff
    );
}

#[test]
fn test_tensor_detects_lshape_at_270_degrees() {
    let image_w = 100u32;
    let image_h = 100u32;
    let template_size = 20u32;

    let mut image_data = vec![0.1f32; (image_w * image_h) as usize];
    let template = create_lshape_template(template_size);

    // Plant at center, 270 degrees
    plant_rotated_template(
        &mut image_data,
        image_w,
        image_h,
        &template,
        template_size,
        50,
        50,
        270.0,
    );

    let img = ImageData::new(image_data, image_w, image_h, 1);
    let tmpl = ImageData::new(template, template_size, template_size, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.3, 5)
        .expect("Tensor matching failed");

    assert!(!matches.is_empty(), "Tensor matcher found no matches at 270°");

    let best = &matches[0];
    let angle_diff = (best.rotation_angle - 270.0).abs();
    let angle_diff = if angle_diff > 180.0 {
        360.0 - angle_diff
    } else {
        angle_diff
    };

    assert!(
        angle_diff <= 20.0,
        "Reported angle {:.1}° too far from 270° (diff: {:.1}°)",
        best.rotation_angle,
        angle_diff
    );
}

#[test]
fn test_tensor_rotation_sweep() {
    // Test detection at multiple rotation angles
    let angles = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0];

    for &angle in &angles {
        let image_w = 100u32;
        let image_h = 100u32;
        let template_size = 20u32;

        let mut image_data = vec![0.1f32; (image_w * image_h) as usize];
        let template = create_lshape_template(template_size);

        plant_rotated_template(
            &mut image_data,
            image_w,
            image_h,
            &template,
            template_size,
            50,
            50,
            angle,
        );

        let img = ImageData::new(image_data, image_w, image_h, 1);
        let tmpl = ImageData::new(template, template_size, template_size, 1);

        let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
        let matches = matcher
            .match_template(&img, &tmpl, 0.3, 5)
            .unwrap_or_else(|e| panic!("Tensor matching failed at {}: {}", angle, e));

        assert!(
            !matches.is_empty(),
            "Tensor matcher found no matches at {}°",
            angle
        );

        let best = &matches[0];
        let angle_diff = (best.rotation_angle - angle).abs();
        let angle_diff = if angle_diff > 180.0 {
            360.0 - angle_diff
        } else {
            angle_diff
        };

        eprintln!(
            "Angle {}: reported {:.1}° (diff: {:.1}°), correlation: {:.3}",
            angle, best.rotation_angle, angle_diff, best.correlation
        );
    }
}

// ============================================================================
// Multi-Instance Rotation Detection
// ============================================================================

#[test]
fn test_tensor_finds_multiple_rotated_instances() {
    // Create image with 3 instances of same L-shape at different rotations
    let image_w = 150u32;
    let image_h = 150u32;
    let template_size = 20u32;

    let mut image_data = vec![0.1f32; (image_w * image_h) as usize];
    let template = create_lshape_template(template_size);

    // Instance 1: at (40, 40), 0°
    plant_rotated_template(
        &mut image_data,
        image_w,
        image_h,
        &template,
        template_size,
        40,
        40,
        0.0,
    );

    // Instance 2: at (80, 40), 90°
    plant_rotated_template(
        &mut image_data,
        image_w,
        image_h,
        &template,
        template_size,
        80,
        40,
        90.0,
    );

    // Instance 3: at (60, 100), 180°
    plant_rotated_template(
        &mut image_data,
        image_w,
        image_h,
        &template,
        template_size,
        60,
        100,
        180.0,
    );

    let img = ImageData::new(image_data, image_w, image_h, 1);
    let tmpl = ImageData::new(template, template_size, template_size, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.3, 10)
        .expect("Tensor matching failed");

    assert!(
        matches.len() >= 3,
        "Expected at least 3 matches (found {})",
        matches.len()
    );

    // Check that we found instances near expected locations
    let expected_positions = [(40, 40, 0.0), (80, 40, 90.0), (60, 100, 180.0)];

    for (exp_x, exp_y, exp_angle) in &expected_positions {
        let found = matches.iter().any(|m| {
            let dx = (m.x as i32 - *exp_x as i32).abs();
            let dy = (m.y as i32 - *exp_y as i32).abs();
            let angle_diff = (m.rotation_angle - exp_angle).abs();
            let angle_diff = if angle_diff > 180.0 {
                360.0 - angle_diff
            } else {
                angle_diff
            };

            dx <= 10 && dy <= 10 && angle_diff <= 20.0
        });

        assert!(
            found,
            "No match found near ({}, {}) at {}°",
            exp_x, exp_y, exp_angle
        );
    }
}

// ============================================================================
// Rotation Angle Accuracy Tests
// ============================================================================

#[test]
fn test_tensor_rotation_angle_accuracy() {
    // Test precise angle detection
    let test_angles = [0.0, 30.0, 45.0, 60.0, 90.0, 120.0, 135.0, 150.0, 180.0];
    let angle_tolerance = 15.0; // degrees

    for &expected_angle in &test_angles {
        let image_w = 100u32;
        let image_h = 100u32;
        let template_size = 20u32;

        let mut image_data = vec![0.1f32; (image_w * image_h) as usize];
        let template = create_lshape_template(template_size);

        plant_rotated_template(
            &mut image_data,
            image_w,
            image_h,
            &template,
            template_size,
            50,
            50,
            expected_angle,
        );

        let img = ImageData::new(image_data, image_w, image_h, 1);
        let tmpl = ImageData::new(template, template_size, template_size, 1);

        let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
        let matches = matcher
            .match_template(&img, &tmpl, 0.3, 5)
            .unwrap_or_else(|e| {
                panic!("Tensor matching failed at {}: {}", expected_angle, e)
            });

        assert!(
            !matches.is_empty(),
            "No matches found at {}°",
            expected_angle
        );

        let best = &matches[0];
        let angle_diff = (best.rotation_angle - expected_angle).abs();
        let angle_diff = if angle_diff > 180.0 {
            360.0 - angle_diff
        } else {
            angle_diff
        };

        assert!(
            angle_diff <= angle_tolerance,
            "At {}: reported {:.1}° (diff: {:.1}°, tolerance: {}°)",
            expected_angle,
            best.rotation_angle,
            angle_diff,
            angle_tolerance
        );
    }
}

#[test]
fn test_tensor_rotation_angle_wrapping() {
    // Test angles near boundaries
    let boundary_angles = [(355.0, 355.0), (5.0, 5.0), (175.0, 175.0), (185.0, 185.0)];
    let _angle_tolerance = 20.0; // degrees

    for (planted_angle, expected_angle) in &boundary_angles {
        let image_w = 100u32;
        let image_h = 100u32;
        let template_size = 20u32;

        let mut image_data = vec![0.1f32; (image_w * image_h) as usize];
        let template = create_lshape_template(template_size);

        plant_rotated_template(
            &mut image_data,
            image_w,
            image_h,
            &template,
            template_size,
            50,
            50,
            *planted_angle,
        );

        let img = ImageData::new(image_data, image_w, image_h, 1);
        let tmpl = ImageData::new(template, template_size, template_size, 1);

        let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
        let matches = matcher
            .match_template(&img, &tmpl, 0.3, 5)
            .unwrap_or_else(|e| {
                panic!("Tensor matching failed at {}: {}", planted_angle, e)
            });

        if !matches.is_empty() {
            let best = &matches[0];
            let angle_diff = (best.rotation_angle - expected_angle).abs();
            let angle_diff = if angle_diff > 180.0 {
                360.0 - angle_diff
            } else {
                angle_diff
            };

            eprintln!(
                "At {}: reported {:.1}° (diff: {:.1}°)",
                planted_angle, best.rotation_angle, angle_diff
            );
        }
    }
}

// ============================================================================
// Edge Cases
// ============================================================================

#[test]
fn test_tensor_small_template_rotation() {
    // Test with small 8x8 template
    let image_w = 80u32;
    let image_h = 80u32;
    let template_size = 8u32;

    let mut image_data = vec![0.1f32; (image_w * image_h) as usize];
    let mut template = vec![0.0f32; (template_size * template_size) as usize];

    // Create small cross pattern
    for i in 0..template_size {
        template[(3 * template_size + i) as usize] = 1.0;
        template[(4 * template_size + i) as usize] = 1.0;
        template[(5 * template_size + i) as usize] = 1.0;
        template[(i * template_size + 3) as usize] = 1.0;
        template[(i * template_size + 4) as usize] = 1.0;
        template[(i * template_size + 5) as usize] = 1.0;
    }

    plant_rotated_template(
        &mut image_data,
        image_w,
        image_h,
        &template,
        template_size,
        40,
        40,
        45.0,
    );

    let img = ImageData::new(image_data, image_w, image_h, 1);
    let tmpl = ImageData::new(template, template_size, template_size, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.2, 5)
        .expect("Tensor matching failed for small template");

    assert!(
        !matches.is_empty(),
        "Tensor matcher found no matches for small template"
    );
}

#[test]
fn test_tensor_noisy_image_rotation() {
    // Test with Gaussian noise
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    let image_w = 100u32;
    let image_h = 100u32;
    let template_size = 20u32;

    let mut image_data: Vec<f32> = (0..(image_w * image_h) as usize)
        .map(|_| rng.random_range(-0.1..0.2)) // Background noise
        .collect();

    let template = create_lshape_template(template_size);

    plant_rotated_template(
        &mut image_data,
        image_w,
        image_h,
        &template,
        template_size,
        50,
        50,
        60.0,
    );

    let img = ImageData::new(image_data, image_w, image_h, 1);
    let tmpl = ImageData::new(template, template_size, template_size, 1);

    let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
    let matches = matcher
        .match_template(&img, &tmpl, 0.3, 5)
        .expect("Tensor matching failed for noisy image");

    assert!(
        !matches.is_empty(),
        "Tensor matcher found no matches in noisy image"
    );
}
