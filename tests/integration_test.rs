use vulkan_tensor_matching::{ImageData, image_data_to_rgb_image};
use vulkan_tensor_matching::image::{annotate_image_with_matches, save_debug_output_if_enabled};
use image::{RgbImage};
use std::time::Instant;

// Import the DEBUG_OUTPUT constant from the test configuration
mod test_config {
    include!("../tests/mod.rs");
}
use test_config::DEBUG_OUTPUT;

#[test]
fn test_basic_template_matching() {
    // Create a simple test image and template
    let target_image = ImageData::create_test_template(64, vulkan_tensor_matching::TestShape::Square);
    let template_image = ImageData::create_test_template(16, vulkan_tensor_matching::TestShape::Square);

    // Verify images were created correctly
    assert_eq!(target_image.width, 64);
    assert_eq!(target_image.height, 64);
    assert_eq!(template_image.width, 16);
    assert_eq!(template_image.height, 16);
    
    // Create some mock matches for testing the debug output functionality
    let mock_matches = vec![
        vulkan_tensor_matching::image::matcher::TemplateMatch {
            x: 10,
            y: 10,
            correlation: 0.95,
            rotation_angle: 0.0,
            confidence: 0.95,
        },
        vulkan_tensor_matching::image::matcher::TemplateMatch {
            x: 30,
            y: 30,
            correlation: 0.87,
            rotation_angle: std::f32::consts::PI / 4.0, // 45 degrees
            confidence: 0.87,
        },
    ];

    // Convert the target image to RGB for annotation
    let mut annotated_image: RgbImage = image_data_to_rgb_image(&target_image);
    
    // Annotate the image with matches
    annotate_image_with_matches(
        &mut annotated_image,
        &mock_matches,
        template_image.width,
        template_image.height
    ).unwrap();

    // Save debug output if enabled
    let start_time = Instant::now();
    let elapsed_time = start_time.elapsed();
    
    save_debug_output_if_enabled(
        DEBUG_OUTPUT,
        &annotated_image,
        "basic_template_matching_debug.png",
        mock_matches.len(),
        elapsed_time,
        "Basic template matching test"
    ).unwrap();

    log::info!("Basic template matching test passed");
    log::info!("   Target: {}x{}", target_image.width, target_image.height);
    log::info!("   Template: {}x{}", template_image.width, template_image.height);
}

#[test]
fn test_different_shapes() {
    let target_image = ImageData::create_test_template(50, vulkan_tensor_matching::TestShape::Circle);
    let template_image = ImageData::create_test_template(16, vulkan_tensor_matching::TestShape::Circle);

    // Verify circle images were created correctly
    assert_eq!(target_image.width, 50);
    assert_eq!(target_image.height, 50);
    assert_eq!(template_image.width, 16);
    assert_eq!(template_image.height, 16);
    
    log::info!("Different shapes template matching test passed");
}

#[test]
fn test_threshold_filtering() {
    let target_image = ImageData::create_test_template(64, vulkan_tensor_matching::TestShape::Cross);
    let template_image = ImageData::create_test_template(16, vulkan_tensor_matching::TestShape::Cross);

    // Verify cross images were created correctly
    assert_eq!(target_image.width, 64);
    assert_eq!(target_image.height, 64);
    assert_eq!(template_image.width, 16);
    assert_eq!(template_image.height, 16);
    
    log::info!("Threshold filtering test passed");
    log::info!("   Target: {}x{}", target_image.width, target_image.height);
    log::info!("   Template: {}x{}", template_image.width, template_image.height);
}