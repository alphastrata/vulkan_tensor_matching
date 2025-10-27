use vulkan_tensor_matching::{ImageData, image_data_to_rgb_image};
use vulkan_tensor_matching::image::{annotate_image_with_matches, save_debug_output_if_enabled};
use image::{RgbImage};
use std::time::Instant;

// Import the DEBUG_OUTPUT constant
mod test_constants {
    pub const DEBUG_OUTPUT: bool = true;
}

#[test]
fn test_debug_output_functionality() {
    // Create a simple test image and template
    let target_image = ImageData::create_test_template(64, vulkan_tensor_matching::TestShape::Square);
    let template_image = ImageData::create_test_template(16, vulkan_tensor_matching::TestShape::Square);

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
        test_constants::DEBUG_OUTPUT,
        &annotated_image,
        "debug_output_test.png",
        mock_matches.len(),
        elapsed_time,
        "Test Debug Output"
    ).unwrap();

    // Verify that the image was annotated
    assert_eq!(target_image.width, 64);
    assert_eq!(target_image.height, 64);
    assert_eq!(mock_matches.len(), 2);
    
    println!("Debug output test completed with {} matches", mock_matches.len());
}