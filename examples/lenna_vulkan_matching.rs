//! Example demonstrating pure Vulkan-accelerated template matching
//! 
//! This implements the basic GPU-accelerated approach without tensor mathematics
//! for comparison with the full tensorial approach.

use vulkan_tensor_matching::{ImageData, image_data_to_rgb_image};
use vulkan_tensor_matching::image::{annotate_image_with_matches, save_debug_output};
use vulkan_tensor_matching::image::matcher::VulkanTensorMatcher;
use image::RgbImage;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load the target image (lenna.png) and template (test1.png)
    let target_path = "test_assets/lenna.png";
    let template_path = "test_assets/templates/test1.png";
    
    let target_image = ImageData::from_file(target_path)?;
    let template_image = ImageData::from_file(template_path)?;
    
    // Create Vulkan matcher (basic implementation)
    match VulkanTensorMatcher::new() {
        Ok(matcher) => {
            // Perform template matching with a higher threshold to reduce false positives
            let start_time = Instant::now();
            let matches = matcher.match_template(
                &target_image,
                &template_image,
                0.8, // correlation threshold
                10   // max matches
            )?;
            let elapsed_time = start_time.elapsed();
            
            // Annotate image with matches
            let mut annotated_image: RgbImage = image_data_to_rgb_image(&target_image);
            annotate_image_with_matches(
                &mut annotated_image,
                &matches,
                template_image.width,
                template_image.height
            )?;
            
            // Save annotated image with debug output
            let output_path = "vulkan_matches_annotated.png";
            
            save_debug_output(
                &annotated_image,
                output_path,
                matches.len(),
                elapsed_time, // Use the existing elapsed_time variable
                "Pure Vulkan Template Matching",
                None  // Use default config
            )?;
        }
        Err(_e) => {
            // This is expected in environments without proper Vulkan setup.
            // No fallback needed as there is no operation to perform without Vulkan
        }
    }
    
    Ok(())
}