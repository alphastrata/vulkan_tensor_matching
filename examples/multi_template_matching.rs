//! Example demonstrating template matching with multiple templates
//!
//! This example shows how to perform template matching with both test1.png and test2.png
//! templates against the lenna.png target image using tensorial template matching.

use vulkan_tensor_matching::{ImageData, image_data_to_rgb_image};
use vulkan_tensor_matching::image::tensor_matcher::VulkanTensorMatcher;
use vulkan_tensor_matching::image::{annotate_image_with_tensor_matches, save_debug_output};
use image::RgbImage;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load the target image (lenna.png)
    let target_path = "test_assets/lenna.png";
    let target_image = ImageData::from_file(target_path)?;

    // Create Vulkan tensor matcher
    let matcher = VulkanTensorMatcher::new()?;

    // Process both test templates
    let template_paths = [
        "test_assets/templates/test1.png",
        "test_assets/templates/test2.png",
    ];

    // Annotate the target image with matches from all templates
    let mut annotated_image: RgbImage = image_data_to_rgb_image(&target_image);
    let mut all_matches = Vec::new();

    for (idx, &template_path) in template_paths.iter().enumerate() {
        println!("Processing template {} from: {}", idx + 1, template_path);
        
        // Load the current template
        let template_image = ImageData::from_file(template_path)?;

        // Perform tensorial template matching for this template
        let start_time = Instant::now();
        let mut matches = matcher.match_template(
            &target_image,
            &template_image,
            0.8, // correlation threshold
            5    // max matches per template
        )?;
        let elapsed_time = start_time.elapsed();

        println!("Found {} matches for template {}", matches.len(), idx + 1);
        println!("Template {} processing time: {:?}", idx + 1, elapsed_time);

        // Add matches to the collection
        all_matches.append(&mut matches);
    }

    // Annotate the image with all matches from both templates
    // Use a reasonable default template size for visualization when multiple templates are used
    annotate_image_with_tensor_matches(
        &mut annotated_image,
        &all_matches,
        30, // Default template width for visualization
        30  // Default template height for visualization
    )?;

    // Save the annotated image with debug output
    let output_path = "multi_template_matches_annotated.png";

    save_debug_output(
        &annotated_image,
        output_path,
        all_matches.len(),
        std::time::Duration::from_secs(0), // Placeholder, we could calculate total time if needed
        "Multi-Template Tensorial Matching (test1.png + test2.png)",
        None  // Use default config
    )?;

    println!("Total matches found from both templates: {}", all_matches.len());
    println!("Annotated image saved to: {}", output_path);

    Ok(())
}