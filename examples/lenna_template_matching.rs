//! Example demonstrating template matching on the classic lenna image
//! Searches for test1.png template within lenna.png and annotates the results

use vulkan_tensor_matching::{ImageData, annotate_image_with_matches, image_data_to_rgb_image};
use image::RgbImage;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Lenna Template Matching Example");
    println!("==============================");
    
    // Load the target image (lenna.png) and template (test1.png)
    let target_path = "test_assets/lenna.png";
    let template_path = "test_assets/templates/test1.png";
    
    println!("Loading images...");
    let target_image = ImageData::from_file(target_path)?;
    let template_image = ImageData::from_file(template_path)?;
    
    println!("Target image: {}x{}", target_image.width, target_image.height);
    println!("Template image: {}x{}", template_image.width, template_image.height);
    
    // Create some mock matches for demonstration purposes
    // In a real implementation, these would come from the VulkanTensorMatcher
    let mock_matches = vec![
        vulkan_tensor_matching::image::matcher::TemplateMatch {
            x: 100,
            y: 150,
            correlation: 0.95,
            rotation_angle: 0.0,
            confidence: 0.95,
        },
        vulkan_tensor_matching::image::matcher::TemplateMatch {
            x: 300,
            y: 200,
            correlation: 0.85,
            rotation_angle: 0.0,
            confidence: 0.85,
        },
    ];
    
    println!("Found {} mock matches", mock_matches.len());
    
    for (i, m) in mock_matches.iter().enumerate() {
        println!("Match {}: ({}, {}) correlation: {:.3}", i, m.x, m.y, m.correlation);
    }
    
    // Convert the target image to RGB for annotation
    let mut annotated_image: RgbImage = image_data_to_rgb_image(&target_image);
    
    // Annotate the image with bounding boxes for matches
    annotate_image_with_matches(
        &mut annotated_image,
        &mock_matches,
        template_image.width,
        template_image.height
    )?;
    
    // Save the annotated image
    let output_path = "lenna_matches_annotated.png";
    annotated_image.save(output_path)?;
    println!("Annotated image saved to: {}", output_path);
    
    println!("Demo completed successfully");
    Ok(())
}