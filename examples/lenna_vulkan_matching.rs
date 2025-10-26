//! Example demonstrating Vulkan-accelerated template matching on the classic lenna image
//! Searches for test1.png template within lenna.png using GPU acceleration

use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Vulkan Lenna Template Matching Example");
    println!("=====================================");
    
    // Load the target image (lenna.png) and template (test1.png)
    let target_path = "test_assets/lenna.png";
    let template_path = "test_assets/templates/test1.png";
    
    println!("Loading images...");
    let target_image = ImageData::from_file(target_path)?;
    let template_image = ImageData::from_file(template_path)?;
    
    println!("Target image: {}x{}", target_image.width, target_image.height);
    println!("Template image: {}x{}", template_image.width, template_image.height);
    
    // Create Vulkan tensor matcher
    println!("Creating Vulkan tensor matcher...");
    let matcher = VulkanTensorMatcher::new()?;
    println!("Vulkan tensor matcher created successfully");
    
    // Perform template matching with a higher threshold to reduce false positives
    println!("Performing template matching...");
    let matches = matcher.match_template(
        &target_image,
        &template_image,
        0.9, // High correlation threshold
        5    // Max matches
    )?;
    
    println!("Template matching completed");
    println!("Found {} matches", matches.len());
    
    for (i, m) in matches.iter().enumerate() {
        println!("Match {}: ({}, {}) correlation: {:.3}", i, m.x, m.y, m.correlation);
    }
    
    // Explicitly drop the matcher to ensure clean resource cleanup
    drop(matcher);
    
    println!("Demo completed successfully");
    Ok(())
}