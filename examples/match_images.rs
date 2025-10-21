use vulkan_tensor_matching::{ImageData, TestShape};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    vulkan_tensor_matching::init_logging();
    log::info!("Vulkan Tensorial Template Matching - Example");

    // Create test images
    log::debug!("Creating test images...");
    let target_image = ImageData::create_test_template(128, TestShape::Square);
    let template_image = ImageData::create_test_template(32, TestShape::Square);

    log::debug!("   Target: {}x{} pixels", target_image.width, target_image.height);
    log::debug!("   Template: {}x{} pixels", template_image.width, template_image.height);

    log::info!("This example demonstrates the API concepts.");
    log::info!("A full implementation would use Vulkan compute shaders for GPU acceleration.");
    log::info!("However, Vulkan initialisation is skipped in this example to avoid segfaults without GPU drivers.");

    // In a real implementation with Vulkan, you would:
    /*
    // Initialise matcher
    let matcher = VulkanTensorMatcher::new()?;
    log::debug!("Matcher initialised");

    // Perform template matching
    let matches = matcher.match_template(
        &target_image,
        &template_image,
        0.5,  // correlation threshold
        10    // maximum matches
    )?;
    
    log::info!("Found {} matches", matches.len());
    */

    log::info!("Example completed successfully");
    log::info!("   Ready for integration with real Vulkan acceleration");

    Ok(())
}