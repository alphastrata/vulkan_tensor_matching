use std::time::Instant;
use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher};
use vulkan_tensor_matching::image::annotate_image_with_matches;

fn main() {
    // Load test images
    let target_path = "test_data/lenna.png";
    let template_path1 = "test_data/templates/test1.png";
    let template_path2 = "test_data/templates/test2.png";

    println!("Loading images...");
    let target = ImageData::from_file(target_path).expect("Failed to load target image");
    let template1 = ImageData::from_file(template_path1).expect("Failed to load template 1");
    let template2 = ImageData::from_file(template_path2).expect("Failed to load template 2");

    println!("Target: {}x{}", target.width, target.height);
    println!("Template 1: {}x{}", template1.width, template1.height);
    println!("Template 2: {}x{}", template2.width, template2.height);

    // Create Vulkan tensor matcher (rotation-invariant)
    let matcher = VulkanTensorMatcher::new().expect("Failed to create Vulkan tensor matcher");

    // Match template 1
    println!("\nMatching template 1...");
    let start = Instant::now();
    let matches1 = matcher
        .match_template(&target, &template1, 0.9, 1)
        .expect("Vulkan matching failed for template 1");
    let duration = start.elapsed();
    println!("Found {} matches in {:?}", matches1.len(), duration);

    for (i, m) in matches1.iter().enumerate() {
        println!("  Match {}: x={}, y={}, corr={}", i + 1, m.x, m.y, m.correlation);
    }

    // Match template 2
    println!("\nMatching template 2...");
    let start = Instant::now();
    let matches2 = matcher
        .match_template(&target, &template2, 0.9, 1)
        .expect("Vulkan matching failed for template 2");
    let duration = start.elapsed();
    println!("Found {} matches in {:?}", matches2.len(), duration);

    for (i, m) in matches2.iter().enumerate() {
        println!("  Match {}: x={}, y={}, corr={}", i + 1, m.x, m.y, m.correlation);
    }

    // Annotate and save results
    if !matches1.is_empty() || !matches2.is_empty() {
        println!("\nSaving annotated results...");
        
        // Annotate with template 1 matches
        let annotated = annotate_image_with_matches(
            &target,
            &matches1,
            template1.width,
            template1.height
        );
        annotated.save("vulkan_match_1.png").expect("Failed to save result 1");
        
        // Annotate with template 2 matches
        let annotated = annotate_image_with_matches(
            &target,
            &matches2,
            template2.width,
            template2.height
        );
        annotated.save("vulkan_match_2.png").expect("Failed to save result 2");
        
        println!("Saved annotated images to vulkan_match_1.png and vulkan_match_2.png");
    }
}
