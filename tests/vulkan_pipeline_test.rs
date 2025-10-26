use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher};

#[test]
fn test_vulkan_tensor_matcher_creation() {
    // Test that we can create a VulkanTensorMatcher
    let matcher = VulkanTensorMatcher::new();
    assert!(matcher.is_ok(), "Failed to create VulkanTensorMatcher");
    // Explicitly drop to ensure cleanup happens before test ends
    drop(matcher);
}

#[test]
fn test_vulkan_template_matching() {
    // Create a simple test image and template
    let target_image = ImageData::create_test_template(64, vulkan_tensor_matching::TestShape::Square);
    let template_image = ImageData::create_test_template(16, vulkan_tensor_matching::TestShape::Square);
    
    // Create the Vulkan matcher
    let matcher = VulkanTensorMatcher::new().expect("Failed to create VulkanTensorMatcher");
    
    // Perform template matching
    let matches = matcher.match_template(
        &target_image,
        &template_image,
        0.8, // correlation threshold
        10   // max matches
    );
    
    assert!(matches.is_ok(), "Vulkan template matching failed");
    let matches = matches.unwrap();
    
    // We should find at least one match
    assert!(!matches.is_empty(), "No matches found");
    
    // All matches should have valid coordinates and correlation values
    for m in &matches {
        assert!(m.x < target_image.width, "Match x coordinate out of bounds");
        assert!(m.y < target_image.height, "Match y coordinate out of bounds");
        assert!(m.correlation >= -1.0 && m.correlation <= 1.0, "Invalid correlation value");
    }
    
    println!("Found {} matches", matches.len());
    for (i, m) in matches.iter().enumerate() {
        println!("Match {}: ({}, {}) correlation: {:.3}", i, m.x, m.y, m.correlation);
    }
    
    // Explicitly drop to ensure cleanup happens before test ends
    drop(matcher);
}

#[test]
fn test_vulkan_matching_with_different_shapes() {
    let target_image = ImageData::create_test_template(50, vulkan_tensor_matching::TestShape::Circle);
    let template_image = ImageData::create_test_template(16, vulkan_tensor_matching::TestShape::Circle);
    
    let matcher = VulkanTensorMatcher::new().expect("Failed to create VulkanTensorMatcher");
    
    let matches = matcher.match_template(
        &target_image,
        &template_image,
        0.7, // correlation threshold
        5    // max matches
    );
    
    assert!(matches.is_ok(), "Vulkan template matching failed");
    let matches = matches.unwrap();
    
    // We should find at least one match
    assert!(!matches.is_empty(), "No matches found for circle shapes");
    
    println!("Found {} circle matches", matches.len());
    
    // Explicitly drop to ensure cleanup happens before test ends
    drop(matcher);
}