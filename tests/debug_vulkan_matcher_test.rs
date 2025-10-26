use vulkan_tensor_matching::VulkanTensorMatcher;

#[test]
fn test_debug_vulkan_tensor_matcher() {
    println!("Creating VulkanTensorMatcher...");
    let matcher = VulkanTensorMatcher::new();
    println!("VulkanTensorMatcher created: {:?}", matcher.is_ok());
    
    if let Ok(matcher) = matcher {
        println!("Dropping VulkanTensorMatcher...");
        drop(matcher);
        println!("VulkanTensorMatcher dropped");
    } else {
        println!("Failed to create VulkanTensorMatcher");
    }
}