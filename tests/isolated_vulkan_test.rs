use vulkan_tensor_matching::VulkanTensorMatcher;

#[test]
fn test_vulkan_tensor_matcher_creation() {
    // Try to create a Vulkan tensor matcher
    let matcher = VulkanTensorMatcher::new();
    assert!(matcher.is_ok(), "Failed to create VulkanTensorMatcher: {:?}", matcher.err());
    
    // The matcher should be dropped automatically at the end of the test
    // without causing a segmentation fault
    println!("VulkanTensorMatcher created and will be dropped safely");
}