use vulkan_tensor_matching::VulkanTensorMatcher;

#[test]
fn test_vulkan_tensor_matcher_no_drop() {
    // Try to create a Vulkan tensor matcher
    let matcher = VulkanTensorMatcher::new();
    assert!(matcher.is_ok(), "Failed to create VulkanTensorMatcher: {:?}", matcher.err());
    
    // Don't drop the matcher, just let it go out of scope
    // This should avoid the Drop implementation
}