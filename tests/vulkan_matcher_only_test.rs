use vulkan_tensor_matching::VulkanTensorMatcher;

#[test]
fn test_vulkan_tensor_matcher_creation_only() {
    // Try to create a Vulkan tensor matcher
    let matcher = VulkanTensorMatcher::new();
    assert!(matcher.is_ok(), "Failed to create VulkanTensorMatcher: {:?}", matcher.err());
    
    // Don't call match_template, just drop the matcher
    // If we successfully created a matcher, drop it explicitly
    if let Ok(matcher) = matcher {
        drop(matcher);
    }
}