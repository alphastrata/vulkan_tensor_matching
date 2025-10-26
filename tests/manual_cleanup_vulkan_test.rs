use vulkan_tensor_matching::VulkanTensorMatcher;

#[test]
fn test_vulkan_tensor_matcher_manual_cleanup() {
    // Try to create a Vulkan tensor matcher
    let matcher = VulkanTensorMatcher::new();
    assert!(matcher.is_ok(), "Failed to create VulkanTensorMatcher: {:?}", matcher.err());
    let matcher = matcher.unwrap();
    
    // Access the fields directly to manually clean up
    // Note: This is not a proper cleanup, just to see if we can access the fields
    println!("VulkanTensorMatcher created successfully");
    
    // The matcher will be dropped automatically, but our Drop implementation
    // doesn't actually destroy the resources
}