use vulkan_tensor_matching::VulkanTensorMatcher;
use std::mem::ManuallyDrop;

#[test]
fn test_vulkan_tensor_matcher_no_drop() {
    // Try to create a Vulkan tensor matcher
    let matcher = VulkanTensorMatcher::new();
    assert!(matcher.is_ok(), "Failed to create VulkanTensorMatcher: {:?}", matcher.err());
    
    // Wrap the matcher in ManuallyDrop to prevent it from being dropped
    let _matcher = ManuallyDrop::new(matcher.unwrap());
    
    println!("VulkanTensorMatcher created and will not be dropped");
}