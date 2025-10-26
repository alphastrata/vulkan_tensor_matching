use vulkan_tensor_matching::vulkan::VulkanInstance;

#[test]
fn test_vulkan_instance_creation() {
    // Try to create a Vulkan instance without validation layers
    let instance = VulkanInstance::new(false);
    assert!(instance.is_ok(), "Failed to create Vulkan instance: {:?}", instance.err());
    
    // If we successfully created an instance, drop it explicitly
    if let Ok(instance) = instance {
        drop(instance);
    }
}