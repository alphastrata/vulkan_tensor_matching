use vulkan_tensor_matching::vulkan::{VulkanInstance, VulkanDevice};

#[test]
fn test_vulkan_device_creation() {
    // Create a Vulkan instance
    let instance = VulkanInstance::new(false);
    assert!(instance.is_ok(), "Failed to create Vulkan instance");
    let instance = instance.unwrap();
    
    // Try to create a Vulkan device
    let device = VulkanDevice::new(&instance.instance);
    assert!(device.is_ok(), "Failed to create Vulkan device: {:?}", device.err());
    
    // If we successfully created a device, drop it explicitly
    if let Ok(device) = device {
        drop(device);
    }
    
    // Drop the instance
    drop(instance);
}