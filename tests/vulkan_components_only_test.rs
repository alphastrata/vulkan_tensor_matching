use vulkan_tensor_matching::vulkan::{instance::VulkanInstance, device::VulkanDevice};

#[test]
fn test_vulkan_components_only() {
    // Try to create a Vulkan instance and device
    let instance = VulkanInstance::new(false);
    assert!(instance.is_ok(), "Failed to create VulkanInstance: {:?}", instance.err());
    
    if let Ok(instance) = instance {
        let device = VulkanDevice::new(&instance.instance);
        assert!(device.is_ok(), "Failed to create VulkanDevice: {:?}", device.err());
        
        // Don't do anything with the device, just drop it
        if let Ok(device) = device {
            drop(device);
        }
        drop(instance);
    }
}