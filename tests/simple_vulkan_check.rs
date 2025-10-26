use vulkan_tensor_matching::vulkan::{VulkanInstance, VulkanDevice, VulkanMemoryManager};

#[test]
fn test_vulkan_components() {
    // Test that we can create Vulkan components without segfault
    let instance = VulkanInstance::new(false);
    assert!(instance.is_ok(), "Failed to create Vulkan instance");
    
    let instance = instance.unwrap();
    let device = VulkanDevice::new(&instance.instance);
    assert!(device.is_ok(), "Failed to create Vulkan device");
    
    let device = device.unwrap();
    let memory_manager = VulkanMemoryManager::new(
        &instance.instance,
        device.device.clone(),
        device.physical_device,
    );
    assert!(memory_manager.is_ok(), "Failed to create memory manager");
    
    // Clean up explicitly
    drop(memory_manager);
    drop(device);
    drop(instance);
}