use vulkan_tensor_matching::vulkan::{VulkanInstance, VulkanDevice, VulkanMemoryManager};

#[test]
fn test_vulkan_components() {
    // Create Vulkan instance
    let instance = VulkanInstance::new(false);
    assert!(instance.is_ok(), "Failed to create Vulkan instance: {:?}", instance.err());
    let instance = instance.unwrap();
    
    // Create Vulkan device
    let device = VulkanDevice::new(&instance.instance);
    assert!(device.is_ok(), "Failed to create Vulkan device: {:?}", device.err());
    let device = device.unwrap();
    
    // Create memory manager
    let memory_manager = VulkanMemoryManager::new(
        &instance.instance,
        device.device.clone(),
        device.physical_device,
    );
    assert!(memory_manager.is_ok(), "Failed to create memory manager: {:?}", memory_manager.err());
    let memory_manager = memory_manager.unwrap();
    
    println!("All Vulkan components created successfully");
    
    // Clean up
    drop(memory_manager);
    drop(device);
    drop(instance);
    
    println!("All Vulkan components dropped successfully");
}