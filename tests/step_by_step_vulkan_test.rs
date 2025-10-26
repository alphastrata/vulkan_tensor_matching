use vulkan_tensor_matching::vulkan::{VulkanInstance, VulkanDevice, VulkanMemoryManager};

#[test]
fn test_vulkan_step_by_step() {
    println!("Creating Vulkan instance...");
    // Create a Vulkan instance
    let instance = VulkanInstance::new(false);
    assert!(instance.is_ok(), "Failed to create Vulkan instance");
    let instance = instance.unwrap();
    println!("Vulkan instance created successfully");
    
    println!("Creating Vulkan device...");
    // Create a Vulkan device
    let device = VulkanDevice::new(&instance.instance);
    assert!(device.is_ok(), "Failed to create Vulkan device: {:?}", device.err());
    let device = device.unwrap();
    println!("Vulkan device created successfully");
    
    println!("Creating memory manager...");
    // Create a memory manager
    let memory_manager = VulkanMemoryManager::new(
        &instance.instance,
        device.device.clone(),
        device.physical_device,
    );
    assert!(memory_manager.is_ok(), "Failed to create memory manager: {:?}", memory_manager.err());
    let memory_manager = memory_manager.unwrap();
    println!("Memory manager created successfully");
    
    // Clean up explicitly
    drop(memory_manager);
    drop(device);
    drop(instance);
    
    println!("All Vulkan components created and cleaned up successfully");
}