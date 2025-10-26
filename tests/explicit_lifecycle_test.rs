use vulkan_tensor_matching::{VulkanTensorMatcher};
use vulkan_tensor_matching::vulkan::{VulkanInstance, VulkanDevice, VulkanMemoryManager};

#[test]
fn test_explicit_lifecycle() {
    println!("Creating Vulkan components explicitly...");
    
    // Create Vulkan instance
    let instance = VulkanInstance::new(false).expect("Failed to create Vulkan instance");
    println!("Vulkan instance created");
    
    // Create Vulkan device
    let device = VulkanDevice::new(&instance.instance).expect("Failed to create Vulkan device");
    println!("Vulkan device created");
    
    // Create memory manager
    let memory_manager = VulkanMemoryManager::new(
        &instance.instance,
        device.device.clone(),
        device.physical_device,
    ).expect("Failed to create memory manager");
    println!("Memory manager created");
    
    // Create Vulkan tensor matcher
    let matcher = VulkanTensorMatcher::new().expect("Failed to create VulkanTensorMatcher");
    println!("VulkanTensorMatcher created");
    
    // Explicitly drop in reverse order
    println!("Dropping VulkanTensorMatcher...");
    drop(matcher);
    println!("VulkanTensorMatcher dropped");
    
    println!("Dropping memory manager...");
    drop(memory_manager);
    println!("Memory manager dropped");
    
    println!("Dropping device...");
    drop(device);
    println!("Device dropped");
    
    println!("Dropping instance...");
    drop(instance);
    println!("Instance dropped");
    
    println!("All components dropped successfully");
}