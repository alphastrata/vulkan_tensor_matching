#[test]
fn test_vulkan_available() {
    // Try to load Vulkan entry points
    let entry = unsafe { ash::Entry::load() };
    assert!(entry.is_ok(), "Failed to load Vulkan entry points: {:?}", entry.err());
    
    // Try to enumerate instance layer properties
    let entry = entry.unwrap();
    let layers = unsafe { entry.enumerate_instance_layer_properties() };
    assert!(layers.is_ok(), "Failed to enumerate instance layer properties: {:?}", layers.err());
    
    println!("Vulkan is available and working");
    println!("Found {} instance layers", layers.unwrap().len());
}