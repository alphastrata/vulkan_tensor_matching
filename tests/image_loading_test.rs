use vulkan_tensor_matching::ImageData;

#[test]
fn test_lenna_and_template_loading() {
    // Test loading lenna.png and the template images
    let target_path = "test_assets/lenna.png";
    let template1_path = "test_assets/templates/test1.png";
    let template2_path = "test_assets/templates/test2.png";
    
    // Check if files exist
    assert!(std::path::Path::new(target_path).exists(), "lenna.png not found");
    assert!(std::path::Path::new(template1_path).exists(), "test1.png not found");
    assert!(std::path::Path::new(template2_path).exists(), "test2.png not found");
    
    // Load images
    let target_image = ImageData::from_file(target_path).expect("Failed to load lenna.png");
    let template1_image = ImageData::from_file(template1_path).expect("Failed to load test1.png");
    let template2_image = ImageData::from_file(template2_path).expect("Failed to load test2.png");
    
    // Verify images loaded correctly
    println!("Lenna image: {}x{}", target_image.width, target_image.height);
    println!("Test1 template: {}x{}", template1_image.width, template1_image.height);
    println!("Test2 template: {}x{}", template2_image.width, template2_image.height);
    
    assert!(target_image.width > 0);
    assert!(target_image.height > 0);
    assert!(template1_image.width > 0);
    assert!(template1_image.height > 0);
    assert!(template2_image.width > 0);
    assert!(template2_image.height > 0);
    
    // Verify data is loaded
    assert!(!target_image.data.is_empty());
    assert!(!template1_image.data.is_empty());
    assert!(!template2_image.data.is_empty());
    
    println!("✅ All images loaded successfully");
}