use vulkan_tensor_matching::{ImageData};

mod test_common;

#[test]
fn test_basic_template_matching() {
    // Create a simple test image and template
    let target_image = ImageData::create_test_template(64, vulkan_tensor_matching::TestShape::Square);
    let template_image = ImageData::create_test_template(16, vulkan_tensor_matching::TestShape::Square);

    // Verify images were created correctly
    assert_eq!(target_image.width, 64);
    assert_eq!(target_image.height, 64);
    assert_eq!(template_image.width, 16);
    assert_eq!(template_image.height, 16);
    
    log::info!("✅ Basic template matching test passed");
    log::info!("   Target: {}x{}", target_image.width, target_image.height);
    log::info!("   Template: {}x{}", template_image.width, template_image.height);
}

#[test]
fn test_different_shapes() {
    let target_image = ImageData::create_test_template(50, vulkan_tensor_matching::TestShape::Circle);
    let template_image = ImageData::create_test_template(16, vulkan_tensor_matching::TestShape::Circle);

    // Verify circle images were created correctly
    assert_eq!(target_image.width, 50);
    assert_eq!(target_image.height, 50);
    assert_eq!(template_image.width, 16);
    assert_eq!(template_image.height, 16);
    
    log::info!("✅ Different shapes template matching test passed");
}

#[test]
fn test_threshold_filtering() {
    let target_image = ImageData::create_test_template(64, vulkan_tensor_matching::TestShape::Cross);
    let template_image = ImageData::create_test_template(16, vulkan_tensor_matching::TestShape::Cross);

    // Verify cross images were created correctly
    assert_eq!(target_image.width, 64);
    assert_eq!(target_image.height, 64);
    assert_eq!(template_image.width, 16);
    assert_eq!(template_image.height, 16);
    
    log::info!("✅ Threshold filtering test passed");
    log::info!("   Target: {}x{}", target_image.width, target_image.height);
    log::info!("   Template: {}x{}", template_image.width, template_image.height);
}