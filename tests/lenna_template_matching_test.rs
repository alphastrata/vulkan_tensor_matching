use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher};

#[test]
fn test_lenna_template_matching_with_test1() {
    // Test with lenna.png as target and test1.png as template
    let target_path = "test_assets/lenna.png";
    let template_path = "test_assets/templates/test1.png";
    
    if std::path::Path::new(target_path).exists() && std::path::Path::new(template_path).exists() {
        let target_image = ImageData::from_file(target_path).unwrap();
        let template_image = ImageData::from_file(template_path).unwrap();
        
        println!("Testing lenna with test1 template: target {}x{}, template {}x{}", 
                  target_image.width, target_image.height,
                  template_image.width, template_image.height);
        
        // Verify images loaded correctly
        assert!(target_image.width > 0);
        assert!(target_image.height > 0);
        assert!(template_image.width > 0);
        assert!(template_image.height > 0);
        
        // Check if template is larger than target (invalid scenario)
        if template_image.width > target_image.width || template_image.height > target_image.height {
            println!("Template is larger than target, skipping test");
            return;
        }
        
        // Create Vulkan tensor matcher
        let matcher = VulkanTensorMatcher::new().expect("Failed to create VulkanTensorMatcher");
        
        // Perform template matching
        let matches = matcher.match_template(
            &target_image,
            &template_image,
            0.8, // correlation threshold
            10   // max matches
        ).expect("Template matching failed");
        
        println!("Found {} matches", matches.len());
        
        for (i, m) in matches.iter().enumerate() {
            println!("Match {}: ({}, {}) correlation: {:.3}", i, m.x, m.y, m.correlation);
        }
        
        println!("✅ Lenna template matching with test1 completed");
    } else {
        println!("Lenna or test1 assets not found, skipping test");
    }
}

#[test]
fn test_lenna_template_matching_with_test2() {
    // Test with lenna.png as target and test2.png as template
    let target_path = "test_assets/lenna.png";
    let template_path = "test_assets/templates/test2.png";
    
    if std::path::Path::new(target_path).exists() && std::path::Path::new(template_path).exists() {
        let target_image = ImageData::from_file(target_path).unwrap();
        let template_image = ImageData::from_file(template_path).unwrap();
        
        println!("Testing lenna with test2 template: target {}x{}, template {}x{}", 
                  target_image.width, target_image.height,
                  template_image.width, template_image.height);
        
        // Verify images loaded correctly
        assert!(target_image.width > 0);
        assert!(target_image.height > 0);
        assert!(template_image.width > 0);
        assert!(template_image.height > 0);
        
        // Check if template is larger than target (invalid scenario)
        if template_image.width > target_image.width || template_image.height > target_image.height {
            println!("Template is larger than target, skipping test");
            return;
        }
        
        // Create Vulkan tensor matcher
        let matcher = VulkanTensorMatcher::new().expect("Failed to create VulkanTensorMatcher");
        
        // Perform template matching
        let matches = matcher.match_template(
            &target_image,
            &template_image,
            0.8, // correlation threshold
            10   // max matches
        ).expect("Template matching failed");
        
        println!("Found {} matches", matches.len());
        
        for (i, m) in matches.iter().enumerate() {
            println!("Match {}: ({}, {}) correlation: {:.3}", i, m.x, m.y, m.correlation);
        }
        
        println!("✅ Lenna template matching with test2 completed");
    } else {
        println!("Lenna or test2 assets not found, skipping test");
    }
}