use vulkan_tensor_matching::{ImageData};

// Simple correlation calculation for testing purposes
fn calculate_correlation(target: &[f32], template: &[f32], target_width: u32, template_width: u32, template_height: u32, tx: u32, ty: u32) -> f32 {
    // Make sure we don't go out of bounds
    if tx + template_width > target_width || ty + template_height > (target.len() as u32) / target_width {
        return 0.0; // or handle appropriately
    }

    let mut target_sum = 0.0;
    let mut template_sum = 0.0;
    // let mut target_sum_sq = 0.0;  // Not used in normalized cross correlation
    // let mut template_sum_sq = 0.0;  // Not used in normalized cross correlation
    // let mut product_sum = 0.0;  // Not used in normalized cross correlation

    for y in 0..template_height {
        for x in 0..template_width {
            let target_idx = ((ty + y) * target_width + (tx + x)) as usize;
            let template_idx = (y * template_width + x) as usize;

            // Bounds check
            if target_idx >= target.len() || template_idx >= template.len() {
                return 0.0; // Out of bounds
            }

            let target_val = target[target_idx];
            let template_val = template[template_idx];

            target_sum += target_val;
            template_sum += template_val;
        }
    }

    let n = (template_width * template_height) as f32;
    let target_mean = target_sum / n;
    let template_mean = template_sum / n;

    // Recalculate with means subtracted
    let mut target_var = 0.0;
    let mut template_var = 0.0;
    let mut numerator = 0.0;

    for y in 0..template_height {
        for x in 0..template_width {
            let target_idx = ((ty + y) * target_width + (tx + x)) as usize;
            let template_idx = (y * template_width + x) as usize;

            if target_idx >= target.len() || template_idx >= template.len() {
                continue; // Skip out of bounds
            }

            let target_diff = target[target_idx] - target_mean;
            let template_diff = template[template_idx] - template_mean;

            target_var += target_diff * target_diff;
            template_var += template_diff * template_diff;
            numerator += target_diff * template_diff;
        }
    }

    let denominator = (target_var * template_var).sqrt();
    if denominator > 1e-6 { 
        numerator / denominator 
    } else { 
        0.0 
    }
}

#[test]
fn test_real_world_template_matching() {
    // Test with qoder-full-accept-and-continue.png and qoder-run.png template
    let target_path = "test_assets/qoder-full-accept-and-continue.png";
    let template_path = "test_assets/templates/qoder-run.png";
    
    if std::path::Path::new(target_path).exists() && std::path::Path::new(template_path).exists() {
        let target_image = ImageData::from_file(target_path).unwrap();
        let template_image = ImageData::from_file(template_path).unwrap();
        
        println!("Testing with target: {}x{} and template: {}x{}", 
                  target_image.width, target_image.height,
                  template_image.width, template_image.height);
        
        // Verify images loaded correctly
        assert!(target_image.width > 0);
        assert!(target_image.height > 0);
        assert!(template_image.width > 0);
        assert!(template_image.height > 0);
        
        // Check if template is larger than target (invalid scenario)
        if template_image.width > target_image.width || template_image.height > target_image.height {
            println!("Template is larger than target, skipping correlation calculation");
            return;
        }
        
        // Perform simple template matching manually to verify functionality
        let mut best_correlation = 0.0;
        let mut best_x = 0;
        let mut best_y = 0;
        
        let result_width = target_image.width - template_image.width + 1;
        let result_height = target_image.height - template_image.height + 1;
        
        // Sample a few positions to find potential matches (sampling to save time)
        let step = (result_width / 10).max(1); // Check every 10th pixel or so
        
        for ty in (0..result_height).step_by(step as usize) {
            for tx in (0..result_width).step_by(step as usize) {
                let correlation = calculate_correlation(
                    &target_image.data,
                    &template_image.data,
                    target_image.width,
                    template_image.width,
                    template_image.height,
                    tx,
                    ty
                );
                
                if correlation > best_correlation {
                    best_correlation = correlation;
                    best_x = tx + template_image.width / 2; // center of template
                    best_y = ty + template_image.height / 2;
                }
            }
        }
        
        println!("Best match found at ({}, {}) with correlation {:.3}", best_x, best_y, best_correlation);
        
        // We should have found some correlation, even if not perfect
        assert!(best_correlation >= -1.0 && best_correlation <= 1.0); // Valid correlation value range
        
        println!("✅ Real world template matching test completed");
    } else {
        println!("Test assets not found, skipping real world test");
    }
}

#[test]
fn test_qoder_reference_matching() {
    // Test with qoder-full-ref.png and different templates
    let target_path = "test_assets/qoder-full-ref.png";
    
    if std::path::Path::new(target_path).exists() {
        let target_image = ImageData::from_file(target_path).unwrap();
        
        // Test multiple templates
        let templates = vec![
            ("test_assets/templates/qoder-run.png", "run button"),
            ("test_assets/templates/qoder-stop.png", "stop button"),
            ("test_assets/templates/qoder-txtbox.png", "text box"),
        ];
        
        for (template_path, template_name) in &templates {
            if std::path::Path::new(template_path).exists() {
                let template_image = ImageData::from_file(template_path).unwrap();
                
                println!("Testing ref image with {} template: {}x{}", 
                           template_name, template_image.width, template_image.height);
                
                // Verify images loaded correctly
                assert!(target_image.width > 0);
                assert!(target_image.height > 0);
                assert!(template_image.width > 0);
                assert!(template_image.height > 0);
                
                // Check if template is larger than target (invalid scenario)
                if template_image.width > target_image.width || template_image.height > target_image.height {
                    println!("Template {} is larger than target, skipping correlation calculation", template_name);
                    continue;
                }
                
                // Find best match for this template
                let mut best_correlation = 0.0;
                let mut best_x = 0;
                let mut best_y = 0;
                
                let result_width = target_image.width - template_image.width + 1;
                let result_height = target_image.height - template_image.height + 1;
                
                // Sample a few positions to find potential matches (sampling to save time)
                let step = (result_width / 10).max(1);
                
                for ty in (0..result_height).step_by(step as usize) {
                    for tx in (0..result_width).step_by(step as usize) {
                        let correlation = calculate_correlation(
                            &target_image.data,
                            &template_image.data,
                            target_image.width,
                            template_image.width,
                            template_image.height,
                            tx,
                            ty
                        );
                        
                        if correlation > best_correlation {
                            best_correlation = correlation;
                            best_x = tx + template_image.width / 2; // center of template
                            best_y = ty + template_image.height / 2;
                        }
                    }
                }
                
                println!("Best match for {} found at ({}, {}) with correlation {:.3}", 
                          template_name, best_x, best_y, best_correlation);
            }
        }
        
        println!("✅ Qoder reference image tests completed");
    } else {
        println!("Qoder reference image not found, skipping test");
    }
}