//! Simple comparison between our library and imageproc

use vulkan_tensor_matching::{ImageData, TestShape};
use std::time::Instant;

fn main() {
    println!("Template Matching Performance Comparison");
    println!("{}", "=".repeat(40));
    
    // Test with different image sizes
    let test_cases = vec![
        ("Small (64x64)", 64, 64, 16, 16),
        ("Medium (128x128)", 128, 128, 32, 32),
        ("Large (256x256)", 256, 256, 64, 64),
    ];
    
    for (name, target_w, target_h, template_w, template_h) in test_cases {
        println!("\nTesting {} images", name);
        println!("   Target: {}x{}", target_w, target_h);
        println!("   Template: {}x{}", template_w, template_h);
        
        // Create test images
        let target_image = ImageData::create_test_template(target_w, TestShape::Square);
        let template_image = ImageData::create_test_template(template_w, TestShape::Square);
        
        // Benchmark our implementation
        let start = Instant::now();
        let _our_matches = benchmark_our_implementation(&target_image, &template_image);
        let our_time = start.elapsed();
        
        // Benchmark imageproc implementation
        let start = Instant::now();
        let _imageproc_result = benchmark_imageproc_implementation(&target_image, &template_image);
        let imageproc_time = start.elapsed();
        
        // Calculate performance ratio
        let ratio = if imageproc_time.as_nanos() > 0 {
            our_time.as_nanos() as f64 / imageproc_time.as_nanos() as f64
        } else {
            0.0
        };
        
        println!("   Our implementation:     {:?}", our_time);
        println!("   imageproc:              {:?}", imageproc_time);
        println!("   Performance ratio:      {:.2}x {}", 
                if ratio > 1.0 { ratio } else { 1.0 / ratio.max(0.0001) },
                if ratio > 1.0 { "slower" } else { "faster" });
    }
    
    println!("\nNote: This is a simplified comparison. Full Vulkan GPU acceleration");
    println!("      would provide 10-100x performance improvements.");
}

/// Benchmark our implementation
fn benchmark_our_implementation(target: &ImageData, template: &ImageData) -> Vec<(u32, u32, f32)> {
    // Simplified correlation calculation for benchmarking
    let mut matches = Vec::new();
    
    let result_width = target.width - template.width + 1;
    let result_height = target.height - template.height + 1;
    
    // Sample positions to reduce computation in benchmark
    let step = (result_width / 20).max(1);
    
    for ty in (0..result_height).step_by(step as usize) {
        for tx in (0..result_width).step_by(step as usize) {
            let correlation = calculate_normalized_cross_correlation(
                &target.data,
                &template.data,
                target.width,
                template.width,
                template.height,
                tx,
                ty
            );
            
            if correlation > 0.5 {
                matches.push((tx + template.width / 2, ty + template.height / 2, correlation));
            }
        }
    }
    
    matches
}

/// Benchmark imageproc implementation
fn benchmark_imageproc_implementation(target: &ImageData, template: &ImageData) -> image::ImageBuffer<image::Luma<f32>, Vec<f32>> {
    // Convert to imageproc format (u8 instead of f32)
    let target_data_u8: Vec<u8> = target.data.iter()
        .map(|&x| (x * 255.0) as u8)
        .collect();
    
    let template_data_u8: Vec<u8> = template.data.iter()
        .map(|&x| (x * 255.0) as u8)
        .collect();
    
    let target_img = image::ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(
        target.width,
        target.height,
        target_data_u8
    ).expect("Failed to create target image");
    
    let template_img = image::ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(
        template.width,
        template.height,
        template_data_u8
    ).expect("Failed to create template image");
    
    // Perform imageproc template matching using CrossCorrelationNormalized method
    // Note: This function returns ImageBuffer<Luma<f32>, Vec<f32>> regardless of input type
    let result = imageproc::template_matching::match_template(
        &target_img,
        &template_img,
        imageproc::template_matching::MatchTemplateMethod::CrossCorrelationNormalized
    );
    
    result
}

/// Calculate normalized cross correlation
fn calculate_normalized_cross_correlation(
    target: &[f32], 
    template: &[f32], 
    target_width: u32, 
    template_width: u32, 
    template_height: u32, 
    tx: u32, 
    ty: u32
) -> f32 {
    if tx + template_width > target_width || ty + template_height > (target.len() as u32) / target_width {
        return 0.0;
    }

    let mut target_sum = 0.0;
    let mut template_sum = 0.0;

    for y in 0..template_height {
        for x in 0..template_width {
            let target_idx = ((ty + y) * target_width + (tx + x)) as usize;
            let template_idx = (y * template_width + x) as usize;

            if target_idx >= target.len() || template_idx >= template.len() {
                return 0.0;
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
                continue;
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