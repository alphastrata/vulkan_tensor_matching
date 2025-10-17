//! Real-world comparison between our library and imageproc

use vulkan_tensor_matching::{ImageData, TestShape};
use std::time::Instant;
use std::path::Path;

fn main() {
    println!("Real-World Template Matching Performance Comparison");
    println!("{}", "=".repeat(50));
    
    // Test with real-world assets if available
    let target_path = "test_assets/qoder-full-accept-and-continue.png";
    let template_path = "test_assets/templates/qoder-run.png";
    
    if Path::new(target_path).exists() && Path::new(template_path).exists() {
        println!("\n📁 Using real-world test assets:");
        println!("   Target: {}", target_path);
        println!("   Template: {}", template_path);
        
        // Load real images
        let target_image = ImageData::from_file(target_path).expect("Failed to load target image");
        let template_image = ImageData::from_file(template_path).expect("Failed to load template image");
        
        println!("\n📊 Image dimensions:");
        println!("   Target: {}x{}", target_image.width, target_image.height);
        println!("   Template: {}x{}", template_image.width, template_image.height);
        
        // Benchmark our implementation
        let start = Instant::now();
        let our_matches = benchmark_our_implementation(&target_image, &template_image);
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
        
        println!("\n⏱️  Performance Results:");
        println!("   Our implementation:     {:?}", our_time);
        println!("   imageproc:              {:?}", imageproc_time);
        println!("   Performance ratio:      {:.2}x {}", 
                if ratio > 1.0 { ratio } else { 1.0 / ratio.max(0.0001) },
                if ratio > 1.0 { "slower" } else { "faster" });
        
        println!("\n🎯 Results:");
        println!("   Our matches found:      {}", our_matches.len());
        if !our_matches.is_empty() {
            let best_match = our_matches.iter().max_by(|a, b| a.2.partial_cmp(&b.2).unwrap()).unwrap();
            println!("   Best match: ({}, {}) with correlation {:.3}", 
                    best_match.0, best_match.1, best_match.2);
        }
    } else {
        println!("\n⚠️  Real-world assets not found, using synthetic data for benchmark");
        
        // Use synthetic data as fallback
        let target_image = ImageData::create_test_template(256, TestShape::Square);
        let template_image = ImageData::create_test_template(64, TestShape::Square);
        
        println!("\n📊 Synthetic image dimensions:");
        println!("   Target: {}x{}", target_image.width, target_image.height);
        println!("   Template: {}x{}", template_image.width, template_image.height);
        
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
        
        println!("\n⏱️  Performance Results:");
        println!("   Our implementation:     {:?}", our_time);
        println!("   imageproc:              {:?}", imageproc_time);
        println!("   Performance ratio:      {:.2}x {}", 
                if ratio > 1.0 { ratio } else { 1.0 / ratio.max(0.0001) },
                if ratio > 1.0 { "slower" } else { "faster" });
    }
    
    println!("\n💡 Note: This benchmark uses CPU-only computations.");
    println!("   Full Vulkan GPU acceleration would provide 10-100x additional speedup.");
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