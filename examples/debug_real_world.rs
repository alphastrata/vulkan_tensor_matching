//! Debug real-world performance differences

use vulkan_tensor_matching::ImageData;
use std::time::Instant;
use std::path::Path;

fn main() {
    let target_path = "test_assets/qoder-full-accept-and-continue.png";
    let template_path = "test_assets/templates/qoder-run.png";
    
    if Path::new(target_path).exists() && Path::new(template_path).exists() {
        println!("Loading real-world test assets:");
        println!("   Target: {}", target_path);
        println!("   Template: {}", template_path);
        
        // Load real images
        let target_image = ImageData::from_file(target_path).expect("Failed to load target image");
        let template_image = ImageData::from_file(template_path).expect("Failed to load template image");
        
        println!("Image dimensions:");
        println!("   Target: {}x{}", target_image.width, target_image.height);
        println!("   Template: {}x{}", template_image.width, template_image.height);
        
        // Calculate the output size
        let out_width = target_image.width - template_image.width + 1;
        let out_height = target_image.height - template_image.height + 1;
        println!("Result dimensions: {}x{} ({} total positions)", out_width, out_height, out_width * out_height);
        
        // Benchmark our implementation
        let start = Instant::now();
        let our_matches = benchmark_our_implementation(&target_image, &template_image);
        let our_time = start.elapsed();
        
        println!("\nOur implementation time: {:?}", our_time);
        println!("Matches found: {}", our_matches.len());
        
        // For the real comparison, let's run with a smaller sample set to avoid taking too long
        println!("\nRunning a sample comparison (first 100 positions)...");
        
        let start = Instant::now();
        
        // Sample a smaller subset for practical comparison
        let sample_matches = benchmark_our_implementation_sampled(&target_image, &template_image, 100);
        let our_sampled_time = start.elapsed();
        
        println!("Sampled implementation time: {:?}", our_sampled_time);
        println!("Sampled matches found: {}", sample_matches.len());
    }
}

/// Benchmark our implementation (full)
fn benchmark_our_implementation(target: &ImageData, template: &ImageData) -> Vec<(u32, u32, f32)> {
    let mut matches = Vec::new();
    
    let result_width = target.width - template.width + 1;
    let result_height = target.height - template.height + 1;
    
    // Sample positions to reduce computation (but do it efficiently for a true comparison)
    let step = 1; // For the real benchmark, let's do every position but optimise the algorithm
    
    for ty in (0..result_height).step_by(step) {
        for tx in (0..result_width).step_by(step) {
            let correlation = calculate_normalised_cross_correlation(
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

/// Benchmark with limited samples for practical comparison
fn benchmark_our_implementation_sampled(target: &ImageData, template: &ImageData, max_positions: usize) -> Vec<(u32, u32, f32)> {
    let mut matches = Vec::new();
    
    let result_width = target.width - template.width + 1;
    let result_height = target.height - template.height + 1;
    
    let total_positions = (result_width * result_height) as usize;
    let step = (total_positions / max_positions).max(1) as usize;
    
    let mut count = 0;
    for ty in (0..result_height).step_by(step) {
        for tx in (0..result_width).step_by(step) {
            if count >= max_positions {
                break;
            }
            
            let correlation = calculate_normalised_cross_correlation(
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
            
            count += 1;
        }
    }
    
    matches
}

/// Calculate normalised cross correlation
fn calculate_normalised_cross_correlation(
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