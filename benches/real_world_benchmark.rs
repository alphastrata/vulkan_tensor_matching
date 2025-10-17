use criterion::{criterion_group, criterion_main, Criterion};
use vulkan_tensor_matching::ImageData;
use std::path::Path;

/// Benchmark using real-world test assets
fn bench_real_world_template_matching(c: &mut Criterion) {
    let target_path = "test_assets/qoder-full-accept-and-continue.png";
    let template_path = "test_assets/templates/qoder-run.png";
    
    if Path::new(target_path).exists() && Path::new(template_path).exists() {
        // Load real images
        let target_image = ImageData::from_file(target_path).expect("Failed to load target image");
        let template_image = ImageData::from_file(template_path).expect("Failed to load template image");
        
        println!("📊 Real-world benchmark:");
        println!("   Target: {}x{} ({})", target_image.width, target_image.height, target_path);
        println!("   Template: {}x{} ({})", template_image.width, template_image.height, template_path);
        
        c.bench_function("real_world_our_library", |b| {
            b.iter(|| {
                // Perform our correlation calculation across the image
                calculate_correlations(&target_image, &template_image, 0.5, 5)
            })
        });
        
        // Also benchmark with other template
        let template_path2 = "test_assets/templates/qoder-stop.png";
        if Path::new(template_path2).exists() {
            let template_image2 = ImageData::from_file(template_path2).expect("Failed to load template image 2");
            c.bench_function("real_world_our_library_qoder_stop", |b| {
                b.iter(|| {
                    calculate_correlations(&target_image, &template_image2, 0.5, 5)
                })
            });
        }
    } else {
        // Fallback to synthetic data if real assets don't exist
        eprintln!("⚠️  Real-world test assets not found, using synthetic data");
        let target_image = ImageData::create_test_template(128, vulkan_tensor_matching::TestShape::Square);
        let template_image = ImageData::create_test_template(32, vulkan_tensor_matching::TestShape::Square);
        
        c.bench_function("synthetic_our_library", |b| {
            b.iter(|| {
                calculate_correlations(&target_image, &template_image, 0.5, 5)
            })
        });
    }
}

/// Calculate correlations using our method
fn calculate_correlations(
    target: &ImageData, 
    template: &ImageData, 
    threshold: f32, 
    max_matches: usize
) -> Vec<(u32, u32, f32)> {
    let mut matches = Vec::new();
    
    let result_width = target.width - template.width + 1;
    let result_height = target.height - template.height + 1;
    
    // Sample positions to avoid excessive computation in benchmark
    // For real-world benchmarks, we'll be more selective
    let step = if result_width > 50 || result_height > 50 {
        (result_width / 20).max(1) // Check 1 in every 20th position for larger images
    } else {
        1 // Check every position for smaller images
    };
    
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
            
            if correlation >= threshold {
                matches.push((tx + template.width / 2, ty + template.height / 2, correlation));
            }
        }
    }
    
    // Sort by correlation and take top matches
    matches.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
    matches.truncate(max_matches);
    
    matches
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

criterion_group!(benches, bench_real_world_template_matching);
criterion_main!(benches);