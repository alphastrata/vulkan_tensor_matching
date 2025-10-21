use criterion::{criterion_group, criterion_main, Criterion};
use vulkan_tensor_matching::ImageData;
use std::path::Path;

/// Benchmark our template matching implementation with real-world assets
fn bench_our_template_matching(c: &mut Criterion) {
    // Define real-world test pairs
    let test_pairs = vec![
        ("qoder-full-accept-and-continue", "qoder-run"),
        ("qoder-full-accept-and-continue", "qoder-stop"),
        ("qoder-full-accept-and-continue", "qoder-txtbox"),
        ("qoder-full-ref", "qoder-run"),
    ];

    for (target_name, template_name) in test_pairs {
        let target_path = format!("test_assets/{}.png", target_name);
        let template_path = format!("test_assets/templates/{}.png", template_name);

        // Only run if both files exist
        if Path::new(&target_path).exists() && Path::new(&template_path).exists() {
            // Create a unique benchmark name
            let bench_name = format!("real_world_{}_with_{}", target_name, template_name);
            
            // Load images and create benchmark
            let target_path_clone = target_path.clone();
            let template_path_clone = template_path.clone();
            
            c.bench_function(&bench_name, |b| {
                b.iter(|| {
                    // Load images inside the loop (in real usage, these would be loaded once)
                    let target_image = ImageData::from_file(&target_path_clone).unwrap();
                    let template_image = ImageData::from_file(&template_path_clone).unwrap();
                    
                    // Perform our correlation calculation
                    calculate_correlations(&target_image, &template_image, 0.5, 5)
                })
            });
        }
    }
    
    // Also include synthetic benchmarks for comparison
    c.bench_function("synthetic_32x32", |b| {
        b.iter(|| {
            let target_image = vulkan_tensor_matching::ImageData::create_test_template(128, vulkan_tensor_matching::TestShape::Square);
            let template_image = vulkan_tensor_matching::ImageData::create_test_template(32, vulkan_tensor_matching::TestShape::Square);
            
            // Perform our correlation calculation
            calculate_correlations(&target_image, &template_image, 0.5, 5)
        })
    });
    
    c.bench_function("synthetic_64x64", |b| {
        b.iter(|| {
            let target_image = vulkan_tensor_matching::ImageData::create_test_template(256, vulkan_tensor_matching::TestShape::Circle);
            let template_image = vulkan_tensor_matching::ImageData::create_test_template(64, vulkan_tensor_matching::TestShape::Circle);
            
            calculate_correlations(&target_image, &template_image, 0.5, 5)
        })
    });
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
    let step = (result_width / 10).max(1);
    
    for ty in (0..result_height).step_by(step as usize) {
        for tx in (0..result_width).step_by(step as usize) {
            let correlation = calculate_normalised_cross_correlation(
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

criterion_group!(benches, bench_our_template_matching);
criterion_main!(benches);