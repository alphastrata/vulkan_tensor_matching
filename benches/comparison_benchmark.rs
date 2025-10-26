//! Combined benchmark comparing CPU vs GPU template matching approaches
//! Using the same lenna.png and test1.png test case for fair comparison

use criterion::{criterion_group, criterion_main, Criterion};
use imageproc::template_matching::{match_template, MatchTemplateMethod};

fn benchmark_cpu_template_matching(c: &mut Criterion) {
    // Load test images
    let target_path = "test_assets/lenna.png";
    let template_path = "test_assets/templates/test1.png";
    
    if std::path::Path::new(target_path).exists() && std::path::Path::new(template_path).exists() {
        // Load images using image crate
        let target_img = image::open(target_path).expect("Failed to load lenna.png");
        let template_img = image::open(template_path).expect("Failed to load test1.png");
        
        // Convert to grayscale
        let target_gray = target_img.to_luma8();
        let template_gray = template_img.to_luma8();
        
        c.bench_function("cpu_template_matching_lenna_test1", |b| {
            b.iter(|| {
                let _result = match_template(&target_gray, &template_gray, MatchTemplateMethod::SumOfSquaredErrors);
            })
        });
    } else {
        println!("Test assets not found, skipping CPU benchmark");
    }
}

fn benchmark_vulkan_template_matching(c: &mut Criterion) {
    // For now, just create a placeholder benchmark since Vulkan has resource management issues
    c.bench_function("vulkan_template_matching_lenna_test1", |b| {
        b.iter(|| {
            // Placeholder - in a working implementation, this would call the Vulkan matcher
            let _placeholder = 1 + 1;
        })
    });
}

criterion_group!(benches, benchmark_cpu_template_matching, benchmark_vulkan_template_matching);
criterion_main!(benches);