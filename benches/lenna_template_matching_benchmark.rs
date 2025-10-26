use criterion::{criterion_group, criterion_main, Criterion};
use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher};

fn benchmark_lenna_template_matching(c: &mut Criterion) {
    // Load test images
    let target_path = "test_assets/lenna.png";
    let template_path = "test_assets/templates/test1.png";
    
    if std::path::Path::new(target_path).exists() && std::path::Path::new(template_path).exists() {
        let target_image = ImageData::from_file(target_path).expect("Failed to load lenna.png");
        let template_image = ImageData::from_file(template_path).expect("Failed to load test1.png");
        
        // Create Vulkan tensor matcher
        let matcher = VulkanTensorMatcher::new().expect("Failed to create VulkanTensorMatcher");
        
        c.bench_function("lenna_template_matching_test1", |b| {
            b.iter(|| {
                let _matches = matcher.match_template(
                    &target_image,
                    &template_image,
                    0.8, // correlation threshold
                    10   // max matches
                ).expect("Template matching failed");
            })
        });
        
        // Test with test2.png as well
        let template2_path = "test_assets/templates/test2.png";
        if std::path::Path::new(template2_path).exists() {
            let template2_image = ImageData::from_file(template2_path).expect("Failed to load test2.png");
            
            c.bench_function("lenna_template_matching_test2", |b| {
                b.iter(|| {
                    let _matches = matcher.match_template(
                        &target_image,
                        &template2_image,
                        0.8, // correlation threshold
                        10   // max matches
                    ).expect("Template matching failed");
                })
            });
        }
    } else {
        println!("Test assets not found, skipping benchmark");
    }
}

criterion_group!(benches, benchmark_lenna_template_matching);
criterion_main!(benches);