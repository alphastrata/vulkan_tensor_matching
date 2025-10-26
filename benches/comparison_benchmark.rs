use criterion::{Criterion, criterion_group, criterion_main};
use vulkan_tensor_matching::{ImageData, MatchTemplateMethod};

/// Ultra-simple benchmark: Vulkan tensor vs imageproc on real assets
fn bench_simple_comparison(c: &mut Criterion) {
    // Load the exact files we want to test
    let target_image = ImageData::from_file("test_assets/lenna.png").unwrap();
    let template_image = ImageData::from_file("test_assets/templates/test1.png").unwrap();

    // Benchmark our Vulkan tensor implementation
    c.bench_function("vulkan_tensor_matching", |b| {
        b.iter(|| {
            target_image.match_template(
                &template_image,
                MatchTemplateMethod::CrossCorrelationNormalised,
            )
        })
    });

    // Benchmark imageproc implementation
    c.bench_function("imageproc_template_matching", |b| {
        b.iter(|| benchmark_imageproc(&target_image, &template_image))
    });
}

/// Simple imageproc benchmark
fn benchmark_imageproc(
    target: &ImageData,
    template: &ImageData,
) -> image::ImageBuffer<image::Luma<f32>, Vec<f32>> {
    // Convert to u8 format for imageproc
    let target_u8: Vec<u8> = target.data.iter().map(|&x| (x * 255.0) as u8).collect();
    let template_u8: Vec<u8> = template.data.iter().map(|&x| (x * 255.0) as u8).collect();

    let target_img = image::ImageBuffer::from_raw(target.width, target.height, target_u8).unwrap();
    let template_img =
        image::ImageBuffer::from_raw(template.width, template.height, template_u8).unwrap();

    // Run imageproc template matching
    imageproc::template_matching::match_template(
        &target_img,
        &template_img,
        imageproc::template_matching::MatchTemplateMethod::CrossCorrelationNormalized,
    )
}

criterion_group!(benches, bench_simple_comparison);
criterion_main!(benches);
