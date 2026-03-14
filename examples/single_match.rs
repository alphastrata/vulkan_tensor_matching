//! Single match example for Python proof pipeline
//! Usage: cargo run --release --example single_match -- <image_path> <tmpl_x> <tmpl_y>

use std::env;
use std::path::Path;
use std::time::Instant;

use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher};

const TEMPLATE_SIZE: u32 = 64;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("Usage: single_match <image_path> <tmpl_x> <tmpl_y>");
        std::process::exit(1);
    }

    let img_path = &args[1];
    let tmpl_x: u32 = args[2].parse().expect("Invalid tmpl_x");
    let tmpl_y: u32 = args[3].parse().expect("Invalid tmpl_y");

    // Load image
    let img = ImageData::from_file(Path::new(img_path)).expect("Failed to load image");

    // Extract template
    let template = img
        .extract_region(tmpl_x, tmpl_y, TEMPLATE_SIZE, TEMPLATE_SIZE)
        .expect("Failed to extract template");

    // Initialize matcher
    let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");

    // Run matching
    let start = Instant::now();
    let matches = matcher
        .match_template(&img, &template, 0.5, 1)
        .expect("Matching failed");
    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    // Output: x,y,correlation,duration_ms
    if let Some(m) = matches.first() {
        println!("{},{},{:.6},{:.2}", m.x, m.y, m.correlation, duration_ms);
    } else {
        eprintln!("No matches found");
        std::process::exit(1);
    }
}
