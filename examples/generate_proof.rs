//! Generate proof images showing template matches

use image::{ImageBuffer, Rgb};
use imageproc::drawing::{draw_text_mut, draw_cross_mut};
use ab_glyph::{FontRef, PxScale};
use std::path::Path;
use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher, TemplateMatch};

fn main() {
    println!("============================================================");
    println!("Vulkan Template Matching - Visual Proof");
    println!("============================================================\n");

    // Create output directory
    let output_dir = Path::new("test_data/proof_images");
    std::fs::create_dir_all(output_dir).expect("Failed to create output directory");

    // Test 1: Lenna
    println!("[1/6] Processing Lenna...");
    process_lenna(output_dir);

    // Test 2-6: Extensive test suite (first 5)
    println!("\n[2/6] Processing extensive test suite...");
    process_extensive_suite(output_dir);

    println!("\n============================================================");
    println!("Proof images saved to: {:?}", output_dir);
    println!("View: open test_data/proof_images/PROOF.md in a browser");
    println!("============================================================");
}

fn process_lenna(output_dir: &Path) {
    let img_path = "test_data/lenna.png";
    let tmpl_path = "test_data/templates/test1.png";

    let img = ImageData::from_file(img_path).expect("Failed to load Lenna");
    let tmpl = ImageData::from_file(tmpl_path).expect("Failed to load template");

    let matcher = VulkanTensorMatcher::new().expect("Failed to create matcher");
    let matches = matcher.match_template(&img, &tmpl, 0.5, 10)
        .expect("Matching failed");

    println!("  Found {} matches (threshold=0.5)", matches.len());
    
    // Ground truth from Rust test
    let gt_x = 45u32;
    let gt_y = 96u32;

    // Create annotated image
    let mut rgb_img = image_data_to_rgb(&img);
    
    // Draw ground truth (purple)
    draw_ground_truth(&mut rgb_img, gt_x, gt_y, 0.0);
    
    // Draw detected matches (green)
    for (i, m) in matches.iter().take(5).enumerate() {
        let dist = ((m.x as i32 - gt_x as i32).pow(2) + (m.y as i32 - gt_y as i32).pow(2)) as f64;
        let dist = dist.sqrt();
        let status = if dist < 5.0 { "✓" } else { "✗" };
        
        draw_detected_match(&mut rgb_img, m, i, status);
    }

    // Save
    let output_path = output_dir.join(format!("proof_{:0>2}_lenna.png", 1));
    rgb_img.save(&output_path).expect("Failed to save");
    println!("  Saved: {:?}", output_path);

    // Print summary
    println!("  Ground Truth: ({}, {})", gt_x, gt_y);
    for (i, m) in matches.iter().take(3).enumerate() {
        let dist = ((m.x as i32 - gt_x as i32).pow(2) + (m.y as i32 - gt_y as i32).pow(2)) as f64;
        let dist = dist.sqrt();
        let status = if dist < 5.0 { "✓ EXACT" } else { "" };
        println!("    Match {}: ({}, {}) corr={:.4} dist={:.1}px {}", 
                 i+1, m.x, m.y, m.correlation, dist, status);
    }

    // Generate markdown
    let mut md = String::new();
    md.push_str("# Vulkan Template Matching - Visual Proof\n\n");
    md.push_str("## Lenna Template Matching\n\n");
    md.push_str("**Ground Truth**: (45, 96)\n\n");
    md.push_str("![Lenna Matches](proof_01_lenna.png)\n\n");
    md.push_str("### Results\n\n");
    md.push_str("| Match | Position | Correlation | Distance from GT |\n");
    md.push_str("|-------|----------|-------------|------------------|\n");
    for (i, m) in matches.iter().take(5).enumerate() {
        let dist = ((m.x as i32 - gt_x as i32).pow(2) + (m.y as i32 - gt_y as i32).pow(2)) as f64;
        let dist = dist.sqrt();
        let status = if dist < 5.0 { "✓" } else { "" };
        md.push_str(&format!("| #{} | ({}, {}) | {:.4} | {:.1}px {} |\n", 
                            i+1, m.x, m.y, m.correlation, dist, status));
    }
    
    std::fs::write(output_dir.join("PROOF.md"), md).expect("Failed to write PROOF.md");
}

fn process_extensive_suite(output_dir: &Path) {
    // Read answers.jsonl
    let answers_path = "test_data/extensive/answers.jsonl";
    let content = std::fs::read_to_string(answers_path).expect("Failed to read answers.jsonl");
    
    let mut count = 0;
    for (i, line) in content.lines().enumerate() {
        if count >= 5 { break; }
        
        let entry: serde_json::Value = serde_json::from_str(line).expect("Failed to parse JSON");
        let img_rel = entry["image_path"].as_str().unwrap();
        let gt = &entry["expected_matches"][0];
        let gt_x = gt["x"].as_u64().unwrap() as u32;
        let gt_y = gt["y"].as_u64().unwrap() as u32;
        let angle = gt["angle"].as_f64().unwrap_or(0.0);

        let img_path = Path::new("test_data").join(img_rel);
        if !img_path.exists() { continue; }

        println!("  [{}] {} -> GT: ({}, {}) @ {:.1}°", 
                 i+1, img_rel, gt_x, gt_y, angle);

        // Load and annotate
        let img = image::open(&img_path).expect("Failed to load image").to_rgb8();
        let mut rgb_img = img;
        
        draw_ground_truth(&mut rgb_img, gt_x, gt_y, angle);
        
        // Note: Can't run tensor matcher here (it's broken), so just show GT
        let text = format!("GT @ {:.1}° (tensor WIP)", angle);
        let font_data = include_bytes!("../src/DejaVuSans.ttf");
        let font = FontRef::try_from_slice(font_data).unwrap();
        draw_text_mut(&mut rgb_img, Rgb([128, 0, 128]), gt_x as i32 + 15, gt_y as i32 - 15, 
                     PxScale::from(16.0), &font, &text);

        let stem = Path::new(img_rel).file_stem().unwrap().to_str().unwrap();
        let output_path = output_dir.join(format!("proof_{:0>2}_{}.png", i+2, stem));
        rgb_img.save(&output_path).expect("Failed to save");
        println!("      Saved: {:?}", output_path);

        count += 1;
    }
}

fn image_data_to_rgb(img: &ImageData) -> ImageBuffer<Rgb<u8>, Vec<u8>> {
    let mut rgb = ImageBuffer::new(img.width, img.height);
    for y in 0..img.height {
        for x in 0..img.width {
            let val = (img.data[(y * img.width + x) as usize] * 255.0).clamp(0.0, 255.0) as u8;
            rgb.put_pixel(x, y, Rgb([val, val, val]));
        }
    }
    rgb
}

fn draw_ground_truth<I>(img: &mut I, x: u32, y: u32, _angle: f64)
where
    I: image::GenericImage<Pixel = Rgb<u8>>,
{
    let radius = 8u32;
    
    // Purple circle
    imageproc::drawing::draw_hollow_rect_mut(
        img,
        imageproc::rect::Rect::at(x as i32 - radius as i32, y as i32 - radius as i32)
            .of_size(radius * 2, radius * 2),
        Rgb([128, 0, 128]),
    );
    
    // Purple cross
    draw_cross_mut(img, Rgb([128, 0, 128]), x as i32, y as i32);
}

fn draw_detected_match<I>(img: &mut I, m: &TemplateMatch, idx: usize, status: &str)
where
    I: image::GenericImage<Pixel = Rgb<u8>>,
{
    let radius = 8u32;
    
    // Green circle (brighter for higher correlation)
    let g = (200.0 + 55.0 * m.correlation) as u8;
    let color = Rgb([50, g, 100]);
    
    imageproc::drawing::draw_hollow_rect_mut(
        img,
        imageproc::rect::Rect::at(m.x as i32 - radius as i32, m.y as i32 - radius as i32)
            .of_size(radius * 2, radius * 2),
        color,
    );
    
    // Label
    let font_data = include_bytes!("../src/DejaVuSans.ttf");
    let font = FontRef::try_from_slice(font_data).unwrap();
    let text = format!("#{}: {:.2} {}", idx + 1, m.correlation, status);
    draw_text_mut(img, color, m.x as i32 + 15, m.y as i32 + 15, 
                 PxScale::from(14.0), &font, &text);
}
