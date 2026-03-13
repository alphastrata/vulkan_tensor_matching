//! Comprehensive Proof Pipeline
//!
//! For ALL images in test_data/extensive/:
//! 1. Find distinctive location (high variance patch)
//! 2. Extract 64x64 template
//! 3. Verify with Vulkan TTM (Rust native)
//! 4. Compare with OpenCV NCC (if available via Python)
//! 5. Generate annotated proof images
//! 6. Generate comprehensive PROOF.md

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use image::{ImageBuffer, Rgb};
use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher};

const TEMPLATE_SIZE: u32 = 64;
const VERIFICATION_THRESHOLD: f32 = 10.0;
const MIN_VARIANCE: f32 = 0.01;

#[derive(Debug, Clone)]
struct MatchResult {
    x: u32,
    y: u32,
    correlation: f32,
    duration_ms: f64,
}

#[derive(Debug, Clone)]
struct TestCase {
    case_num: usize,
    image_name: String,
    image_path: String,
    template_path: String,
    tmpl_x: u32,
    tmpl_y: u32,
    image_width: u32,
    image_height: u32,
    
    // Rust Vulkan TTM results
    rust_match: Option<MatchResult>,
    rust_distance: f32,
    rust_verified: bool,
    
    // OpenCV results (if available)
    opencv_match: Option<MatchResult>,
    opencv_distance: f32,
    opencv_verified: bool,
    
    // Comparison
    position_match: bool,
    correlation_diff: f32,
}

fn find_best_location(img: &ImageData) -> Option<(u32, u32, f32)> {
    let mut best_loc = None;
    let mut best_var = 0.0f32;
    
    let margin = 50u32;
    let step = 32u32;
    
    for y in (margin..img.height.saturating_sub(TEMPLATE_SIZE + margin)).step_by(step as usize) {
        for x in (margin..img.width.saturating_sub(TEMPLATE_SIZE + margin)).step_by(step as usize) {
            let mut sum = 0.0f32;
            let mut sum2 = 0.0f32;
            let mut count = 0u32;
            
            for row in 0..TEMPLATE_SIZE {
                for col in 0..TEMPLATE_SIZE {
                    let px = x + col;
                    let py = y + row;
                    if py < img.height && px < img.width {
                        let idx = (py * img.width + px) as usize;
                        let val = img.data[idx];
                        sum += val;
                        sum2 += val * val;
                        count += 1;
                    }
                }
            }
            
            if count > 0 {
                let mean = sum / count as f32;
                let var = (sum2 / count as f32) - (mean * mean);
                
                if var > MIN_VARIANCE && var > best_var {
                    best_var = var;
                    best_loc = Some((x, y, var));
                }
            }
        }
    }
    
    best_loc
}

fn extract_patch(img: &ImageData, x: u32, y: u32, w: u32, h: u32) -> ImageData {
    let mut data = Vec::with_capacity((w * h) as usize);
    for row in 0..h {
        for col in 0..w {
            let px = x + col;
            let py = y + row;
            if py < img.height && px < img.width {
                let idx = (py * img.width + px) as usize;
                data.push(img.data[idx]);
            } else {
                data.push(0.0);
            }
        }
    }
    ImageData::new(data, w, h, 1)
}

fn run_vulkan_match(
    matcher: &VulkanTensorMatcher,
    img: &ImageData,
    template: &ImageData,
) -> Option<MatchResult> {
    let start = Instant::now();
    let matches = matcher.match_template(img, template, 0.5, 1).ok()?;
    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
    
    matches.first().map(|m| MatchResult {
        x: m.x,
        y: m.y,
        correlation: m.correlation,
        duration_ms,
    })
}

fn run_opencv_match(
    img: &ImageData,
    template: &ImageData,
) -> Option<MatchResult> {
    // Call Python script for OpenCV comparison
    use std::process::Command;
    
    // Save temp files
    let img_path = "/tmp/opencv_test_img.raw";
    let tmpl_path = "/tmp/opencv_test_tmpl.raw";
    
    // Write raw float data
    let mut img_file = File::create(img_path).ok()?;
    for &val in &img.data {
        img_file.write_all(&val.to_le_bytes()).ok()?;
    }
    
    let mut tmpl_file = File::create(tmpl_path).ok()?;
    for &val in &template.data {
        tmpl_file.write_all(&val.to_le_bytes()).ok()?;
    }
    
    // Run Python OpenCV script
    let output = Command::new("python3")
        .args([
            "tests/opencv_ncc_compare.py",
            img_path,
            tmpl_path,
            &img.width.to_string(),
            &img.height.to_string(),
            &template.width.to_string(),
            &template.height.to_string(),
        ])
        .output()
        .ok()?;
    
    if output.status.success() {
        let result = String::from_utf8_lossy(&output.stdout);
        let parts: Vec<&str> = result.trim().split(',').collect();
        if parts.len() >= 3 {
            let x = parts[0].parse::<u32>().ok()?;
            let y = parts[1].parse::<u32>().ok()?;
            let corr = parts[2].parse::<f32>().ok()?;
            
            return Some(MatchResult {
                x,
                y,
                correlation: corr,
                duration_ms: 0.0, // Not measured
            });
        }
    }
    
    None
}

fn create_annotated_image(
    img: &ImageData,
    tmpl_x: u32,
    tmpl_y: u32,
    rust_match: &Option<MatchResult>,
    opencv_match: &Option<MatchResult>,
) -> ImageBuffer<Rgb<u8>, Vec<u8>> {
    let mut out: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::new(img.width, img.height);
    
    // Draw grayscale image
    for (i, pixel) in out.pixels_mut().enumerate() {
        let gray = (img.data[i].clamp(0.0, 1.0) * 255.0) as u8;
        *pixel = Rgb([gray, gray, gray]);
    }
    
    // Draw template location (green box)
    draw_box(&mut out, tmpl_x, tmpl_y, TEMPLATE_SIZE, TEMPLATE_SIZE, [0, 255, 0]);
    
    // Draw Rust match (red cross)
    if let Some(m) = rust_match {
        draw_cross(&mut out, m.x, m.y, [255, 0, 0], 15);
    }
    
    // Draw OpenCV match (blue circle)
    if let Some(m) = opencv_match {
        draw_circle(&mut out, m.x, m.y, 10, [0, 0, 255]);
    }
    
    out
}

fn draw_box(img: &mut ImageBuffer<Rgb<u8>, Vec<u8>>, x: u32, y: u32, w: u32, h: u32, color: [u8; 3]) {
    let (iw, ih) = (img.width(), img.height());
    
    // Top and bottom edges
    for dx in 0..w {
        let px = x + dx;
        if px < iw {
            if y < ih { img.put_pixel(px, y, Rgb(color)); }
            if y + h - 1 < ih { img.put_pixel(px, y + h - 1, Rgb(color)); }
        }
    }
    
    // Left and right edges
    for dy in 0..h {
        let py = y + dy;
        if py < ih {
            if x < iw { img.put_pixel(x, py, Rgb(color)); }
            if x + w - 1 < iw { img.put_pixel(x + w - 1, py, Rgb(color)); }
        }
    }
}

fn draw_cross(img: &mut ImageBuffer<Rgb<u8>, Vec<u8>>, x: u32, y: u32, color: [u8; 3], size: u32) {
    let (iw, ih) = (img.width(), img.height());
    
    for i in 0..size {
        if x >= i && x + i < iw {
            if y < ih { img.put_pixel(x - i, y, Rgb(color)); }
            if y < ih { img.put_pixel(x + i, y, Rgb(color)); }
        }
        if y >= i && y + i < ih {
            if x < iw { img.put_pixel(x, y - i, Rgb(color)); }
            if x < iw { img.put_pixel(x, y + i, Rgb(color)); }
        }
    }
}

fn draw_circle(img: &mut ImageBuffer<Rgb<u8>, Vec<u8>>, cx: u32, cy: u32, r: u32, color: [u8; 3]) {
    let (iw, ih) = (img.width(), img.height());
    
    for dy in 0..=r {
        for dx in 0..=r {
            if dx * dx + dy * dy <= r * r {
                for (sx, sy) in [
                    (cx.wrapping_add(dx), cy.wrapping_add(dy)),
                    (cx.wrapping_sub(dx), cy.wrapping_add(dy)),
                    (cx.wrapping_add(dx), cy.wrapping_sub(dy)),
                    (cx.wrapping_sub(dx), cy.wrapping_sub(dy)),
                ] {
                    if sx < iw && sy < ih {
                        img.put_pixel(sx, sy, Rgb(color));
                    }
                }
            }
        }
    }
}

fn process_image(
    img_path: &Path,
    case_num: usize,
    matcher: &VulkanTensorMatcher,
    templates_dir: &Path,
    output_dir: &Path,
) -> Option<TestCase> {
    let image_name = img_path.file_name()?.to_str()?.to_string();
    println!("\n{:=>70}", "");
    println!("Case {}: {}", case_num, image_name);
    println!("{:=>70}", "");
    
    // Load image
    let img = ImageData::from_file(img_path.to_str()?).ok()?;
    println!("  Image: {}x{}", img.width, img.height);
    
    // Find best location
    let (tmpl_x, tmpl_y, var) = find_best_location(&img)?;
    println!("  Best location: ({}, {}) variance={:.4}", tmpl_x, tmpl_y, var);
    
    // Extract template
    let template = extract_patch(&img, tmpl_x, tmpl_y, TEMPLATE_SIZE, TEMPLATE_SIZE);
    
    // Save template
    let template_path = templates_dir.join(format!("gt_{:03}.png", case_num));
    save_grayscale_image(&template_path, &template.data, template.width, template.height);
    
    // Run Vulkan TTM
    let rust_match = run_vulkan_match(matcher, &img, &template);
    let rust_verified = if let Some(ref m) = rust_match {
        let expected_cx = tmpl_x as f32 + TEMPLATE_SIZE as f32 / 2.0;
        let expected_cy = tmpl_y as f32 + TEMPLATE_SIZE as f32 / 2.0;
        let dx = m.x as f32 - expected_cx;
        let dy = m.y as f32 - expected_cy;
        let dist = (dx * dx + dy * dy).sqrt();
        dist < VERIFICATION_THRESHOLD && m.correlation > 0.7
    } else {
        false
    };
    
    let rust_distance = if let Some(ref m) = rust_match {
        let expected_cx = tmpl_x as f32 + TEMPLATE_SIZE as f32 / 2.0;
        let expected_cy = tmpl_y as f32 + TEMPLATE_SIZE as f32 / 2.0;
        let dx = m.x as f32 - expected_cx;
        let dy = m.y as f32 - expected_cy;
        (dx * dx + dy * dy).sqrt()
    } else {
        f32::MAX
    };
    
    println!("  Rust TTM: {:?} dist={:.1}px verified={}", 
             rust_match.as_ref().map(|m| format!("({},{}) corr={:.3}", m.x, m.y, m.correlation)),
             rust_distance, rust_verified);
    
    // Run OpenCV comparison
    let opencv_match = run_opencv_match(&img, &template);
    let opencv_verified = if let Some(ref m) = opencv_match {
        let expected_cx = tmpl_x as f32 + TEMPLATE_SIZE as f32 / 2.0;
        let expected_cy = tmpl_y as f32 + TEMPLATE_SIZE as f32 / 2.0;
        let dx = m.x as f32 - expected_cx;
        let dy = m.y as f32 - expected_cy;
        let dist = (dx * dx + dy * dy).sqrt();
        dist < VERIFICATION_THRESHOLD && m.correlation > 0.7
    } else {
        false
    };
    
    let opencv_distance = if let Some(ref m) = opencv_match {
        let expected_cx = tmpl_x as f32 + TEMPLATE_SIZE as f32 / 2.0;
        let expected_cy = tmpl_y as f32 + TEMPLATE_SIZE as f32 / 2.0;
        let dx = m.x as f32 - expected_cx;
        let dy = m.y as f32 - expected_cy;
        (dx * dx + dy * dy).sqrt()
    } else {
        f32::MAX
    };
    
    println!("  OpenCV:   {:?} dist={:.1}px verified={}", 
             opencv_match.as_ref().map(|m| format!("({},{}) corr={:.3}", m.x, m.y, m.correlation)),
             opencv_distance, opencv_verified);
    
    // Position match between Rust and OpenCV
    let position_match = if let (Some(r), Some(o)) = (&rust_match, &opencv_match) {
        let dx = (r.x as i32 - o.x as i32).abs();
        let dy = (r.y as i32 - o.y as i32).abs();
        dx <= 2 && dy <= 2
    } else {
        false
    };
    
    let correlation_diff = if let (Some(r), Some(o)) = (&rust_match, &opencv_match) {
        (r.correlation - o.correlation).abs()
    } else {
        0.0
    };
    
    // Generate annotated proof image
    let annotated = create_annotated_image(&img, tmpl_x, tmpl_y, &rust_match, &opencv_match);
    let proof_path = output_dir.join(format!("case_{:03}_proof.png", case_num));
    annotated.save(&proof_path).ok()?;
    
    // Save template visualization
    let tmpl_path = output_dir.join(format!("case_{:03}_template.png", case_num));
    save_grayscale_image(&tmpl_path, &template.data, template.width, template.height);
    
    println!("  Position match: {} corr_diff={:.3}", position_match, correlation_diff);
    println!("  Saved: {:?}", proof_path);
    
    Some(TestCase {
        case_num,
        image_name,
        image_path: img_path.to_str()?.to_string(),
        template_path: template_path.to_str()?.to_string(),
        tmpl_x,
        tmpl_y,
        image_width: img.width,
        image_height: img.height,
        rust_match,
        rust_distance,
        rust_verified,
        opencv_match,
        opencv_distance,
        opencv_verified,
        position_match,
        correlation_diff,
    })
}

fn save_grayscale_image(path: &Path, data: &[f32], width: u32, height: u32) {
    let mut img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::new(width, height);
    for (i, val) in data.iter().enumerate() {
        let x = (i as u32) % width;
        let y = (i as u32) / width;
        let gray = (val.clamp(0.0, 1.0) * 255.0) as u8;
        img.put_pixel(x, y, Rgb([gray, gray, gray]));
    }
    img.save(path).expect("Failed to save image");
}

fn generate_proof_md(cases: &[TestCase], output_path: &Path) {
    let mut md = String::new();
    
    md.push_str("# Vulkan Tensorial Template Matching - Complete Proof\n\n");
    md.push_str("**Generated:** ");
    md.push_str(&chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string());
    md.push_str("\n\n");
    
    md.push_str("## Methodology\n\n");
    md.push_str("For each of the **");
    md.push_str(&cases.len().to_string());
    md.push_str("** images in the extensive dataset:\n\n");
    md.push_str("1. Find distinctive location (highest variance 64×64 patch)\n");
    md.push_str("2. Extract template from that location\n");
    md.push_str("3. **Verify** Rust Vulkan TTM finds it back (< 10px error, correlation > 0.7)\n");
    md.push_str("4. **Compare** with OpenCV NCC reference implementation\n");
    md.push_str("5. Generate annotated proof images\n\n");
    md.push_str("### Legend\n\n");
    md.push_str("- **Green box**: Template extraction location (ground truth)\n");
    md.push_str("- **Red cross**: Rust Vulkan TTM match\n");
    md.push_str("- **Blue circle**: OpenCV NCC match\n\n");
    
    // Summary table
    md.push_str("## Summary Results\n\n");
    md.push_str("| # | Image | Rust Corr | Rust Dist | OpenCV Corr | OpenCV Dist | Match | ΔCorr | Status |\n");
    md.push_str("|---|-------|-----------|-----------|-------------|-------------|-------|-------|--------|\n");
    
    let mut rust_success = 0;
    let mut opencv_success = 0;
    let mut position_matches = 0;
    let mut total_rust_corr = 0.0;
    let mut total_opencv_corr = 0.0;
    
    for case in cases {
        let rust_corr_str = case.rust_match.as_ref()
            .map(|m| format!("{:.3}", m.correlation)).unwrap_or_else(|| "N/A".to_string());
        let rust_dist_str = if case.rust_verified { 
            format!("{:.1}px", case.rust_distance) 
        } else { 
            format!("{:.1}px ✗", case.rust_distance)
        };
        let opencv_corr_str = case.opencv_match.as_ref()
            .map(|m| format!("{:.3}", m.correlation)).unwrap_or_else(|| "N/A".to_string());
        let opencv_dist_str = if case.opencv_verified {
            format!("{:.1}px", case.opencv_distance)
        } else if case.opencv_match.is_some() {
            format!("{:.1}px ✗", case.opencv_distance)
        } else {
            "N/A".to_string()
        };
        let match_str = if case.position_match { "✓" } else { "✗" };
        let status = if case.rust_verified {
            rust_success += 1;
            "✓"
        } else {
            "✗"
        };
        if case.opencv_verified { opencv_success += 1; }
        if case.position_match { position_matches += 1; }
        if let Some(ref m) = case.rust_match { total_rust_corr += m.correlation; }
        if let Some(ref m) = case.opencv_match { total_opencv_corr += m.correlation; }
        
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {:.3} | {} |\n",
            case.case_num,
            case.image_name.replace("source_", ""),
            rust_corr_str,
            rust_dist_str,
            opencv_corr_str,
            opencv_dist_str,
            match_str,
            case.correlation_diff,
            status
        ));
    }
    
    md.push_str("\n### Summary Statistics\n\n");
    md.push_str(&format!("- **Rust TTM Success**: {}/{} ({:.0}%)\n", 
                         rust_success, cases.len(), 
                         100.0 * rust_success as f32 / cases.len() as f32));
    md.push_str(&format!("- **OpenCV Success**: {}/{} ({:.0}%)\n", 
                         opencv_success, cases.len(),
                         100.0 * opencv_success as f32 / cases.len() as f32));
    md.push_str(&format!("- **Position Agreement**: {}/{} ({:.0}%)\n", 
                         position_matches, cases.len(),
                         100.0 * position_matches as f32 / cases.len() as f32));
    if rust_success > 0 {
        md.push_str(&format!("- **Avg Rust Correlation**: {:.3}\n", 
                             total_rust_corr / rust_success as f32));
    }
    if opencv_success > 0 {
        md.push_str(&format!("- **Avg OpenCV Correlation**: {:.3}\n", 
                             total_opencv_corr / opencv_success as f32));
    }
    
    // Individual case details
    md.push_str("\n---\n\n## Detailed Results\n\n");
    
    for case in cases {
        md.push_str(&format!("### Case {}: {}\n\n", case.case_num, case.image_name));
        
        md.push_str(&format!("**Ground Truth**: top-left=({}, {}), center=({}, {})\n\n", 
                             case.tmpl_x, case.tmpl_y,
                             case.tmpl_x + TEMPLATE_SIZE / 2,
                             case.tmpl_y + TEMPLATE_SIZE / 2));
        
        md.push_str("**Rust Vulkan TTM**:\n");
        if let Some(ref m) = case.rust_match {
            md.push_str(&format!("- Position: ({}, {})\n", m.x, m.y));
            md.push_str(&format!("- Correlation: {:.3}\n", m.correlation));
            md.push_str(&format!("- Distance from GT: {:.1}px\n", case.rust_distance));
            md.push_str(&format!("- Duration: {:.1}ms\n", m.duration_ms));
            md.push_str(&format!("- Status: {}\n", if case.rust_verified { "✓ VERIFIED" } else { "✗ FAILED" }));
        } else {
            md.push_str("- No match found\n");
        }
        md.push_str("\n");
        
        md.push_str("**OpenCV NCC**:\n");
        if let Some(ref m) = case.opencv_match {
            md.push_str(&format!("- Position: ({}, {})\n", m.x, m.y));
            md.push_str(&format!("- Correlation: {:.3}\n", m.correlation));
            md.push_str(&format!("- Distance from GT: {:.1}px\n", case.opencv_distance));
            md.push_str(&format!("- Status: {}\n", if case.opencv_verified { "✓ VERIFIED" } else { "✗ FAILED" }));
        } else {
            md.push_str("- Not available\n");
        }
        md.push_str("\n");
        
        md.push_str(&format!("**Comparison**:\n"));
        md.push_str(&format!("- Position match: {}\n", if case.position_match { "✓" } else { "✗" }));
        md.push_str(&format!("- Correlation difference: {:.3}\n", case.correlation_diff));
        md.push_str("\n");
        
        md.push_str(&format!("![Proof Image](proof_output/case_{:03}_proof.png)\n\n", case.case_num));
        md.push_str(&format!("![Template](proof_output/case_{:03}_template.png)\n\n", case.case_num));
        md.push_str("---\n\n");
    }
    
    fs::write(output_path, md).expect("Failed to write PROOF.md");
}

fn generate_answers_jsonl(cases: &[TestCase], output_path: &Path) {
    let mut file = File::create(output_path).expect("Failed to create answers.jsonl");
    
    for case in cases {
        let line = format!(
            r#"{{"image_path": "{}", "template_path": "{}", "expected_matches": [{{"x": {}, "y": {}, "w": {}, "h": {}, "angle": 0.0}}]}}"#,
            case.image_path.replace("test_data/", ""),
            case.template_path.replace("test_data/", ""),
            case.tmpl_x,
            case.tmpl_y,
            TEMPLATE_SIZE,
            TEMPLATE_SIZE
        );
        writeln!(file, "{}", line).ok();
    }
}

fn main() {
    println!("{:=<70}", "");
    println!("Full Proof Pipeline - Vulkan Tensorial Template Matching");
    println!("{:=<70}", "");
    
    // Paths
    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let test_data_dir = project_root.join("test_data");
    let extensive_dir = test_data_dir.join("extensive");
    let source_dir = extensive_dir.join("source_images");
    let templates_dir = test_data_dir.join("templates");
    let output_dir = test_data_dir.join("proof_output");
    
    fs::create_dir_all(&templates_dir).ok();
    fs::create_dir_all(&output_dir).ok();
    
    // Initialize matcher
    println!("\nInitializing Vulkan Tensor Matcher...");
    let matcher = VulkanTensorMatcher::new().expect("Failed to create VulkanTensorMatcher");
    
    // Get all source images
    let mut source_images: Vec<PathBuf> = fs::read_dir(&source_dir)
        .expect("Failed to read source directory")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|e| e == "png").unwrap_or(false))
        .collect();
    source_images.sort();
    
    println!("Processing {} images...", source_images.len());
    
    // Process each image
    let mut cases = Vec::new();
    for (idx, img_path) in source_images.iter().enumerate() {
        if let Some(case_result) = process_image(
            img_path,
            idx,
            &matcher,
            &templates_dir,
            &output_dir,
        ) {
            cases.push(case_result);
        }
    }
    
    // Generate outputs
    println!("\n{:=>70}", "");
    println!("Generating output files...");
    println!("{:=>70}", "");
    
    let proof_path = test_data_dir.join("PROOF.md");
    generate_proof_md(&cases, &proof_path);
    println!("  Generated: {:?}", proof_path);
    
    let answers_path = test_data_dir.join("answers.jsonl");
    generate_answers_jsonl(&cases, &answers_path);
    println!("  Generated: {:?}", answers_path);
    
    // Summary
    println!("\n{:=>70}", "");
    println!("SUMMARY");
    println!("{:=>70}", "");
    
    let rust_verified: usize = cases.iter().filter(|c| c.rust_verified).count();
    let opencv_verified: usize = cases.iter().filter(|c| c.opencv_verified).count();
    let position_matches: usize = cases.iter().filter(|c| c.position_match).count();
    
    println!("Processed: {} images", cases.len());
    println!("Rust TTM verified: {}/{} ({:.0}%)", rust_verified, cases.len(), 
             100.0 * rust_verified as f32 / cases.len() as f32);
    println!("OpenCV verified: {}/{} ({:.0}%)", opencv_verified, cases.len(),
             100.0 * opencv_verified as f32 / cases.len() as f32);
    println!("Position agreement: {}/{} ({:.0}%)", position_matches, cases.len(),
             100.0 * position_matches as f32 / cases.len() as f32);
    
    if rust_verified == cases.len() {
        println!("\n✓✓✓ ALL CASES VERIFIED ✓✓✓");
    } else {
        println!("\n⚠ {} cases failed verification", cases.len() - rust_verified);
    }
}
