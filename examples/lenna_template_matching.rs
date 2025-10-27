//! Example demonstrating CPU-based template matching using imageproc
//! 
//! This implements the traditional rotation-sampling approach for comparison
//! with the tensorial template matching approach.

use vulkan_tensor_matching::{ImageData, image_data_to_rgb_image};
use vulkan_tensor_matching::image::annotate_image_with_matches;
use imageproc::template_matching::{match_template, MatchTemplateMethod};
use image::{GrayImage, RgbImage};
use std::time::Instant;

/// Rotate an image by a given angle using bilinear interpolation
fn rotate_image(image: &GrayImage, angle: f32) -> GrayImage {
    let (width, height) = image.dimensions();
    let center_x = width as f32 / 2.0;
    let center_y = height as f32 / 2.0;
    let cos_angle = angle.cos();
    let sin_angle = angle.sin();
    
    let mut rotated = GrayImage::new(width, height);
    
    for y in 0..height {
        for x in 0..width {
            // Translate to center
            let dx = x as f32 - center_x;
            let dy = y as f32 - center_y;
            
            // Apply inverse rotation
            let rotated_x = dx * cos_angle + dy * sin_angle + center_x;
            let rotated_y = -dx * sin_angle + dy * cos_angle + center_y;
            
            // Bilinear interpolation
            if rotated_x >= 0.0 && rotated_x < (width - 1) as f32
                && rotated_y >= 0.0 && rotated_y < (height - 1) as f32 {
                
                let x0 = rotated_x.floor() as u32;
                let y0 = rotated_y.floor() as u32;
                let x1 = x0 + 1;
                let y1 = y0 + 1;
                
                let fx = rotated_x - x0 as f32;
                let fy = rotated_y - y0 as f32;
                
                let i00 = image.get_pixel(x0, y0)[0] as f32;
                let i10 = image.get_pixel(x1, y0)[0] as f32;
                let i01 = image.get_pixel(x0, y1)[0] as f32;
                let i11 = image.get_pixel(x1, y1)[0] as f32;
                
                let i0 = i00 * (1.0 - fx) + i10 * fx;
                let i1 = i01 * (1.0 - fx) + i11 * fx;
                let interpolated = i0 * (1.0 - fy) + i1 * fy;
                
                rotated.put_pixel(x, y, image::Luma([interpolated as u8]));
            }
        }
    }
    
    rotated
}

/// Perform traditional rotation-sampling template matching
/// 
/// This implements the traditional approach where we sample rotations
/// and compute normalized cross-correlation for each rotation.
fn traditional_template_matching(
    target: &ImageData,
    template: &ImageData,
    num_rotations: usize,
    correlation_threshold: f32,
    max_matches: usize,
) -> Result<Vec<vulkan_tensor_matching::image::matcher::TemplateMatch>, Box<dyn std::error::Error>> {
    // Convert to GrayImage for imageproc
    let target_img = GrayImage::from_raw(
        target.width,
        target.height,
        target.data.iter().map(|&x| (x.clamp(0.0, 1.0) * 255.0) as u8).collect()
    ).ok_or("Failed to create target image")?;
    
    let template_img = GrayImage::from_raw(
        template.width,
        template.height,
        template.data.iter().map(|&x| (x.clamp(0.0, 1.0) * 255.0) as u8).collect()
    ).ok_or("Failed to create template image")?;
    
    let mut all_matches = Vec::new();
    let angle_step = 2.0 * std::f32::consts::PI / num_rotations as f32;
    
    // Sample rotations and match each one
    for i in 0..num_rotations {
        let angle = i as f32 * angle_step;
        let rotated_template = rotate_image(&template_img, angle);
        
        // Compute normalized cross-correlation
        let correlation_map = match_template(
            &target_img,
            &rotated_template,
            MatchTemplateMethod::SumOfSquaredErrorsNormalized
        );
        
        // Find local maxima above threshold
        let (out_width, out_height) = correlation_map.dimensions();
        for y in 0..out_height {
            for x in 0..out_width {
                let correlation = correlation_map.get_pixel(x, y)[0] as f32 / 255.0;
                if correlation >= correlation_threshold {
                    // Simple local maximum check (3x3 neighborhood)
                    let mut is_local_max = true;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 { continue; }
                            let check_x = x as i32 + dx;
                            let check_y = y as i32 + dy;
                            if check_x >= 0 && check_x < out_width as i32
                                && check_y >= 0 && check_y < out_height as i32 {
                                let neighbor_corr = correlation_map.get_pixel(check_x as u32, check_y as u32)[0] as f32 / 255.0;
                                if neighbor_corr > correlation {
                                    is_local_max = false;
                                    break;
                                }
                            }
                        }
                        if !is_local_max { break; }
                    }
                    
                    if is_local_max {
                        all_matches.push(vulkan_tensor_matching::image::matcher::TemplateMatch {
                            x,
                            y,
                            correlation,
                            rotation_angle: angle,
                            confidence: correlation,
                        });
                    }
                }
            }
        }
    }
    
    // Sort by correlation (descending) and limit to max_matches
    all_matches.sort_by(|a, b| b.correlation.partial_cmp(&a.correlation).unwrap());
    all_matches.truncate(max_matches);
    
    Ok(all_matches)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("CPU Template Matching Example (Traditional Approach)");
    println!("==================================================");
    println!("Implements traditional rotation-sampling template matching for comparison");
    
    // Load the target image (lenna.png) and template (test1.png)
    let target_path = "test_assets/lenna.png";
    let template_path = "test_assets/templates/test1.png";
    
    println!("\n1. Loading images...");
    let target_image = ImageData::from_file(target_path)?;
    let template_image = ImageData::from_file(template_path)?;
    
    println!("   Target image: {}x{}", target_image.width, target_image.height);
    println!("   Template image: {}x{}", template_image.width, template_image.height);
    
    // Perform traditional template matching with rotation sampling
    println!("\n2. Performing traditional template matching with rotation sampling...");
    let start_time = Instant::now();
    let matches = traditional_template_matching(
        &target_image,
        &template_image,
        36, // Sample 36 rotations (10° intervals)
        0.8, // correlation threshold
        10   // max matches
    )?;
    let elapsed_time = start_time.elapsed();
    
    println!("   ✅ Traditional template matching completed in {:.3}ms", elapsed_time.as_millis());
    println!("   Found {} matches", matches.len());
    
    // Display matches
    for (i, m) in matches.iter().enumerate() {
        println!("   Match {}: ({}, {}) correlation: {:.3}, rotation: {:.1}°", 
                i+1, m.x, m.y, m.correlation, m.rotation_angle.to_degrees());
    }
    
    // Annotate image with matches
    println!("\n3. Annotating image with matches...");
    let mut annotated_image: RgbImage = image_data_to_rgb_image(&target_image);
    annotate_image_with_matches(
        &mut annotated_image,
        &matches,
        template_image.width,
        template_image.height
    )?;
    
    // Save annotated image
    let output_path = "cpu_matches_annotated.png";
    annotated_image.save(output_path)?;
    println!("   Annotated image saved to: {}", output_path);
    
    println!("\n✅ CPU template matching demo completed successfully!");
    println!("\nComparison with tensorial approach:");
    println!("- Traditional approach: {} rotations sampled", 36);
    println!("- Time taken: {:.3}ms", elapsed_time.as_millis());
    println!("- Matches found: {}", matches.len());
    
    Ok(())
}