//! # Visualization Example for Template Matching Results
//!
//! This example demonstrates how to visualise template matching results
//! by drawing bounding boxes around detected matches.

use vulkan_tensor_matching::{ImageData, TemplateMatch, TestShape};

/// Draw matches on an image (conceptual - would use image crate in practice)
fn visualize_matches(
    target_image: &ImageData, 
    _template_image: &ImageData,
    matches: &[TemplateMatch]
) -> Result<(), Box<dyn std::error::Error>> {
    println!("Visualising {} matches on {}x{} image", 
             matches.len(), target_image.width, target_image.height);
    
    // In a real implementation, we would use the image crate to draw:
    /*
    // Load the target image
    let mut img = image::open("test.png")?;
    
    // Create a drawing context
    let mut imgbuf = img.to_rgb8();
    let font = Vec::from(include_bytes!("../assets/DejaVuSans.ttf") as &[u8]);
    let font = ab_glyph_rasterizer::FontRef::try_from_slice(&font)?;
    
    // Draw bounding boxes around matches
    for (i, m) in matches.iter().enumerate() {
        let colour = if m.correlation > 0.9 {
            image::Rgb([0, 255, 0]) // Green for strong matches
        } else if m.correlation > 0.8 {
            image::Rgb([255, 255, 0]) // Yellow for medium matches
        } else {
            image::Rgb([255, 0, 0]) // Red for weak matches
        };
        
        // Draw rectangle around match
        draw_hollow_rect_mut(&mut imgbuf, 
            Rect::at(m.x as i32 - template_image.width as i32 / 2,
                    m.y as i32 - template_image.height as i32 / 2)
                .of_size(template_image.width, template_image.height),
            colour);
        
        // Add label with correlation score
        draw_text_mut(&mut imgbuf, 
            image::Rgb([255, 255, 255]),
            m.x as i32 - template_image.width as i32 / 2,
            m.y as i32 - template_image.height as i32 / 2 - 15,
            font,
            &format!("{:.2}", m.correlation));
    }
    
    // Save result
    imgbuf.save("matches_visualised.png")?;
    */
    
    println!("Match Visualisation Data:");
    println!("   {}", "-".repeat(60));
    for (i, m) in matches.iter().enumerate() {
        let strength = if m.correlation > 0.9 {
            "STRONG"
        } else if m.correlation > 0.8 {
            "GOOD"
        } else {
            "WEAK"
        };
        
        println!("   Match {}: ({}, {}) | Corr: {:.3} | {}",
                 i + 1, m.x, m.y, m.correlation, strength);
    }
    println!("   {}", "-".repeat(60));
    
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Template Matching Visualisation Example");
    println!("{}", "=".repeat(50));
    
    // Create test images
    let target_image = ImageData::create_test_template(256, TestShape::Square);
    let template_image = ImageData::create_test_template(64, TestShape::Square);
    
    // Create sample matches to visualise
    let sample_matches = vec![
        TemplateMatch {
            x: 128,
            y: 128,
            correlation: 0.942,
            rotation_angle: 0.0,
            confidence: 0.942,
        },
        TemplateMatch {
            x: 64,
            y: 192,
            correlation: 0.876,
            rotation_angle: 15.5,
            confidence: 0.876,
        },
        TemplateMatch {
            x: 192,
            y: 64,
            correlation: 0.812,
            rotation_angle: -5.2,
            confidence: 0.812,
        },
        TemplateMatch {
            x: 200,
            y: 200,
            correlation: 0.734,
            rotation_angle: 45.0,
            confidence: 0.734,
        },
    ];
    
    println!("Sample Matches Generated");
    println!("   Target: {}x{} pixels", target_image.width, target_image.height);
    println!("   Template: {}x{} pixels", template_image.width, template_image.height);
    println!("   Matches found: {}", sample_matches.len());
    
    // Visualise the matches
    visualize_matches(&target_image, &template_image, &sample_matches)?;
    
    // Explain what visualisation shows
    println!("\nVisualisation Legend:");
    println!("   Green boxes: Strong matches (correlation > 0.9)");
    println!("   Yellow boxes: Good matches (correlation 0.8-0.9)");
    println!("   Red boxes: Weak matches (correlation 0.7-0.8)");
    println!("   Numbers: Correlation scores for each match");
    
    // Explain practical applications
    println!("\nPractical Applications:");
    println!("   • Quality control in manufacturing");
    println!("   • Object detection in surveillance");
    println!("   • Medical image analysis");
    println!("   • Satellite/aerial imagery processing");
    println!("   • Augmented reality object recognition");
    
    // Show how to interpret results
    println!("\nInterpreting Results:");
    println!("   1. Position (x,y): Location of template centre");
    println!("   2. Correlation: 1.0 = perfect match, 0.0 = no match");
    println!("   3. Rotation: Template orientation in degrees");
    println!("   4. Confidence: Algorithm's certainty in detection");
    
    // Explain filtering strategies
    println!("\nFiltering Strategies:");
    println!("   • High threshold (0.9+): Fewer false positives");
    println!("   • Medium threshold (0.8+): Balanced detection");
    println!("   • Low threshold (0.7+): More detections, more false positives");
    println!("   • Non-maximum suppression: Remove overlapping matches");
    
    println!("\nVisualisation Complete!");
    println!("   In a real implementation, this would save 'matches_visualised.png'");
    
    Ok(())
}