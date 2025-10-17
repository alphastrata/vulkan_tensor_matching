//! # Vulkan Tensor Matching - Real Image Workflow
//!
//! This example demonstrates how to use the Vulkan tensor matching library
//! with real images loaded from disk, showing what a "match" really means.
//!
//! ## Understanding Template Matching
//!
//! Template matching is a technique used to find areas in an image that
//! match a template image. A "match" consists of:
//!
//! 1. **Location** (x, y): The position where the template was found
//! 2. **Correlation Score**: How well the template matches (0.0 to 1.0)
//! 3. **Rotation Angle**: The rotation of the matched template (0° to 360°)
//! 4. **Confidence**: The reliability of the match
//!
//! Higher correlation scores indicate better matches. Scores above 0.8
//! are typically considered strong matches, while scores above 0.95
//! indicate very strong matches.
//!
//! ## Tensor-Based Matching Advantages
//!
//! Unlike traditional template matching which only works with
//! non-rotated templates, tensor-based matching can detect:
//!
//! - Templates at any rotation angle
//! - Sub-degree rotation precision
//! - Robust detection despite noise
//! - Invariant to lighting variations

use vulkan_tensor_matching::{ImageData, TestShape};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🖼️  Vulkan Tensorial Template Matching - Real Image Workflow");
    println!("{}", "=".repeat(70));
    
    // Load or create images for demonstration
    println!("📂 Loading images...");
    
    // For this demo, we'll create test images since we don't have real templates yet
    // In a real workflow, you would load these from disk:
    //
    // let target_image = ImageData::from_file("test.png")?;
    // let template_image = ImageData::from_file("template.png")?;
    
    let target_image = ImageData::create_test_template(256, TestShape::Square);
    let template_image = ImageData::create_test_template(64, TestShape::Square);
    
    println!("   Target image: {}x{} pixels", target_image.width, target_image.height);
    println!("   Template image: {}x{} pixels", template_image.width, template_image.height);
    
    // Demonstrate what template matching does
    println!("\n🔍 What is Template Matching?");
    println!("   Template matching finds regions in a target image that");
    println!("   resemble a template image. Each 'match' includes:");
    println!("   • Location (x,y): Position of the match");
    println!("   • Correlation: How well it matches (0.0 to 1.0)");
    println!("   • Rotation: Orientation of the match (0° to 360°)");
    println!("   • Confidence: Reliability of the detection");
    
    // Simulate template matching (in a real implementation, this would use Vulkan)
    println!("\n⚡ Simulating template matching...");
    println!("   Note: This demo shows the API - full Vulkan implementation");
    println!("         would provide GPU-accelerated tensor operations.");
    
    // In a real implementation, we would do:
    /*
    let matcher = VulkanTensorMatcher::new().await?;
    
    let matches = matcher.match_template(
        &target_image,
        &template_image,
        0.7,  // correlation threshold - only report matches above 0.7
        10,   // maximum number of matches to return
    ).await?;
    */
    
    // For demo purposes, let's create some fake matches to show the concept
    let fake_matches = vec![
        vulkan_tensor_matching::TemplateMatch {
            x: 128,
            y: 128,
            correlation: 0.92,
            rotation_angle: 0.0,
            confidence: 0.92,
        },
        vulkan_tensor_matching::TemplateMatch {
            x: 64,
            y: 192,
            correlation: 0.85,
            rotation_angle: 0.0,
            confidence: 0.85,
        },
        vulkan_tensor_matching::TemplateMatch {
            x: 192,
            y: 64,
            correlation: 0.78,
            rotation_angle: 0.0,
            confidence: 0.78,
        },
    ];
    
    // Display results
    println!("\n🎯 Matching Results:");
    if fake_matches.is_empty() {
        println!("   No matches found above threshold.");
    } else {
        println!("   Found {} potential matches:", fake_matches.len());
        println!("");
        println!("   {:>4} {:>4} {:>4} {:>12} {:>8} {:>10}", 
                 "X", "Y", "Idx", "Correlation", "Rotation", "Confidence");
        println!("   {}", "-".repeat(50));
        
        for (i, m) in fake_matches.iter().enumerate() {
            println!("   {:>4} {:>4} {:>4} {:>12.3} {:>8.1}° {:>10.3}",
                     m.x, m.y, i+1, m.correlation, 
                     m.rotation_angle.to_degrees(), m.confidence);
        }
    }
    
    // Explain what the matches mean
    println!("\n📘 Interpreting Results:");
    println!("   • High correlation (>0.8): Strong match");
    println!("   • Medium correlation (0.6-0.8): Possible match");
    println!("   • Low correlation (<0.6): Weak match");
    println!("   • Rotation: Template orientation in degrees");
    println!("   • Confidence: Algorithm's certainty");
    
    // Demonstrate real-world workflow
    println!("\n📋 Real-World Workflow:");
    println!("   1. Load target image (e.g., 'test.png')");
    println!("   2. Extract template from region of interest");
    println!("   3. Run tensorial template matching");
    println!("   4. Filter results by correlation threshold");
    println!("   5. Validate matches visually or programmatically");
    
    // Example of how you would load real images:
    println!("\n💾 Loading Real Images (Example Code):");
    println!("   // Load target image from disk");
    println!("   let target = ImageData::from_file(\"test.png\")?;");
    println!("   ");
    println!("   // Extract template from a region (e.g., 100x100 pixels starting at 50,50)");
    println!("   let template = ImageData::extract_region(&target, 50, 50, 100, 100)?;");
    println!("   ");
    println!("   // Perform matching");
    println!("   let matches = matcher.match_template(");
    println!("       &target, &template, 0.8, 20).await?;");
    println!("   ");
    println!("   // Process results");
    println!("   for (i, m) in matches.iter().enumerate() {{");
    println!("       println!(\"Match {{}}: ({{}}, {{}}) corr={{:.3}}\", i+1, m.x, m.y, m.correlation);");
    println!("   }}");
    
    println!("\n✨ Key Advantages of Tensorial Matching:");
    println!("   • Single-pass rotation-invariant detection");
    println!("   • Sub-degree rotation precision");
    println!("   • Robust to noise and lighting variations");
    println!("   • GPU acceleration with Vulkan compute shaders");
    println!("   • Optimal memory layout for tensor operations");
    
    println!("\n🎯 Try it yourself:");
    println!("   1. Place your target image as 'test.png'");
    println!("   2. Extract templates using image editors");
    println!("   3. Adjust correlation thresholds for your needs");
    println!("   4. Experiment with different template sizes");
    
    Ok(())
}