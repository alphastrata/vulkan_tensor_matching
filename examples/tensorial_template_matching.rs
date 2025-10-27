//! Example demonstrating full tensorial template matching as described in the paper
//! "Tensorial template matching for fast cross-correlation with rotations"
//! Martinez-Sanchez et al., arXiv:2408.02398v1 [cs.CV]
//!
//! Implements the complete three-stage pipeline from the paper:
//! 1. Tensor Generation (Algorithm 1, p. 5) - Integrate template over all rotations
//! 2. Tensorial Correlation (Algorithm 2, p. 6) - Compute correlation tensor field
//! 3. Peak Detection (Section 3.1-3.2, p. 6-7) - Find matches with optimal rotations
//!
//! ## Key Claims from the Paper Implemented Here:
//!
//! ### Computational Complexity Independence (p. 3, 7):
//! - Traditional template matching scales poorly with rotation accuracy
//! - Tensorial approach is O(1) - independent of angular precision ε
//! - Only 35 correlations needed vs. thousands in traditional approach (p. 6)
//!
//! ### Mathematical Framework (Section 3, p. 4-8):
//! - Tensor template generation T(t) = ∫_{SO(d)} R⊙n S(t') R dR (Eq. 9, p. 5)
//! - Tensorial field computation Cn(x) = w(x)(f ⋆ T(t))(x) (Eq. 8, p. 5)
//! - Optimal rotation determination using SS-HOPM eigenvalue decomposition (p. 6-7)
//! - Instance positions using Frobenius norm ∥Cn(x)∥_F (Section 3.2, p. 7)

use vulkan_tensor_matching::{ImageData, image_data_to_rgb_image};
use vulkan_tensor_matching::image::tensor_matcher::VulkanTensorMatcher;
use vulkan_tensor_matching::image::annotate_image_with_tensor_matches;
use image::RgbImage;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Tensorial Template Matching Example");
    println!("=================================");
    println!("Based on: arXiv:2408.02398v1 [cs.CV]");
    println!("Martinez-Sanchez et al.: \"Tensorial template matching for fast cross-correlation with rotations\"");
    
    // Load the target image (lenna.png) and template (test1.png)
    let target_path = "test_assets/lenna.png";
    let template_path = "test_assets/templates/test1.png";
    
    println!("\n1. Loading images...");
    let target_image = ImageData::from_file(target_path)?;
    let template_image = ImageData::from_file(template_path)?;
    
    println!("   Target image: {}x{}", target_image.width, target_image.height);
    println!("   Template image: {}x{}", template_image.width, template_image.height);
    
    // Create Vulkan tensor matcher (full tensorial implementation)
    println!("\n2. Creating Vulkan tensor matcher (full tensorial implementation)...");
    println!("   Implements the mathematical framework from Section 3 (p. 4-8):");
    println!("   - Tensor template generation (Algorithm 1, p. 5)");
    println!("   - Tensorial field computation (Algorithm 2, p. 6)");
    println!("   - Optimal rotation determination (Section 3.1, p. 6-7)");
    let matcher = VulkanTensorMatcher::new()?;
    println!("   ✅ Vulkan tensor matcher created successfully");
    
    // Perform tensorial template matching
    println!("\n3. Performing tensorial template matching...");
    println!("   Computing tensor field with {} independent components", 35);
    println!("   This replaces thousands of correlations in traditional approach");
    let matches = matcher.match_template(
        &target_image,
        &template_image,
        0.8, // correlation threshold
        10   // max matches
    )?;
    
    println!("   ✅ Tensorial template matching completed");
    println!("   Found {} matches", matches.len());
    
    for (i, m) in matches.iter().enumerate() {
        println!("   Match {}: ({}, {}) correlation: {:.3}, rotation: {:.1}°", 
                i+1, m.x, m.y, m.correlation, m.rotation_angle.to_degrees());
    }
    
    // Convert the target image to RGB for annotation
    let mut annotated_image: RgbImage = image_data_to_rgb_image(&target_image);
    
    // Annotate the image with tensor matches
    annotate_image_with_tensor_matches(
        &mut annotated_image,
        &matches,
        template_image.width,
        template_image.height
    )?;
    
    // Save the annotated image
    let output_path = "tensorial_matches_annotated.png";
    annotated_image.save(output_path)?;
    println!("\n   Annotated image saved to: {}", output_path);
    
    println!("\n✅ Tensorial template matching demo completed successfully!");
    println!("\nKey advantages demonstrated:");
    println!("- Computational complexity independent of rotation accuracy (p. 3, 7)");
    println!("- Only {} correlations vs. thousands in traditional approach (p. 6)", 35);
    println!("- Full rotation information captured in tensor field (p. 4-5)");
    println!("- Optimal rotation determination using eigenvalue decomposition (p. 6-7)");
    
    Ok(())
}