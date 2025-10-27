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
use vulkan_tensor_matching::image::{annotate_image_with_tensor_matches, save_debug_output};
use image::RgbImage;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load the target image (lenna.png) and template (test1.png)
    let target_path = "test_assets/lenna.png";
    let template_path = "test_assets/templates/test1.png";
    
    let target_image = ImageData::from_file(target_path)?;
    let template_image = ImageData::from_file(template_path)?;
    
    // Create Vulkan tensor matcher (full tensorial implementation)
    let matcher = VulkanTensorMatcher::new()?;
    
    // Perform tensorial template matching
    let start_time = Instant::now();
    let matches = matcher.match_template(
        &target_image,
        &template_image,
        0.8, // correlation threshold
        10   // max matches
    )?;
    let elapsed_time = start_time.elapsed();
    
    // Convert the target image to RGB for annotation
    let mut annotated_image: RgbImage = image_data_to_rgb_image(&target_image);
    
    // Annotate the image with tensor matches
    annotate_image_with_tensor_matches(
        &mut annotated_image,
        &matches,
        template_image.width,
        template_image.height
    )?;
    
    // Save the annotated image with debug output
    let output_path = "tensorial_matches_annotated.png";
    
    save_debug_output(
        &annotated_image,
        output_path,
        matches.len(),
        elapsed_time,
        "Tensorial Template Matching (Full Implementation)",
        None  // Use default config
    )?;
    
    Ok(())
}