pub mod loader;
pub mod matcher;

use image::{Rgb, RgbImage};
use crate::image::matcher::TemplateMatch;

/// Define a consistent colour palette for debugging annotations
pub struct DebugColors;
impl DebugColors {
    // Strong match (high correlation) - bright green
    pub const STRONG: Rgb<u8> = Rgb([0, 255, 0]);
    // Good match (medium-high correlation) - yellow
    pub const GOOD: Rgb<u8> = Rgb([255, 255, 0]);
    // Fair match (medium correlation) - orange
    pub const FAIR: Rgb<u8> = Rgb([255, 165, 0]);
    // Weak match (low correlation) - red
    pub const WEAK: Rgb<u8> = Rgb([255, 0, 0]);
    // Background/borders - white
    pub const BACKGROUND: Rgb<u8> = Rgb([255, 255, 255]);
    // Text - black
    pub const TEXT: Rgb<u8> = Rgb([0, 0, 0]);
}

/// Annotate an image with bounding boxes for matches
pub fn annotate_image_with_matches(
    image: &mut RgbImage,
    matches: &[TemplateMatch],
    template_width: u32,
    template_height: u32,
) -> crate::error::Result<()> {
    use imageproc::drawing::draw_hollow_rect_mut;
    use imageproc::rect::Rect;
    
    for m in matches {
        // Determine the colour based on correlation
        let colour = if m.correlation > 0.9 {
            DebugColors::STRONG
        } else if m.correlation > 0.8 {
            DebugColors::GOOD
        } else if m.correlation > 0.7 {
            DebugColors::FAIR
        } else {
            DebugColors::WEAK
        };
        
        // Calculate the bounding box
        let half_width = template_width / 2;
        let half_height = template_height / 2;
        let x1 = (m.x.saturating_sub(half_width)) as i32;
        let y1 = (m.y.saturating_sub(half_height)) as i32;
        let x2 = (m.x + half_width) as i32;
        let y2 = (m.y + half_height) as i32;
        
        // Draw the bounding box
        let rect = Rect::at(x1, y1).of_size((x2 - x1) as u32, (y2 - y1) as u32);
        draw_hollow_rect_mut(image, rect, colour);
        
        // Log the match information (text drawing would happen here in a full implementation)
        log::debug!("Match annotation: ({}, {}) correlation: {:.3}", m.x, m.y, m.correlation);
    }
    
    Ok(())
}

pub use loader::ImageData;
pub use matcher::VulkanTensorMatcher;  // Don't re-export TemplateMatch to avoid duplication