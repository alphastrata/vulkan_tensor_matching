pub mod fft;
pub mod loader;
pub mod matcher;
pub mod tensor_matcher;

use crate::image::tensor_matcher::TensorTemplateMatch;
use ab_glyph::{FontRef, PxScale};
use image::{Rgb, RgbImage};
use imageproc::drawing::{draw_hollow_rect_mut, draw_text_mut};
use imageproc::rect::Rect;

/// Annotates an image with bounding boxes around detected matches
pub fn annotate_image_with_matches(
    image: &ImageData,
    matches: &[TensorTemplateMatch],
    template_width: u32,
    template_height: u32,
) -> RgbImage {
    let mut rgb_image = image_data_to_rgb_image(image);

    // Default font
    let font_data = include_bytes!("../DejaVuSans.ttf");
    let font = FontRef::try_from_slice(font_data).unwrap();
    let scale = PxScale::from(14.0);

    for (i, match_result) in matches.iter().enumerate() {
        let x = match_result.x as i32 - (template_width / 2) as i32;
        let y = match_result.y as i32 - (template_height / 2) as i32;

        let rect = Rect::at(x, y).of_size(template_width, template_height);
        let color = Rgb([255, 0, 0]); // Red box

        draw_hollow_rect_mut(&mut rgb_image, rect, color);

        // Draw correlation and rotation if significant
        let text = if match_result.rotation_angle.abs() > 0.01 {
            format!(
                "#{}: {:.2} @ {:.1}°",
                i + 1,
                match_result.correlation,
                match_result.rotation_angle
            )
        } else {
            format!("#{}: {:.2}", i + 1, match_result.correlation)
        };

        draw_text_mut(
            &mut rgb_image,
            color,
            x,
            (y - 15).max(0),
            scale,
            &font,
            &text,
        );
    }

    rgb_image
}

/// Converts ImageData to an image::RgbImage for display or saving
pub fn image_data_to_rgb_image(image: &ImageData) -> RgbImage {
    let mut rgb_image = RgbImage::new(image.width, image.height);

    for y in 0..image.height {
        for x in 0..image.width {
            let val = image.data[(y * image.width + x) as usize];
            let gray_value = (val * 255.0).clamp(0.0, 255.0) as u8;
            rgb_image.put_pixel(x, y, image::Rgb([gray_value, gray_value, gray_value]));
        }
    }

    rgb_image
}

// Public API - VulkanTensorMatcher is the main implementation
pub use loader::ImageData;
pub use tensor_matcher::VulkanTensorMatcher;

// Internal utilities (not part of public API)
// VulkanNCCMatcher is kept for benchmarking/comparison but not exported
#[allow(unused_imports)]
pub(crate) use matcher::VulkanNCCMatcher;
