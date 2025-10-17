//! # Vulkan Tensorial Template Matching
//!
//! A high-performance, rotation-invariant template matching library
//! using Vulkan compute shaders and tensor mathematics.

pub mod vulkan;
pub mod tensor;
pub mod image;
pub mod error;

pub use image::{matcher::VulkanTensorMatcher, loader::ImageData, matcher::TemplateMatch, loader::TestShape, loader::MatchTemplateMethod, annotate_image_with_matches};
pub use error::{TensorMatchingError, Result};

// Import based on selected async runtime
#[cfg(feature = "tokio")]
pub use tokio;

#[cfg(feature = "smol")]
pub use smol;

#[cfg(feature = "pollster")]
pub use pollster;

// Re-exports for ease of use
pub use ash;
pub use gpu_allocator;

// Log initialization - should be called at application start
pub fn init_logging() {
    env_logger::init();
}

// Export imageproc-compatible functions
pub use image::loader::{find_extremes, match_template, compress};