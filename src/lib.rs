#![doc = include_str!("../README.md")]

pub mod error;
pub mod image;
pub mod tensor;
pub mod vulkan;

pub use error::{Result, TensorMatchingError};
pub use image::{
    annotate_image_with_matches, loader::ImageData, loader::MatchTemplateMethod, loader::TestShape,
    matcher::TemplateMatch, matcher::VulkanTensorMatcher,
};

#[cfg(feature = "tokio")]
pub use tokio;

#[cfg(feature = "smol")]
pub use smol;

#[cfg(feature = "pollster")]
pub use pollster;

pub use ash;
pub use gpu_allocator;

pub use image::loader::{compress, find_extremes, match_template};
