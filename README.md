# Vulkan Tensorial Template Matching

GPU-accelerated template matching library using Vulkan compute shaders.

Based on: [Tensorial template matching for fast cross-correlation with rotations](https://arxiv.org/abs/2408.02398) by Martinez-Sanchez et al.

### Installation

Requires:
- Vulkan SDK
- shaderc
- Rust toolchain

### Usage

See `just --list`

or, for library:
```rust
use vulkan_tensor_matching::{ImageData, VulkanTensorMatcher};

// Load images
let target = ImageData::from_file("target.png")?;
let template = ImageData::from_file("template.png")?;

// Initialize matcher
let matcher = VulkanTensorMatcher::new()?;

// Find matches
let matches = matcher.match_template(
    &target,
    &template,
    0.8,    // Minimum correlation
    10      // Maximum matches
)?;

for m in matches {
    println!("Match at ({}, {}) with correlation {:.3}", m.x, m.y, m.correlation);
}
```

or, see `./examples`

```py
todo
```
