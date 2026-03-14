# Vulkan Tensorial Template Matching

GPU-accelerated template matching library using Vulkan compute shaders.

Based on: [Tensorial template matching for fast cross-correlation with rotations](https://arxiv.org/abs/2408.02398) by Martinez-Sanchez et al.

## Features

- GPU-accelerated normalized cross-correlation using Vulkan compute shaders
- ~50ms matching time for 800x600 images with 64x64 templates
- 100% agreement with OpenCV reference implementation
- Verified on 20 test images

## Quick Start

### Installation

Requires:
- Vulkan SDK
- shaderc
- Rust toolchain

```bash
cargo build --release
```

### Usage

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

### Examples

```bash
# Run Lenna demo
cargo run --release --example lenna_vulkan_matching

# Run single match (for testing)
cargo run --release --example single_match -- image.png 100 100
```

### Proof Pipeline

Run the complete proof pipeline with OpenCV comparison:

```bash
# Install Python dependencies
uv sync

# Run proof pipeline (processes all 20 test images)
uv run python tests/proof_pipeline.py

# View results
open test_data/proof.html
```

The proof pipeline:
1. Finds distinctive locations in each test image
2. Extracts 64x64 templates
3. Runs both OpenCV NCC and Rust Vulkan TTM
4. Generates annotated comparison images
5. Creates HTML report with visual results table

### Testing

```bash
# Run Rust tests
cargo test --release

# Compare with imageproc
cargo test --test imageproc_comparison_test --release -- --nocapture
```

## Performance

| Image Size | Template Size | Duration |
|------------|---------------|----------|
| 800x600 | 64x64 | ~50ms |
| 512x512 | 64x64 | ~30ms |

## Verification Results

All 20 test images verified:

| Metric | Result |
|--------|--------|
| Rust TTM Success | 20/20 (100%) |
| OpenCV Success | 20/20 (100%) |
| Position Agreement | 20/20 (100%) |
| Average Correlation | 1.000 |
| Average Distance | 0.0px |

## License

MIT
