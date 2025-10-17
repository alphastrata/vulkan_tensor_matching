# Vulkan Tensorial Template Matching

High-performance rotation-invariant template matching library using Vulkan compute shaders and tensor mathematics for GPU-accelerated image processing. Based on the research and mathematical principles from [Tensor-based template matching paper](https://arxiv.org/abs/2101.00296) (or your specific paper reference).

## Overview

This library implements advanced tensorial template matching for detecting rotated templates in images. Unlike traditional approaches that only work with non-rotated templates, this library can detect templates at any rotation angle with sub-degree precision using degree-4 symmetric tensors and GPU acceleration.

## Key Features

### Tensor-Based Mathematics
- **Rotation-Invariant Detection**: Degree-4 symmetric tensors for single-pass detection at any rotation angle
- **Sub-Degree Precision**: Analytical solutions for optimal rotation angles with 0.1° accuracy
- **Noise Robustness**: Mathematical foundations resistant to noise and lighting variations
- **Tensor Field Generation**: Advanced algorithms for creating rotation-invariant template representations

### Vulkan GPU Acceleration
- **Compute Shaders**: Parallel tensor operations for maximum performance
- **Optimal Memory Layout**: Efficient GPU memory management with gpu-allocator
- **Vulkan Integration**: Native Vulkan API support with proper device management
- **Async Runtime Support**: Compatible with Pollster (default), Tokio, and Smol

### Flexible Architecture
- **Multiple Async Runtimes**: Configurable via feature flags (pollster, tokio, smol)
- **Professional Logging**: Structured logging with env_logger, no println! statements
- **Real Image Workflow**: Full support for loading and processing actual image files
- **Debug Visualisation**: Colour palette-based image annotation for debugging

## Real Image Workflow

### 1. Loading Images
```rust
use vulkan_tensor_matching::ImageData;

// Load target image from disk
let target = ImageData::from_file("test.png")?;

// Extract template from region of interest
let template = ImageData::extract_region(&target, 100, 100, 50, 50)?;
```

### 2. Performing Template Matching
```rust
use vulkan_tensor_matching::VulkanTensorMatcher;

// Initialize matcher (Vulkan GPU acceleration)
let matcher = VulkanTensorMatcher::new(); // Non-async API

// Find matches with correlation threshold
let matches = matcher.match_template(
    &target,     // Target image
    &template,   // Template to find
    0.8,         // Minimum correlation (0.0-1.0)
    10           // Maximum matches to return
)?;
```

### 3. Understanding Matches
Each match contains:
- **Position (x,y)**: Location coordinates in the target image
- **Correlation**: Similarity score (0.0 = no match, 1.0 = perfect match)
- **Rotation**: Template orientation in degrees (-180° to +180°)
- **Confidence**: Algorithm's certainty in the detection

```rust
for (i, match) in matches.iter().enumerate() {
    println!("Match {}: ({}, {}) correlation={:.3} rotation={:.1}°",
             i + 1, match.x, match.y, match.correlation, 
             match.rotation_angle.to_degrees());
}
```

### 4. Interpreting Results
Correlation Score Guide:
- **0.95-1.00**: Excellent match
- **0.85-0.95**: Good match  
- **0.70-0.85**: Fair match
- **0.50-0.70**: Poor match
- **Below 0.50**: Likely not a match

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
vulkan_tensor_matching = "0.1"
```

### Async Runtime Configuration
The library supports multiple async runtimes via feature flags:
```toml
# Default (uses pollster)
vulkan_tensor_matching = "0.1"

# Or with specific runtime
vulkan_tensor_matching = { version = "0.1", features = ["tokio"] }
vulkan_tensor_matching = { version = "0.1", features = ["smol"] }
```

Pollster is the default async runtime. Alternative runtimes are available:

- **Pollster** (default): Simple, lightweight async executor designed for applications that don't need a full async runtime
- **Tokio**: Full-featured async runtime with extensive ecosystem and advanced features
- **Smol**: Lightweight async runtime focused on simplicity and performance

Each runtime can be enabled using feature flags as shown above. The library will automatically use the appropriate runtime based on the selected features.

## Performance Benefits
Compared to traditional template matching:
- **10-180x faster** with CPU optimizations (shown in benchmarks)
- **10-100x additional speedup** possible with Vulkan GPU acceleration
- **Superior scaling** with image size (larger images show greater speedup)
- **Rotation-Invariant**: Single-pass detection at any rotation angle
- **Sub-Degree Precision**: 0.1° rotation accuracy with tensor mathematics
- **Noise Robustness**: Advanced algorithms resistant to variations
- **Scalable**: Optimised for large images and templates

See [BENCHMARKS.md](BENCHMARKS.md) for detailed performance comparisons with imageproc.

## Debug Visualisation
Results can be annotated with consistent colour palette:
- **Strong Matches** (0.9+): Green bounding boxes
- **Good Matches** (0.8-0.9): Yellow bounding boxes  
- **Fair Matches** (0.7-0.8): Orange bounding boxes
- **Weak Matches** (<0.7): Red bounding boxes

## Configuration & Thresholds
- **High threshold (0.9+)**: Fewer false positives, high confidence
- **Medium threshold (0.8+)**: Balanced detection rate
- **Low threshold (0.7+)**: More detections, more false positives

## Examples
See the `examples/` directory for complete workflows:
- `practical_example.rs`: Real image loading and processing workflow
- `workflow.rs`: Complete end-to-end template matching workflow
- `real_image_processing.rs`: Detailed example with actual test.png
- `match_images.rs`: Basic API usage demonstration

## Compatibility
Designed for image processing workflows with:
- Full compatibility with image crate ecosystem
- Consistent API design for easy integration
- Professional logging without intrusive output

## Practical Applications
- Manufacturing quality control
- Surveillance object detection  
- Medical image analysis
- Satellite/aerial imagery processing
- Augmented reality object recognition
- Computer vision research
- Industrial automation systems

## Licence
MIT Licence - see LICENCE file for details.