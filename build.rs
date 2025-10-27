use std::env;
use std::fs;
use std::path::Path;

/// Build script for Vulkan Tensor Matching Library
/// Implements the compilation pipeline for tensorial template matching shaders
/// Based on: "Tensorial template matching for fast cross-correlation with rotations"
/// Martinez-Sannez et al., arXiv:2408.02398v1 [cs.CV]
/// 
/// Compiles the compute shaders required for the three-stage tensorial matching pipeline:
/// 1. Tensor generation (Algorithm 1, p. 5)
/// 2. Tensorial correlation (Algorithm 2, p. 6)
/// 3. Peak detection with rotation determination (Section 3.1-3.2, p. 6-7)

fn compile_shader(compiler: &shaderc::Compiler, shader_path: &str, output_name: &str) {
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let out_path = Path::new(&out_dir).join(output_name);
    let shader_source = fs::read_to_string(shader_path).unwrap_or_else(|_| panic!("Failed to read shader source: {}", shader_path));
    let compile_options = shaderc::CompileOptions::new().expect("Failed to init compile options");
    let binary_result = compiler
        .compile_into_spirv(
            &shader_source,
            shaderc::ShaderKind::Compute,
            shader_path,
            "main",
            Some(&compile_options),
        )
        .unwrap_or_else(|_| panic!("Failed to compile shader: {}", shader_path));
    fs::write(&out_path, binary_result.as_binary_u8()).unwrap_or_else(|_| panic!("Failed to write SPIR-V: {}", output_name));
    println!("cargo:rerun-if-changed={}", shader_path);
}

fn main() {
    let compiler = shaderc::Compiler::new().expect("Failed to create shader compiler");
    
    // Compile the main correlation shader
    compile_shader(&compiler, "src/shader/corr.comp", "corr.spv");
    
    // Compile the new tensorial shaders
    // These implement the full tensorial template matching algorithm from the paper
    compile_shader(&compiler, "src/shader/tensor_generation_full.comp", "tensor_generation_full.spv");
    compile_shader(&compiler, "src/shader/tensorial_correlation.comp", "tensorial_correlation.spv");
    compile_shader(&compiler, "src/shader/tensorial_peak_detection.comp", "tensorial_peak_detection.spv");
}
