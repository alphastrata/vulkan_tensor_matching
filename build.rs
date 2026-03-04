use std::env;
use std::fs;
use std::path::Path;

/// Build script for Vulkan Tensor Matching Library.
/// Implements the compilation pipeline for tensorial template matching shaders.
fn compile_shader(
    compiler: &shaderc::Compiler,
    shader_path: &str,
    output_name: &str,
) -> Result<(), String> {
    let out_dir = env::var("OUT_DIR").map_err(|e| format!("OUT_DIR not set: {e}"))?;
    let out_path = Path::new(&out_dir).join(output_name);
    let shader_source =
        fs::read_to_string(shader_path).map_err(|e| format!("Failed to read {shader_path}: {e}"))?;
    let compile_options =
        shaderc::CompileOptions::new().map_err(|_| "Failed to init compile options")?;
    let binary_result = compiler
        .compile_into_spirv(
            &shader_source,
            shaderc::ShaderKind::Compute,
            shader_path,
            "main",
            Some(&compile_options),
        )
        .map_err(|e| format!("Failed to compile {shader_path}: {e}"))?;
    fs::write(&out_path, binary_result.as_binary_u8())
        .map_err(|e| format!("Failed to write {output_name}: {e}"))?;
    println!("cargo:rerun-if-changed={shader_path}");
    Ok(())
}

fn create_dummy_shaders(out_path: &Path) -> Result<(), String> {
    let shaders = [
        "corr.spv",
        "tensor_generation_full.spv",
        "tensorial_correlation.spv",
        "tensorial_peak_detection.spv",
    ];
    for shader in &shaders {
        let path = out_path.join(shader);
        fs::write(&path, b"").map_err(|e| format!("Failed to write {shader}: {e}"))?;
    }
    Ok(())
}

fn main() {
    println!("Running build script...");

    // macOS-specific: Add rpath for MoltenVK library loading
    #[cfg(target_os = "macos")]
    {
        // Tell the linker to add rpath for Homebrew libraries
        println!("cargo:rustc-link-arg=-Wl,-rpath,/opt/homebrew/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/local/lib");

        // Also link against MoltenVK directly for Python extension
        println!("cargo:rustc-link-lib=dylib=MoltenVK");
        println!("cargo:rustc-link-search=native=/opt/homebrew/lib");
        println!("cargo:rustc-link-search=native=/usr/local/lib");
    }

    // Try to compile shaders, but don't fail if shaderc is not available
    let out_dir = match env::var("OUT_DIR") {
        Ok(dir) => dir,
        Err(e) => {
            println!("cargo:warning=OUT_DIR not set: {e}");
            return;
        }
    };
    let out_path = Path::new(&out_dir);

    match shaderc::Compiler::new() {
        Ok(compiler) => {
            println!("Compiling shaders...");
            if let Err(e) = compile_shader(&compiler, "src/shader/corr.comp", "corr.spv") {
                println!("cargo:warning=Failed to compile corr.comp: {e}");
            }
            if let Err(e) = compile_shader(
                &compiler,
                "src/shader/tensor_generation_full.comp",
                "tensor_generation_full.spv",
            ) {
                println!("cargo:warning=Failed to compile tensor_generation_full.comp: {e}");
            }
            if let Err(e) = compile_shader(
                &compiler,
                "src/shader/tensorial_correlation.comp",
                "tensorial_correlation.spv",
            ) {
                println!("cargo:warning=Failed to compile tensorial_correlation.comp: {e}");
            }
            if let Err(e) = compile_shader(
                &compiler,
                "src/shader/tensorial_peak_detection.comp",
                "tensorial_peak_detection.spv",
            ) {
                println!("cargo:warning=Failed to compile tensorial_peak_detection.comp: {e}");
            }
        }
        Err(e) => {
            println!("cargo:warning=shaderc not available: {e}, creating dummy shader files");
            if let Err(e) = create_dummy_shaders(out_path) {
                println!("cargo:warning=Failed to create dummy shaders: {e}");
            }
        }
    }

    // Don't try to link shaderc_shared if it's not available
    // println!("cargo:rustc-link-lib=dylib=shaderc_shared");
}
