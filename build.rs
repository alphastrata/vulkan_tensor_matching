use std::env;
use std::fs;
use std::path::Path;

fn main() {
    // Compile the compute shader at build time
    let shader_path = "src/shader/corr.comp";
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let out_path = Path::new(&out_dir).join("corr.spv");
    let shader_source = fs::read_to_string(shader_path).expect("Failed to read shader source");
    let mut compiler = shaderc::Compiler::new().expect("Failed to create shader compiler");
    let compile_options = shaderc::CompileOptions::new().expect("Failed to init compile options");
    let binary_result = compiler
        .compile_into_spirv(
            &shader_source,
            shaderc::ShaderKind::Compute,
            shader_path,
            "main",
            Some(&compile_options),
        )
        .expect("Failed to compile shader");
    fs::write(&out_path, binary_result.as_binary_u8()).expect("Failed to write SPIR-V");
    println!("cargo:rerun-if-changed={}", shader_path);
}
```

We'll output this.

```rust
use std::env;
use std::fs;
use std::path::Path;

fn main() {
    // Compile the compute shader at build time
    let shader_path = "src/shader/corr.comp";
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let out_path = Path::new(&out_dir).join("corr.spv");
    let shader_source = fs::read_to_string(shader_path).expect("Failed to read shader source");
    let mut compiler = shaderc::Compiler::new().expect("Failed to create shader compiler");
    let compile_options = shaderc::CompileOptions::new().expect("Failed to init compile options");
    let binary_result = compiler
        .compile_into_spirv(
            &shader_source,
            shaderc::ShaderKind::Compute,
            shader_path,
            "main",
            Some(&compile_options),
        )
        .expect("Failed to compile shader");
    fs::write(&out_path, binary_result.as_binary_u8()).expect("Failed to write SPIR-V");
    println!("cargo:rerun-if-changed={}", shader_path);
}
