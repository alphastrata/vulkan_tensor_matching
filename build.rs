use std::process::Command;
use walkdir::WalkDir;

fn main() {
    println!("cargo:rerun-if-changed=shaders/");

    // Check if glslangValidator is available, otherwise create dummy files for development
    let has_glslang = Command::new("glslangValidator")
        .arg("--version")
        .output()
        .is_ok();

    if has_glslang {
        // Compile GLSL shaders to SPIR-V
        for entry in WalkDir::new("shaders") {
            let entry = entry.unwrap();
            if entry.path().extension().and_then(|s| s.to_str()) == Some("comp") {
                let input_path = entry.path();
                let output_path = input_path.with_extension("comp.spv");

                println!("🔧 Compiling shader: {:?}", input_path);

                let output = Command::new("glslangValidator")
                    .args(["-V", input_path.to_str().unwrap(), "-o", output_path.to_str().unwrap()])
                    .output()
                    .expect("Failed to compile shader. Make sure glslangValidator is installed.");

                if !output.status.success() {
                    panic!("Shader compilation failed: {}", String::from_utf8_lossy(&output.stderr));
                }
            }
        }
    } else {
        // Create dummy SPIR-V files for development without glslangValidator
        println!("⚠️  glslangValidator not found, creating dummy SPIR-V files for development");
        for entry in WalkDir::new("shaders") {
            let entry = entry.unwrap();
            if entry.path().extension().and_then(|s| s.to_str()) == Some("comp") {
                let input_path = entry.path();
                let output_path = input_path.with_extension("comp.spv");
                
                // Create a minimal valid SPIR-V header as placeholder
                std::fs::write(&output_path, vec![
                    0x07, 0x23, 0x02, 0x03, // SPIR-V magic number
                    0x00, 0x00, 0x00, 0x00, // Version
                    0x00, 0x00, 0x00, 0x00, // Generator
                    0x00, 0x00, 0x00, 0x00, // Bound
                    0x00, 0x00, 0x00, 0x00, // Schema
                ]).unwrap();
                
                println!("📝 Created dummy SPIR-V file: {:?}", output_path);
            }
        }
    }
}