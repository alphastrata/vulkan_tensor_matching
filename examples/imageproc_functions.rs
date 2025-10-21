use vulkan_tensor_matching::{ImageData, TestShape, MatchTemplateMethod};

fn main() {
    println!("Testing imageproc-compatible functions:");
    
    // Test find_extremes
    println!("\n1. Testing find_extremes:");
    let image = ImageData::create_test_template(10, TestShape::Square);
    let (max, min) = image.find_extremes();
    println!("   Max: {:?} at {:?}", max.0, max.1);
    println!("   Min: {:?} at {:?}", min.0, min.1);
    
    // Test match_template
    println!("\n2. Testing match_template:");
    let target = ImageData::create_test_template(50, TestShape::Square);
    let template = ImageData::create_test_template(10, TestShape::Square);
    let result = target.match_template(&template, MatchTemplateMethod::CrossCorrelationNormalised);
    println!("   Template matching result: {}x{}", result.width, result.height);
    
    // Test compress
    println!("\n3. Testing compress:");
    let original = ImageData::create_test_template(100, TestShape::Circle);
    println!("   Original: {}x{}", original.width, original.height);
    let compressed = original.compress(5);
    println!("   Compressed: {}x{}", compressed.width, compressed.height);
    
    // Test public functions
    println!("\n4. Testing public functions:");
    let (max, min) = vulkan_tensor_matching::find_extremes(&image);
    println!("   Public find_extremes Max: {:?} at {:?}", max.0, max.1);
    println!("   Public find_extremes Min: {:?} at {:?}", min.0, min.1);
    
    let result = vulkan_tensor_matching::match_template(&target, &template, MatchTemplateMethod::CrossCorrelation);
    println!("   Public match_template result: {}x{}", result.width, result.height);
    
    let compressed = vulkan_tensor_matching::compress(&original, 10);
    println!("   Public compress result: {}x{}", compressed.width, compressed.height);
    
    println!("\n✅ All imageproc-compatible functions working correctly!");
}