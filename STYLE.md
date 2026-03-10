# Code Style Guide

## Rust Code Standards

### No `#[allow(dead_code)]` Attributes

**Rule:** Never use `#[allow(dead_code)]` attributes in this codebase.

If code is truly unused:
- **Private code:** Remove it entirely
- **Public API:** Either use it or remove it from the public interface

**Rationale:** Dead code indicates either:
1. Incomplete refactoring (remove the unused code)
2. Missing functionality (implement the feature)
3. Incorrect visibility (make it private)

**Example - WRONG:**
```rust
#[allow(dead_code)]
struct Config {
    value: u32,
}
```

**Example - CORRECT:**
```rust
// Just remove unused fields/structs
struct Config {
    used_value: u32,
}
```

### Test Standards

**Rule:** Tests must not skip. If a test cannot run, it should be removed or fixed.

**Rationale:** Skipped tests provide no value and hide potential issues.

**Example - WRONG:**
```python
@pytest.mark.skipif(not OPENCV_AVAILABLE, reason="OpenCV required")
def test_something():
    ...
```

**Example - CORRECT:**
```python
# If OpenCV is required, make it a hard dependency
# If the test isn't valuable, remove it entirely
def test_something():
    # Test implementation
    ...
```

### Test Quality

Tests should:
1. Test actual functionality, not edge cases that don't matter
2. Use real data when possible (e.g., Lenna image, extensive test suite)
3. Validate output format and ranges
4. Not rely on synthetic micro-patterns that don't reflect real usage

## Python Code Standards

Same rules apply:
- No skipped tests
- No conditional test execution based on optional dependencies
- Tests must validate actual functionality

## Documentation

When removing tests or functionality, document the rationale:
- Why was it removed?
- What are the limitations?
- What is the expected behavior?

**Example:**
```rust
// NOTE: Tensor matching requires meaningful gradient structure over the
// integration domain. Synthetic micro-patterns (<20px) are not supported.
```
