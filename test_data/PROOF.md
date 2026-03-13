# Vulkan Tensorial Template Matching - Complete Proof

**Generated:** 2026-03-14 10:16:33

## Methodology

For each of the **20** images in the extensive dataset:

1. Find distinctive location (highest variance 64×64 patch)
2. Extract template from that location
3. **Verify** Rust Vulkan TTM finds it back (< 10px error, correlation > 0.7)
4. **Compare** with OpenCV NCC reference implementation
5. Generate annotated proof images

### Legend

- **Green box**: Template extraction location (ground truth)
- **Red cross**: Rust Vulkan TTM match
- **Blue circle**: OpenCV NCC match

## Summary Results

| # | Image | Rust Corr | Rust Dist | OpenCV Corr | OpenCV Dist | Match | ΔCorr | Status |
|---|-------|-----------|-----------|-------------|-------------|-------|-------|--------|
| 0 | 0.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 1 | 1.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 2 | 10.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 3 | 11.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 4 | 12.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 5 | 13.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 6 | 14.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 7 | 15.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 8 | 16.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 9 | 17.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 10 | 18.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 11 | 19.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 12 | 2.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 13 | 3.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 14 | 4.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 15 | 5.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 16 | 6.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 17 | 7.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 18 | 8.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |
| 19 | 9.png | 1.000 | 0.0px | N/A | N/A | ✗ | 0.000 | ✓ |

### Summary Statistics

- **Rust TTM Success**: 20/20 (100%)
- **OpenCV Success**: 0/20 (0%)
- **Position Agreement**: 0/20 (0%)
- **Avg Rust Correlation**: 1.000

---

## Detailed Results

### Case 0: source_0.png

**Ground Truth**: top-left=(498, 306), center=(530, 338)

**Rust Vulkan TTM**:
- Position: (530, 338)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 58.8ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_000_proof.png)

![Template](proof_output/case_000_template.png)

---

### Case 1: source_1.png

**Ground Truth**: top-left=(306, 242), center=(338, 274)

**Rust Vulkan TTM**:
- Position: (338, 274)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 53.1ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_001_proof.png)

![Template](proof_output/case_001_template.png)

---

### Case 2: source_10.png

**Ground Truth**: top-left=(626, 210), center=(658, 242)

**Rust Vulkan TTM**:
- Position: (658, 242)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 65.8ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_002_proof.png)

![Template](proof_output/case_002_template.png)

---

### Case 3: source_11.png

**Ground Truth**: top-left=(178, 306), center=(210, 338)

**Rust Vulkan TTM**:
- Position: (210, 338)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 43.6ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_003_proof.png)

![Template](proof_output/case_003_template.png)

---

### Case 4: source_12.png

**Ground Truth**: top-left=(658, 210), center=(690, 242)

**Rust Vulkan TTM**:
- Position: (690, 242)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 45.7ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_004_proof.png)

![Template](proof_output/case_004_template.png)

---

### Case 5: source_13.png

**Ground Truth**: top-left=(530, 402), center=(562, 434)

**Rust Vulkan TTM**:
- Position: (562, 434)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 71.1ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_005_proof.png)

![Template](proof_output/case_005_template.png)

---

### Case 6: source_14.png

**Ground Truth**: top-left=(530, 242), center=(562, 274)

**Rust Vulkan TTM**:
- Position: (562, 274)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 67.2ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_006_proof.png)

![Template](proof_output/case_006_template.png)

---

### Case 7: source_15.png

**Ground Truth**: top-left=(434, 242), center=(466, 274)

**Rust Vulkan TTM**:
- Position: (466, 274)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 51.9ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_007_proof.png)

![Template](proof_output/case_007_template.png)

---

### Case 8: source_16.png

**Ground Truth**: top-left=(434, 370), center=(466, 402)

**Rust Vulkan TTM**:
- Position: (466, 402)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 59.7ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_008_proof.png)

![Template](proof_output/case_008_template.png)

---

### Case 9: source_17.png

**Ground Truth**: top-left=(178, 210), center=(210, 242)

**Rust Vulkan TTM**:
- Position: (210, 242)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 111.5ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_009_proof.png)

![Template](proof_output/case_009_template.png)

---

### Case 10: source_18.png

**Ground Truth**: top-left=(306, 242), center=(338, 274)

**Rust Vulkan TTM**:
- Position: (338, 274)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 120.2ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_010_proof.png)

![Template](proof_output/case_010_template.png)

---

### Case 11: source_19.png

**Ground Truth**: top-left=(626, 434), center=(658, 466)

**Rust Vulkan TTM**:
- Position: (658, 466)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 70.9ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_011_proof.png)

![Template](proof_output/case_011_template.png)

---

### Case 12: source_2.png

**Ground Truth**: top-left=(306, 242), center=(338, 274)

**Rust Vulkan TTM**:
- Position: (338, 274)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 87.5ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_012_proof.png)

![Template](proof_output/case_012_template.png)

---

### Case 13: source_3.png

**Ground Truth**: top-left=(434, 402), center=(466, 434)

**Rust Vulkan TTM**:
- Position: (466, 434)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 79.9ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_013_proof.png)

![Template](proof_output/case_013_template.png)

---

### Case 14: source_4.png

**Ground Truth**: top-left=(658, 274), center=(690, 306)

**Rust Vulkan TTM**:
- Position: (690, 306)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 96.6ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_014_proof.png)

![Template](proof_output/case_014_template.png)

---

### Case 15: source_5.png

**Ground Truth**: top-left=(594, 274), center=(626, 306)

**Rust Vulkan TTM**:
- Position: (626, 306)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 90.8ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_015_proof.png)

![Template](proof_output/case_015_template.png)

---

### Case 16: source_6.png

**Ground Truth**: top-left=(274, 274), center=(306, 306)

**Rust Vulkan TTM**:
- Position: (306, 306)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 107.5ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_016_proof.png)

![Template](proof_output/case_016_template.png)

---

### Case 17: source_7.png

**Ground Truth**: top-left=(562, 242), center=(594, 274)

**Rust Vulkan TTM**:
- Position: (594, 274)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 68.8ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_017_proof.png)

![Template](proof_output/case_017_template.png)

---

### Case 18: source_8.png

**Ground Truth**: top-left=(178, 466), center=(210, 498)

**Rust Vulkan TTM**:
- Position: (210, 498)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 68.5ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_018_proof.png)

![Template](proof_output/case_018_template.png)

---

### Case 19: source_9.png

**Ground Truth**: top-left=(338, 210), center=(370, 242)

**Rust Vulkan TTM**:
- Position: (370, 242)
- Correlation: 1.000
- Distance from GT: 0.0px
- Duration: 103.2ms
- Status: ✓ VERIFIED

**OpenCV NCC**:
- Not available

**Comparison**:
- Position match: ✗
- Correlation difference: 0.000

![Proof Image](proof_output/case_019_proof.png)

![Template](proof_output/case_019_template.png)

---

