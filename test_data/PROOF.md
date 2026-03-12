# Vulkan Tensorial Template Matching - Visual Proof

**Generated:** 2026-03-12 17:58:51

## Methodology

This proof uses **GENERATED ground truth**:
1. For each source image, find a distinctive location (high variance)
2. Extract a 64×64 template from that location
3. Match with both NumPy NCC (reference) and Vulkan TTM
4. Ground truth is the **exact extraction location**

## Summary Table

| Case | Image | NumPy Corr | Vulkan Corr | NumPy Dist | Vulkan Dist | Status |
|------|-------|------------|-------------|------------|-------------|--------|
| 0 | lenna.png | 0.945 ✓ | 1.000 ✓ | 2.8px | 2.8px | ✓ |

---

### Case 0: lenna.png

**Ground Truth**: top-left=(370, 114), center=(402, 146)

**NumPy NCC Result**:
- Position: (404, 144)
- Correlation: 0.945
- Distance from GT: 2.8px

**Vulkan TTM Result**:
- Position: (402, 146)
- Correlation: 1.000
- Rotation: 0.0°
- Distance from GT: 2.8px
- Duration: 0.03s

![Proof](proof_output/case_000_proof.png)

![Template](proof_output/case_000_template.png)

---
