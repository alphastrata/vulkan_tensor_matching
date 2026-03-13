#!/usr/bin/env python3
"""
OpenCV NCC comparison for template matching.
Called from Rust full_proof_pipeline.rs

Usage: python3 opencv_ncc_compare.py <img_path> <tmpl_path> <img_w> <img_h> <tmpl_w> <tmpl_h>

Output: x,y,correlation (center of best match)
"""

import sys
import numpy as np

def main():
    if len(sys.argv) != 7:
        print("Usage: opencv_ncc_compare.py <img_path> <tmpl_path> <img_w> <img_h> <tmpl_w> <tmpl_h>", file=sys.stderr)
        sys.exit(1)
    
    img_path = sys.argv[1]
    tmpl_path = sys.argv[2]
    img_w = int(sys.argv[3])
    img_h = int(sys.argv[4])
    tmpl_w = int(sys.argv[5])
    tmpl_h = int(sys.argv[6])
    
    try:
        import cv2
    except ImportError:
        print("OpenCV not available", file=sys.stderr)
        sys.exit(1)
    
    # Read raw float data
    img_data = np.fromfile(img_path, dtype=np.float32).reshape((img_h, img_w))
    tmpl_data = np.fromfile(tmpl_path, dtype=np.float32).reshape((tmpl_h, tmpl_w))
    
    # Convert to uint8 for OpenCV (scale 0-1 to 0-255)
    img_u8 = (img_data * 255).astype(np.uint8)
    tmpl_u8 = (tmpl_data * 255).astype(np.uint8)
    
    # Perform template matching with NCC
    result = cv2.matchTemplate(img_u8, tmpl_u8, cv2.TM_CCOEFF_NORMED)
    
    # Find best match
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    
    # Convert to center coordinates
    best_x = max_loc[0] + tmpl_w // 2
    best_y = max_loc[1] + tmpl_h // 2
    
    # Output: x,y,correlation
    print(f"{best_x},{best_y},{max_val:.6f}")

if __name__ == "__main__":
    main()
