# Color Style Transfer

## Approach

This script transfers color characteristics from a reference image to target images using LAB color space. It first extracts the mean A (green-red) and B (blue-yellow) channel values from the reference, then normalizes target image exposure using CLAHE on the L (lightness) channel, and finally shifts the target's A/B channels toward the reference means. This approach is deterministic, preserves image contrast, and produces natural-looking results without any ML or generative methods.

## Usage

```bash
python3 color_match.py
```

Place images in `input/` folder:
- Reference image: filename must contain "reference" (e.g., `reference.jpg`)
- Target images: any other jpg/png files

Outputs are saved to `output/` folder.
