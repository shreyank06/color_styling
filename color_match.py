"""
Color Style Transfer Script

Transfers color/tone characteristics from a reference image to target images.
Deterministic, no ML/generative methods.

Steps:
1. Extract color characteristics from reference (LAB means)
2. Normalize exposure of targets (CLAHE on L channel)
3. Shift target colors toward reference (A/B channel mean shift)
"""

import cv2
import numpy as np
from pathlib import Path


def extract_color_characteristics(image: np.ndarray) -> dict:
    """Extract color characteristics from image in LAB space."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    return {
        'l_mean': np.mean(lab[:, :, 0]),
        'a_mean': np.mean(lab[:, :, 1]),
        'b_mean': np.mean(lab[:, :, 2]),
    }


def normalize_exposure(image: np.ndarray) -> np.ndarray:
    """
    Normalize exposure using CLAHE on L channel.
    Improves contrast without blowing out highlights.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_color_shift(image: np.ndarray, ref_chars: dict, strength: float = 0.7) -> np.ndarray:
    """
    Shift image colors toward reference by adjusting A/B channel means.
    Only affects color, not brightness.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Current means
    a_mean = np.mean(lab[:, :, 1])
    b_mean = np.mean(lab[:, :, 2])

    # Shift toward reference
    a_shift = (ref_chars['a_mean'] - a_mean) * strength
    b_shift = (ref_chars['b_mean'] - b_mean) * strength

    lab[:, :, 1] = np.clip(lab[:, :, 1] + a_shift, 0, 255)
    lab[:, :, 2] = np.clip(lab[:, :, 2] + b_shift, 0, 255)

    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def process_images(reference_path: str, target_paths: list, output_dir: str) -> list:
    """Process target images to match reference color style."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load reference and extract characteristics
    reference = cv2.imread(reference_path)
    if reference is None:
        raise FileNotFoundError(f"Could not load: {reference_path}")

    ref_chars = extract_color_characteristics(reference)
    print(f"Reference characteristics (LAB):")
    print(f"  L: {ref_chars['l_mean']:.1f}, A: {ref_chars['a_mean']:.1f}, B: {ref_chars['b_mean']:.1f}")

    output_paths = []

    for i, target_path in enumerate(target_paths, 1):
        print(f"\nProcessing target {i}: {Path(target_path).name}")

        target = cv2.imread(target_path)
        if target is None:
            print(f"  Skipping - could not load")
            continue

        orig_chars = extract_color_characteristics(target)
        print(f"  Original - A: {orig_chars['a_mean']:.1f}, B: {orig_chars['b_mean']:.1f}")

        # Step 1: Normalize exposure
        normalized = normalize_exposure(target)

        # Step 2: Apply color shift
        result = apply_color_shift(normalized, ref_chars)

        result_chars = extract_color_characteristics(result)
        print(f"  Result   - A: {result_chars['a_mean']:.1f}, B: {result_chars['b_mean']:.1f}")

        # Save
        output_path = output_dir / f"edited_{i}.jpg"
        cv2.imwrite(str(output_path), result, [cv2.IMWRITE_JPEG_QUALITY, 95])
        output_paths.append(str(output_path))
        print(f"  Saved: {output_path.name}")

    return output_paths


def main():
    base_dir = Path(__file__).parent
    input_dir = base_dir / "input"
    output_dir = base_dir / "output"

    # Find reference image (first file with 'reference' in name or first image)
    reference_path = None
    target_paths = []

    for f in sorted(input_dir.glob("*")):
        if f.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            if "reference" in f.name.lower():
                reference_path = f
            else:
                target_paths.append(f)

    if reference_path is None:
        raise FileNotFoundError("No reference image found in input/ (name should contain 'reference')")

    if not target_paths:
        raise FileNotFoundError("No target images found in input/")

    print("=" * 50)
    print("Color Style Transfer")
    print("=" * 50)
    print(f"Reference: {reference_path.name}")
    print(f"Targets: {[p.name for p in target_paths]}")

    outputs = process_images(
        reference_path=str(reference_path),
        target_paths=[str(p) for p in target_paths],
        output_dir=str(output_dir),
    )

    print("\n" + "=" * 50)
    print(f"Done! Processed {len(outputs)} images.")
    print(f"Outputs saved to: {output_dir}/")
    print("=" * 50)


if __name__ == "__main__":
    main()
