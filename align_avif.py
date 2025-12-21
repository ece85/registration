import argparse
import sys
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
from pillow_heif import register_heif_opener

# Enable AVIF/HEIF support in Pillow (harmless if not used)
try:
    register_heif_opener()
except Exception:
    # Not critical for TIFF workflows
    pass

# Non-interactive plotting for saving histograms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_tiff_as_float_rgb(path: Path, source_bits: int = 16) -> tuple[np.ndarray, int]:
    """
    Load a TIFF image as a float32 array in [0,1].
    Uses `tifffile` when available to preserve bit depth; otherwise falls back to Pillow.
    Supports grayscale (H,W) and RGB (H,W,3) images. `source_bits` is used as a
    fallback nominal bit depth when the array dtype is not uint8/uint16.
    
    Returns: (float_array, observed_max_used_for_normalization)
    """
    try:
        import tifffile

        arr = tifffile.imread(path)
    except Exception:
        # Fallback to Pillow
        img = Image.open(path)
        arr = np.array(img)

    # If image is float already, assume it's in [0,1]
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float32), 1  # Already normalized

    # Use the actual observed maximum for normalization when possible to avoid
    # inadvertent clipping (e.g., 12-bit data stored in 16-bit container).
    if np.issubdtype(arr.dtype, np.integer):
        observed_max = int(arr.max()) if arr.size > 0 else 0
        if observed_max > 0:
            max_possible = observed_max
        else:
            # Fallback to nominal bit-depth
            if arr.dtype == np.uint8:
                max_possible = 255
            elif arr.dtype == np.uint16:
                max_possible = 65535 if source_bits > 16 else (1 << source_bits) - 1
            else:
                max_possible = (1 << source_bits) - 1
    else:
        # Non-integer types: fallback to nominal
        max_possible = (1 << source_bits) - 1

    arr_f = arr.astype(np.float32) / float(max_possible)
    return arr_f, max_possible


def phase_correlation_shift(ref: np.ndarray, mov: np.ndarray) -> tuple[float, float]:
    """
    Compute sub-pixel translation between ref and mov using phase correlation.
    Handles both grayscale (H, W) and RGB (H, W, 3) images.
    For RGB, computes shift using luminance channel.
    Returns (dx, dy) such that mov(x, y) should be shifted by (-dx, -dy)
    to align with ref.
    """
    if ref.shape != mov.shape:
        raise ValueError(f"Image shapes must match. Got {ref.shape} vs {mov.shape}")

    # Convert to grayscale if RGB for phase correlation
    if len(ref.shape) == 3 and ref.shape[2] == 3:
        # Use luminance: 0.299*R + 0.587*G + 0.114*B
        ref_gray = 0.299 * ref[:, :, 0] + 0.587 * ref[:, :, 1] + 0.114 * ref[:, :, 2]
        mov_gray = 0.299 * mov[:, :, 0] + 0.587 * mov[:, :, 1] + 0.114 * mov[:, :, 2]
    else:
        ref_gray = ref
        mov_gray = mov

    # Optional: apply a Hanning window to reduce edge effects
    h, w = ref_gray.shape
    win_y = np.hanning(h).reshape(h, 1)
    win_x = np.hanning(w).reshape(1, w)
    window = (win_y * win_x).astype(np.float32)

    ref_win = ref_gray * window
    mov_win = mov_gray * window

    # OpenCV expects float32
    ref32 = ref_win.astype(np.float32)
    mov32 = mov_win.astype(np.float32)

    shift, _ = cv2.phaseCorrelate(ref32, mov32)
    dx, dy = shift  # note: (x, y) order

    return dx, dy


def warp_image(mov: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """
    Apply sub-pixel translation (dx, dy) to mov image to align it with ref.
    Handles both grayscale (H, W) and RGB (H, W, 3) images.
    phaseCorrelate returns shift such that g(x,y) = f(x - dx, y - dy).
    To align mov to ref, we translate by (-dx, -dy).
    """
    h, w = mov.shape[:2]
    # Affine transform for translation: dst(x,y) = src(x - tx, y - ty)
    # To sample src(x + dx, y + dy), we set tx = -dx, ty = -dy.
    tx = -dx
    ty = -dy
    M = np.array([[1.0, 0.0, tx],
                  [0.0, 1.0, ty]], dtype=np.float32)

    aligned = cv2.warpAffine(
        mov,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )
    return aligned


def save_as_16bit_tiff(path: Path, img_float: np.ndarray, reference_max: int = 65535) -> None:
    """
    Save a float32 image in [0,1] as a 16-bit TIFF.
    Handles both grayscale (H, W) and RGB (H, W, 3) images.
    Scaled using the observed maximum from the reference image to preserve dynamic range.
    Requires tifffile for proper 16-bit RGB support.
    
    reference_max: the observed max value used to normalize the reference image.
                   The aligned output is scaled by this same value for consistent dynamic range.
    """
    import tifffile
    
    # Scale by the same max that was used to load the reference
    arr = np.clip(img_float * reference_max + 0.5, 0, reference_max).astype(np.uint16)
    #logg the input image min max
    
    
    if len(arr.shape) == 3 and arr.shape[2] == 3:
        # RGB image - save as 16-bit RGB using tifffile
        tifffile.imwrite(path, arr, photometric='rgb')
    else:
        # Grayscale image - save as 16-bit grayscale
        tifffile.imwrite(path, arr, photometric='minisblack')

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Sub-pixel alignment of two 16-bit TIFF images using phase correlation."
    )
    parser.add_argument("reference", type=Path, help="Reference AVIF image")
    parser.add_argument("moving", type=Path, help="Moving AVIF image to be aligned")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=Path("aligned.tiff"),
        help="Output aligned 16-bit TIFF (default: aligned.tiff)",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=16,
        help="Nominal source bit depth (for output scaling). Default: 16",
    )
    parser.add_argument(
        "--save-hist",
        action="store_true",
        help="Save per-channel histograms as PNG files (uses Agg backend).",
    )

    args = parser.parse_args(argv)

    if not args.reference.is_file():
        print(f"Reference image not found: {args.reference}", file=sys.stderr)
        return 1
    if not args.moving.is_file():
        print(f"Moving image not found: {args.moving}", file=sys.stderr)
        return 1

    print(f"Loading reference: {args.reference}")
    ref, ref_max = load_tiff_as_float_rgb(args.reference, source_bits=args.bits)
    print(f"  Reference observed max: {ref_max}")

    print(f"Loading moving: {args.moving}")
    mov, mov_max = load_tiff_as_float_rgb(args.moving, source_bits=args.bits)
    print(f"  Moving observed max: {mov_max}")

    if args.save_hist:
        print("Saving input histograms (PNG)...")
        save_histograms(ref, 'ref_input', bits=args.bits)
        save_histograms(mov, 'mov_input', bits=args.bits)

    if ref.shape != mov.shape:
        print(f"Error: image shapes must match. Ref: {ref.shape}, Mov: {mov.shape}", file=sys.stderr)
        return 1

    print("Computing sub-pixel shift using phase correlation...")
    dx, dy = phase_correlation_shift(ref, mov)
    print(f"Estimated shift (dx, dy): ({dx:.4f}, {dy:.4f})")

    print("Warping moving image to align with reference...")
    aligned = warp_image(mov, dx, dy)

    print(f"Saving aligned image as 16-bit TIFF: {args.output}")
    save_as_16bit_tiff(args.output, aligned, reference_max=ref_max)

    if args.save_hist:
        print("Saving histograms (PNG)...")
        save_histograms(ref, 'ref', bits=args.bits)
        save_histograms(mov, 'mov', bits=args.bits)
        save_histograms(aligned, 'aligned', bits=args.bits)
        print("Histograms saved: ref_input_hist_*.png, mov_input_hist_*.png, ref_hist_*.png, mov_hist_*.png, aligned_hist_*.png")

    print("Done.")
    return 0

def save_histograms(img: np.ndarray, filename_prefix: str = 'aligned', bits: int = 12) -> None:
    """
    Save per-channel histograms (or single-channel) for a float image in [0,1].
    Writes PNG files using the Agg backend so no interactive display is required.
    """
    max_level = (1 << bits) - 1
    img_i = np.clip((img * max_level).round(), 0, max_level).astype(np.int32)

    if img_i.ndim == 3 and img_i.shape[2] == 3:
        channels = ('R', 'G', 'B')
        for c, name in enumerate(channels):
            plt.figure(figsize=(6, 3))
            plt.hist(img_i[:, :, c].ravel(), bins=256, color=name.lower(), alpha=0.7)
            plt.title(f'{filename_prefix} channel {name} histogram')
            plt.xlabel('Value')
            plt.ylabel('Count')
            out = f'{filename_prefix}_hist_{name}.png'
            plt.tight_layout()
            plt.savefig(out)
            plt.close()
    else:
        plt.figure(figsize=(6, 3))
        plt.hist(img_i.ravel(), bins=256, color='k', alpha=0.7)
        plt.title(f'{filename_prefix} histogram')
        plt.xlabel('Value')
        plt.ylabel('Count')
        out = f'{filename_prefix}_hist.png'
        plt.tight_layout()
        plt.savefig(out)
        plt.close()

if __name__ == "__main__":
    raise SystemExit(main())