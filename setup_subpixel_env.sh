#!/usr/bin/env bash

#this setup script never worked.  but all of the guts are in here to get your dev env going.
set -euo pipefail

# Basic config
PROJECT_DIR="${HOME}/subpixel_registration"
VENV_DIR="${PROJECT_DIR}/.venv"

echo "=== Subpixel registration environment setup ==="

# 1) Require Homebrew
if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is not installed."
  echo "Install it from https://brew.sh and rerun this script."
  exit 1
fi

# 2) Ensure Python 3 (Homebrew python has a good recent version)
echo "--- Installing Python 3 with Homebrew (if needed) ---"
brew install python || true

PYTHON_BIN="$(brew --prefix)/bin/python3"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Could not find python3 from Homebrew, falling back to system python3."
  PYTHON_BIN="$(command -v python3 || true)"
fi

if [ -z "$PYTHON_BIN" ]; then
  echo "No python3 found on PATH. Please install Python 3 and rerun."
  exit 1
fi

echo "Using Python: $PYTHON_BIN"

# 3) Create project directory and virtual environment
echo "--- Creating project directory and virtual environment ---"
mkdir -p "$PROJECT_DIR"
cd "$PROJECT_DIR"

if [ ! -d "$VENV_DIR" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip

# 4) Install Python packages
echo "--- Installing Python dependencies (numpy, opencv, pillow, pillow-heif) ---"
pip install --upgrade numpy opencv-python pillow pillow-heif matplotlib tifffile

# 5) Write the alignment script
echo "--- Writing align_avif.py ---"
cat > align_avif.py << 'EOF'
#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
from pillow_heif import register_heif_opener

# Enable AVIF/HEIF support in Pillow
register_heif_opener()


def load_avif_as_float_gray(path: Path) -> np.ndarray:
    """
    Load an AVIF image as a single-channel float32 image in [0,1].
    Handles high bit depth (e.g., 10/12/16-bit) via Pillow + pillow-heif.
    """
    img = Image.open(path)

    # Convert to 16-bit grayscale to preserve as much depth as possible
    # 'I;16' is 16-bit unsigned integer in Pillow
    img = img.convert("I;16")
    arr = np.array(img, dtype=np.uint16)

    # Normalize to [0,1] float32 (keep relative differences; absolute bit depth doesn't matter)
    arr_f = arr.astype(np.float32)
    max_val = arr_f.max()
    if max_val == 0:
        return arr_f  # all zeros; avoid division by zero
    arr_f /= max_val

    return arr_f


def phase_correlation_shift(ref: np.ndarray, mov: np.ndarray) -> tuple[float, float]:
    """
    Compute sub-pixel translation between ref and mov using phase correlation.
    Returns (dx, dy) such that mov(x, y) should be shifted by (-dx, -dy)
    to align with ref.
    """
    if ref.shape != mov.shape:
        raise ValueError(f"Image shapes must match. Got {ref.shape} vs {mov.shape}")

    # Optional: apply a Hanning window to reduce edge effects
    h, w = ref.shape
    win_y = np.hanning(h).reshape(h, 1)
    win_x = np.hanning(w).reshape(1, w)
    window = (win_y * win_x).astype(np.float32)

    ref_win = ref * window
    mov_win = mov * window

    # OpenCV expects float32
    ref32 = ref_win.astype(np.float32)
    mov32 = mov_win.astype(np.float32)

    shift, _ = cv2.phaseCorrelate(ref32, mov32)
    dx, dy = shift  # note: (x, y) order

    return dx, dy


def warp_image(mov: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """
    Apply sub-pixel translation (dx, dy) to mov image to align it with ref.
    phaseCorrelate returns shift such that g(x,y) = f(x - dx, y - dy).
    To align mov to ref, we translate by (-dx, -dy).
    """
    h, w = mov.shape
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


def save_as_16bit_tiff(path: Path, img_float: np.ndarray, source_bits: int = 12) -> None:
    """
    Save a float32 image in [0,1] as a 16-bit TIFF, scaled to the given source bit depth.
    """
    max_level = (1 << source_bits) - 1  # e.g. 4095 for 12-bit
    arr = np.clip(img_float * max_level + 0.5, 0, max_level).astype(np.uint16)
    out_img = Image.fromarray(arr, mode="I;16")
    out_img.save(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Sub-pixel alignment of two AVIF images using phase correlation."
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
        default=12,
        help="Nominal source bit depth (for output scaling). Default: 12",
    )

    args = parser.parse_args(argv)

    if not args.reference.is_file():
        print(f"Reference image not found: {args.reference}", file=sys.stderr)
        return 1
    if not args.moving.is_file():
        print(f"Moving image not found: {args.moving}", file=sys.stderr)
        return 1

    print(f"Loading reference: {args.reference}")
    ref = load_avif_as_float_gray(args.reference)

    print(f"Loading moving: {args.moving}")
    mov = load_avif_as_float_gray(args.moving)

    if ref.shape != mov.shape:
        print(f"Error: image shapes must match. Ref: {ref.shape}, Mov: {mov.shape}", file=sys.stderr)
        return 1

    print("Computing sub-pixel shift using phase correlation...")
    dx, dy = phase_correlation_shift(ref, mov)
    print(f"Estimated shift (dx, dy): ({dx:.4f}, {dy:.4f})")

    print("Warping moving image to align with reference...")
    aligned = warp_image(mov, dx, dy)

    print(f"Saving aligned image as 16-bit TIFF: {args.output}")
    save_as_16bit_tiff(args.output, aligned, source_bits=args.bits)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
EOF

chmod +x align_avif.py

# 6) Optional: convenience run script
cat > run_alignment.sh << 'EOF'
#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 reference.avif moving.avif [output.tiff]"
  exit 1
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"

# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

REF="$1"
MOV="$2"
OUT="${3:-aligned.tiff}"

python "${PROJECT_DIR}/align_avif.py" "$REF" "$MOV" "$OUT"
EOF

chmod +x run_alignment.sh

echo "=== Setup complete ==="
echo "Project directory: $PROJECT_DIR"
echo
echo "To use now:"
echo "  cd \"$PROJECT_DIR\""
echo "  source .venv/bin/activate"
echo "  python align_avif.py /path/to/ref.avif /path/to/mov.avif output_aligned.tiff"
echo
echo "Or use the helper script:"
echo "  ./run_alignment.sh /path/to/ref.avif /path/to/mov.avif output_aligned.tiff"
