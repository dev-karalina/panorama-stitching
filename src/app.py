import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from . import stitching
from .errors import ApplicationError
from .image_io import (
    Image,
    collect_paths,
    load_images,
    save_panorama,
    validate_output,
    validate_panorama,
)


def stitch_panorama(images: list[Image]) -> Image:
    """Adapt stitch_images(images) -> (OpenCV status, uint8 BGR panorama)."""
    stitch_images = getattr(stitching, "stitch_images", None)
    if not callable(stitch_images):
        raise ApplicationError(
            "Stitching is unavailable: src.stitching must implement "
            "stitch_images."
        )
    try:
        result = stitch_images(images)
    except cv2.error as exc:
        raise ApplicationError(f"OpenCV stitching failed: {exc}") from exc
    if not isinstance(result, tuple) or len(result) != 2:
        raise ApplicationError(
            "Stitching must return a (status, panorama) tuple."
        )
    status, panorama = result
    if isinstance(status, bool) or not isinstance(status, (int, np.integer)):
        raise ApplicationError("Stitching returned an invalid status.")
    if status != cv2.Stitcher_OK:
        reasons = {
            cv2.Stitcher_ERR_NEED_MORE_IMGS: "not enough matching images",
            cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "homography failed",
            cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: (
                "camera adjustment failed"
            ),
        }
        reason = reasons.get(status, "unknown stitching error")
        raise ApplicationError(
            f"Stitching failed: {reason} (status {status})."
        )
    return validate_panorama(panorama)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Combine overlapping JPEG or PNG images into a panorama."
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--images", nargs="+", type=Path, metavar="PATH",
        help="input images in stitching order (at least two)",
    )
    inputs.add_argument(
        "--input-dir", type=Path, metavar="DIR",
        help="JPEG/PNG directory, sorted by filename (non-recursive)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, metavar="PATH",
        help="new JPEG/PNG output file; existing files are never overwritten",
    )
    parser.add_argument(
        "--show", action="store_true", help="display the saved panorama",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        paths = collect_paths(args.images, args.input_dir)
        validate_output(args.output, paths)
        images = load_images(paths)
        panorama = stitch_panorama(images)
        save_panorama(panorama, args.output, paths)
        print(f"Panorama saved to: {args.output.resolve()}")
        if args.show:
            from .visualization import show_panorama

            show_panorama(panorama)
    except ApplicationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
