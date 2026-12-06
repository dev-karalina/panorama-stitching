import os
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .errors import ApplicationError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
type Image = NDArray[np.uint8]


def collect_paths(
    images: Sequence[Path] | None, input_dir: Path | None
) -> list[Path]:
    if (images is None) == (input_dir is None):
        raise ApplicationError("Provide either --images or --input-dir.")
    try:
        if input_dir is not None:
            if not input_dir.is_dir():
                raise ApplicationError(
                    f"Input directory does not exist: {input_dir}"
                )
            paths = sorted(
                (
                    path for path in input_dir.iterdir()
                    if path.suffix.lower() in SUPPORTED_EXTENSIONS
                    and not path.is_dir()
                ),
                key=lambda path: (path.name.casefold(), path.name),
            )
        else:
            paths = list(images) if images is not None else []
        for path in paths:
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ApplicationError(f"Unsupported image format: {path}")
            if not path.is_file():
                raise ApplicationError(f"Input image is not a file: {path}")
        if len(paths) < 2:
            raise ApplicationError("At least two input images are required.")
        return paths
    except OSError as exc:
        raise ApplicationError(f"Cannot access input images: {exc}") from exc


def load_images(paths: Sequence[Path]) -> list[Image]:
    if len(paths) < 2:
        raise ApplicationError("At least two input images are required.")
    images = []
    for path in paths:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ApplicationError(f"Unsupported image format: {path}")
        try:
            data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except (OSError, cv2.error) as exc:
            raise ApplicationError(
                f"Cannot read image '{path}': {exc}"
            ) from exc
        if image is None or image.size == 0:
            raise ApplicationError(f"Image is empty or corrupted: {path}")
        images.append(image)
    return images


def validate_panorama(panorama: object) -> Image:
    if (
        not isinstance(panorama, np.ndarray)
        or panorama.dtype != np.uint8
        or panorama.ndim != 3
        or panorama.shape[2] != 3
        or panorama.size == 0
    ):
        raise ApplicationError(
            "Stitching must return a non-empty uint8 BGR image."
        )
    return panorama


def validate_output(output: Path, inputs: Sequence[Path]) -> None:
    if output.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ApplicationError(
            "Output must use a .jpg, .jpeg or .png extension."
        )
    if os.name == "nt" and os.path.isreserved(output):
        raise ApplicationError(
            f"Output path contains a reserved name: {output}"
        )
    try:
        for path in inputs:
            if output.resolve() == path.resolve() or (
                output.exists() and output.samefile(path)
            ):
                raise ApplicationError(
                    "Output must not overwrite an input image."
                )
        if output.exists() or output.is_symlink():
            raise ApplicationError(f"Output already exists: {output}")
        for parent in output.parents:
            if parent.exists() and not parent.is_dir():
                raise ApplicationError(
                    f"Output parent is not a directory: {parent}"
                )
    except OSError as exc:
        raise ApplicationError(f"Cannot access output path: {exc}") from exc


def save_panorama(
    panorama: Image, output: Path, inputs: Sequence[Path]
) -> None:
    validate_panorama(panorama)
    validate_output(output, inputs)
    created = False
    try:
        success, encoded = cv2.imencode(output.suffix.lower(), panorama)
        if not success or encoded is None or encoded.size == 0:
            raise ApplicationError("OpenCV could not encode the panorama.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            created = True
            data = encoded.tobytes()
            if stream.write(data) != len(data):
                raise OSError("Incomplete panorama write")
    except (OSError, cv2.error) as exc:
        if created:
            try:
                output.unlink()
            except OSError as cleanup_error:
                raise ApplicationError(
                    f"Cannot save panorama '{output}': {exc}; "
                    f"cannot remove incomplete file: {cleanup_error}"
                ) from exc
        raise ApplicationError(
            f"Cannot save panorama '{output}': {exc}"
        ) from exc
