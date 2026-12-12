from collections.abc import Sequence

import cv2
import numpy as np

from .image_io import Image


def _is_valid_input_image(image: object) -> bool:
    return (
        isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.ndim == 3
        and image.shape[2] == 3
        and image.size > 0
    )


def crop_black_borders(image: Image) -> Image:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (gray > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return np.ascontiguousarray(image, dtype=np.uint8)

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    sub_mask = mask[y : y + h, x : x + w]
    initial_area = h * w

    top, bottom = 0, h
    left, right = 0, w

    while top < bottom and left < right:
        if (bottom - top) * (right - left) < 0.5 * initial_area:
            return np.ascontiguousarray(
                image[y : y + h, x : x + w], dtype=np.uint8
            )

        region = sub_mask[top:bottom, left:right]
        if np.all(region > 0):
            break

        rh, rw = region.shape
        edge_zero_ratios = {
            "top": float(np.mean(region[0, :] == 0)),
            "bottom": float(np.mean(region[-1, :] == 0)),
            "left": float(np.mean(region[:, 0] == 0)),
            "right": float(np.mean(region[:, -1] == 0)),
        }
        worst_edge = max(edge_zero_ratios, key=edge_zero_ratios.get)  # type: ignore[arg-type]
        if edge_zero_ratios[worst_edge] == 0.0:
            break

        if worst_edge == "top" and rh > 1:
            top += 1
        elif worst_edge == "bottom" and rh > 1:
            bottom -= 1
        elif worst_edge == "left" and rw > 1:
            left += 1
        elif worst_edge == "right" and rw > 1:
            right -= 1
        else:
            break

    cropped = image[y + top : y + bottom, x + left : x + right]
    if cropped.size == 0:
        cropped = image[y : y + h, x : x + w]
    return np.ascontiguousarray(cropped, dtype=np.uint8)


def stitch_images(
    images: Sequence[Image],
    *,
    crop_borders: bool = True,
) -> tuple[int, Image | None]:
    image_list = list(images)
    if len(image_list) < 2 or not all(
        _is_valid_input_image(img) for img in image_list
    ):
        return int(cv2.Stitcher_ERR_NEED_MORE_IMGS), None

    stitcher = cv2.Stitcher.create(cv2.Stitcher_PANORAMA)
    status, panorama = stitcher.stitch(image_list)
    status_code = int(status)

    if status_code != cv2.Stitcher_OK or panorama is None or panorama.size == 0:
        return status_code, None

    result = np.ascontiguousarray(panorama, dtype=np.uint8)
    if crop_borders:
        result = crop_black_borders(result)

    return int(cv2.Stitcher_OK), result
