import cv2
import numpy as np
import pytest

from src import app
from src.image_io import Image
from src.stitching import crop_black_borders, stitch_images


def _make_textured_scene(height: int = 320, width: int = 840) -> Image:
    rng = np.random.default_rng(42)
    scene = rng.integers(30, 225, size=(height, width, 3), dtype=np.uint8)
    scene = cv2.GaussianBlur(scene, (3, 3), 0)

    for step in range(0, width, 40):
        color = ((step * 3) % 255, (step * 7) % 255, (step * 11) % 255)
        cv2.rectangle(scene, (step + 5, 25), (step + 32, 110), color, 2)
        cv2.circle(
            scene, (step + 20, 200), 16, (255 - color[0], color[1], 180), -1
        )
        cv2.line(scene, (step, 260), (step + 35, 305), (240, 240, 40), 2)

    return scene


@pytest.fixture
def overlapping_pair() -> list[Image]:
    scene = _make_textured_scene(height=300, width=640)
    return [scene[:, :400].copy(), scene[:, 240:].copy()]


@pytest.fixture
def overlapping_triplet() -> list[Image]:
    scene = _make_textured_scene(height=320, width=840)
    return [
        scene[:, :380].copy(),
        scene[:, 230:610].copy(),
        scene[:, 460:].copy(),
    ]


def test_stitch_two_images_success(overlapping_pair: list[Image]) -> None:
    status, panorama = stitch_images(overlapping_pair)
    assert isinstance(status, int)
    assert not isinstance(status, bool)
    assert status == cv2.Stitcher_OK
    assert panorama is not None
    assert panorama.dtype == np.uint8
    assert panorama.ndim == 3
    assert panorama.shape[2] == 3
    assert panorama.shape[1] > overlapping_pair[0].shape[1]


def test_stitch_three_images_success(
    overlapping_triplet: list[Image],
) -> None:
    status, panorama = stitch_images(overlapping_triplet)
    assert status == cv2.Stitcher_OK
    assert panorama is not None
    assert panorama.shape[1] > overlapping_triplet[0].shape[1] * 1.5


def test_crop_black_borders_trims_padding() -> None:
    canvas = np.zeros((100, 140, 3), dtype=np.uint8)
    canvas[15:85, 20:120] = (40, 120, 200)
    cropped = crop_black_borders(canvas)
    assert cropped.shape == (70, 100, 3)
    assert np.all(cropped > 0)


def test_stitch_insufficient_images_returns_error_status(
    overlapping_pair: list[Image],
) -> None:
    status, panorama = stitch_images(overlapping_pair[:1])
    assert status == cv2.Stitcher_ERR_NEED_MORE_IMGS
    assert panorama is None


def test_stitch_unrelated_images_fails_cleanly() -> None:
    rng = np.random.default_rng(123)
    img_a = rng.integers(0, 255, size=(120, 120, 3), dtype=np.uint8)
    img_b = np.full((120, 120, 3), 128, dtype=np.uint8)
    status, panorama = stitch_images([img_a, img_b])
    assert status != cv2.Stitcher_OK
    assert panorama is None


def test_integration_with_app_stitch_panorama(
    overlapping_pair: list[Image],
) -> None:
    panorama = app.stitch_panorama(overlapping_pair)
    assert panorama.dtype == np.uint8
    assert panorama.ndim == 3
    assert panorama.shape[2] == 3
