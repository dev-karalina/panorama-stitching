import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src import app
from src.errors import ApplicationError
from src.image_io import Image, collect_paths, load_images, save_panorama


@pytest.fixture
def plotting(monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib

    monkeypatch.setitem(matplotlib.rcParams, "backend", "Agg")


@pytest.fixture
def panorama() -> Image:
    return np.full((12, 24, 3), (10, 80, 160), dtype=np.uint8)


@pytest.fixture
def image_paths(tmp_path: Path, panorama: Image) -> list[Path]:
    paths = [tmp_path / "b image.PNG", tmp_path / "a image.jpg"]
    for index, path in enumerate(paths):
        image = panorama if index == 0 else np.full_like(panorama, 50)
        success, encoded = cv2.imencode(path.suffix, image)
        assert success
        path.write_bytes(encoded.tobytes())
    return paths


@pytest.fixture
def stitch_mock(monkeypatch: pytest.MonkeyPatch, panorama: Image) -> Mock:
    mock = Mock(return_value=(cv2.Stitcher_OK, panorama))
    monkeypatch.setattr(app.stitching, "stitch_images", mock, raising=False)
    return mock


def test_load_valid_images(image_paths: list[Path], panorama: Image) -> None:
    loaded = load_images(image_paths)
    assert len(loaded) == 2
    assert all(image.shape == panorama.shape for image in loaded)
    np.testing.assert_array_equal(loaded[0], panorama)


def test_directory_order_and_filtering(
    tmp_path: Path,
    image_paths: list[Path],
) -> None:
    (tmp_path / "notes.txt").write_text("not an image")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested.png").mkdir()
    assert collect_paths(None, tmp_path) == list(reversed(image_paths))


def test_missing_input_file(tmp_path: Path, image_paths: list[Path]) -> None:
    with pytest.raises(ApplicationError, match="not a file"):
        collect_paths([image_paths[0], tmp_path / "missing.png"], None)


def test_unsupported_image(tmp_path: Path, image_paths: list[Path]) -> None:
    path = tmp_path / "image.gif"
    path.write_bytes(b"gif")
    with pytest.raises(ApplicationError, match="Unsupported"):
        collect_paths([image_paths[0], path], None)


def test_directory_does_not_skip_corrupt_images(
    tmp_path: Path,
    image_paths: list[Path],
) -> None:
    (tmp_path / "corrupt.png").write_bytes(b"bad")
    with pytest.raises(ApplicationError, match="corrupted"):
        load_images(collect_paths(None, tmp_path))


def test_insufficient_images(image_paths: list[Path]) -> None:
    with pytest.raises(ApplicationError, match="At least two"):
        collect_paths(image_paths[:1], None)
    with pytest.raises(ApplicationError, match="At least two"):
        load_images(image_paths[:1])


@pytest.mark.parametrize("arguments", [
    ["--images", "a.png", "b.png"],
    ["--images", "a.png", "--input-dir", ".", "--output", "out.png"],
])
def test_cli_argument_errors(
    arguments: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        app.main(arguments)
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_save_creates_directories(tmp_path: Path, panorama: Image) -> None:
    output = tmp_path / "new" / "nested" / "panorama.PNG"
    save_panorama(panorama, output, [])
    decoded = cv2.imdecode(np.frombuffer(output.read_bytes(), np.uint8), 1)
    np.testing.assert_array_equal(decoded, panorama)


def test_existing_output_is_preserved(
    image_paths: list[Path],
    panorama: Image,
) -> None:
    original = image_paths[0].read_bytes()
    with pytest.raises(ApplicationError, match="already exists"):
        save_panorama(panorama, image_paths[0], [])
    assert image_paths[0].read_bytes() == original


def test_cannot_overwrite_input(
    image_paths: list[Path],
    panorama: Image,
) -> None:
    original = image_paths[0].read_bytes()
    with pytest.raises(ApplicationError, match="input image"):
        save_panorama(panorama, image_paths[0], image_paths)
    assert image_paths[0].read_bytes() == original


def test_failed_encoding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    panorama: Image,
) -> None:
    monkeypatch.setattr(cv2, "imencode", Mock(return_value=(False, None)))
    with pytest.raises(ApplicationError, match="could not encode"):
        save_panorama(panorama, tmp_path / "out.png", [])
    assert not (tmp_path / "out.png").exists()


def test_save_permission_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    panorama: Image,
) -> None:
    monkeypatch.setattr(
        Path, "open", Mock(side_effect=PermissionError("denied"))
    )
    with pytest.raises(ApplicationError, match="Cannot save"):
        save_panorama(panorama, tmp_path / "out.png", [])


def test_stitching_success(stitch_mock: Mock, panorama: Image) -> None:
    images = [panorama, panorama]
    assert app.stitch_panorama(images) is panorama
    stitch_mock.assert_called_once_with(images)


def test_stitching_failure(
    stitch_mock: Mock,
    panorama: Image,
) -> None:
    stitch_mock.return_value = (cv2.Stitcher_ERR_NEED_MORE_IMGS, None)
    with pytest.raises(ApplicationError, match="Stitching failed"):
        app.stitch_panorama([panorama, panorama])


def test_stitching_opencv_exception(
    stitch_mock: Mock,
    panorama: Image,
) -> None:
    stitch_mock.side_effect = cv2.error("failure")
    with pytest.raises(ApplicationError, match="OpenCV stitching failed"):
        app.stitch_panorama([panorama, panorama])


@pytest.mark.parametrize("result", [None, (cv2.Stitcher_OK, None)])
def test_invalid_stitching_result(
    stitch_mock: Mock,
    result: object,
    panorama: Image,
) -> None:
    stitch_mock.return_value = result
    with pytest.raises(ApplicationError):
        app.stitch_panorama([panorama, panorama])


def test_missing_stitching(
    monkeypatch: pytest.MonkeyPatch,
    panorama: Image,
) -> None:
    monkeypatch.delattr(app.stitching, "stitch_images", raising=False)
    with pytest.raises(ApplicationError, match="Stitching is unavailable"):
        app.stitch_panorama([panorama, panorama])


@pytest.mark.parametrize("input_mode", ["images", "directory"])
def test_cli_success(
    monkeypatch: pytest.MonkeyPatch,
    input_mode: str,
    image_paths: list[Path],
    tmp_path: Path,
    stitch_mock: Mock,
    panorama: Image,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from src import visualization

    display = Mock()
    monkeypatch.setattr(visualization, "show_panorama", display)
    output = tmp_path / "results" / "panorama.png"
    if input_mode == "images":
        arguments = ["--images", *map(str, image_paths)]
        expected_paths = image_paths
    else:
        arguments = ["--input-dir", str(tmp_path), "--show"]
        expected_paths = list(reversed(image_paths))
    code = app.main([*arguments, "--output", str(output)])
    if input_mode == "images":
        display.assert_not_called()
    else:
        display.assert_called_once_with(panorama)
    assert code == 0
    assert str(output.resolve()) in capsys.readouterr().out
    decoded = cv2.imdecode(np.frombuffer(output.read_bytes(), np.uint8), 1)
    np.testing.assert_array_equal(decoded, panorama)
    loaded = stitch_mock.call_args.args[0]
    for actual, expected in zip(loaded, load_images(expected_paths), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_cli_show_failure_keeps_saved_image(
    monkeypatch: pytest.MonkeyPatch,
    image_paths: list[Path],
    tmp_path: Path,
    stitch_mock: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from src import visualization

    display = Mock(side_effect=ApplicationError("No graphical environment"))
    monkeypatch.setattr(visualization, "show_panorama", display)
    output = tmp_path / "out.png"
    assert app.main([
        "--images", *map(str, image_paths), "--output", str(output), "--show",
    ]) == 1
    assert output.exists()
    display.assert_called_once()
    assert "No graphical environment" in capsys.readouterr().err


def test_visualization_headless(plotting: None) -> None:
    from src.visualization import show_panorama

    with pytest.raises(ApplicationError, match="graphical environment"):
        show_panorama(np.zeros((2, 3, 3), dtype=np.uint8))


def test_visualization_color_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    panorama: Image,
    plotting: None,
) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.backends.registry import backend_registry
    from src.visualization import show_panorama

    monkeypatch.setattr(
        backend_registry, "resolve_backend",
        Mock(return_value=("test", "qt")),
    )
    figure, axes = plt.subplots()
    monkeypatch.setattr(plt, "subplots", Mock(return_value=(figure, axes)))
    monkeypatch.setattr(plt, "show", Mock())
    show_panorama(panorama)
    np.testing.assert_array_equal(
        axes.images[0].get_array(), panorama[:, :, ::-1]
    )
    assert axes.get_aspect() == 1
    assert not plt.fignum_exists(figure.number)


@pytest.mark.parametrize("arguments, exit_code, message", [
    (["--help"], 0, "--input-dir"),
    ([], 2, "error:"),
    (["--input-dir", "missing", "--output", "out.png"], 1, "does not exist"),
])
def test_process_exit_codes(
    tmp_path: Path,
    arguments: list[str],
    exit_code: int,
    message: str,
) -> None:
    if exit_code == 1:
        arguments = ["--input-dir", str(tmp_path / "missing"),
                     "--output", str(tmp_path / "out.png")]
    result = subprocess.run(
        [sys.executable, "-m", "src.app", *arguments],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == exit_code
    assert message in (result.stdout if exit_code == 0 else result.stderr)
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "out.png").exists()
