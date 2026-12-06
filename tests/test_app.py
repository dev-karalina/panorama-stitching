import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src import app
from src.errors import ApplicationError
from src.image_io import (
    Image,
    collect_paths,
    load_images,
    save_panorama,
    validate_output,
)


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


def test_explicit_order(image_paths: list[Path]) -> None:
    assert collect_paths(image_paths, None) == image_paths


def test_directory_order_and_filtering(
    tmp_path: Path,
    image_paths: list[Path],
) -> None:
    (tmp_path / "notes.txt").write_text("not an image")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested.png").mkdir()
    assert collect_paths(None, tmp_path) == list(reversed(image_paths))


def test_relative_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    image_paths: list[Path],
) -> None:
    monkeypatch.chdir(tmp_path)
    paths = [Path(path.name) for path in image_paths]
    assert collect_paths(paths, None) == paths
    assert len(load_images(paths)) == 2


@pytest.mark.parametrize("suffix", [".jpg", ".JPEG", ".PNG"])
def test_supported_extensions(
    tmp_path: Path,
    panorama: Image,
    suffix: str,
) -> None:
    path = tmp_path / f"image{suffix}"
    save_panorama(panorama, path, [])
    assert len(load_images([path, path])) == 2


def test_missing_input_file(tmp_path: Path, image_paths: list[Path]) -> None:
    with pytest.raises(ApplicationError, match="not a file"):
        collect_paths([image_paths[0], tmp_path / "missing.png"], None)


def test_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(ApplicationError, match="directory does not exist"):
        collect_paths(None, tmp_path / "missing")


def test_file_instead_of_directory(image_paths: list[Path]) -> None:
    with pytest.raises(ApplicationError, match="directory does not exist"):
        collect_paths(None, image_paths[0])


def test_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(ApplicationError, match="At least two"):
        collect_paths(None, tmp_path)


def test_unsupported_image(tmp_path: Path, image_paths: list[Path]) -> None:
    path = tmp_path / "image.gif"
    path.write_bytes(b"gif")
    with pytest.raises(ApplicationError, match="Unsupported"):
        collect_paths([image_paths[0], path], None)


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_corrupt_image(
    tmp_path: Path,
    image_paths: list[Path],
    data: bytes,
) -> None:
    path = tmp_path / "corrupt.png"
    path.write_bytes(data)
    with pytest.raises(ApplicationError, match="empty or corrupted"):
        load_images([image_paths[0], path])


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


def test_conflicting_inputs(image_paths: list[Path], tmp_path: Path) -> None:
    with pytest.raises(ApplicationError, match="either"):
        collect_paths(image_paths, tmp_path)


@pytest.mark.parametrize("arguments", [
    [],
    ["--images", "a.png", "b.png"],
    ["--output", "out.png"],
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


def test_invalid_output_format(tmp_path: Path, panorama: Image) -> None:
    with pytest.raises(ApplicationError, match="extension"):
        save_panorama(panorama, tmp_path / "out.bmp", [])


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


def test_cannot_overwrite_hardlinked_input(
    tmp_path: Path,
    image_paths: list[Path],
) -> None:
    output = tmp_path / "alias.png"
    output.hardlink_to(image_paths[0])
    with pytest.raises(ApplicationError, match="input image"):
        validate_output(output, image_paths)


def test_invalid_output_parent(
    image_paths: list[Path],
    panorama: Image,
) -> None:
    with pytest.raises(ApplicationError, match="not a directory"):
        save_panorama(panorama, image_paths[0] / "out.png", [])


def test_failed_encoding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    panorama: Image,
) -> None:
    monkeypatch.setattr(cv2, "imencode", Mock(return_value=(False, None)))
    with pytest.raises(ApplicationError, match="could not encode"):
        save_panorama(panorama, tmp_path / "out.png", [])
    assert not (tmp_path / "out.png").exists()


def test_encoding_exception(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    panorama: Image,
) -> None:
    monkeypatch.setattr(cv2, "imencode", Mock(side_effect=cv2.error("failed")))
    with pytest.raises(ApplicationError, match="Cannot save"):
        save_panorama(panorama, tmp_path / "out.png", [])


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


def test_read_permission_error(
    monkeypatch: pytest.MonkeyPatch,
    image_paths: list[Path],
) -> None:
    monkeypatch.setattr(
        Path, "read_bytes", Mock(side_effect=PermissionError("denied"))
    )
    with pytest.raises(ApplicationError, match="Cannot read"):
        load_images(image_paths)


def test_decode_exception(
    monkeypatch: pytest.MonkeyPatch,
    image_paths: list[Path],
) -> None:
    monkeypatch.setattr(cv2, "imdecode", Mock(side_effect=cv2.error("failed")))
    with pytest.raises(ApplicationError, match="Cannot read"):
        load_images(image_paths)


def test_stitching_success(stitch_mock: Mock, panorama: Image) -> None:
    images = [panorama, panorama]
    assert app.stitch_panorama(images) is panorama
    stitch_mock.assert_called_once_with(images)


@pytest.mark.parametrize("status", [1, 2, 3, 99])
def test_stitching_failure(
    stitch_mock: Mock,
    status: int,
    panorama: Image,
) -> None:
    stitch_mock.return_value = (status, None)
    with pytest.raises(ApplicationError, match="Stitching failed"):
        app.stitch_panorama([panorama, panorama])


def test_stitching_opencv_exception(
    stitch_mock: Mock,
    panorama: Image,
) -> None:
    stitch_mock.side_effect = cv2.error("failure")
    with pytest.raises(ApplicationError, match="OpenCV stitching failed"):
        app.stitch_panorama([panorama, panorama])


@pytest.mark.parametrize("result", [
    None, (0,), (False, None), ("0", None), (0, None),
    (0, np.zeros((0, 3, 3), dtype=np.uint8)),
    (0, np.zeros((3, 3), dtype=np.uint8)),
    (0, np.zeros((3, 3, 4), dtype=np.uint8)),
    (0, np.zeros((3, 3, 3), dtype=np.float64)),
])
def test_invalid_stitching_result(
    stitch_mock: Mock,
    result: object,
    panorama: Image,
) -> None:
    stitch_mock.return_value = result
    with pytest.raises(ApplicationError):
        app.stitch_panorama([panorama, panorama])


def test_invalid_panorama_not_saved(tmp_path: Path) -> None:
    with pytest.raises(ApplicationError, match="non-empty"):
        save_panorama(None, tmp_path / "out.png", [])
    assert not (tmp_path / "out.png").exists()


def test_missing_stitching(
    monkeypatch: pytest.MonkeyPatch,
    panorama: Image,
) -> None:
    monkeypatch.delattr(app.stitching, "stitch_images", raising=False)
    with pytest.raises(ApplicationError, match="Stitching is unavailable"):
        app.stitch_panorama([panorama, panorama])


def test_cli_success(
    image_paths: list[Path],
    tmp_path: Path,
    stitch_mock: Mock,
    panorama: Image,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "results" / "panorama.png"
    code = app.main([
        "--images", *map(str, image_paths), "--output", str(output),
    ])
    assert code == 0
    assert str(output.resolve()) in capsys.readouterr().out
    decoded = cv2.imdecode(np.frombuffer(output.read_bytes(), np.uint8), 1)
    np.testing.assert_array_equal(decoded, panorama)
    loaded = stitch_mock.call_args.args[0]
    for actual, expected in zip(loaded, load_images(image_paths), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_cli_directory(
    tmp_path: Path,
    image_paths: list[Path],
    stitch_mock: Mock,
) -> None:
    output = tmp_path / "results" / "panorama.png"
    code = app.main(["--input-dir", str(tmp_path), "--output", str(output)])
    assert code == 0
    expected = load_images(list(reversed(image_paths)))
    loaded = stitch_mock.call_args.args[0]
    for actual, image in zip(loaded, expected, strict=True):
        np.testing.assert_array_equal(actual, image)


def test_cli_runtime_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = app.main(["--input-dir", str(tmp_path), "--output", "out.png"])
    assert code == 1
    error = capsys.readouterr().err
    assert "At least two" in error
    assert "Traceback" not in error


def test_cli_stitching_failure(
    image_paths: list[Path],
    tmp_path: Path,
    stitch_mock: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stitch_mock.return_value = (1, None)
    output = tmp_path / "out.png"
    assert app.main([
        "--images", *map(str, image_paths), "--output", str(output),
    ]) == 1
    assert not output.exists()
    assert "Stitching failed" in capsys.readouterr().err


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


def test_module_help_from_repository_root() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "src.app", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    flags = ("--images", "--input-dir", "--output", "--show")
    assert all(flag in result.stdout for flag in flags)


def test_module_missing_arguments() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "src.app"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert "error:" in result.stderr


def test_directory_permission_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        Path, "iterdir", Mock(side_effect=PermissionError("denied"))
    )
    with pytest.raises(ApplicationError, match="Cannot access input"):
        collect_paths(None, tmp_path)


def test_output_directory_permission_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    panorama: Image,
) -> None:
    monkeypatch.setattr(
        Path, "mkdir", Mock(side_effect=PermissionError("denied"))
    )
    with pytest.raises(ApplicationError, match="Cannot save"):
        save_panorama(panorama, tmp_path / "new" / "out.png", [])


def test_incomplete_write_removed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    panorama: Image,
) -> None:
    output = tmp_path / "out.png"
    original_open = Path.open

    def short_write(path: Path, mode: str) -> Mock:
        stream = original_open(path, mode)
        wrapped = Mock(wraps=stream)
        wrapped.write = lambda data: stream.write(data[:5])
        context = Mock()
        context.__enter__ = Mock(return_value=wrapped)
        context.__exit__ = Mock(side_effect=lambda *args: stream.close())
        return context

    monkeypatch.setattr(Path, "open", short_write)
    with pytest.raises(ApplicationError, match="Incomplete panorama write"):
        save_panorama(panorama, output, [])
    assert not output.exists()


def test_no_display_without_show(
    monkeypatch: pytest.MonkeyPatch,
    image_paths: list[Path],
    tmp_path: Path,
    stitch_mock: Mock,
) -> None:
    from src import visualization

    display = Mock()
    monkeypatch.setattr(visualization, "show_panorama", display)
    assert app.main([
        "--images", *map(str, image_paths),
        "--output", str(tmp_path / "out.png"),
    ]) == 0
    display.assert_not_called()


def test_visualization_failure_closes_figure(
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
    monkeypatch.setattr(
        plt, "show", Mock(side_effect=RuntimeError("display unavailable"))
    )
    with pytest.raises(ApplicationError, match="Cannot display"):
        show_panorama(panorama)
    assert not plt.fignum_exists(figure.number)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path rules")
@pytest.mark.parametrize("name", ["NUL.png", "out.png:extra.png"])
def test_reserved_windows_output(tmp_path: Path, name: str) -> None:
    with pytest.raises(ApplicationError, match="reserved"):
        validate_output(tmp_path / name, [])


@pytest.mark.parametrize("backend, show, exit_code", [
    ("Agg", False, 0),
    ("Agg", True, 1),
    ("invalid_backend", True, 1),
])
def test_headless_process(
    tmp_path: Path,
    image_paths: list[Path],
    panorama: Image,
    backend: str,
    show: bool,
    exit_code: int,
) -> None:
    output = tmp_path / "out.png"
    script = (
        "import runpy; from src import stitching; "
        "stitching.stitch_images = lambda images: (0, images[0]); "
        "runpy.run_module('src.app', run_name='__main__')"
    )
    command = [
        sys.executable, "-c", script, "--images", *map(str, image_paths),
        "--output", str(output),
    ]
    if show:
        command.append("--show")
    result = subprocess.run(
        command, cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "MPLBACKEND": backend},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == exit_code
    assert "Traceback" not in result.stderr
    assert str(output) in result.stdout
    decoded = cv2.imdecode(np.frombuffer(output.read_bytes(), np.uint8), 1)
    np.testing.assert_array_equal(decoded, panorama)
    if show:
        assert "Error:" in result.stderr
    else:
        assert not result.stderr


def test_tk_display_failure(
    monkeypatch: pytest.MonkeyPatch,
    plotting: None,
    panorama: Image,
) -> None:
    tkinter = pytest.importorskip("tkinter")
    from matplotlib import pyplot as plt
    from matplotlib.backends.registry import backend_registry
    from src.visualization import show_panorama

    monkeypatch.setattr(
        backend_registry, "resolve_backend",
        Mock(return_value=("tkagg", "tk")),
    )
    monkeypatch.setattr(
        plt, "subplots", Mock(side_effect=tkinter.TclError("no display"))
    )
    with pytest.raises(ApplicationError, match="Cannot display"):
        show_panorama(panorama)
