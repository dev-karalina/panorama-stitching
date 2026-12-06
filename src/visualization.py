import cv2

from .errors import ApplicationError
from .image_io import Image


def show_panorama(panorama: Image) -> None:
    display_errors: tuple[type[Exception], ...] = (
        ImportError, RuntimeError, OSError, ValueError, cv2.error,
    )
    try:
        import matplotlib
        from matplotlib import pyplot as plt
        from matplotlib.backends.registry import backend_registry

        _, interactive = backend_registry.resolve_backend(
            matplotlib.get_backend()
        )
        if interactive is None:
            raise ApplicationError(
                "Visualization requires a graphical environment."
            )
        if interactive == "tk":
            from tkinter import TclError

            display_errors += (TclError,)
        figure = None
        try:
            figure, axes = plt.subplots(figsize=(12, 6))
            axes.imshow(
                cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB), aspect="equal"
            )
            axes.set_axis_off()
            figure.tight_layout()
            plt.show()
        finally:
            if figure is not None:
                plt.close(figure)
    except display_errors as exc:
        raise ApplicationError(f"Cannot display panorama: {exc}") from exc
