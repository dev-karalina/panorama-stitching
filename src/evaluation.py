import argparse

import time
import cv2
import numpy as np
from pathlib import Path
from skimage.metrics import structural_similarity

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def _load_gray(path, max_side):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape
    s = min(1.0, int(max_side) / max(h, w))
    new_size = (max(1, int(round(w * s))), max(1, int(round(h * s))))  # (width, height)
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)

def _make_detector():
    for name, norm in (("SIFT_create", cv2.NORM_L2),
                       ("ORB_create", cv2.NORM_HAMMING),
                       ("AKAZE_create", cv2.NORM_HAMMING)):
        fn = getattr(cv2, name, None)
        if fn is not None:
            return fn(), norm
    # OpenCV 2.4 style
    fn = getattr(cv2, "ORB", None)
    if fn is not None:
        return fn(), cv2.NORM_HAMMING
    raise RuntimeError(
        f"No feature detector found in cv2 {cv2.__version__} ({cv2.__file__}). "
        "Reinstall with: pip install opencv-python"
    )


def _list_tiles(tiles_dir):
    tiles_dir = Path(tiles_dir)
    if not tiles_dir.is_dir():
        raise NotADirectoryError(tiles_dir)
    return sorted(p for p in tiles_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def stitch_score(tiles_dir, stitched_path, max_side=2000):
    tile_paths = _list_tiles(tiles_dir)
    if not tile_paths:
        raise ValueError(f"No images found in {tiles_dir}")

    stitched = _load_gray(stitched_path, max_side)
    h, w = stitched.shape

    detector, norm = _make_detector()
    bf = cv2.BFMatcher(norm)
    k2, d2 = detector.detectAndCompute(stitched, None)

    results = []
    for path in tile_paths:
        tile = _load_gray(path, max_side)
        k1, d1 = detector.detectAndCompute(tile, None)
        if d1 is None or d2 is None:
            print(f"{path.name}: no features found, skipped")
            continue

        pairs = [p for p in bf.knnMatch(d1, d2, k=2) if len(p) == 2]
        good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
        if len(good) < 10:
            print(f"{path.name}: could not locate in stitched image, skipped")
            continue

        src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if H is None:
            continue

        warped = cv2.warpPerspective(tile, H, (w, h))
        mask = cv2.warpPerspective(np.full(tile.shape, 255, np.uint8), H, (w, h)) > 250
        mask = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        if mask.sum() < 1000:
            continue

        _, smap = structural_similarity(warped, stitched, data_range=255, full=True)
        mse = np.mean((warped[mask].astype(float) - stitched[mask].astype(float)) ** 2)
        results.append((smap[mask].mean(), mse, mask.sum()))

    if not results:
        return None
    s, m, n = zip(*results)
    return {
        "ssim": float(np.average(s, weights=n)),
        "mse": float(np.average(m, weights=n)),
        "tiles_used": f"{len(results)}/{len(tile_paths)}",
    }
parser = argparse.ArgumentParser(description='Stitched picture evaluation, TO 26L')

parser.add_argument("filepath", help='Filepath (absolute path)')
parser.add_argument("tile",  help="Tiles path (absolute path)")

args = parser.parse_args()
print(args.filepath, args.tile)
filename = args.filepath.split('/')[-1]
image = cv2.imread(args.filepath)

tilepath = args.tile
filepath = args.filepath

begin = time.time()
result= stitch_score(tilepath,filepath)
end = time.time()

elapsed = end-begin
ssim_calculated = result["ssim"]
mse = result["mse"]
used_tiles = result["tiles_used"]

name_file = filename.split(".")[0]

with open(f"results/{name_file}.txt", 'w') as file:
    file.writelines("------------------")
    file.writelines("Stitched picture evaluation")
    file.writelines("------------------")
    file.write("\n")
    file.write("File name: " + filename + "\n")
    file.write(f"SSIM = {ssim_calculated}"+" \n")
    file.write(f"MSE = {mse}"+" \n")
    file.write(f"Tiles used = {used_tiles}"+" \n")
    file.write(f"Time elapsed = {elapsed} \n")


