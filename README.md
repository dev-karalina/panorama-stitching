# Panorama Stitching

## Project overview

We are developing a Python application that combines multiple overlapping images into a panorama using OpenCV. This is our group project for the Technika Obrazowa course at Warsaw University of Technology.

The application layer supports command-line input, image validation, output saving and optional visualization. The stitching module is still empty, so generating real panoramas depends on Member 1's implementation. Application tests use mocked stitching results.

## Technology stack

- Python 3.13
- OpenCV (`opencv-python`) for image processing and stitching
- NumPy (`numpy`) for numerical operations
- scikit-image for image quality metrics
- Matplotlib (`matplotlib`) for visualization
- pytest for testing

## Dataset

We will use the Adobe Panoramas Dataset. Store downloaded images in `data/`; dataset files are excluded from version control.

## Quality evaluation

We will evaluate panorama quality using Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index (SSIM). Comparisons require appropriately aligned reference images of the same scene, cropped to the shared valid region and matched in dimensions, color representation and intensity range. Both metrics must use the correct data range.

## Installation

Install Git and Python 3.13, then clone the repository:

```bash
git clone https://github.com/dev-karalina/panorama-stitching.git
cd panorama-stitching
```

Create and activate a virtual environment on Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS (bash or zsh):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Install dependencies in the activated environment:

```bash
python -m pip install -r requirements.txt
```

## Running the application

Run commands from the repository root with the virtual environment activated:

```bash
python -m src.app --images image1.jpg image2.jpg image3.jpg --output results/panorama.jpg
python -m src.app --input-dir data/example --output results/panorama.png --show
python -m src.app --help
```

- `--images PATH [PATH ...]`: at least two images, in the supplied order.
- `--input-dir DIR`: load JPEG/PNG files directly inside a directory, sorted by filename without regard to case, with case-sensitive tie-breaking. Other extensions and nested directories are not loaded.
- `--output PATH`: required JPEG/PNG destination. Missing parent directories are created; existing files and input images are never overwritten.
- `--show`: display the saved panorama with Matplotlib. Normal execution does not open a window or require a graphical environment.

Choose exactly one of `--images` and `--input-dir`. Supported extensions are `.jpg`, `.jpeg` and `.png`, regardless of case. Relative and absolute paths are accepted; quote paths containing spaces. Images are decoded as 8-bit BGR without resizing. Unreadable or corrupted selected images cause an error rather than being skipped.

Successful execution prints the output path and returns exit code `0`. Argument errors return `2`; input, stitching, saving and display failures return `1`. If display fails, the saved panorama remains available. PNG output preserves pixel values; JPEG uses OpenCV's default lossy encoding.

### Stitching integration

The application expects `src.stitching.stitch_images(images)` to accept a list of full-resolution `uint8` BGR NumPy arrays and return `(status, panorama)`. Status must be an integer OpenCV stitching status (`cv2.Stitcher_OK` on success). A successful panorama must be a non-empty `uint8` array with shape `(height, width, 3)` in BGR order. OpenCV exceptions and unsuccessful statuses are reported as application errors.

Real end-to-end stitching remains unverified until this function is implemented.

### Quality evaluation

As mentioned before, we are using SSIM and MSE for quality evaluation. They are calculated with a standalone script that can calculate both of those parameters and write them to a file for later reference. You can run that program with a command as below
```bash
python -m src.evaluation PATH_TO_PANORAMA PATH_TO_TILESET
```
This will output a text file with all the calculated values and save it under the input image's name.
## Tests

```bash
python -m pytest -q
```

Application tests generate small images in temporary directories and mock the stitching interface. They require neither the dataset nor a graphical environment, and do not evaluate stitching quality or PSNR/SSIM.

## Project structure

```text
panorama-stitching/
|── data/                 # Local dataset storage (currently empty)
|── results/              # Generated outputs; contains .gitkeep
|── src/                  # Application modules; stitching/evaluation placeholders
|── tests/                # Application tests; stitching/evaluation test placeholders
|── .gitignore            # Files excluded from version control
|── README.md             # Project documentation
|── requirements.txt      # Python dependencies
```

Create `data/` locally after cloning; Git does not track empty directories. Dataset files and generated results are ignored, with exceptions for `data/README.md` and `results/.gitkeep`.

## Project milestones

- December 13, 2026 – initial implementation and preliminary testing.
- January 29, 2027 – final implementation, testing, evaluation and documentation.

## More recent articles for reference

While researching the topic of panorama stitching, we have stumbled upon two useful articles, that helped with understanding the basics of the subject and figuring out where to begin with this project. These articles were:

- [Image Stitching in OpenCV](https://www.opencvhelp.org/tutorials/advanced/image-stitching/)
- [CodeWalkthrough: Image Stitching with OpenCV](https://blog.thoughtsre.com/p/codewalkthrough-image-stitching-with)