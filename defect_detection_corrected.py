"""
Image defect detection along a selected vertical/diagonal line.

Dependencies:
    pip install opencv-python numpy matplotlib statsmodels python-docx

Example:
    python defect_detection.py --input-dir ./images --output-dir ./output
    python defect_detection.py --input-dir ./images --output-dir ./output --show-circles

The script creates, for each image:
    - intermediate processing images
    - a marked result image
    - diagnostic graphs
    - a CSV file with row measurements and detected segments

It also creates defect-report.docx in the output directory.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from statsmodels.nonparametric.smoothers_lowess import lowess
from docx import Document


# ---------------------------------------------------------------------------
# Configuration
# Change these values to suit your images.
# ---------------------------------------------------------------------------

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

CROP_LEFT = 1200
CROP_RIGHT = 1200
TOP_CROP = 70
BOTTOM_CROP = 85

CANNY_LOW = 20
CANNY_HIGH = 80

HOUGH_THRESHOLD = 20
MIN_LINE_LENGTH = 30
MAX_LINE_GAP = 20

STRIP_HALF_WIDTH = 20
LOWESS_WINDOW = 100
INITIAL_ROWS_FOR_THRESHOLD = 30
THRESHOLD_PERCENTAGE = 0.10

MERGE_GAP = 30
MIN_SEGMENT_LENGTH = 10
EDGE_MARGIN = 20
MIN_VERTICALITY = 0.01


Line = Tuple[int, int, int, int]
Segment = Tuple[int, int]


# ---------------------------------------------------------------------------
# Image loading and edge detection
# ---------------------------------------------------------------------------

def load_image(path: Path) -> np.ndarray:
    """Load an image from disk and return it as a BGR image."""
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not read image: {path}")

    print(f"[load] Loaded: {path.name}")
    print(f"[load] Size (width x height): {image.shape[1]} x {image.shape[0]}")
    return image


def detect_edges(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an image to grayscale, blur it, and detect Canny edges."""
    if image is None or image.size == 0:
        raise ValueError("Invalid or empty image supplied to detect_edges().")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)

    print("[step 2] Computed grayscale image and Canny edges.")
    return gray, edges


# ---------------------------------------------------------------------------
# Hough line detection
# ---------------------------------------------------------------------------

def find_reference_line(
    edges: np.ndarray,
    min_verticality: float = MIN_VERTICALITY,
) -> Tuple[Optional[Line], Optional[np.ndarray]]:
    """Find the strongest sufficiently vertical/diagonal Hough line."""
    if edges is None or edges.size == 0:
        print("[step 3] Empty edge image.")
        return None, None

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=MIN_LINE_LENGTH,
        maxLineGap=MAX_LINE_GAP,
    )

    if lines is None:
        print("[step 3] No Hough lines found.")
        return None, None

    candidates = []

    for raw_line in lines:
        x1, y1, x2, y2 = map(int, raw_line[0])
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))

        if length < MIN_LINE_LENGTH:
            continue

        verticality = abs(dy) / max(length, 1e-12)
        if verticality < min_verticality:
            continue

        score = verticality * length
        candidates.append((score, verticality, length, (x1, y1, x2, y2)))

    if not candidates:
        print("[step 3] No usable vertical/diagonal line found.")
        return None, lines

    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best_score, best_verticality, best_length, best_line = candidates[0]

    print(f"[step 3] Selected line: {best_line}")
    print(f"[step 3] Line length: {best_length:.2f}")
    print(f"[step 3] Verticality: {best_verticality:.3f}")
    print(f"[step 3] Score: {best_score:.2f}")

    return best_line, lines


def draw_hough_lines(
    image: np.ndarray,
    lines: Optional[np.ndarray],
) -> np.ndarray:
    """Draw all detected Hough lines on a copy of the image."""
    canvas = image.copy()
    if lines is None:
        return canvas

    for raw_line in lines:
        x1, y1, x2, y2 = map(int, raw_line[0])
        cv2.line(canvas, (x1, y1), (x2, y2), (0, 0, 225), 1)

    return canvas


def draw_reference_line(image: np.ndarray, best_line: Optional[Line]) -> np.ndarray:
    """Draw the selected reference line on a copy of the image."""
    canvas = image.copy()
    if best_line is None:
        return canvas

    x1, y1, x2, y2 = best_line
    cv2.line(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.circle(canvas, (x1, y1), 4, (0, 255, 0), -1)
    cv2.circle(canvas, (x2, y2), 4, (0, 255, 0), -1)
    return canvas


def x_position_on_line(line: Line, y: float) -> float:
    """Return the x-coordinate on a line at the supplied y-coordinate."""
    x1, y1, x2, y2 = map(float, line)
    dy = y2 - y1

    if abs(dy) < 1e-12:
        return (x1 + x2) / 2.0

    return x1 + ((y - y1) / dy) * (x2 - x1)


# ---------------------------------------------------------------------------
# Crop a strip around the reference line
# ---------------------------------------------------------------------------

def crop_strip_following_line(
    gray: np.ndarray,
    line: Line,
    half_width: int = STRIP_HALF_WIDTH,
    top_crop: int = TOP_CROP,
    bottom_crop: int = BOTTOM_CROP,
) -> Tuple[np.ndarray, int, int, int, int]:
    """
    Extract a strip around a vertical/diagonal line.

    Returns:
        strip, x_start, x_end, y_start, y_end
    """
    if gray is None or gray.size == 0:
        raise ValueError("Cannot crop an empty grayscale image.")
    if half_width <= 0:
        raise ValueError(f"half_width must be positive, got {half_width}")

    height, width = gray.shape[:2]
    y_start = max(0, int(top_crop))
    y_end = min(height, height - max(0, int(bottom_crop)))

    if y_end <= y_start:
        raise ValueError(
            f"Invalid vertical crop: y_start={y_start}, y_end={y_end}, "
            f"image height={height}"
        )

    x1, y1, x2, y2 = map(float, line)

    # For a nearly vertical line, a simple rectangular crop is sufficient.
    if abs(x2 - x1) < 1e-8:
        center_x = int(round((x1 + x2) / 2.0))
        x_start = max(0, center_x - half_width)
        x_end = min(width, center_x + half_width + 1)
        strip = gray[y_start:y_end, x_start:x_end].copy()

        if strip.size == 0:
            raise ValueError("Vertical strip crop produced an empty image.")

        print(
            f"[step 4] Vertical strip x=[{x_start}:{x_end}], "
            f"y=[{y_start}:{y_end}], shape={strip.shape}"
        )
        return strip, x_start, x_end, y_start, y_end

    # For a diagonal line, remap each output row to a location around the line.
    strip_width = 2 * half_width + 1
    rows = np.arange(y_start, y_end, dtype=np.float32)
    center_x = x1 + ((rows - y1) * (x2 - x1) / (y2 - y1))

    offsets = np.arange(-half_width, half_width + 1, dtype=np.float32)
    map_x = center_x[:, None] + offsets[None, :]
    map_y = np.repeat(rows[:, None], strip_width, axis=1)

    strip = cv2.remap(
        gray,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    x_start = max(0, int(np.floor(np.min(map_x))))
    x_end = min(width, int(np.ceil(np.max(map_x))) + 1)

    print("[step 4] Diagonal strip follows the selected line.")
    print(f"[step 4] Strip shape: {strip.shape}")
    return strip, x_start, x_end, y_start, y_end


def draw_strip_region(
    image: np.ndarray,
    line: Line,
    half_width: int,
    y_start: int,
    y_end: int,
) -> np.ndarray:
    """Draw the approximate strip region around the reference line."""
    canvas = image.copy()
    height, width = canvas.shape[:2]

    x_top = x_position_on_line(line, float(y_start))
    x_bottom = x_position_on_line(line, float(max(y_start, y_end - 1)))

    points = np.array(
        [
            [round(x_top - half_width), y_start],
            [round(x_top + half_width), y_start],
            [round(x_bottom + half_width), max(y_start, y_end - 1)],
            [round(x_bottom - half_width), max(y_start, y_end - 1)],
        ],
        dtype=np.int32,
    )

    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    cv2.polylines(canvas, [points], isClosed=True, color=(0, 255, 255), thickness=2)
    return canvas


# ---------------------------------------------------------------------------
# Row measurements, LOWESS smoothing, and anomaly detection
# ---------------------------------------------------------------------------

def calculate_row_sums(strip: np.ndarray) -> np.ndarray:
    """Calculate the sum of pixel intensities for each row."""
    if strip is None or strip.size == 0:
        raise ValueError("Cannot calculate row sums from an empty strip.")

    row_sums = strip.astype(np.float64).sum(axis=1)
    print(f"[step 5] Computed {len(row_sums)} row sums.")
    return row_sums


def lowess_smooth(data: np.ndarray, window_size: int) -> np.ndarray:
    """Smooth a one-dimensional signal using LOWESS."""
    values = np.asarray(data, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot smooth an empty data array.")
    if values.size < 3 or np.allclose(values, values[0]):
        return values.copy()

    # LOWESS frac must be between 0 and 1.
    frac = min(1.0, max(3.0 / len(values), float(window_size) / len(values)))

    try:
        smoothed = lowess(
            values,
            np.arange(len(values), dtype=np.float64),
            frac=frac,
            it=2,
            return_sorted=False,
        )
        smoothed = np.asarray(smoothed, dtype=np.float64)

        if smoothed.shape != values.shape or not np.all(np.isfinite(smoothed)):
            raise ValueError("LOWESS returned invalid values.")

        print("[LOWESS] Smoothing completed.")
        return smoothed
    except Exception as exc:
        print(f"[LOWESS] Smoothing failed ({exc}); using original signal.")
        return values.copy()


def compute_row_sum_difference(
    row_sums: np.ndarray,
    window_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the LOWESS-smoothed signal and absolute first difference."""
    if row_sums is None or len(row_sums) == 0:
        raise ValueError("Row sums are empty.")

    smoothed = lowess_smooth(row_sums, window_size)
    difference = np.diff(smoothed, prepend=smoothed[0])
    absolute_difference = np.abs(difference)

    print(
        f"[step 6] Absolute difference range: "
        f"{absolute_difference.min():.3f} to {absolute_difference.max():.3f}"
    )
    return smoothed, absolute_difference


def compute_threshold_from_initial_rows(
    absolute_difference: np.ndarray,
    initial_rows: int = INITIAL_ROWS_FOR_THRESHOLD,
    threshold_percentage: float = THRESHOLD_PERCENTAGE,
) -> float:
    """Calculate a threshold from the first part of the signal."""
    if absolute_difference is None or len(absolute_difference) == 0:
        raise ValueError("Cannot compute a threshold from an empty signal.")

    count = min(max(1, int(initial_rows)), len(absolute_difference))
    initial_values = absolute_difference[:count]
    initial_average = float(np.mean(initial_values))

    threshold = initial_average * (1.0 + float(threshold_percentage))

    print(f"[threshold] Initial average: {initial_average:.3f}")
    print(f"[threshold] Percentage: {threshold_percentage * 100:.1f}%")
    print(f"[threshold] Threshold: {threshold:.3f}")
    return threshold


def find_anomalous_segments(
    difference: np.ndarray,
    threshold: float,
    merge_gap: int = MERGE_GAP,
    min_segment_length: int = MIN_SEGMENT_LENGTH,
    edge_margin: int = EDGE_MARGIN,
) -> List[Segment]:
    """Find threshold-exceeding row ranges and merge nearby ranges."""
    if difference is None or len(difference) == 0:
        raise ValueError("Difference signal is empty.")

    n = len(difference)
    margin = min(max(0, int(edge_margin)), max(0, (n - 1) // 2))

    anomalous_rows = np.flatnonzero(np.asarray(difference) > threshold)
    anomalous_rows = anomalous_rows[
        (anomalous_rows >= margin) & (anomalous_rows < n - margin)
    ]

    print(f"[step 7] Threshold: {threshold:.3f}")
    print(f"[step 7] Anomalous rows: {len(anomalous_rows)}")

    if len(anomalous_rows) == 0:
        return []

    events: List[Segment] = []
    current_start = int(anomalous_rows[0])
    current_end = int(anomalous_rows[0])

    for row in anomalous_rows[1:]:
        row = int(row)
        if row - current_end <= merge_gap:
            current_end = row
        else:
            events.append((current_start, current_end))
            current_start = current_end = row

    events.append((current_start, current_end))

    segments = [
        (start, end)
        for start, end in events
        if end - start + 1 >= min_segment_length
    ]

    print(f"[step 7] Detected {len(segments)} anomalous segment(s).")
    return segments


# ---------------------------------------------------------------------------
# Diagnostic plots and output files
# ---------------------------------------------------------------------------

def save_diagnostic_graph(
    path: Path,
    row_sums: np.ndarray,
    smoothed: np.ndarray,
    difference: np.ndarray,
    segments: List[Segment],
    show_circles: bool = False,
) -> None:
    """Save row sums, smoothed signal, and difference in one diagnostic graph."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(row_sums, label="Row sums", linewidth=1)
    ax.plot(smoothed, label="LOWESS smoothed", linewidth=1.5, linestyle="--")
    ax.set_title("Row sums and LOWESS smoothing")
    ax.set_xlabel("Row index (top to bottom)")
    ax.set_ylabel("Pixel-intensity sum")
    ax.legend(loc="best")

    for start, end in segments:
        ax.axvspan(start, end, color="red", alpha=0.15)

        if show_circles:
            center = (start + end) / 2.0
            ellipse = Ellipse(
                (center, float(np.mean(smoothed))),
                width=max(1, end - start + 1),
                height=max(1, float(np.ptp(smoothed)) * 0.08),
                edgecolor="red",
                facecolor="none",
                linewidth=1.5,
            )
            ax.add_patch(ellipse)

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[output] Saved diagnostic graph: {path}")


def save_single_series_plot(
    path: Path,
    data: np.ndarray,
    title: str,
    color: str = "tab:blue",
    xlabel: str = "Row index (top to bottom)",
    ylabel: str = "Pixel value",
    linestyle: str = "-",
) -> None:
    """Save a simple one-series plot."""
    plt.figure(figsize=(8, 3))
    plt.plot(data, color=color, linewidth=1, linestyle=linestyle)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"[output] Saved plot: {path}")


def save_results_csv(
    path: Path,
    row_sums: np.ndarray,
    smoothed: np.ndarray,
    difference: np.ndarray,
    threshold: float,
    segments: List[Segment],
) -> None:
    """Save row measurements and segment labels to a CSV file."""
    anomalous = np.zeros(len(row_sums), dtype=int)

    for start, end in segments:
        anomalous[start : end + 1] = 1

    data = np.column_stack(
        [
            np.arange(len(row_sums)),
            row_sums,
            smoothed,
            difference,
            np.full(len(row_sums), threshold),
            anomalous,
        ]
    )

    header = "row,row_sum,smoothed,absolute_difference,threshold,is_anomalous"
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.6f")
    print(f"[output] Saved CSV: {path}")


def save_image(path: Path, image: np.ndarray) -> None:
    """Save an image and check whether writing succeeded."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Could not save image: {path}")


def mark_detected_segments(
    image: np.ndarray,
    original_line: Line,
    segments: List[Segment],
    y_offset: int,
    strip_half_width: int = STRIP_HALF_WIDTH,
    color: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Draw detected segment regions on the original image."""
    marked = image.copy()
    height, width = marked.shape[:2]

    for start, end in segments:
        y_top = int(y_offset + start)
        y_bottom = int(y_offset + end)

        x_top = x_position_on_line(original_line, float(y_top))
        x_bottom = x_position_on_line(original_line, float(y_bottom))

        points = np.array(
            [
                [round(x_top - strip_half_width), y_top],
                [round(x_top + strip_half_width), y_top],
                [round(x_bottom + strip_half_width), y_bottom],
                [round(x_bottom - strip_half_width), y_bottom],
            ],
            dtype=np.int32,
        )

        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)

        cv2.polylines(
            marked,
            [points],
            isClosed=True,
            color=color,
            thickness=thickness,
        )

    return marked


def generate_defect_report(
    all_results: List[dict],
    output_path: Path,
) -> None:
    """Create a Word report summarizing detected segments for each image."""
    document = Document()
    document.add_heading("Defect Detection Report", level=1)

    table = document.add_table(rows=1, cols=4)
    table.style = "Table Grid"

    headers = ["Image name", "Number of defects", "Defect ID", "Length (px)"]
    for cell, heading in zip(table.rows[0].cells, headers):
        cell.text = heading

    for result in all_results:
        defects = result["defects"]

        if not defects:
            row = table.add_row().cells
            row[0].text = result["image_name"]
            row[1].text = "0"
            row[2].text = "-"
            row[3].text = "-"
            continue

        for defect in defects:
            row = table.add_row().cells
            row[0].text = result["image_name"]
            row[1].text = str(len(defects))
            row[2].text = str(defect["id"])
            row[3].text = str(defect["length_px"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(output_path))
    print(f"[output] Saved Word report: {output_path}")


# ---------------------------------------------------------------------------
# Main processing pipeline
# ---------------------------------------------------------------------------

def process_image(
    image_path: Path,
    output_dir: Path,
    show_circles: bool = False,
) -> Optional[dict]:
    """Run the complete defect-detection pipeline on one image."""
    image_output_dir = output_dir / image_path.stem
    image_output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"[process] {image_path.name}")
    print("=" * 70)

    original = load_image(image_path)
    processed = original.copy()

    height, width = processed.shape[:2]

    # Apply the requested left/right crop, but avoid invalid slicing.
    x_start = min(max(0, CROP_LEFT), width - 1)
    x_end = max(x_start + 1, width - max(0, CROP_RIGHT))
    if x_end <= x_start:
        raise ValueError(
            f"Left/right crop removes the full image. Image width={width}; "
            f"CROP_LEFT={CROP_LEFT}; CROP_RIGHT={CROP_RIGHT}. "
            "Adjust the crop constants near the top of the script."
        )

    y_start = min(max(0, TOP_CROP), height - 1)
    y_end = max(y_start + 1, height - max(0, BOTTOM_CROP))
    if y_end <= y_start:
        raise ValueError("Top/bottom crop removes the full image.")

    processed = processed[y_start:y_end, x_start:x_end].copy()
    save_image(image_output_dir / "01_cropped.png", processed)

    gray, edges = detect_edges(processed)
    save_image(image_output_dir / "02_gray.png", gray)
    save_image(image_output_dir / "03_edges.png", edges)

    best_line, all_lines = find_reference_line(edges)
    save_image(
        image_output_dir / "04_all_hough_lines.png",
        draw_hough_lines(processed, all_lines),
    )

    if best_line is None:
        print("[process] No usable reference line; skipping this image.")
        return None

    save_image(
        image_output_dir / "05_selected_line.png",
        draw_reference_line(processed, best_line),
    )

    strip, _, _, strip_y_start, _ = crop_strip_following_line(
        gray,
        best_line,
        STRIP_HALF_WIDTH,
        top_crop=0,  # y-cropping is already applied above
        bottom_crop=0,
    )

    # Save the strip and the strip region overlay.
    save_image(image_output_dir / "06_strip.png", strip)
    save_image(
        image_output_dir / "07_strip_region.png",
        draw_strip_region(
            processed,
            best_line,
            STRIP_HALF_WIDTH,
            strip_y_start,
            strip_y_start + strip.shape[0],
        ),
    )

    row_sums = calculate_row_sums(strip)
    save_single_series_plot(
        image_output_dir / "08_row_sums.png",
        row_sums,
        "Row sums",
        color="red",
        ylabel="Pixel-intensity sum",
    )

    smoothed, absolute_difference = compute_row_sum_difference(
        row_sums,
        LOWESS_WINDOW,
    )

    save_single_series_plot(
        image_output_dir / "09_row_sums_lowess.png",
        smoothed,
        "Row sums with LOWESS smoothing",
        color="tab:blue",
        ylabel="Pixel-intensity sum",
    )
    save_single_series_plot(
        image_output_dir / "10_absolute_difference.png",
        absolute_difference,
        "Absolute difference after LOWESS smoothing",
        color="darkgreen",
        ylabel="Absolute difference",
    )

    threshold = compute_threshold_from_initial_rows(
        absolute_difference,
        INITIAL_ROWS_FOR_THRESHOLD,
        THRESHOLD_PERCENTAGE,
    )

    segments = find_anomalous_segments(
        absolute_difference,
        threshold,
        MERGE_GAP,
        MIN_SEGMENT_LENGTH,
        EDGE_MARGIN,
    )

    # Convert the selected line from cropped-image coordinates to original-image
    # coordinates. Segment rows are relative to the extracted strip.
    x1, y1, x2, y2 = best_line
    original_line = (
        x1 + x_start,
        y1 + y_start,
        x2 + x_start,
        y2 + y_start,
    )

    marked = mark_detected_segments(
        original,
        original_line,
        segments,
        y_offset=y_start + strip_y_start,
        strip_half_width=STRIP_HALF_WIDTH,
    )

    save_diagnostic_graph(
        image_output_dir / "11_diagnostic_graph.png",
        row_sums,
        smoothed,
        absolute_difference,
        segments,
        show_circles,
    )
    save_image(image_output_dir / "12_marked_result.png", marked)

    save_results_csv(
        image_output_dir / "13_results.csv",
        row_sums,
        smoothed,
        absolute_difference,
        threshold,
        segments,
    )

    defect_info = []
    for index, (start, end) in enumerate(segments, start=1):
        defect_info.append(
            {
                "id": index,
                "start_row": start,
                "end_row": end,
                "length_px": end - start + 1,
                "width_px": STRIP_HALF_WIDTH * 2 + 1,
            }
        )

    print(f"[done] Processed: {image_path.name}")
    print(f"[done] Defects detected: {len(defect_info)}")
    print(f"[done] Output folder: {image_output_dir}")

    return {
        "image_name": image_path.name,
        "defects": defect_info,
        "output_folder": str(image_output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect anomalous regions along a vertical/diagonal image line."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Folder containing input images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("defect_output"),
        help="Folder where results will be saved (default: defect_output).",
    )
    parser.add_argument(
        "--show-circles",
        action="store_true",
        help="Add ellipse highlights to the diagnostic graph.",
    )

    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Input folder does not exist: {args.input_dir}")

    image_paths = sorted(
        path
        for path in args.input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        print(f"[main] No supported image files found in: {args.input_dir}")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[main] Found {len(image_paths)} image(s).")

    all_results = []
    failed = 0

    for image_path in image_paths:
        try:
            result = process_image(
                image_path,
                args.output_dir,
                show_circles=args.show_circles,
            )
            if result is not None:
                all_results.append(result)
            else:
                failed += 1
        except KeyboardInterrupt:
            print("\n[main] Interrupted by user.")
            sys.exit(130)
        except Exception as exc:
            failed += 1
            print(f"[error] Failed to process {image_path.name}: {exc}")

    if all_results:
        report_path = args.output_dir / "defect-report.docx"
        generate_defect_report(all_results, report_path)

    print("\n" + "=" * 70)
    print(f"Finished. Successful: {len(all_results)}; failed/skipped: {failed}")
    print(f"Output directory: {args.output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
