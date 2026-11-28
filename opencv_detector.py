import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Minimum pixel area to count as a real defect (filters out tiny sensor noise)
MIN_DEFECT_AREA = 80


def detect_defects(image_path):
    """
    Runs classical OpenCV defect detection on a single image.
    Returns: (original_rgb, annotated_rgb, defect_count, defect_area_pct)
    """
    # 1. Load image in BGR (OpenCV's default) and keep an RGB copy for plotting
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    annotated = bgr.copy()

    # 2. Convert to grayscale & apply Gaussian blur to suppress surface grain
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Canny edge detection + morphological dilation to connect nearby edges
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)

    # 4. Find external contours of candidate defect regions
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    defect_count = 0
    total_defect_area = 0.0
    total_image_area = bgr.shape[0] * bgr.shape[1]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_DEFECT_AREA:
            continue

        defect_count += 1
        total_defect_area += area

        # Draw a red bounding box (BGR: Blue=0, Green=0, Red=255)
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), thickness=2)
        cv2.putText(
            annotated,
            f"Defect #{defect_count}",
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            thickness=2,
        )

    defect_area_pct = (total_defect_area / total_image_area) * 100.0
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return original_rgb, annotated_rgb, defect_count, defect_area_pct


def save_comparison(original_rgb, annotated_rgb, filename, defect_count, defect_area_pct, out_dir="outputs"):
    """Saves a side-by-side before/after comparison image."""
    os.makedirs(out_dir, exist_ok=True)
    status = "PASS" if defect_count == 0 else f"FAIL ({defect_count} defects, {defect_area_pct:.2f}% area)"

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Before (Original)")
    axes[0].axis("off")

    axes[1].imshow(annotated_rgb)
    axes[1].set_title(f"After (OpenCV) — {status}")
    axes[1].axis("off")

    plt.suptitle(f"Visual Inspection: {filename}", fontsize=12, fontweight="bold")
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"opencv_{filename}")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    image_paths = sorted(glob.glob("data/good/*.png") + glob.glob("data/defective/*.png"))

    print(f"{'Image':<20} | {'Defects':<8} | {'Area %':<8} | {'Status'}")
    print("-" * 55)

    for path in image_paths:
        fname = os.path.basename(path)
        orig, ann, count, pct = detect_defects(path)
        save_comparison(orig, ann, fname, count, pct)
        status = "PASS" if count == 0 else "FAIL"
        print(f"{fname:<20} | {count:<8} | {pct:<7.2f}% | {status}")

    print("\nSaved all before/after comparisons to outputs/")