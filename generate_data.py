import os
import cv2
import numpy as np

# Fix random seed so your dataset is reproducible
np.random.seed(42)

os.makedirs("data/good", exist_ok=True)
os.makedirs("data/defective", exist_ok=True)

IMG_SIZE = 400


def create_base_surface(size=IMG_SIZE):
    """Creates a realistic brushed-metal gray surface with subtle lighting and grain."""
    # Base gray metallic tone (BGR format in OpenCV)
    base = np.full((size, size, 3), 180, dtype=np.float32)

    # Subtle horizontal brushed-metal streaks
    streaks = np.random.normal(0, 6, (size, 1, 1))
    base += streaks

    # Subtle lighting gradient across the surface
    gradient = np.linspace(-15, 15, size).reshape(1, size, 1)
    base += gradient

    # Fine sensor noise
    noise = np.random.normal(0, 4, (size, size, 3))
    surface = np.clip(base + noise, 0, 255).astype(np.uint8)
    return surface


# 1. Generate 5 "good" (defect-free) images
for i in range(1, 6):
    img = create_base_surface()
    path = f"data/good/good_{i}.png"
    cv2.imwrite(path, img)

# 2. Generate 5 "defective" images with varied anomalies
for i in range(1, 6):
    img = create_base_surface()

    if i in (1, 3, 5):
        # Simulated scratch (jagged dark line)
        x1, y1 = np.random.randint(60, 150), np.random.randint(60, 150)
        x2, y2 = np.random.randint(220, 340), np.random.randint(200, 340)
        mid_x, mid_y = (x1 + x2) // 2 + np.random.randint(-20, 20), (y1 + y2) // 2 + np.random.randint(-20, 20)
        cv2.line(img, (x1, y1), (mid_x, mid_y), (45, 45, 45), thickness=3)
        cv2.line(img, (mid_x, mid_y), (x2, y2), (45, 45, 45), thickness=2)

    if i in (2, 4, 5):
        # Simulated dent / dark spot
        cx, cy = np.random.randint(100, 300), np.random.randint(100, 300)
        radius = np.random.randint(12, 24)
        cv2.circle(img, (cx, cy), radius, (35, 35, 40), thickness=-1)

    if i in (3, 4):
        # Simulated rust / color anomaly patch (brownish-orange in BGR)
        rx, ry = np.random.randint(90, 310), np.random.randint(90, 310)
        cv2.ellipse(img, (rx, ry), (28, 16), angle=np.random.randint(0, 180),
                    startAngle=0, endAngle=360, color=(40, 85, 165), thickness=-1)

    path = f"data/defective/defect_{i}.png"
    cv2.imwrite(path, img)

print("Generated 5 good images in data/good/ and 5 defective images in data/defective/")