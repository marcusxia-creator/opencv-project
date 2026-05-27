import cv2
import numpy as np

# === Camera calibration ===
FOCAL_LENGTH = 143.0  # pixels (from prior calibration)
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
cx = IMAGE_WIDTH / 2
cy = IMAGE_HEIGHT / 2

cameraMatrix = np.array([
    [FOCAL_LENGTH, 0, cx],
    [0, FOCAL_LENGTH, cy],
    [0, 0, 1]
], dtype=np.float64)

distCoeffs = np.zeros((4, 1))  # assuming no lens distortion

# === Real-world rectangle size (in mm) ===
RECT_WIDTH = 89.0
RECT_HEIGHT = 38.0

# 3D object points in mm (assuming origin at top-left and clockwise)
objectPoints = np.array([
    [0, 0, 0],
    [RECT_WIDTH, 0, 0],
    [RECT_WIDTH, RECT_HEIGHT, 0],
    [0, RECT_HEIGHT, 0]
], dtype=np.float32)

# === Helper: Normalize angle from minAreaRect ===
def normalize_angle(rect):
    _, (w, h), angle = rect
    return angle if w < h else angle + 90

# === Helper: Sort box points clockwise ===
def sort_points_clockwise(pts):
    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:,1] - center[1], pts[:,0] - center[0])
    return pts[np.argsort(angles)]

# === Load and preprocess image ===
image = cv2.imread("captured_image.jpg")
image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT))
blurred = cv2.GaussianBlur(image, (7, 7), 0)
hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

# === Yellow mask ===
lower_yellow = np.array([20, 100, 100])
upper_yellow = np.array([35, 255, 255])
mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

# === Morphological operations ===
kernel = np.ones((5, 5), np.uint8)
mask_dilated = cv2.dilate(mask, kernel, iterations=3)
mask_cleaned = cv2.morphologyEx(mask_dilated, cv2.MORPH_CLOSE, kernel)

# === Canny edge detection ===
edges = cv2.Canny(mask_cleaned, 50, 150)

# === Find contours ===
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
output = image.copy()

for cnt in contours:
    if cv2.contourArea(cnt) < 300:
        continue

    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    box = np.array(box, dtype=np.float32)
    box = sort_points_clockwise(box)

    angle = normalize_angle(rect)
    center = tuple(np.int32(rect[0]))

    # Draw the rectangle
    cv2.drawContours(output, [box.astype(int)], 0, (0, 0, 255), 2)
    
    # Get center from minAreaRect
    center = tuple(np.int0(rect[0]))

    # Draw center point
    cv2.circle(output, center, 5, (255, 0, 0), -1)

    # Draw rectangle
    cv2.drawContours(output, [box.astype(int)], 0, (0, 0, 255), 2)

    # === Apply solvePnP ===
    success, rvec, tvec = cv2.solvePnP(objectPoints, box, cameraMatrix, distCoeffs)

    if success:
        x, y, z = tvec.flatten()

        # === Display results ===
        cv2.putText(output, f"{angle:.1f}°", (center[0] + 10, center[1] + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.putText(output, f"X: {x:.0f} mm", (center[0] + 10, center[1] + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(output, f"Y: {y:.0f} mm", (center[0] + 10, center[1] + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(output, f"Z: {z:.0f} mm", (center[0] + 10, center[1] + 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# === Show final image ===
cv2.imshow("Yellow Rectangle Pose Estimation", output)
cv2.waitKey(0)
cv2.destroyAllWindows()
