# calculate the distance between the camera and the object
import cv2
import numpy as np

# === Camera calibration ===
FOCAL_LENGTH = 1184.0  # pixels
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
cx = IMAGE_WIDTH / 2
cy = IMAGE_HEIGHT / 2

cameraMatrix = np.array([
    [FOCAL_LENGTH, 0, cx],
    [0, FOCAL_LENGTH, cy],
    [0, 0, 1]
], dtype=np.float64)

distCoeffs = np.zeros((4, 1))  # assume no distortion

# === Real-world rectangle size (in mm) ===
RECT_WIDTH = 76.0
RECT_HEIGHT = 38.0

# 3D object points in mm (assume bottom-left origin)
objectPoints = np.array([
    [0, 0, 0],
    [RECT_WIDTH, 0, 0],
    [RECT_WIDTH, RECT_HEIGHT, 0],
    [0, RECT_HEIGHT, 0]
], dtype=np.float32)

# === Helper to normalize angle ===
def normalize_angle(rect):
    _, (w, h), angle = rect
    return angle if w < h else angle + 90

#2. Load and resize image
image = cv2.imread("captured_image_2.jpg")
image = cv2.resize(image, (640, 480))
blurred = cv2.GaussianBlur(image, (7, 7), 0)
cv2.imshow("1. Blurred - reduce noise", blurred)

#3. Convert to HSV
hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

#4. Yellow color mask - the masking values are important for the detection.
#lower_yellow = np.array([15, 40, 40])
#upper_yellow = np.array([40, 255, 255])
lower_yellow = np.array([20, 100, 100]) # brighter yellow threshold
upper_yellow = np.array([35, 255, 255]) # brighter yellow threshold
mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
cv2.imshow("2. Yellow Mask", mask)

#5.Morphology: dilation + closing
    #* dilation to connect weak edges for 3 iterations
    #* closing to fill small holes and clean up
kernel = np.ones((5, 5), np.uint8)
mask_dilated = cv2.dilate(mask, kernel, iterations=3)
mask_cleaned = cv2.morphologyEx(mask_dilated, cv2.MORPH_CLOSE, kernel)
cv2.imshow("3. after Morphology Change", mask_cleaned)

#6. Edge detection - Canny edge detection, it is not necessary since we are using contours
# it can visualize the edges
# but it is not necessary for the detection of the rectangles
edges = cv2.Canny(mask_cleaned, 50, 150)
cv2.imshow("4. Edges", edges)

#7. Contour detection
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#8. Output image
output = image.copy()

for cnt in contours:
    if cv2.contourArea(cnt) < 300:
        continue

    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    box = np.int0(box)
    angle = normalize_angle(rect)

    # Get pixel height of the rectangle
    w, h = rect[1]
    pixel_height = min(w, h)  # use the shorter side

    # Estimate distance
    if pixel_height > 0:
        distance_mm = (REAL_HEIGHT_MM * FOCAL_LENGTH_PIXELS) / pixel_height
    else:
        distance_mm = float('inf')
    
    # Get image size and center (principal point)
    image_height, image_width = image.shape[:2]
    cx = image_width / 2 
    cy = image_height / 2

    # Get object center in image
    x_pixel, y_pixel = rect[0]

    # Estimate real-world X and Y from image plane
    x_mm = ((x_pixel - cx) * distance_mm) / FOCAL_LENGTH_PIXELS
    y_mm = ((y_pixel - cy) * distance_mm) / FOCAL_LENGTH_PIXELS

    # Draw angle and distance text
    center = tuple(np.int0(rect[0]))
    text_pos = (center[0] + 10, center[1] + 10)
    cv2.putText(output, f"{angle:.1f}°", text_pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    dist_text_pos = (center[0] + 10, center[1] + 35)
    cv2.putText(output, f"{distance_mm:.0f} mm", dist_text_pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Draw X and Y offset on image
    cv2.putText(output, f"X: {x_mm:.0f} mm", (center[0] + 10, center[1] + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(output, f"Y: {y_mm:.0f} mm", (center[0] + 10, center[1] + 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # Draw rectangle
    cv2.drawContours(output, [box], 0, (0, 0, 255), 2)  
    cv2.circle(output, (int(x_pixel), int(y_pixel)), 5, (255, 0, 0), -1)  # Draw center
    cv2.putText(output, f"({x_pixel:.0f}, {y_pixel:.0f})", (int(x_pixel) + 10, int(y_pixel) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)


# Display result
cv2.imshow("Detected Rectangle with Distance and Angle", output)
cv2.waitKey(0)
cv2.destroyAllWindows()
