import cv2
import numpy as np


CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 360

REAL_BALL_DIAMETER_CM = 7.6

# Replace this with your calibrated value.
# Formula:
# focal_length_pixels = (measured_ball_diameter_pixels * known_distance_cm) / real_ball_diameter_cm
FOCAL_LENGTH_PIXELS = 475.83026308119184


def create_yellow_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Increase the second value if reflections are detected as yellow.
    # Decrease it if the real ball becomes broken in the mask.
    lower_yellow = np.array([20, 130, 70])
    upper_yellow = np.array([35, 255, 255])

    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    kernel_small = np.ones((3, 3), np.uint8)
    kernel_big = np.ones((5, 5), np.uint8)

    mask_opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
    mask_eroded = cv2.erode(mask_opened, kernel_small, iterations=1)
    mask_dilated = cv2.dilate(mask_eroded, kernel_small, iterations=1)
    mask_cleaned = cv2.morphologyEx(mask_dilated, cv2.MORPH_CLOSE, kernel_big)

    return mask, mask_opened, mask_eroded, mask_dilated, mask_cleaned


def edge_method(image, mask_cleaned):
    edges = cv2.Canny(mask_cleaned, 50, 150)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    contour_display = image.copy()
    cv2.drawContours(contour_display, contours, -1, (255, 0, 0), 2)

    filtered_display = image.copy()
    final_display = image.copy()

    best_contour = None
    best_score = 0

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < 500:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / (perimeter * perimeter)

        (x, y), radius = cv2.minEnclosingCircle(contour)

        if radius < 10:
            continue

        if circularity > 0.6:
            cv2.drawContours(filtered_display, [contour], -1, (0, 255, 255), 2)

            score = area * circularity

            if score > best_score:
                best_score = score
                best_contour = contour

    result = {
        "detected": False,
        "center": None,
        "radius_pixels": None,
        "distance_cm": None,
        "x_error": None,
        "edges": edges,
        "contour_display": contour_display,
        "filtered_display": filtered_display,
        "final_display": final_display,
    }

    if best_contour is None:
        return result

    (x, y), radius = cv2.minEnclosingCircle(best_contour)
    center = (int(x), int(y))
    radius = int(radius)

    diameter_pixels = radius * 2
    distance_cm = (REAL_BALL_DIAMETER_CM * FOCAL_LENGTH_PIXELS) / diameter_pixels
    x_error = center[0] - (image.shape[1] // 2)
    x_cm = (x_error * distance_cm) / FOCAL_LENGTH_PIXELS

    cv2.circle(final_display, center, radius, (0, 255, 0), 2)
    cv2.circle(final_display, center, 5, (0, 0, 255), -1)
    cv2.putText(
        final_display,
        f"edge: x={x_error}, d={distance_cm:.1f}cm",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    result["detected"] = True
    result["center"] = center
    result["radius_pixels"] = radius
    result["distance_cm"] = distance_cm
    result["x_error"] = x_error
    result["x_cm"] = x_cm
    result["final_display"] = final_display

    return result


def area_method(image, mask_cleaned):
    contours, _ = cv2.findContours(
        mask_cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    contour_display = image.copy()
    cv2.drawContours(contour_display, contours, -1, (255, 0, 0), 2)

    filtered_display = image.copy()
    final_display = image.copy()

    best_contour = None
    best_score = 0

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < 500:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / (perimeter * perimeter)

        if circularity < 0.65:
            continue

        (x, y), enclosing_radius = cv2.minEnclosingCircle(contour)

        circle_area = np.pi * enclosing_radius * enclosing_radius
        area_ratio = area / circle_area

        if area_ratio < 0.55:
            continue

        cv2.drawContours(filtered_display, [contour], -1, (0, 255, 255), 2)

        score = area * circularity * area_ratio

        if score > best_score:
            best_score = score
            best_contour = contour

    result = {
        "detected": False,
        "center": None,
        "radius_pixels": None,
        "distance_cm": None,
        "x_error": None,
        "contour_display": contour_display,
        "filtered_display": filtered_display,
        "final_display": final_display,
    }

    if best_contour is None:
        return result

    area = cv2.contourArea(best_contour)
    area_radius = np.sqrt(area / np.pi)

    moments = cv2.moments(best_contour)

    if moments["m00"] == 0:
        return result

    ball_x = int(moments["m10"] / moments["m00"])
    ball_y = int(moments["m01"] / moments["m00"])
    center = (ball_x, ball_y)

    diameter_pixels = area_radius * 2
    distance_cm = (REAL_BALL_DIAMETER_CM * FOCAL_LENGTH_PIXELS) / diameter_pixels
    x_error = ball_x - (image.shape[1] // 2)
    x_cm = (x_error * distance_cm) / FOCAL_LENGTH_PIXELS

    cv2.circle(final_display, center, int(area_radius), (0, 255, 0), 2)
    cv2.circle(final_display, center, 5, (0, 0, 255), -1)
    cv2.putText(
        final_display,
        f"area: x={x_error}, d={distance_cm:.1f}cm",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    result["detected"] = True
    result["center"] = center
    result["radius_pixels"] = area_radius
    result["distance_cm"] = distance_cm
    result["x_error"] = x_error
    result["x_cm"] = x_cm
    result["final_display"] = final_display

    return result


def print_result(method_name, result):
    print(f"---- {method_name} Method ----")

    if not result["detected"]:
        print("No ball detected")
        return

    print("Center:", result["center"])
    print("X error:", result["x_error"])
    print("X error cm:", result.get("x_cm", "N/A"))
    print("Radius pixels:", result["radius_pixels"])
    print("Distance cm:", result["distance_cm"])


def capture_image_from_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Could not open camera.")
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # These settings may or may not be accepted by your webcam driver.
    cap.set(cv2.CAP_PROP_BRIGHTNESS, 80)
    cap.set(cv2.CAP_PROP_CONTRAST, 40)
    cap.set(cv2.CAP_PROP_SATURATION, 70)

    print("Camera opened.")
    print("Press c to capture an image.")
    print("Press q to quit.")
    print("Camera width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print("Camera height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("Brightness:", cap.get(cv2.CAP_PROP_BRIGHTNESS))
    print("Contrast:", cap.get(cv2.CAP_PROP_CONTRAST))
    print("Saturation:", cap.get(cv2.CAP_PROP_SATURATION))

    captured_frame = None

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Could not read frame from camera.")
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        preview = frame.copy()

        cv2.putText(
            preview,
            "Press c to capture, q to quit",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Camera Preview", preview)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("c"):
            captured_frame = frame.copy()
            cv2.imwrite("captured_yellow_ball.jpg", captured_frame)
            print("Captured image saved as captured_yellow_ball.jpg")
            break

        if key == ord("q"):
            break

    cap.release()
    cv2.destroyWindow("Camera Preview")

    return captured_frame


def detect_yellow_ball_from_image(image):
    mask, mask_opened, mask_eroded, mask_dilated, mask_cleaned = create_yellow_mask(image)

    cv2.imshow("0. Captured Image", image)
    cv2.imshow("1. Raw Yellow Mask", mask)
    cv2.imshow("2. Opened Mask", mask_opened)
    cv2.imshow("3. Eroded Mask", mask_eroded)
    cv2.imshow("4. Dilated Mask", mask_dilated)
    cv2.imshow("5. Cleaned Mask", mask_cleaned)

    edge_result = edge_method(image, mask_cleaned)

    cv2.imshow("6-edge. Canny Edges", edge_result["edges"])
    cv2.imshow("7-edge. All Edge Contours", edge_result["contour_display"])
    cv2.imshow("8-edge. Filtered Edge Contours", edge_result["filtered_display"])
    cv2.imshow("9-edge. Final Edge Detection", edge_result["final_display"])

    area_result = area_method(image, mask_cleaned)

    cv2.imshow("6-area. All Area Contours", area_result["contour_display"])
    cv2.imshow("7-area. Filtered Area Contours", area_result["filtered_display"])
    cv2.imshow("8-area. Final Area Detection", area_result["final_display"])

    print_result("Edge", edge_result)
    print_result("Area", area_result)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    image = capture_image_from_camera()

    if image is None:
        print("No image captured.")
        return

    detect_yellow_ball_from_image(image)


if __name__ == "__main__":
    main()
