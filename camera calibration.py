import cv2
import numpy as np
import glob

# Set the number of inner corners per chessboard row and column
chessboard_size = (9, 6)  # inner corners
square_size = 1.0         # in any unit (e.g., cm)

# Prepare 3D object points (0,0,0), (1,0,0), ..., (8,5,0)
objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0],
                      0:chessboard_size[1]].T.reshape(-1, 2)
objp *= square_size

objpoints = []  # 3D points in real world
imgpoints = []  # 2D points in image plane

# Load calibration images
images = glob.glob('calib_images/*.jpg')

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Find the chess board corners
    ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

    # If found, save object/image points
    if ret:
        objpoints.append(objp)
        imgpoints.append(corners)

        # Draw and display the corners
        cv2.drawChessboardCorners(img, chessboard_size, corners, ret)
        cv2.imshow('Chessboard', img)
        cv2.waitKey(100)

cv2.destroyAllWindows()

# Run calibration
ret, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None)

print("Camera matrix:\n", cameraMatrix)
print("Distortion coefficients:\n", distCoeffs)
print("Rotation vectors:\n", rvecs)
print("Translation vectors:\n", tvecs)
# Save the calibration results
np.savez('camera_calibration.npz', cameraMatrix=cameraMatrix,
         distCoeffs=distCoeffs, rvecs=rvecs, tvecs=tvecs)   
# Load the calibration results
calibration_data = np.load('camera_calibration.npz')
cameraMatrix = calibration_data['cameraMatrix'] 
distCoeffs = calibration_data['distCoeffs']
rvecs = calibration_data['rvecs']
tvecs = calibration_data['tvecs']
# Test the calibration
test_image = cv2.imread('test_image.jpg')
test_image = cv2.resize(test_image, (640, 480))

hsv = cv2.cvtColor(test_image, cv2.COLOR_BGR2HSV)
lower_yellow = np.array([20, 100, 100])
upper_yellow = np.array([35, 255, 255])
mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
kernel = np.ones((5, 5), np.uint8)
mask_dilated = cv2.dilate(mask, kernel, iterations=3)
mask_cleaned = cv2.morphologyEx(mask_dilated, cv2.MORPH_CLOSE, kernel)
edges = cv2.Canny(mask_cleaned, 50, 150)
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for cnt in contours:
    if cv2.contourArea(cnt) > 1000:  # filter small areas
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        cv2.drawContours(test_image, [box], 0, (0, 255, 0), 2)

        # Get the rotation and translation vectors
        _, rvec, tvec = cv2.solvePnP(objp, box, cameraMatrix, distCoeffs)

        # Project the 3D points to the image plane
        imgpts, _ = cv2.projectPoints(objp, rvec, tvec, cameraMatrix, distCoeffs)
        imgpts = np.int32(imgpts).reshape(-1, 2)
        for i in range(len(imgpts)):
            cv2.circle(test_image, tuple(imgpts[i]), 5, (255, 0, 0), -1)
cv2.imshow('Test Image', test_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# This code performs camera calibration using chessboard images, computes the camera matrix and distortion coefficients, and tests the calibration on a new image. It also includes image processing steps to detect yellow objects in the test image.
# The code uses OpenCV for image processing and camera calibration. It first prepares 3D object points based on the chessboard pattern, then finds the chessboard corners in the calibration images, and finally runs the calibration to obtain the camera matrix and distortion coefficients. The results are saved to a file for later use.

# The test image is processed to detect yellow objects, and the camera calibration results are used to project 3D points onto the image plane. The detected contours and projected points are drawn on the test image for visualization.
# The code is structured to be modular, with clear sections for loading images, processing them, and performing camera calibration. It also includes comments to explain each step of the process.
# The code is designed to be run in an environment where OpenCV is installed and the necessary images are available in the specified directories.
# The code is intended for educational purposes and can be modified to suit specific needs, such as changing the chessboard size or the color range for object detection.
# The code can be further improved by adding error handling, optimizing the image processing steps, and providing a user interface for easier interaction.
# The code can be extended to include additional features such as saving the processed images, allowing for different calibration patterns, or integrating with other computer vision tasks.
# The code can also be adapted for real-time camera calibration and object detection using video streams, making it suitable for robotics and automation applications.
# The code can be used as a starting point for more complex computer vision projects, such as augmented reality, 3D reconstruction, or object tracking.
# The code can be further enhanced by adding functionality for saving and loading calibration results, allowing for easy reuse of the calibration data without needing to recalibrate each time.
# The code can be modified to include additional image processing techniques, such as filtering, edge detection, or feature extraction, to improve the accuracy of object detection and tracking.
# The code can be integrated with machine learning models for more advanced object recognition and classification tasks, enabling the development of intelligent systems that can understand and interact with their environment.
# The code can be used in various applications, including robotics, augmented reality, and computer vision research, making it a versatile tool for developers and researchers in the field.        