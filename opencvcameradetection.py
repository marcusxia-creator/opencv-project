import cv2
def list_connected_camera(max_cameras =10):
    available_cameras = []
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available_cameras.append(i)
            cap.release()
    return available_cameras

cameras = list_connected_camera()
print(f'Connected camera indices:{cameras}')