import cv2
import numpy as np

cap=cv2.VideoCapture(1)

print("press SPACE to take a snaphot, or Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    
    """ show the live webcam frame and take a screen shot for processing
    cv2.imshow('Live WebCam',frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord(' '):
        snapshot = frame.copy()
        break
    elif key == ord('q'):
        cap.release()
        cv2.destroyAllWindows()
        exit()
    cap.release
    cv2.destroyAllWindows()
    """

    # Load image
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Threshold: Detect black shape on white/light background
    _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        # Filter small contours
        if cv2.contourArea(contour) > 500 and cv2.contourArea(contour) < 1000 :
            # Fit a rotated rectangle to the contour
            rect = cv2.minAreaRect(contour)  # Returns ((center_x, center_y), (width, height), angle)
            box = cv2.boxPoints(rect)
            box = np.int0(box)

            ## Draw the box
            #cv2.drawContours(frame, [box], 0, (0, 255, 0), 2)

            # Get angle
            angle = rect[2]
            if rect[1][0] < rect[1][1]:  
                angle = 90 + angle
            cv2.drawContours(frame,[box],0,(0,255,0),2)
            
            # Display angle
            center = tuple(np.int0(rect[0]))
            cv2.putText(frame, f"{angle:.1f} deg", center, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Show result
    cv2.imshow('Live show Detected Shape and Angle', frame)
        
    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release
cv2.destroyAllWindows()
