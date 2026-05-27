import cv2

## ! read in img
image = cv2.imread('C:/Users/gxia/Desktop/yellow sample.jpg')         # Load image

## ! draw on images
cv2.rectangle(image,(50,50),(200,200),(255,0,0),2)    # blue rectangle
cv2.circle(image,(300,300),50,(0,255,0),-1)           # green filled circle
cv2.putText(image,"Hellow!",(50,400),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

cv2.imshow('My Image', image)             # Display image in window

cv2.waitKey( )                            # Wait for key press
cv2.destroyAllWindows()   

## !Capture web cam
cap = cv2.VideoCapture(1)  # 0 = default camera

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow('Webcam', frame)

    if cv2.waitKey(1) & 0xFF == ord('z'):  # Press 'q' to quit
        break

cap.release()
cv2.destroyAllWindows()

