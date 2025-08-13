import numpy as np
import cv2
import face_recognition
import os
from datetime import datetime

path = 'ImagesAttendance'
images = []
classNames = []
myList = os.listdir(path)

for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

def markAttendance(name):
    with open('Attendance.csv', 'r+') as f:
        myDataList = f.readlines()
        nameList = []
        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{dtString}')

encodeListKnown = findEncodings(images)
print('Encoding Complete')

print("\nAvailable Filter Keys:")
print("g - Grayscale")
print("e - Histogram Equalization")
print("s - Gaussian Blur")
print("m - Median Blur")
print("b - Bilateral Filter")
print("c - Canny Edge Detection")
print("l - Laplacian Edge Detection")
print("x - Sobel X")
print("y - Sobel Y")
print("o - Original Image")
print("p - Save Screenshot")
print("q - Quit\n")

cap = cv2.VideoCapture(0)
filter_mode = 'original'
screenshot_count = 0

while True:
    success, img = cap.read()
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgEqualized = cv2.equalizeHist(imgGray)
    imgBlurred = cv2.GaussianBlur(img, (5, 5), 0)
    imgMedianBlur = cv2.medianBlur(img, 5)
    imgBilateral = cv2.bilateralFilter(img, 9, 75, 75)
    imgCanny = cv2.Canny(img, 100, 200)
    laplacian = cv2.Laplacian(imgGray, cv2.CV_64F)
    sobelX = cv2.Sobel(imgGray, cv2.CV_64F, 1, 0, ksize=5)
    sobelY = cv2.Sobel(imgGray, cv2.CV_64F, 0, 1, ksize=5)

    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            markAttendance(name)

    # Display based on filter_mode
    if filter_mode == 'gray':
        cv2.imshow("Filter View", imgGray)
    elif filter_mode == 'equalized':
        cv2.imshow("Filter View", imgEqualized)
    elif filter_mode == 'gaussian':
        cv2.imshow("Filter View", imgBlurred)
    elif filter_mode == 'median':
        cv2.imshow("Filter View", imgMedianBlur)
    elif filter_mode == 'bilateral':
        cv2.imshow("Filter View", imgBilateral)
    elif filter_mode == 'canny':
        cv2.imshow("Filter View", imgCanny)
    elif filter_mode == 'laplacian':
        cv2.imshow("Filter View", laplacian.astype(np.uint8))
    elif filter_mode == 'sobelx':
        cv2.imshow("Filter View", sobelX.astype(np.uint8))
    elif filter_mode == 'sobely':
        cv2.imshow("Filter View", sobelY.astype(np.uint8))
    else:
        cv2.imshow("Filter View", img)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('g'):
        filter_mode = 'gray'
    elif key == ord('e'):
        filter_mode = 'equalized'
    elif key == ord('s'):
        filter_mode = 'gaussian'
    elif key == ord('m'):
        filter_mode = 'median'
    elif key == ord('b'):
        filter_mode = 'bilateral'
    elif key == ord('c'):
        filter_mode = 'canny'
    elif key == ord('l'):
        filter_mode = 'laplacian'
    elif key == ord('x'):
        filter_mode = 'sobelx'
    elif key == ord('y'):
        filter_mode = 'sobely'
    elif key == ord('o'):
        filter_mode = 'original'
    elif key == ord('p'):
        cv2.imwrite(f'screenshot_{screenshot_count}.png', img)
        screenshot_count += 1
        print("Screenshot saved.")

cap.release()
cv2.destroyAllWindows()