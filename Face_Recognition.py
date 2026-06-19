import cv2
import face_recognition
import numpy as np
import os
from datetime import datetime

# ==========================
# Load Images
# ==========================

path = 'images'

images = []
classNames = []

myList = os.listdir(path)

for cl in myList:
    img = cv2.imread(f'{path}/{cl}')
    images.append(img)
    classNames.append(os.path.splitext(cl)[0])

print("Loaded Persons:", classNames)

# ==========================
# Encode Faces
# ==========================

def findEncodings(images):
    encodeList = []

    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)

    return encodeList

# ==========================
# Attendance Function
# ==========================

def markAttendance(name):

    with open('Attendance.csv', 'a+') as f:

        f.seek(0)

        dataList = f.readlines()

        nameList = []

        for line in dataList:
            entry = line.split(',')
            nameList.append(entry[0])

        if name not in nameList:

            now = datetime.now()

            dtString = now.strftime('%H:%M:%S')

            f.writelines(f'\n{name},{dtString},Present')

            print(f"{name} Marked Present")

# ==========================
# Encode Known Faces
# ==========================

print("Encoding Faces...")
encodeListKnown = findEncodings(images)
print("Encoding Complete")

# ==========================
# Start Webcam
# ==========================

cap = cv2.VideoCapture(0)

while True:

    success, img = cap.read()

    imgSmall = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgSmall)
    encodesCurFrame = face_recognition.face_encodings(
        imgSmall,
        facesCurFrame
    )

    for encodeFace, faceLoc in zip(
            encodesCurFrame,
            facesCurFrame):

        matches = face_recognition.compare_faces(
            encodeListKnown,
            encodeFace
        )

        faceDis = face_recognition.face_distance(
            encodeListKnown,
            encodeFace
        )

        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:

            name = classNames[matchIndex].upper()

            y1, x2, y2, x1 = faceLoc

            y1 *= 4
            x2 *= 4
            y2 *= 4
            x1 *= 4

            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.rectangle(
                img,
                (x1, y2 - 35),
                (x2, y2),
                (0, 255, 0),
                cv2.FILLED
            )

            cv2.putText(
                img,
                name,
                (x1 + 6, y2 - 6),
                cv2.FONT_HERSHEY_COMPLEX,
                1,
                (255, 255, 255),
                2
            )

            markAttendance(name)

        else:

            y1, x2, y2, x1 = faceLoc

            y1 *= 4
            x2 *= 4
            y2 *= 4
            x1 *= 4

            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            cv2.putText(
                img,
                "UNKNOWN",
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_COMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

    cv2.imshow("Face Attendance System", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()