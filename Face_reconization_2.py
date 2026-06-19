import cv2
import face_recognition
import numpy as np
import os
import mediapipe as mpss
from datetime import datetime

# ==========================
# OFFICE TIMING INPUT
# ==========================

office_start = input("Enter Office Start Time (HH:MM): ")
office_end = input("Enter Office End Time (HH:MM): ")

office_start = datetime.strptime(
    office_start,
    "%H:%M"
).time()

office_end = datetime.strptime(
    office_end,
    "%H:%M"
).time()

# ==========================
# LOAD IMAGES
# ==========================

path = "images"

images = []
classNames = []

for file in os.listdir(path):

    img = cv2.imread(f"{path}/{file}")

    if img is not None:

        images.append(img)

        classNames.append(
            os.path.splitext(file)[0]
        )

print("Loaded Persons:", classNames)

# ==========================
# FACE ENCODING
# ==========================

def findEncodings(images):

    encodeList = []

    for img in images:

        rgb = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        encodes = face_recognition.face_encodings(rgb)

        if len(encodes) > 0:

            encodeList.append(encodes[0])

    return encodeList

print("Encoding Faces...")

encodeListKnown = findEncodings(images)

print("Encoding Complete")

# ==========================
# MEDIAPIPE HAND
# ==========================

mpHands = mp.solutions.hands

hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==========================
# FINGER COUNT
# ==========================

def countFingers(img):

    imgRGB = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(imgRGB)

    fingers = 0

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            lmList = []

            h, w, c = img.shape

            for id, lm in enumerate(
                handLms.landmark
            ):

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                lmList.append([cx, cy])

            if len(lmList) != 21:
                return 0

            # Thumb

            if lmList[4][0] > lmList[3][0]:
                fingers += 1

            # Other fingers

            tips = [8, 12, 16, 20]

            for tip in tips:

                if lmList[tip][1] < lmList[tip - 2][1]:
                    fingers += 1

    return fingers

# ==========================
# ATTENDANCE FUNCTIONS
# ==========================

def markIn(name):

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    currentTime = datetime.now().strftime(
        "%H:%M:%S"
    )

    try:

        with open(
            "Attendance.csv",
            "r"
        ) as f:

            lines = f.readlines()

    except FileNotFoundError:

        with open(
            "Attendance.csv",
            "w"
        ) as f:

            f.write(
                "Name,Date,In_Time,Out_Time,Status\n"
            )

        lines = []

    for line in lines:

        data = line.strip().split(",")

        if len(data) >= 5:

            if (
                data[0] == name and
                data[1] == today
            ):
                return

    with open(
        "Attendance.csv",
        "a"
    ) as f:

        f.write(
            f"{name},{today},{currentTime},,Present\n"
        )

    print(name, "IN Marked")

def markOut(name):

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    currentTime = datetime.now().strftime(
        "%H:%M:%S"
    )

    try:

        with open(
            "Attendance.csv",
            "r"
        ) as f:

            lines = f.readlines()

    except FileNotFoundError:

        return

    updated = []

    for line in lines:

        data = line.strip().split(",")

        if len(data) >= 5:

            if (
                data[0] == name and
                data[1] == today
            ):

                if data[3] == "":
                    data[3] = currentTime

                line = ",".join(data)

        updated.append(line)

    with open(
        "Attendance.csv",
        "w"
    ) as f:

        for row in updated:

            if row.endswith("\n"):
                f.write(row)
            else:
                f.write(row + "\n")

    print(name, "OUT Marked")

# ==========================
# WEBCAM
# ==========================

cap = cv2.VideoCapture(0)

attendance_mode = "IN"

print("Press I for IN Attendance")
print("Press O for OUT Attendance")
print("Press Q to Quit")

while True:

    success, img = cap.read()

    if not success:
        break

    imgSmall = cv2.resize(
        img,
        (0, 0),
        None,
        0.25,
        0.25
    )

    imgSmall = cv2.cvtColor(
        imgSmall,
        cv2.COLOR_BGR2RGB
    )

    facesCurFrame = (
        face_recognition.face_locations(
            imgSmall
        )
    )

    encodesCurFrame = (
        face_recognition.face_encodings(
            imgSmall,
            facesCurFrame
        )
    )

    fingers = countFingers(img)

    current_time = datetime.now().time()

    for encodeFace, faceLoc in zip(
        encodesCurFrame,
        facesCurFrame
    ):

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

            name = classNames[
                matchIndex
            ].upper()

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

            cv2.putText(
                img,
                name,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # IN ATTENDANCE

            if attendance_mode == "IN":

                if current_time >= office_start:

                    if fingers == 5:

                        markIn(name)

            # OUT ATTENDANCE

            elif attendance_mode == "OUT":

                if current_time >= office_end:

                    if fingers == 1:

                        markOut(name)

    cv2.putText(
        img,
        f"MODE : {attendance_mode}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 0),
        2
    )

    cv2.putText(
        img,
        f"FINGERS : {fingers}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 0),
        2
    )

    cv2.imshow(
        "Face Attendance System",
        img
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord('i'):
        attendance_mode = "IN"

    elif key == ord('o'):
        attendance_mode = "OUT"

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()