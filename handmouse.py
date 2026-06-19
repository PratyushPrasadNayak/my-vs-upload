import cv2
import mediapipe as mp
import pyautogui
import math
import time

# Camera window size
CAM_W = 1000
CAM_H = 700

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, CAM_W)
cap.set(4, CAM_H)

screen_w, screen_h = pyautogui.size()

last_click_time = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            # Index finger tip (8)
            index_tip = hand.landmark[8]

            # Thumb tip (4)
            thumb_tip = hand.landmark[4]

            ix = int(index_tip.x * w)
            iy = int(index_tip.y * h)

            tx = int(thumb_tip.x * w)
            ty = int(thumb_tip.y * h)

            # Draw points
            cv2.circle(frame, (ix, iy), 10, (0, 255, 0), -1)
            cv2.circle(frame, (tx, ty), 10, (255, 0, 0), -1)

            # Move mouse with index finger
            mouse_x = int(index_tip.x * screen_w)
            mouse_y = int(index_tip.y * screen_h)
            pyautogui.moveTo(mouse_x, mouse_y)

            # Distance between thumb and index
            distance = math.hypot(ix - tx, iy - ty)

            # Tap gesture -> Double Click
            if distance < 30:
                current_time = time.time()

                if current_time - last_click_time > 0.5:
                    pyautogui.doubleClick()
                    last_click_time = current_time

                    cv2.putText(
                        frame,
                        "DOUBLE CLICK",
                        (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        3
                    )

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()