import cv2
import mediapipe as mp
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=3,   
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)   
mp_drawing = mp.solutions.drawing_utils
tip_ids = [4, 8, 12, 16, 20]
cap = cv2.VideoCapture(0)   
while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb) 
    finger_count = 0
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm_list = []
            h,w,c = frame.shape
            for id, lm in enumerate(hand_landmarks.landmark):
                cx = int(lm.x * w)
                cy = int(lm.y * h)
                lm_list.append((cx, cy))
            if lm_list[tip_ids[0]][0] > lm_list[tip_ids[0] - 1][0]:
                finger_count += 1
            for i in range(1, 5):
                if lm_list[tip_ids[i]][1] < lm_list[tip_ids[i] - 2][1]:
                    finger_count += 1
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            cv2.rectangle(frame, (20, 20), (220, 120), (0, 255, 0), -1)
            cv2.putText(frame, f'Fingers:{finger_count}',(35,80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 225, 25), 2)
    cv2.imshow("Finger Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
import cv2
import mediapipe as mp
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=3,   
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)   
mp_drawing = mp.solutions.drawing_utils
tip_ids = [4, 8, 12, 16, 20]
cap = cv2.VideoCapture(0)   
while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb) 
    finger_count = 0
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm_list = []
            h,w,c = frame.shape
            for id, lm in enumerate(hand_landmarks.landmark):
                cx = int(lm.x * w)
                cy = int(lm.y * h)
                lm_list.append((cx, cy))
            if lm_list[tip_ids[0]][0] > lm_list[tip_ids[0] - 1][0]:
                finger_count += 1
            for i in range(1, 5):
                if lm_list[tip_ids[i]][1] < lm_list[tip_ids[i] - 2][1]:
                    finger_count += 1
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            cv2.rectangle(frame, (20, 20), (220, 120), (0, 255, 0), -1)
            cv2.putText(frame, f'Fingers:{finger_count}',(35,80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 225, 25), 2)
    cv2.imshow("Finger Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()