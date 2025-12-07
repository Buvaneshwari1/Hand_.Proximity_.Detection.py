import cv2
import numpy as np
import time
import random
import warnings
from playsound import playsound
import threading

warnings.filterwarnings("ignore")

# PARAMETERS
lower_skin = np.array([0, 30, 60], dtype=np.uint8)
upper_skin = np.array([20, 150, 255], dtype=np.uint8)
obj_x, obj_y, obj_w, obj_h = 300, 120, 200, 200
WARNING_MARGIN = 50

particles = []
sound_playing = False

# VIDEO WRITER SETUP
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = None

# FUNCTIONS
def play_danger_sound():
    global sound_playing
    if not sound_playing:
        sound_playing = True
        threading.Thread(
            target=lambda: (playsound("danger.wav"), reset_sound()),
            daemon=True
        ).start()

def reset_sound():
    global sound_playing
    time.sleep(0.5)
    sound_playing = False

def detect_hand(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    fingertip = None

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 1500:
            hull_indices = cv2.convexHull(largest, returnPoints=False)
            if hull_indices is not None and len(hull_indices) > 3:
                defects = cv2.convexityDefects(largest, hull_indices)
                if defects is not None:
                    max_far = 0
                    for i in range(defects.shape[0]):
                        _, _, f, d = defects[i, 0]
                        fx, fy = largest[f][0]
                        if d > max_far:
                            max_far = d
                            fingertip = (fx, fy)
                    if fingertip:
                        cv2.circle(frame, fingertip, 10, (0, 0, 255), -1)

    return fingertip

def update_particles(particles):
    new_particles = []
    for x, y, dx, dy, life in particles:
        x += dx
        y += dy
        life -= 1
        if life > 0:
            new_particles.append([x, y, dx, dy, life])
    return new_particles

def draw_particles(frame, particles):
    for x, y, dx, dy, life in particles:
        cv2.circle(frame, (int(x), int(y)), 5, (0, 0, 255), -1)

# CAMERA INITIALIZATION
cap = cv2.VideoCapture(0)
prev_frame_time = 0
cv2.namedWindow("Fun Hand Tracking - Danger Detection", cv2.WINDOW_NORMAL)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Initialize writer once
    if out is None:
        out = cv2.VideoWriter("hand_proximity_demo.mp4", fourcc, 10, (w, h))

    fingertip = detect_hand(frame)

    state = "SAFE"
    color = (0, 255, 0)

    if fingertip:
        fx, fy = fingertip

        if obj_x <= fx <= obj_x + obj_w and obj_y <= fy <= obj_y + obj_h:
            state = "DANGER"
            color = (0, 0, 255)
            for _ in range(5):
                particles.append([
                    fx, fy,
                    random.randint(-5, 5),
                    random.randint(-5, 5),
                    20
                ])
            play_danger_sound()

        elif (obj_x - WARNING_MARGIN <= fx <= obj_x + obj_w + WARNING_MARGIN and
              obj_y - WARNING_MARGIN <= fy <= obj_y + obj_h + WARNING_MARGIN):
            state = "WARNING"
            color = (0, 165, 255)

    if state == "WARNING":
        thickness = max(2, int(2 + 2 * np.sin(time.time() * 5)))
    elif state == "DANGER":
        thickness = max(2, int(2 + 3 * np.sin(time.time() * 20)))
    else:
        thickness = 2

    cv2.rectangle(
        frame,
        (obj_x, obj_y),
        (obj_x + obj_w, obj_y + obj_h),
        color,
        thickness
    )

    particles = update_particles(particles)
    draw_particles(frame, particles)

    cv2.putText(
        frame, f"STATE: {state}", (30, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3
    )

    if state == "DANGER":
        cv2.putText(
            frame, "DANGER DANGER", (30, 70),
            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4
        )

    new_frame_time = time.time()
    fps = int(1 / (new_frame_time - prev_frame_time + 1e-6))
    prev_frame_time = new_frame_time

    cv2.putText(
        frame, f"FPS: {fps}", (450, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
    )

    # WRITE FRAME TO VIDEO
    out.write(frame)

    cv2.imshow("Fun Hand Tracking - Danger Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break
cap.release()
out.release()
cv2.destroyAllWindows()