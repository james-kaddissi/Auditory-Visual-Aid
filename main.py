import cv2
import torch
import numpy as np
import pygame
import threading
import time

pygame.mixer.init()

def play_beep(frequency, duration=0.1, pan=0.5, volume=0.5):
    sample_rate = 44100
    n_samples = int(round(duration * sample_rate))
    buf = np.zeros((n_samples, 2), dtype=np.int16)
    max_sample = 32767

    left_volume = volume * (1.0 - pan)
    right_volume = volume * pan

    for s in range(n_samples):
        t = float(s) / sample_rate
        val = max_sample * 0.5 * np.sin(2 * np.pi * frequency * t)
        buf[s][0] = int(val * left_volume)
        buf[s][1] = int(val * right_volume)

    sound = pygame.sndarray.make_sound(buf)
    sound.play()

model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
model.eval()

KNOWN_OBJECTS = {
    0: ('height', 1700),
    1: ('width', 600),
    2: ('width', 1800),
    3: ('width', 700),
    9: ('height', 1500),
    11: ('diameter', 750),
    7: ('width', 2500),
    5: ('width', 2500),
    39: ('height', 1200),
    'default': ('height', 1200)
}

f = 10
h = 24
ih = 1080

focal_length = f * (ih / h)
object_average_height = 1700

camera_index = 0
cap = cv2.VideoCapture(camera_index)

if not cap.isOpened():
    print(f"Error: Could not open camera at index {camera_index}.")
    exit()

active_beats = {}
active_beats_bpm = {}
lock = threading.Lock()

def beat_manager(cls, frequency, bpm, pan):
    interval = 60.0 / bpm
    next_time = time.time()
    while True:
        with lock:
            if cls not in active_beats:
                break
        current_time = time.time()
        if current_time >= next_time:
            volume = 0.5 + (bpm - 60) / (180 - 60) * 0.5
            play_beep(frequency, duration=0.1, pan=pan, volume=volume)
            next_time += interval
        else:
            time.sleep(next_time - current_time)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = model(image)
    detections = results.xyxy[0].numpy()

    current_classes = set()

    for d in detections:
        x1, y1, x2, y2, conf, cls = d
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        conf = float(conf)
        cls = int(cls)

        if conf < 0.5:
            continue

        if cls not in KNOWN_OBJECTS:
            cls_key = 'default'
        else:
            cls_key = cls

        dimension_type, dimension_value = KNOWN_OBJECTS[cls_key]

        if dimension_type == 'height':
            object_height = y2 - y1
            if object_height == 0:
                continue
            estimated_distance = (object_average_height * focal_length) / object_height
        elif dimension_type == 'width':
            object_width = x2 - x1
            if object_width == 0:
                continue
            estimated_distance = (object_average_height * focal_length) / object_width
        elif dimension_type == 'diameter':
            object_diameter = max(x2 - x1, y2 - y1)
            if object_diameter == 0:
                continue
            estimated_distance = (object_average_height * focal_length) / object_diameter
        else:
            object_height = y2 - y1
            if object_height == 0:
                continue
            estimated_distance = (object_average_height * focal_length) / object_height

        estimated_distance_meters = estimated_distance / 1000

        base_frequencies = {
            0: 261.63,
            1: 293.66,
            2: 329.63,
            3: 349.23,
            5: 392.00,
            7: 440.00,
            9: 493.88,
            11: 523.25,
            39: 587.33,
            'default': 659.25
        }

        frequency = base_frequencies.get(cls_key, 659.25)

        min_bpm = 60
        max_bpm = 180
        distance_clamped = max(0.5, min(estimated_distance_meters, 10))
        bpm = max_bpm - ((distance_clamped - 0.5) / (10 - 0.5)) * (max_bpm - min_bpm)
        bpm = int(max(min_bpm, min(bpm, max_bpm)))

        current_classes.add(cls_key)

        bbox_center_x = (x1 + x2) / 2
        frame_width = frame.shape[1]
        pan = bbox_center_x / frame_width
        pan = max(0.0, min(pan, 1.0))

        with lock:
            if cls_key not in active_beats:
                active_beats[cls_key] = True
                active_beats_bpm[cls_key] = bpm
                thread = threading.Thread(target=beat_manager, args=(cls_key, frequency, bpm, pan))
                thread.daemon = True
                thread.start()
            else:
                active_beats_bpm[cls_key] = bpm

        display_text = f"{estimated_distance_meters:.2f}m, {bpm} BPM"

        if bpm > 150:
            text_color = (0, 0, 255)
        elif bpm > 100:
            text_color = (0, 255, 255)
        else:
            text_color = (36, 255, 12)

        (text_width, text_height), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - 25), (x1 + text_width, y1), (0, 0, 0), -1)
        cv2.putText(frame, display_text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)

    with lock:
        beats_to_remove = [cls_key for cls_key in active_beats if cls_key not in current_classes]
        for cls_key in beats_to_remove:
            del active_beats[cls_key]
            del active_beats_bpm[cls_key]

    cv2.imshow('Obstacle Detection and Distance Estimation', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
