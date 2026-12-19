import cv2
import time
import csv
from datetime import datetime
from pathlib import Path
from collections import deque

from ultralytics import YOLO

'''
Motion capture with YOLO demonstration. This script supports time-series data collection 
for capturing the motion of a sports ball in a high-contrast scene. A pre-trained YOLO model
is used for object detection of the ball in the camera stream. The location of the ball is
computed as the pixel-coordinates of the center. A poly-line connects the detected points 
in the image to show the live tracking of the ball.  A video recording is saved to the 
"experiments" folder in a subfolder labeled by the time-stamp of the recording.

The example experiment shows a tennis ball rolling off a table in the lab in front of a blank wall.
Camera exposure is reduced to minimize motion blur but additional lights were not available 
which is why the image is dim.

Author: Prof. Caine w/ Chat GPT
'''

CAMERA_IDX = 1

# Load pretrained model
model = YOLO("yolo11s.pt")

OBJECT_CLASS = 32
CONFIDENCE = 0.05

# Open webcam
cap = cv2.VideoCapture(CAMERA_IDX)

# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
# cap.set(cv2.CAP_PROP_FPS, 120)

print("Backend:", cap.getBackendName())
print("Manual exposure accepted:",
      cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25))
print("Exposure request accepted:",
     cap.set(cv2.CAP_PROP_EXPOSURE, -8))
print("FPS request accepted:", 
      cap.set(cv2.CAP_PROP_FPS, 120))

trajectory = []
# Save experiments alongside this script.
EXPERIMENTS = Path(__file__).resolve().parent / "experiments"
recording = False
video_writer = None
csv_file = None
csv_writer = None
experiment_dir = None
recent_times = deque(maxlen=60)


def stop_recording():
    global recording, video_writer, csv_file, csv_writer
    if video_writer is not None:
        video_writer.release()
        video_writer = None
    if csv_file is not None:
        csv_file.close()
        csv_file = None
    csv_writer = None
    if recording:
        print(f"Experiment saved to {experiment_dir}")
    recording = False


t0 = time.perf_counter()
previous_time = t0

frame_number = 0
detection_count = 0

try:
    while cap.isOpened():

        success, frame = cap.read()
        timestamp = time.perf_counter() - t0

        if not success:
            break

        frame_number += 1

        # Object detection
        result = model.predict(
            frame,
            classes=[OBJECT_CLASS],
            conf=CONFIDENCE,
            imgsz=640,
            verbose=False
        )[0]

        display = frame.copy()
        boxes = result.boxes

        detected = False

        if boxes is not None and len(boxes) > 0:

            # Select the highest-confidence sports ball
            index = int(boxes.conf.argmax().item())

            xmin, ymin, xmax, ymax = (
                boxes.xyxy[index].cpu().tolist()
            )

            confidence = float(boxes.conf[index].item())

            x = (xmin + xmax) / 2
            y = (ymin + ymax) / 2

            center = (int(x), int(y))

            trajectory.append(center)

            measurement = [
                frame_number, timestamp,
                x, y, confidence
            ]

            detection_count += 1
            detected = True

            # Draw bounding box
            cv2.rectangle(
                display,
                (int(xmin), int(ymin)),
                (int(xmax), int(ymax)),
                (0, 255, 0), 2
            )

            # Draw center
            cv2.circle(
                display, center, 4,
                (0, 0, 255), -1
            )

            # # Display detection confidence
            # cv2.putText(
            #     display,
            #     f"Ball: {confidence:.3f}",
            #     (int(xmin), max(400, int(ymax) - 10)),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6, (0, 255, 0), 2
            # )

        else:

            # Record missed detections explicitly
            measurement = [
                frame_number, timestamp,
                None, None, None
            ]

            # Break trajectory curve at missing observations
            trajectory.append(None)

        # Draw trajectory without connecting across gaps
        for p1, p2 in zip(trajectory[:-1], trajectory[1:]):

            if p1 is not None and p2 is not None:

                cv2.line(
                    display, p1, p2,
                    (255, 0, 0), 2
                )

        # Measure processing frame rate
        current_time = time.perf_counter()

        fps = 1.0 / max(
            current_time - previous_time, 1e-9
        )

        previous_time = current_time
        recent_times.append(current_time)

        detection_rate = (
            100 * detection_count / frame_number
        )

        # Display performance statistics
        status = [
            f"Processing FPS: {fps:.1f}",
            f"Detection rate: {detection_rate:.1f}%",
            f"Ball detected: {detected}",
            (f"REC {timestamp:.2f} s | S: stop" if recording
                   else "S: start recording | R: reset | Q: quit")
        ]

        height, width = display.shape[:2]

        left_margin = 20
        bottom_margin = 20
        line_spacing = 30

        for i, text in enumerate(status):

            cv2.putText(
                display,
                text,
                (
                    left_margin,
                    height - bottom_margin
                    - (len(status) - 1 - i) * line_spacing
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )


        if recording:
            video_writer.write(display)
            csv_writer.writerow(measurement)
            csv_file.flush()

        cv2.imshow("YOLO Ball Detection", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("s"):
            if recording:
                stop_recording()
            else:
                # Estimate actual display FPS, not the camera's requested FPS.
                if len(recent_times) >= 2:
                    video_fps = (len(recent_times) - 1) / max(
                        recent_times[-1] - recent_times[0], 1e-9)
                else:
                    video_fps = 15.0

                experiment_dir = EXPERIMENTS / datetime.now().strftime(
                    "%Y-%m-%d_%H-%M-%S_%f")
                try:
                    experiment_dir.mkdir(parents=True, exist_ok=False)
                    height, width = display.shape[:2]
                    video_writer = cv2.VideoWriter(
                        str(experiment_dir / "video.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        video_fps, (width, height))
                    if not video_writer.isOpened():
                        raise RuntimeError("Could not open MP4 video writer")
                    csv_file = open(experiment_dir / "trajectory.csv", "w",
                                    newline="", encoding="utf-8")
                    csv_writer = csv.writer(csv_file)
                    csv_writer.writerow([
                        "frame", "time", "x_pixel", "y_pixel", "confidence"])
                    csv_file.flush()
                except (OSError, RuntimeError, cv2.error) as error:
                    stop_recording()
                    print(f"Could not start recording: {error}")
                else:
                    trajectory.clear()
                    frame_number = 0
                    detection_count = 0
                    t0 = time.perf_counter()
                    previous_time = t0
                    recording = True
                    print(f"Recording to {experiment_dir}")
                    print(f"Video playback FPS: {video_fps:.2f}")

        if key == ord("r") and not recording:
            trajectory.clear()
            frame_number = 0
            detection_count = 0
            t0 = time.perf_counter()
            previous_time = t0
finally:
    stop_recording()
    cap.release()
    cv2.destroyAllWindows()
