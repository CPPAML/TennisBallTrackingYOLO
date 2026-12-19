# Tennis Ball Motion Tracking with YOLO

Motion capture with YOLO demonstration. A small pre-trained YOLO model is used for object detection of a single sports ball in the camera stream. The location of the ball is computed as the pixel-coordinates of the center of the bounding box. 

## Prerequisites
* Python 3.11+ (specify your version, e.g., Python 3.12+)

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd CPPAML/TennisBallTrackingYOLO
   ```

2. **Create and activate a virtual environment:**
   * **Windows:**
     ```bash
     python -m venv venv
     venv\Scripts\activate
     ```
   * **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Connect camera and update CAMERA_IDX in track_demo_recording.py (e.g. 0 for built-in laptop web-cam, 1 for secondary USB web-cam). Fix camera perpendicular to plane of motion of the ball using a tripod.  Light scene and arrange for the ball to move against a neutral background.

Run the main script with:
```bash
python track_demo_recording.py
```

It may take 30-60 seconds for the camera to boot up and accept changes to frame rate and exposure settings. Once the stream is live, a detection box will be drawn live around sports balls in the scene. For good data, make sure no other balls are visible in the scene.  Click on the stream window and press "s" to start recording motion, then "s" again to stop. Each recording is stored as an .mp4 file in the "experiments" folder in a subfolder labeled by the time-stamp. Also written to that folder is a .csv file with the detections by frame of the recording. You can start/stop again and again to produce additional recordings. When done, press "q" to quit.  

## Results
## Output & Results

Each time the script runs, it creates a new time-stamped sub-folder inside the `experiments/` directory containing the recorded video and trajectory data:

```text
experiments/
└── YYYY-MM-DD_HH-MM-SS-MS/    # Timestamped experiment folder (e.g., 2026-12-18_11-30-00)
    ├── video.mp4              # Annotated video recording of the experiment
    └── trajectory.csv         # Logged data of detections by video frame
```

### File Details
* **`video.mp4`**: Annotated video feed with detection box and track-path, along with performance stats.
* **`trajectory.csv`**: Comma-separated values containing frame number, time, x_pixel and y_pixel of center, detection confidence.

## Demo Video

[![Motion Tracking with YOLO Demo](experiments/2026-12-18_11-31-30_367626/video_thumbnail.png)](https://streaming.cpp.edu/media/t/1_ckr6ergg "Watch Example Clip")

*Click the image above to watch the [Motion Tracking with YOLO Demo](https://streaming.cpp.edu/media/t/1_ckr6ergg) on Cal Poly Pomona Streaming.*


<img width="640" height="480" alt="plot_ball_detections_in_pixel_coords" src="https://github.com/user-attachments/assets/77a99ed7-2e53-458e-a4b4-ffc1b892255e" />

