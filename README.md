# YOLO Object Detection and Tracking

A real-time object detection and tracking project using Python, YOLOv11, OpenCV and ByteTrack. It detects objects in webcam, image and video, and shows them with bounding boxes, class name, confidence score and unique Tracking ID.

### Features
- Detects objects using YOLOv11 with 0.25 confidence
- Tracks each object with a unique ID using ByteTrack
- Supports 3 inputs: Webcam, Upload Image, Upload Video
- Shows bounding box + label + confidence + ID on every object
- Saves tracked video in `output` folder
- Shows FPS and total object count in desktop version
- Desktop version: Press `q` to quit, `s` to save a frame

### Technologies Used
Python, YOLOv11, OpenCV, ByteTrack, Streamlit, NumPy

### Project Structure
- `app.py` - Streamlit web version
- `main.py` - Desktop version with webcam / video file
- `input/` - Input videos
- `output/` - Tracked videos and saved frames

### How to Run - Web Version
pip install -r requirements.txt
streamlit run app.py
### How to Run - Desktop Version
python main.py
Then choose:
1. Webcam
2. Video File
## Demo

<video src="https://github.com/user-attachments/assets/4fa7b162-1e22-4de4-9dbf-3555e648f59a" controls width="100%"></video>

Watch the full demo on LinkedIn: https://www.linkedin.com/posts/neelima-mandala-9079b5422_codealpha-artificialintelligence-machinelearning-ugcPost-7507367370445873152-bVsm/

