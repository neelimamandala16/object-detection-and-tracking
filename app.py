import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO


MODEL_NAME = "yolo11n.pt"
TRACKER_NAME = "bytetrack.yaml"
PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "input"
OUTPUT_DIR = PROJECT_DIR / "output"
INPUT_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


@st.cache_resource
def load_model():
    """Load the pretrained YOLO model once and reuse it."""
    return YOLO(MODEL_NAME)


def draw_annotations(frame, result):
    """Draw bounding boxes, labels, and IDs on a frame."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return frame

    names = result.names
    coordinates = boxes.xyxy.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)

    if boxes.id is not None:
        track_ids = boxes.id.int().cpu().tolist()
    else:
        track_ids = [None] * len(boxes)

    for box, confidence, class_id, track_id in zip(coordinates, confidences, class_ids, track_ids):
        x1, y1, x2, y2 = box
        class_name = names[int(class_id)]
        id_text = f"ID: {track_id}" if track_id is not None else "ID: -"
        label = f"{class_name} | {id_text} | {confidence:.0%}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_top = max(y1 - text_height - baseline - 6, 0)
        cv2.rectangle(frame, (x1, label_top), (x1 + text_width + 6, y1), (0, 255, 0), -1)
        cv2.putText(
            frame,
            label,
            (x1 + 3, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    return frame


def process_frame(frame, model):
    """Run YOLO tracking on one frame and return the annotated version."""
    result = model.track(frame, persist=True, tracker=TRACKER_NAME, conf=0.25, verbose=False)[0]
    annotated = draw_annotations(frame.copy(), result)
    return annotated, result


def process_video_file(uploaded_file, model):
    """Process uploaded video and save a tracked version."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
        temp_file.write(uploaded_file.read())
        temp_file_path = temp_file.name

    source = cv2.VideoCapture(temp_file_path)
    if not source.isOpened():
        st.error("Could not open the uploaded video file.")
        return None

    fps = source.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(source.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(source.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_name = f"tracked_{uploaded_file.name}"
    output_path = OUTPUT_DIR / output_name
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frame_count = 0
    while True:
        success, frame = source.read()
        if not success:
            break
        annotated, _ = process_frame(frame, model)
        writer.write(annotated)
        frame_count += 1

    source.release()
    writer.release()

    if frame_count == 0:
        st.warning("The uploaded video did not contain readable frames.")
        return None

    return output_path


st.set_page_config(page_title="YOLO Object Detection and Tracking", page_icon="🎥", layout="wide")

st.title("YOLO Object Detection and Tracking")
st.caption("Web version of the beginner-friendly object detection and tracking project")

model = load_model()
source_option = st.radio("Choose a source", ["Webcam", "Upload image", "Upload video"])

if source_option == "Webcam":
    st.write("Use your webcam and click the button to detect objects.")
    image = st.camera_input("Take a picture")

    if image is not None:
        frame = np.array(image)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        annotated, result = process_frame(frame, model)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", caption="Detected objects")

        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            st.success(f"Detected {len(boxes)} object(s)")
        else:
            st.info("No objects were detected in this frame.")

elif source_option == "Upload image":
    uploaded_image = st.file_uploader("Upload an image file", type=["png", "jpg", "jpeg", "bmp", "webp"])
    if uploaded_image is not None:
        image_bytes = uploaded_image.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            st.error("The uploaded image could not be read. Please upload a valid image file.")
        else:
            annotated, result = process_frame(frame, model)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", caption="Detected objects")

            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                st.success(f"Detected {len(boxes)} object(s) in the uploaded image.")
            else:
                st.info("No objects were detected in the uploaded image.")

else:
    uploaded = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi", "mkv", "webm"])
    if uploaded is not None:
        if st.button("Process video"):
            with st.spinner("Running YOLO tracking on your video..."):
                output_path = process_video_file(uploaded, model)
            if output_path is not None:
                st.success(f"Video saved to: {output_path}")
                st.video(str(output_path))

st.markdown("---")
st.markdown("Keyboard controls for desktop version: `q` to quit, `s` to save frame.")
