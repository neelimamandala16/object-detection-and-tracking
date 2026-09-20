import cv2
import pathlib
from ultralytics import YOLO

project = pathlib.Path(r"C:\Users\ADMIN\Desktop\task 1 code alpha\object_detection_tracking")
input_dir = project / "input"
input_dir.mkdir(exist_ok=True)
video_path = input_dir / "sample_track.mp4"

img = cv2.imread(r"C:\Users\ADMIN\AppData\Local\Programs\Python\Python314\Lib\site-packages\ultralytics\assets\bus.jpg")
if img is None:
    raise FileNotFoundError("Ultralytics sample bus image is missing.")

h, w = img.shape[:2]
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(str(video_path), fourcc, 10, (w, h))
if not writer.isOpened():
    raise RuntimeError("Could not create sample video test file.")

for i in range(20):
    frame = img.copy()
    x = (i * 8) % max(1, w - 220)
    y = 30 + (i % 12) * 6
    for dy in range(0, min(180, img.shape[0])):
        for dx in range(0, min(220, img.shape[1])):
            yy = y + dy
            xx = x + dx
            if 0 <= yy < frame.shape[0] and 0 <= xx < frame.shape[1]:
                frame[yy, xx] = img[dy, dx]
    writer.write(frame)
writer.release()

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(str(video_path))
frame_count = 0
all_ids = []

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    result = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        if boxes.id is not None:
            all_ids.extend([int(x) for x in boxes.id.int().tolist()])
    frame_count += 1
    if frame_count >= 3:
        break

cap.release()

print("video_exists", video_path.exists(), "size", video_path.stat().st_size if video_path.exists() else 0)
print("processed_frames", frame_count)
print("tracking_ids", all_ids[:10])
print("detection_check", len(all_ids) > 0)
