"""Object Detection and Tracking using YOLO and OpenCV."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO


PROJECT_FOLDER = Path(__file__).resolve().parent
INPUT_FOLDER = PROJECT_FOLDER / "input"
OUTPUT_FOLDER = PROJECT_FOLDER / "output"
MODEL_NAME = "yolo11n.pt"
TRACKER_NAME = "bytetrack.yaml"


def parse_args():
    """Allow a simple CLI override for automated testing and headless runs."""
    parser = argparse.ArgumentParser(description="YOLO Object Detection and Tracking")
    parser.add_argument("--source", type=str, default=None, help="Path to a video file or webcam index (default: prompt user)")
    parser.add_argument("--headless", action="store_true", help="Run without showing OpenCV windows")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many frames in headless mode")
    parser.add_argument("--confidence", type=float, default=0.25, help="Minimum detection confidence")
    return parser.parse_args()


def choose_source():
    """Ask the user whether to use a webcam or a video file."""
    print("\nChoose a video source:")
    print("1. Webcam")
    print("2. Video file")

    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        return 0

    if choice == "2":
        videos = sorted(
            path for path in INPUT_FOLDER.iterdir()
            if path.is_file() and path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        )

        if videos:
            print("\nVideos in the input folder:")
            for index, video in enumerate(videos, start=1):
                print(f"{index}. {video.name}")
            print("You can enter a number or type a video path.")
        else:
            print("No supported videos were found in the input folder.")

        selected = input("Enter the video number or path: ").strip().strip('"')
        if selected.isdigit() and videos:
            video_index = int(selected) - 1
            if 0 <= video_index < len(videos):
                return str(videos[video_index])
            print("Invalid video number.")
            return None

        video_path = Path(selected)
        if not video_path.is_absolute():
            video_path = INPUT_FOLDER / video_path
        if video_path.is_file():
            return str(video_path)

        print(f"Video file not found: {video_path}")
        return None

    print("Invalid input. Please restart and enter 1 or 2.")
    return None


def draw_detections(frame, result):
    """Draw tracked boxes, labels, and IDs on one frame."""
    object_count = 0
    object_details = []
    names = result.names
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return object_count, object_details

    coordinates = boxes.xyxy.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)
    track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)

    for box, confidence, class_id, track_id in zip(
        coordinates, confidences, class_ids, track_ids
    ):
        x1, y1, x2, y2 = box
        class_name = names[class_id]
        track_label = f"ID: {track_id}" if track_id is not None else "ID: -"
        label = f"{class_name} | {track_label} | {confidence:.0%}"

        # A bright green box and filled label make the detection easy to read.
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        label_top = max(y1 - text_height - baseline - 6, 0)
        cv2.rectangle(
            frame,
            (x1, label_top),
            (x1 + text_width + 6, y1),
            (0, 220, 0),
            -1,
        )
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
        object_count += 1
        object_details.append(f"{class_name} | {track_label}")

    return object_count, object_details


def process_stream(source, model, headless=False, max_frames=None, confidence=0.25):
    """Process a webcam or video stream and optionally skip OpenCV window display."""
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        if source == 0:
            print("Webcam could not be opened. Check that it is connected and available.")
        else:
            print(f"Video could not be opened: {source}")
        return False

    print("\nRunning detection and tracking...")
    print("Press 'q' to quit or 's' to save the current frame.")
    previous_time = perf_counter()
    frame_count = 0
    total_detected = 0
    tracked_ids = []

    try:
        while True:
            success, frame = capture.read()
            if not success:
                print("The video has ended or a frame could not be read.")
                break

            result = model.track(
                frame,
                persist=True,
                tracker=TRACKER_NAME,
                conf=confidence,
                verbose=False,
            )[0]
            object_count, object_details = draw_detections(frame, result)

            if result.boxes is not None and result.boxes.id is not None:
                tracked_ids.extend([int(x) for x in result.boxes.id.int().tolist()])
            total_detected += object_count
            frame_count += 1

            current_time = perf_counter()
            elapsed = current_time - previous_time
            fps = 1 / elapsed if elapsed > 0 else 0
            previous_time = current_time

            if not headless:
                overlay_lines = [
                    f"Source: {'Webcam' if source == 0 else 'Video file'}",
                    f"FPS: {fps:.1f}",
                    f"Objects: {object_count}",
                ]
                if object_details:
                    overlay_lines.append("Objects/IDs: " + ", ".join(object_details[:5]))
                else:
                    overlay_lines.append("Objects/IDs: None")

                panel_height = 28 + len(overlay_lines) * 22
                cv2.rectangle(frame, (10, 10), (640, panel_height), (15, 15, 15), -1)
                cv2.rectangle(frame, (10, 10), (640, panel_height), (60, 180, 255), 2)

                for index, line in enumerate(overlay_lines):
                    cv2.putText(
                        frame,
                        line,
                        (20, 32 + index * 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                    )

                cv2.putText(
                    frame,
                    "Press 'q' to quit | 's' to save frame",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("YOLO Object Detection and Tracking", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    snapshot_path = OUTPUT_FOLDER / f"snapshot_{int(perf_counter() * 1000)}.jpg"
                    cv2.imwrite(str(snapshot_path), frame)
                    print(f"Saved frame to: {snapshot_path}")

            if max_frames is not None and frame_count >= max_frames:
                break

        print(f"Processed frames: {frame_count}")
        print(f"Total detected objects: {total_detected}")
        print(f"Tracking IDs seen: {sorted(set(tracked_ids))[:20]}")
        return True
    finally:
        capture.release()
        cv2.destroyAllWindows()
        print("Resources released. Program finished safely.")


def main():
    """Open the chosen source, track objects, and display the result."""
    args = parse_args()
    INPUT_FOLDER.mkdir(exist_ok=True)
    OUTPUT_FOLDER.mkdir(exist_ok=True)

    if args.source:
        source = args.source
    else:
        source = choose_source()

    if source is None:
        return

    try:
        model = YOLO(MODEL_NAME)
    except Exception as error:
        print(f"Could not load {MODEL_NAME}. The model may need to download first.")
        print(f"Details: {error}")
        return

    if args.headless or not args.source and not args.headless:
        # interactive mode is the normal default; headless is used for CI or local validation.
        pass

    if args.headless:
        print(f"Running in headless mode with source: {source}")
        process_stream(source, model, headless=True, max_frames=args.max_frames, confidence=args.confidence)
        return

    process_stream(source, model, headless=False, max_frames=args.max_frames, confidence=args.confidence)


if __name__ == "__main__":
    main()
