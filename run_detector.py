import cv2
from ultralytics import YOLO
import torch
import os
from PIL import Image

# --- 1. SET YOUR MODEL PATH ---
MODEL_PATH = "runs/detect/yolov12n_pothole_detector5/weights/best.pt"
# ----------------------------

# --- 2. SET YOUR INPUT SOURCE ---
INPUT_SOURCE = "input_video.mp4"
# ---------------------------------

# --- 3. SET YOUR OUTPUT FILENAME (for videos only) ---
OUTPUT_VIDEO_PATH = "pothole_detection_result.mp4"
# ----------------------------------------------------


def get_input_type(source):
    """Checks if the input source is an image, video, or webcam."""
    source = str(source).lower()
    if source.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp')):
        return 'image'
    if source.endswith(('.mp4', '.mov', '.avi', '.mkv', '.wmv')):
        return 'video'
    if source == '0' or source == 'cam':
        return 'webcam'
    return 'unknown'

def process_image(model, source_path):
    """Runs prediction on a single image, saves it, and shows it."""
    print(f"Loading image... {source_path}")

    results = model.predict(source_path, save=True, conf=0.5)

    saved_image_path = os.path.join(results[0].save_dir, os.path.basename(source_path))

    print(f"\nPrediction complete!")
    print(f"Result image saved to: {saved_image_path}")

    try:
        Image.open(saved_image_path).show()
    except Exception:
        print(f"Could not open image. You can open it manually: {saved_image_path}")

def process_video_or_webcam(model, source):
    """Runs real-time prediction on a video stream and saves the output."""

    is_webcam = False
    if source == '0' or source == 'cam':
        video_source = 0
        is_webcam = True
        print("Opening webcam...")
    else:
        video_source = source
        print(f"Opening video file: {source}")

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: Could not open video source: {source}")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))

    print(f"Saving detected video to: {OUTPUT_VIDEO_PATH}")
    print("Stream opened successfully. Press 'q' in the video window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video stream.")
            break

        results = model(frame, verbose=False, conf=0.5)
        annotated_frame = results[0].plot()

        if not is_webcam:
            out.write(annotated_frame)

        cv2.imshow("Pothole Detector (Press 'q' to quit)", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Video stream stopped. Output file saved to {OUTPUT_VIDEO_PATH}")

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    try:
        model = YOLO(MODEL_PATH)
    except FileNotFoundError:
        print(f"Error: Model file not found at {MODEL_PATH}")
        return

    model.to(device)

    input_type = get_input_type(INPUT_SOURCE)

    if input_type == 'image':
        process_image(model, INPUT_SOURCE)
    elif input_type == 'video' or input_type == 'webcam':
        process_video_or_webcam(model, INPUT_SOURCE)
    else:
        print(f"Error: Unknown input source '{INPUT_SOURCE}'.")

if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()