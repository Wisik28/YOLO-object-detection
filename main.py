import os, shutil
from ultralytics import YOLO
import cv2

MODEL_PATH = "yolov8n.pt"
INPUT_FOLDER = "input_images"
OUTPUT_FOLDERS = "output"

def detect_object():
    model = YOLO(MODEL_PATH)

    # delete folder input if already exist
    os.makedirs(OUTPUT_FOLDERS)
    if os.path.exists(OUTPUT_FOLDERS):
        shutil.rmtree(OUTPUT_FOLDERS)
        os.makedirs(OUTPUT_FOLDERS)
 
    # loop for joining path + folders
    for image_name in os.listdir(INPUT_FOLDER):
        input_path = os.path.join(INPUT_FOLDER, image_name)
        output_path = os.path.join(OUTPUT_FOLDERS, image_name)

        # filtering extension for images
        if not input_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        # predict the result confidence >= 50% to show
        results = model.predict(input_path, conf=0.5, save=False)

        # lookin for result
        for result in results:
            annotated_image = result.plot(result)
            cv2.imwrite(output_path, annotated_image)
            print(f"Hasil deteksi gambar disimpan ke: {image_name}")

# run main 
if __name__ == "__main__":
    detect_object()
