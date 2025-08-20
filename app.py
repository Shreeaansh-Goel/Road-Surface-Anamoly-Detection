from flask import Flask, render_template, request, send_file
import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO

# Initialize Flask app
app = Flask(__name__)

# Define upload and output folders
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load YOLOv8 model
model_path = "yolo.pt"
model = YOLO(model_path)

class_mapping = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Aligator Crack",
    3: "Pothole"
}

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Check if file is uploaded
        if "file" not in request.files:
            return "No file part", 400
        file = request.files["file"]
        if file.filename == "":
            return "No selected file", 400

        # Save uploaded file
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)

        # Perform YOLO prediction
        results = model(file_path)

        # Process results
        detections = []
        annotated_image = cv2.imread(file_path)

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                class_id = int(box.cls[0])
                class_label = class_mapping.get(class_id, "Unknown")

                # Draw bounding box
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_image, f"{class_label} ({conf:.2f})", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                detections.append({"label": class_label, "confidence": conf})

        # Save annotated image
        output_filename = "annotated_" + file.filename
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        cv2.imwrite(output_path, annotated_image)

        return render_template("index.html", image_url=f"/outputs/{output_filename}", labels=detections)

    return render_template("index.html", image_url=None, labels=None)

@app.route("/outputs/<filename>")
def output_image(filename):
    return send_file(os.path.join(OUTPUT_FOLDER, filename), mimetype="image/jpeg")

if __name__ == "__main__":
    app.run(debug=True,use_reloader=False)
