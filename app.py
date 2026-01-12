from flask import Flask, request, send_file, jsonify
from ultralytics import YOLO
import cv2
import os
import uuid

app = Flask(__name__)
model = YOLO("yolov8n.pt")

UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

@app.route("/detect", methods=["POST"])
def detect():
    file = request.files["image"]
    filename = str(uuid.uuid4()) + ".jpg"
    input_path = os.path.join(UPLOAD_FOLDER, filename)
    output_path = os.path.join(RESULT_FOLDER, filename)

    file.save(input_path)

    img = cv2.imread(input_path)
    results = model.predict(img, conf=0.35)[0]

    count = 0
    for box in results.boxes:
        if int(box.cls.item()) == 0:
            count += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)

    cv2.putText(img, f"TOTAL ORANG: {count}", (10,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,0,0), 3)

    cv2.imwrite(output_path, img)

    return jsonify({
        "count": count,
        "image_url": f"/result/{filename}"
    })

@app.route("/result/<name>")
def result(name):
    return send_file(os.path.join(RESULT_FOLDER, name), mimetype="image/jpeg")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)