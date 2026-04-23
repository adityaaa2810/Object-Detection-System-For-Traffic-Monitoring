from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS
from flask_jwt_extended import JWTManager, create_access_token, jwt_required
import cv2
import os
import threading
from ultralytics import YOLO
import time

# ---------------- APP CONFIG ----------------
app = Flask(__name__)
app.config["JWT_SECRET_KEY"] = "secret123"

jwt = JWTManager(app)
CORS(app)

# ✅ Load model
try:
    model = YOLO("best.pt")
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Model load error:", e)
    model = None

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ---------------- GLOBAL STATE ----------------
state = {
    "video_path": None,
    "counts": {},
    "progress": 0,
    "running": False,
    "density": "Low"   # ✅ NEW
}

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "1234"

# ---------------- DENSITY FUNCTION ----------------
def calculate_density(counts):
    vehicle_classes = ["car", "bus", "truck", "motorcycle"]
    total = sum(counts.get(v, 0) for v in vehicle_classes)

    if total < 5:
        return "Low"
    elif total < 15:
        return "Medium"
    else:
        return "High"

# ---------------- ROUTES ----------------
@app.route('/')
def login_page():
    return render_template("login.html")

@app.route('/dashboard')
def dashboard():
    return render_template("dashboard.html")

@app.route('/forgot')
def forgot_page():
    return render_template("forgot.html")

# ---------------- LOGIN ----------------
@app.route('/login', methods=['POST'])
def login():
    data = request.json

    if data["username"] == ADMIN_USERNAME and data["password"] == ADMIN_PASSWORD:
        token = create_access_token(identity=data["username"])
        return jsonify({"token": token})

    return jsonify({"error": "Invalid login"}), 401

# ---------------- RESET ----------------
@app.route('/reset', methods=['POST'])
def reset_state():
    state["video_path"] = None
    state["counts"] = {}
    state["progress"] = 0
    state["running"] = False
    state["density"] = "Low"  # ✅ RESET

    return jsonify({"message": "State reset"})

# ---------------- IMAGE UPLOAD ----------------
@app.route('/upload_image', methods=['POST'])
@jwt_required()
def upload_image():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    file = request.files['file']
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    img = cv2.imread(path)

    # ✅ Resize for better detection (IMPORTANT)
    img = cv2.resize(img, (640, 480))

    # ✅ Better detection settings
    results = model.predict(
        source=img,
        conf=0.25,   # lower = more detections
        iou=0.45,
        imgsz=640,
        verbose=False
    )

    counts = {}
    output = img.copy()

    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                cls = int(box.cls[0])
                name = model.names[cls].lower()

                counts[name] = counts.get(name, 0) + 1

        output = r.plot()

    # ✅ Density calculation
    density = calculate_density(counts)

    # ✅ UNIQUE filename (fix caching permanently)
    filename = f"{int(time.time())}_{file.filename}"
    out_path = os.path.join(OUTPUT_FOLDER, filename)

    cv2.imwrite(out_path, output)

    return jsonify({
        "file": f"http://127.0.0.1:5000/{out_path.replace('\\', '/')}",
        "counts": counts,
        "density": density
    })

    

# ---------------- VIDEO UPLOAD ----------------
@app.route('/upload_video', methods=['POST'])
@jwt_required()
def upload_video():
    file = request.files['file']
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    state["video_path"] = path
    state["counts"] = {}
    state["progress"] = 0
    state["running"] = True
    state["density"] = "Low"

    thread = threading.Thread(target=process_video, daemon=True)
    thread.start()

    return jsonify({"message": "Video processing started"})

# ---------------- VIDEO PROCESSING ----------------
def process_video():
    cap = cv2.VideoCapture(state["video_path"])

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    seen_ids = set()
    frame_count = 0

    while cap.isOpened() and state["running"]:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, persist=True, verbose=False)

        for r in results:
            if r.boxes is not None and r.boxes.id is not None:
                for i, box in enumerate(r.boxes):
                    obj_id = int(r.boxes.id[i])
                    cls = int(box.cls[0])
                    name = model.names[cls].lower() 

                    if obj_id not in seen_ids:
                        seen_ids.add(obj_id)
                        state["counts"][name] = state["counts"].get(name, 0) + 1

            frame = r.plot()

        # ✅ UPDATE DENSITY LIVE
        state["density"] = calculate_density(state["counts"])

        frame_count += 1
        state["progress"] = int((frame_count / total_frames) * 100)

        time.sleep(0.01)

    cap.release()
    state["running"] = False

# ---------------- VIDEO STREAM ----------------
def generate_frames():
    cap = cv2.VideoCapture(state["video_path"])

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)

        for r in results:
            frame = r.plot()

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/video_stream')
def video_stream():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ---------------- LIVE DATA ----------------
@app.route('/live_data')
def live_data():
    return jsonify({
        "counts": state["counts"],
        "progress": state["progress"],
        "density": state["density"]   # ✅ NEW
    })

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True, threaded=True)