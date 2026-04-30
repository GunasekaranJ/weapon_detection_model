from ultralytics import YOLO
import cv2
import threading
import torch
import json
import time
import os
import requests
from datetime import datetime
from collections import defaultdict

# ── Telegram Config ──────────────────────────────────────────────────────────
TELEGRAM_TOKEN = "8081506947:AAGWmhayGDVgmQGFdIONGNqcITOMdbUmve4"       # from BotFather
TELEGRAM_CHAT_ID = "6170461072"       # from getUpdates

def send_telegram_alert(label, confidence, frame):
    """Send photo + caption to Telegram."""
    try:
        # Save snapshot
        snapshot_path = "snapshot_temp.jpg"
        cv2.imwrite(snapshot_path, frame)

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        caption = (
            f"🚨 WEAPON DETECTED\n\n"
            f"🔫 Type      : {label.upper()}\n"
            f"📊 Confidence: {round(confidence * 100, 1)}%\n"
            f"🕒 Time      : {now}\n\n"
            f"⚠️ Immediate attention required!"
        )

        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        with open(snapshot_path, "rb") as photo:
            requests.post(url, data={
                "chat_id": TELEGRAM_CHAT_ID,
                "caption": caption,
                "parse_mode": "HTML"
            }, files={"photo": photo}, timeout=10)

    except Exception as e:
        print(f"[Telegram Error] {e}")


# ── Model ────────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on: {device}")

model = YOLO("best.pt")
model.to(device)

# ── Alert Log File ────────────────────────────────────────────────────────────
LOG_FILE = "detections.json"
SNAPSHOTS_DIR = "snapshots"
os.makedirs(SNAPSHOTS_DIR, exist_ok=True)

def load_log():
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            return json.load(f)
    return []

def save_alert(label, confidence, frame):
    log = load_log()

    # Save snapshot with timestamp name
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    snapshot_name = f"{ts_str}_{label}.jpg"
    snapshot_path = os.path.join(SNAPSHOTS_DIR, snapshot_name)
    cv2.imwrite(snapshot_path, frame)

    entry = {
        "id": int(time.time() * 1000),
        "label": label,
        "confidence": round(confidence * 100, 1),
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp": time.time(),
        "snapshot": snapshot_name        # dashboard will load this
    }
    log.append(entry)
    log = log[-100:]
    with open(LOG_FILE, "w") as f:
        json.dump(log, f)

    print(f"[ALERT] {entry['time']} — {label} ({entry['confidence']}%)")

# ── Cooldown tracker ──────────────────────────────────────────────────────────
last_alert_time = defaultdict(float)
ALERT_COOLDOWN = 10   # seconds between alerts per label

# ── Threaded Camera ───────────────────────────────────────────────────────────
class VideoStream:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.ret, self.frame = self.cap.read()
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._update, daemon=True).start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret, self.frame = ret, frame

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy()

    def stop(self):
        self.running = False
        self.cap.release()

# ── Telegram sender runs in background thread ─────────────────────────────────
telegram_queue = []
telegram_lock = threading.Lock()

def telegram_worker():
    while True:
        with telegram_lock:
            if telegram_queue:
                label, conf, frame = telegram_queue.pop(0)
                send_telegram_alert(label, conf, frame)
        time.sleep(0.5)

threading.Thread(target=telegram_worker, daemon=True).start()

# ── Main Loop ─────────────────────────────────────────────────────────────────
vs = VideoStream(src=0)
frame_count = 0
skip_frames = 2
annotated = None

while True:
    ret, frame = vs.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % skip_frames == 0:
        results = model(frame, conf=0.7, imgsz=480, verbose=False)
        annotated = results[0].plot()

        boxes = results[0].boxes
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                label  = model.names[cls_id]
                now    = time.time()

                if now - last_alert_time[label] > ALERT_COOLDOWN:
                    last_alert_time[label] = now

                    # Save to JSON + snapshot file
                    save_alert(label, conf, annotated)

                    # Queue Telegram alert (non-blocking)
                    with telegram_lock:
                        telegram_queue.append((label, conf, annotated.copy()))

    display = annotated if annotated is not None else frame

    # On-screen overlay
    active = [l for l in last_alert_time if time.time() - last_alert_time[l] < 3]
    if active:
        cv2.rectangle(display, (0, 0), (640, 50), (0, 0, 180), -1)
        cv2.putText(display, f"DETECTED: {active[0].upper()}",
                    (15, 33), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255,255,255), 2)

    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(display, ts, (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

    cv2.imshow("Weapon Detection", display)
    if cv2.waitKey(1) == ord('q'):
        break

vs.stop()
cv2.destroyAllWindows()