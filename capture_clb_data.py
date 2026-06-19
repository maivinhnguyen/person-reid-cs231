import cv2
import time
import threading
import datetime
import os

urls = [
    "rtsp://admin:clbAI_2021@192.168.16.64:554/Streaming/Channels/1",
    "rtsp://admin:AIClub_2025@192.168.16.67:554/Streaming/Channels/1",
    "rtsp://admin:clbAI_2021@192.168.16.224:554/Streaming/Channels/1",
    "rtsp://admin:clbAI_2021@192.168.16.142:554/Streaming/Channels/1",
    "rtsp://admin:AIClub_2025@192.168.16.69:554/Streaming/Channels/1",
]

BASE_DIR = "imagesd4"
os.makedirs(BASE_DIR, exist_ok=True)

INTERVAL = 300  # seconds


def capture_loop(url, cam_id):
    cam_dir = os.path.join(BASE_DIR, f"cam_{cam_id}")
    os.makedirs(cam_dir, exist_ok=True)

    while True:
        start = time.time()

        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

        # giảm buffer
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ret, frame = cap.read()

        if ret:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(cam_dir, f"{ts}.jpg")
            cv2.imwrite(filename, frame)
            print(f"[cam {cam_id}] saved {filename}")
        else:
            print(f"[cam {cam_id}] failed")

        cap.release()

        # đảm bảo đúng 20s
        elapsed = time.time() - start
        time.sleep(max(0, INTERVAL - elapsed))


threads = []

for i, url in enumerate(urls):
    t = threading.Thread(target=capture_loop, args=(url, i))
    t.daemon = True
    t.start()
    threads.append(t)

print("Running... Press Ctrl+C to stop")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("Stopped")
