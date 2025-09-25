from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict, Counter
import datetime
import os
import pandas as pd
import sqlite3
from elasticsearch import Elasticsearch
import time

# --- Setup ---
session_id = "clip_4_3"
video_path = r"C:\Users\Oge\Desktop\project\data to label\sample videos\clip 4.mp4"
run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# --- Elasticsearch ---
es = Elasticsearch(["http://localhost:9200"])
index_name = f"baggage_logs_{session_id}"
if not es.indices.exists(index=index_name):
    es.indices.create(index=index_name)

# --- Model ---
model = YOLO(r"C:\Users\Oge\Desktop\project\data to label\runs\detect\train2\weights\best.pt")

# --- ROI Polygon ---
carousel_roi = np.array([[700, 170], [790, 170], [1250, 1100], [550, 1100]], dtype=np.int32)

# --- Counting Line ---
line_start = (600, 1000)
line_end = (1200, 1000)
count_direction = "down"

# --- State ---
counted_ids = set()
baggage_count = 0
prev_center = {}
track_age = defaultdict(int)
min_age_to_count = 2

# --- Ground Truth ---
gt_path = r"C:\Users\Oge\Desktop\project\data to label\ground_truth\clip_4_gt2.csv"
ground_truth = None
if os.path.exists(gt_path):
    try:
        ground_truth = pd.read_csv(gt_path)
        print(f"Ground truth loaded successfully: {gt_path}")
    except Exception as e:
        print(f"Error loading ground truth: {e}")
else:
    print(f"Ground truth file not found at: {gt_path}")

# --- Evaluation Counters ---
predicted_counts = defaultdict(int)

# --- Signed Side Helper ---
def signed_side(pt, a, b):
    (px, py), (ax, ay), (bx, by) = pt, a, b
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)

# --- SQLite Setup ---
sqlite_dir = r"C:\Users\Oge\Desktop\project\data to label\storage\SQLite"
os.makedirs(sqlite_dir, exist_ok=True)
db_path = os.path.join(sqlite_dir, f"{session_id}.db")

# Force reset the database file if it exists
if os.path.exists(db_path):
    for attempt in range(3):
        try:
            conn = sqlite3.connect(db_path)
            conn.close()
            time.sleep(1)
            os.remove(db_path)
            print(f"Deleted existing database file: {db_path}")
            break
        except sqlite3.ProgrammingError:
            pass
        except PermissionError:
            if attempt == 2:
                print(f"Warning: Failed to delete {db_path} after 3 attempts. Creating new database with timestamp suffix.")
                timestamp = datetime.datetime.now().strftime("%H%M%S")
                db_path = os.path.join(sqlite_dir, f"{session_id}_{timestamp}.db")
                break
            time.sleep(2)

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Create table with session_id as table name
cursor.execute(f"""
    CREATE TABLE "{session_id}" (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        run_id TEXT,
        date TEXT,
        time TEXT,
        device_time TEXT,
        timestamp TEXT,
        video_time TEXT,
        track_id INTEGER,
        cx INTEGER,
        cy INTEGER,
        direction TEXT,
        confidence REAL,
        cumulative_count INTEGER
    )
""")
print(f"Created new table '{session_id}' with timestamp column.")
conn.commit()

# --- CSV Setup ---
csv_dir = r"C:\Users\Oge\Desktop\project\data to label\storage\CSV"
os.makedirs(csv_dir, exist_ok=True)
csv_path = os.path.join(csv_dir, f"{session_id}.csv")
if not os.path.exists(csv_path):
    pd.DataFrame(columns=[
        "session_id", "run_id", "date", "time", "device_time", "timestamp",
        "video_time", "track_id", "cx", "cy", "direction", "confidence", "cumulative_count"
    ]).to_csv(csv_path, index=False)

# --- Reset Logs for Session ---
cursor.execute(f"DELETE FROM \"{session_id}\" WHERE session_id = ?", (session_id,))
conn.commit()
es.delete_by_query(index=index_name, body={"query": {"match": {"session_id": session_id}}})
es.indices.refresh(index=index_name)

# --- Video Processing ---
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: Could not open video.")
    cv2.destroyAllWindows()
else:
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video FPS: {fps:.2f}")
    frame_number = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video reached.")
            break
        frame_number += 1
        h, w = frame.shape[:2]
        ls = (max(0, min(w-1, line_start[0])), max(0, min(h-1, line_start[1])))
        le = (max(0, min(w-1, line_end[0])), max(0, min(h-1, line_end[1])))

        # --- Run Tracking ---
        try:
            results = model.track(frame, conf=0.25, iou=0.45, persist=True, tracker="bytetrack.yaml", verbose=False)
        except KeyboardInterrupt:
            print("Tracking interrupted by user.")
            break

        display = frame.copy()
        cv2.polylines(display, [carousel_roi], True, (0, 255, 0), 2)
        cv2.line(display, ls, le, (0, 0, 255), 2)

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                tid = int(boxes.id[i])
                x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if cv2.pointPolygonTest(carousel_roi, (cx, cy), False) < 0:
                    prev_center[tid] = (cx, cy)
                    continue
                conf = float(boxes.conf[i])
                cls = int(boxes.cls[i])
                cv2.rectangle(display, (x1, y1), (x2, y2), (255, 0, 0), 1)
                cv2.putText(display, f"{model.names[cls]} {conf:.2f} ID:{tid}", 
                            (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.circle(display, (cx, cy), 3, (0, 0, 255), -1)
                track_age[tid] += 1

                if tid not in counted_ids and track_age[tid] >= min_age_to_count:
                    if tid in prev_center:
                        prev_cx, prev_cy = prev_center[tid]
                        s_prev = signed_side((prev_cx, prev_cy), ls, le)
                        s_now = signed_side((cx, cy), ls, le)
                        crossed = (s_prev < 0 and s_now >= 0) or (s_prev > 0 and s_now <= 0)
                        if crossed:
                            dir_ok = dir_str = "any"
                            if abs(le[1] - ls[1]) <= 2:
                                line_y = (ls[1] + le[1]) // 2
                                moved_down = (prev_cy < line_y) and (cy >= line_y)
                                moved_up = (prev_cy > line_y) and (cy <= line_y)
                                if count_direction == "down" and moved_down:
                                    dir_ok, dir_str = True, "down"
                                elif count_direction == "up" and moved_up:
                                    dir_ok, dir_str = True, "up"
                            if dir_ok:
                                baggage_count += 1
                                counted_ids.add(tid)
                                predicted_counts[frame_number] += 1
                                cv2.putText(display, "+1", (cx, cy), 
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                                now = datetime.datetime.now()
                                elapsed_seconds = int(frame_number / fps) if fps > 0 else 0
                                video_time = f"{elapsed_seconds//60:02}:{elapsed_seconds%60:02}"
                                
                                # --- Log to CSV ---
                                log_entry = pd.DataFrame([{
                                    "session_id": session_id,
                                    "run_id": run_id,
                                    "date": now.strftime("%Y-%m-%d"),
                                    "time": now.strftime("%H:%M:%S"),
                                    "device_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                                    "timestamp": now.isoformat(),
                                    "video_time": video_time,
                                    "track_id": tid,
                                    "cx": cx,
                                    "cy": cy,
                                    "direction": dir_str,
                                    "confidence": conf,
                                    "cumulative_count": baggage_count
                                }])
                                log_entry.to_csv(csv_path, mode='a', header=False, index=False)

                                # --- Log to SQLite ---
                                cursor.execute(f"""
                                    INSERT INTO "{session_id}" (session_id, run_id, date, time, device_time, timestamp, 
                                                            video_time, track_id, cx, cy, direction, confidence, cumulative_count)
                                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """, (session_id, run_id, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"),
                                      now.strftime("%Y-%m-%d %H:%M:%S"), now.isoformat(), video_time, tid, cx, cy, 
                                      dir_str, conf, baggage_count))
                                conn.commit()

                                # --- Log to Elasticsearch ---
                                doc = {
                                    "session_id": session_id,
                                    "run_id": run_id,
                                    "date": now.strftime("%Y-%m-%d"),
                                    "time": now.strftime("%H:%M:%S"),
                                    "device_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                                    "@timestamp": now.isoformat(),
                                    "video_time": video_time,
                                    "track_id": tid,
                                    "cx": cx,
                                    "cy": cy,
                                    "direction": dir_str,
                                    "confidence": conf,
                                    "cumulative_count": baggage_count
                                }
                                es.index(index=index_name, body=doc)

                                # --- Print Newest Log Row ---
                                df = pd.read_sql_query(
                                    f"SELECT * FROM \"{session_id}\" WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                                    conn, params=(session_id,)
                                )
                                print(df)

                prev_center[tid] = (cx, cy)

        cv2.putText(display, f"Session: {session_id}  Count: {baggage_count}", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(display, f"Clip: {run_id}", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, f"Device Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 
                    (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        elapsed_seconds = int(frame_number / fps) if fps > 0 else 0
        video_time = f"{elapsed_seconds//60:02}:{elapsed_seconds%60:02}"
        cv2.putText(display, f"Video Time: {video_time}", (50, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        scale = 0.7
        display = cv2.resize(display, (int(display.shape[1]*scale), int(display.shape[0]*scale)))
        cv2.imshow("Baggage Tracking + Counting (ROI)", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("User interrupted with 'q'.")
            break

    # --- Evaluation Metrics ---
    print("\n--- Computing Evaluation Metrics ---")
    gt_counts = {}
    if ground_truth is not None:
        gt_counts = ground_truth.groupby("frame_number").size().to_dict()
        print(f"Ground truth counts: {gt_counts}")

    all_frames = sorted(set(gt_counts.keys()) | set(predicted_counts.keys()))
    TP = sum(min(gt_counts.get(f, 0), predicted_counts.get(f, 0)) for f in all_frames)
    FP = sum(max(0, predicted_counts.get(f, 0) - gt_counts.get(f, 0)) for f in all_frames)
    FN = sum(max(0, gt_counts.get(f, 0) - predicted_counts.get(f, 0)) for f in all_frames)
    frame_errors = [abs(gt_counts.get(f, 0) - predicted_counts.get(f, 0)) for f in all_frames]

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    mae = sum(frame_errors) / len(frame_errors) if frame_errors else 0

    print("\n--- Evaluation Metrics ---")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"MAE:       {mae:.2f}")
    print("Predicted:", predicted_counts)

    cap.release()
    conn.close()
    cv2.destroyAllWindows()