import cv2
from ultralytics import YOLO
from collections import defaultdict
import time
# =======================
# LOAD MODEL
# =======================
model = YOLO('runs/detect/train/weights/best.pt')
class_list = model.names

cap = cv2.VideoCapture('tol_jatingaleh.mp4')
start_time = time.time()
frame_count = 0
# =======================
# LINE SETTING
# =======================
line_y_red = 230     # garis hitung horizontal
line_x_blue = 400    # pemisah jalur kiri & kanan

# =======================
# COUNTER
# =======================
left_counts = defaultdict(int)
right_counts = defaultdict(int)

counted_ids = set()        # ID yang sudah dihitung
stable_class = {}          # class stabil per ID
prev_centroid_y = {}       # posisi Y sebelumnya

# =======================
# MAIN LOOP
# =======================
while cap.isOpened():
    ret, frame = cap.read()
    frame_count += 1
    elapsed_time = time.time() - start_time

    # Hindari pembagian nol
    fps = frame_count / elapsed_time if elapsed_time > 0 else 0

    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        classes=[1, 2, 3, 5, 6, 7],
        tracker="botsort.yaml"
    )

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        class_indices = results[0].boxes.cls.int().cpu().tolist()

        # =======================
        # DRAW LINES
        # =======================
        cv2.line(frame, (150, line_y_red), (575, line_y_red), (0, 0, 255), 3)
        cv2.line(frame, (line_x_blue, 230), (line_x_blue, 600), (255, 0, 0), 3)

        for box, track_id, class_idx in zip(boxes, track_ids, class_indices):
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            detected_class = class_list[class_idx]

            # =======================
            # CLASS STABILIZATION
            # =======================
            if track_id not in stable_class:
                stable_class[track_id] = detected_class
            class_name = stable_class[track_id]

            # =======================
            # PREVIOUS POSITION
            # =======================
            if track_id not in prev_centroid_y:
                prev_centroid_y[track_id] = cy
                continue

            prev_y = prev_centroid_y[track_id]
            prev_centroid_y[track_id] = cy

            # =======================
            # DETERMINE LANE
            # =======================
            is_left_lane = cx < line_x_blue
            is_right_lane = cx >= line_x_blue

            # =======================
            # COUNTING LOGIC (TWO WAY)
            # =======================
            if track_id not in counted_ids:

                # JALUR KANAN (ATAS → BAWAH)
                if is_right_lane and prev_y < line_y_red and cy >= line_y_red:
                    counted_ids.add(track_id)
                    right_counts[class_name] += 1

                # JALUR KIRI (BAWAH → ATAS)
                elif is_left_lane and prev_y > line_y_red and cy <= line_y_red:
                    counted_ids.add(track_id)
                    left_counts[class_name] += 1

            # =======================
            # VISUALIZATION
            # =======================
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"ID:{track_id} {class_name}",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

        # =======================
        # DISPLAY COUNTER
        # =======================

        # Jalur kiri
        y_offset = 30
        cv2.putText(frame, "JALUR KIRI:", (50, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        y_offset += 30
        for cname, count in left_counts.items():
            cv2.putText(frame, f"{cname}: {count}", (50, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            y_offset += 30

        # Jalur kanan
        y_offset2 = 30
        cv2.putText(frame, "JALUR KANAN:", (300, y_offset2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        y_offset2 += 30
        for cname, count in right_counts.items():
            cv2.putText(frame, f"{cname}: {count}", (300, y_offset2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            y_offset2 += 30

        cv2.putText(
            frame,
            f"Processing Time: {elapsed_time:.2f} s",
            (20, frame.shape[0] - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.2f}",
            (20, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )



    cv2.imshow("Vehicle Tracking Two Direction", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
