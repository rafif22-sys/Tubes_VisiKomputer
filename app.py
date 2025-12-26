import streamlit as st 
import cv2
from ultralytics import YOLO
from collections import defaultdict
import tempfile
import pandas as pd
import os, sys

st.set_page_config(layout="wide") #Titik 0

st.title("🚗 TOLLICS - Toll Intelligent Counting System")

# ============================
# Upload Video
# ============================
uploaded_file = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

# ============================
# Load Model
# ============================
@st.cache_resource
def load_model():
    return YOLO("runs/detect/train/weights/best.pt")

model = load_model()
class_list = model.names

# ============================
# Session State untuk tombol
# ============================
if "status" not in st.session_state:
    st.session_state.status = "idle"  # idle, running, done

if uploaded_file:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    cap = cv2.VideoCapture(video_path)

    # ===== Line Settings =====
    line_y_red = 230
    line_x_blue = 400

    left_counts = defaultdict(int)
    right_counts = defaultdict(int)

    counted_ids = set()        # ID yang sudah dihitung
    stable_class = {}          # class stabil per ID
    prev_centroid_y = {}       # posisi Y sebelumnya

    # ======================
    # Layout 2 Columns
    # ======================
    col1, col2 = st.columns([2, 1])

    frame_placeholder = col1.empty()
    table_placeholder = col2.empty()
    rekap_placeholder = col2.empty()
    download_placeholder = col2.empty()

    # ======================
    # Tombol Dinamis
    # ======================
    if st.session_state.status == "idle":
        if st.button("▶️ Mulai Hitung"):
            st.session_state.status = "running"
            st.rerun()

    elif st.session_state.status == "running":
        st.button("⏳ Sedang mendeteksi...", disabled=True)

        # ======================
        # Setup Video Writer
        # ======================
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        last_frame = None

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(
                frame,
                persist=True,
                classes=[1,2,3,5,6,7],
                tracker="botsort.yaml"
            )

            if results[0].boxes.data is not None:
                boxes = results[0].boxes.xyxy.cpu()
                #track_ids = results[0].boxes.id.int().cpu().tolist()
                class_indices = results[0].boxes.cls.int().cpu().tolist()
                if results[0].boxes.id is not None:
                    track_ids = results[0].boxes.id.int().cpu().tolist()
                else:
                    track_ids = []


                # GARIS
                cv2.line(frame, (150, line_y_red), (575, line_y_red), (0,0,255), 3)
                cv2.line(frame, (line_x_blue, 230), (line_x_blue, 600), (255,0,0), 3)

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

                    cv2.circle(frame, (cx, cy), 4, (0,0,255), -1)
                    cv2.putText(frame, f"ID: {track_id} {class_name}",
                                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0,255,255), 2)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)


                # ---- Jalur KIRI ----
                y_offset = 30
                cv2.putText(frame, "JALUR KIRI:", (50, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                y_offset += 30
                for cname, count in left_counts.items():
                    cv2.putText(frame, f"{cname}: {count}", (50, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                    y_offset += 30

                # ---- Jalur KANAN ----
                y_offset2 = 30
                cv2.putText(frame, "JALUR KANAN:", (300, y_offset2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                y_offset2 += 30
                for cname, count in right_counts.items():
                    cv2.putText(frame, f"{cname}: {count}", (300, y_offset2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                    y_offset2 += 30

                # STREAM VIDEO
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, width=900)

                # SIMPAN FRAME KE OUTPUT
                out.write(frame)

                # ===== TABEL PERHITUNGAN =====
                all_classes = sorted(set(left_counts.keys()) | set(right_counts.keys()))

                df = pd.DataFrame({
                    "Jenis Kendaraan": all_classes,
                    "Jalur Kiri": [left_counts[k] for k in all_classes],
                    "Jalur Kanan": [right_counts[k] for k in all_classes]
                })

                html_table = df.to_html(index=False)

                table_placeholder.markdown(
                    f"""
                    <div style="width:100%; overflow-x:auto;">
                        {html_table}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                last_frame = frame.copy()


        # ===== SELESAI =====
        cap.release()
        out.release()

        total_left = sum(left_counts.values())
        total_right = sum(right_counts.values())

        st.success("✅ Proses selesai!")

        # simpan hasil ke session_state sebelum rerun
        st.session_state.total_left = total_left
        st.session_state.total_right = total_right
        st.session_state.status = "done"
        st.session_state.out_path = out_path

        # simpan frame terakhir dan tabel
        if last_frame is not None:
            frame_rgb = cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB)
            st.session_state.last_frame = frame_rgb

        all_classes = sorted(set(left_counts.keys()) | set(right_counts.keys()))
        df = pd.DataFrame({
            "Jenis Kendaraan": all_classes,
            "Jalur Kiri": [left_counts[k] for k in all_classes],
            "Jalur Kanan": [right_counts[k] for k in all_classes]
        })
        st.session_state.last_table = df.to_html(index=False)

        st.rerun()


    elif st.session_state.status == "done":
        total_left = st.session_state.total_left
        total_right = st.session_state.total_right

        # tampilkan frame terakhir
        frame_placeholder.image(st.session_state.last_frame, width=900)

        # tampilkan tabel terakhir
        table_placeholder.markdown(
            f"""
            <div style="width:100%; overflow-x:auto;">
                {st.session_state.last_table}
            </div>
            """,
            unsafe_allow_html=True
        )

        rekap_placeholder.markdown(f"""
        <div style='
            font-size:18px; 
            padding:12px; 
            background:#f0f2f6; 
            border-radius:8px;
            margin-top:10px;
            border:1px solid #d0d7de;'>
            <b>📊 Rekap Total Kendaraan</b><br><br>
            🚗 <b>Total Jalur Kiri:</b> {total_left} kendaraan<br>
            🚙 <b>Total Jalur Kanan:</b> {total_right} kendaraan
        </div>
        """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div style="
                margin-top:10px;
                padding:10px;
                text-align:center;
            ">
        """, unsafe_allow_html=True)

            with open(st.session_state.out_path, "rb") as f:
                st.download_button(
                    label="⬇️ Download Video Hasil Deteksi",
                    data=f,
                    file_name="hasil_deteksi.mp4",
                    mime="video/mp4",
                    key="download_video"
                )

                st.markdown("</div>", unsafe_allow_html=True)

            st.subheader("🔄 Ingin mendeteksi video lagi?")
            if st.button("🔁 Ya, deteksi lagi"):
                try:
                    os.remove(video_path)
                    os.remove(st.session_state.out_path)
                except:
                    pass
                st.success("🔄 Memulai ulang...")
                st.session_state.status = "idle"
                st.rerun()