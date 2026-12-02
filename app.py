
import os
import tempfile
import subprocess

import cv2
import pandas as pd
import streamlit as st
import plotly.express as px
import imageio_ffmpeg
from ultralytics import YOLO


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Traffic Intelligence | HCLTech Project",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

VEHICLE_COLUMNS = ["Car", "Motorcycle", "Bus", "Truck"]
RESULT_COLUMNS = [
    "Frame", "Car", "Motorcycle", "Bus", "Truck",
    "Total_Vehicles", "Congestion_Level"
]

CSV_PATH = "results/traffic_data.csv"
VIDEO_PATH = "results/detected_traffic.mp4"


# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f7fb;
}

[data-testid="stSidebar"] {
    background: #101c32;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.hero {
    background: linear-gradient(120deg, #101c32, #173c68);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 30px;
    font-weight: 800;
    margin-bottom: 8px;
    color: white;
}

.hero p {
    color: #d5e4f5;
    font-size: 14px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 13px;
    border: 1px solid #e5eaf2;
    box-shadow: 0 3px 12px rgba(20,40,70,0.04);
    min-height: 112px;
}

.metric-label {
    font-size: 13px;
    color: #68778d;
    font-weight: 600;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: #142b49;
    margin-top: 8px;
}

.section-title {
    font-size: 19px;
    font-weight: 750;
    color: #142b49;
    margin: 20px 0 12px 0;
}

.note {
    background: #eaf2fc;
    padding: 12px 15px;
    border-radius: 9px;
    color: #24466f;
    font-size: 12px;
}

.stButton > button {
    border-radius: 9px;
    font-weight: 650;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# MODEL
# =====================================================

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


# =====================================================
# CONGESTION CLASSIFICATION
# =====================================================

def congestion_level(total):
    if total <= 7:
        return "LOW"
    elif total <= 14:
        return "MEDIUM"
    return "HIGH"


# =====================================================
# VIDEO PROCESSING
# =====================================================

def process_video(video_path, confidence, max_frames):

    model = load_model()

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Unable to open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video dimensions.")

    output_temp = tempfile.NamedTemporaryFile(
        suffix=".mp4", delete=False
    )
    output_path = output_temp.name
    output_temp.close()

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Unable to create output video.")

    records = []
    progress = st.progress(0)
    status = st.empty()

    frame_number = 0

    try:
        while True:

            success, frame = cap.read()

            if not success:
                break

            if max_frames > 0 and frame_number >= max_frames:
                break

            prediction = model.predict(
                frame,
                conf=confidence,
                imgsz=640,
                classes=list(VEHICLE_CLASSES.keys()),
                verbose=False
            )[0]

            counts = {
                "Car": 0,
                "Motorcycle": 0,
                "Bus": 0,
                "Truck": 0
            }

            if prediction.boxes is not None:
                for class_id in prediction.boxes.cls.tolist():
                    vehicle = VEHICLE_CLASSES.get(int(class_id))
                    if vehicle:
                        counts[vehicle] += 1

            total = sum(counts.values())
            level = congestion_level(total)

            records.append({
                "Frame": frame_number,
                **counts,
                "Total_Vehicles": total,
                "Congestion_Level": level
            })

            annotated = prediction.plot()

            color = {
                "LOW": (0, 190, 90),
                "MEDIUM": (0, 165, 255),
                "HIGH": (0, 0, 255)
            }[level]

            cv2.putText(
                annotated,
                f"Vehicles: {total} | Congestion: {level}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            writer.write(annotated)

            frame_number += 1

            if total_frames > 0:
                progress.progress(
                    min(frame_number / total_frames, 1.0)
                )
            elif max_frames > 0:
                progress.progress(
                    min(frame_number / max_frames, 1.0)
                )

            status.text(f"Analysing frame {frame_number}...")

    finally:
        cap.release()
        writer.release()

    if not records:
        if os.path.exists(output_path):
            os.remove(output_path)
        raise ValueError("No frames were processed.")

    progress.progress(1.0)
    status.success(f"Analysis completed: {len(records)} frames.")

    df = pd.DataFrame(records)

    # Convert video to browser-compatible H.264 format
    h264_temp = tempfile.NamedTemporaryFile(
        suffix="_h264.mp4", delete=False
    )
    h264_path = h264_temp.name
    h264_temp.close()

    try:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        subprocess.run(
            [
                ffmpeg, "-y",
                "-i", output_path,
                "-an",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                h264_path
            ],
            check=True,
            capture_output=True
        )

        with open(h264_path, "rb") as f:
            video_bytes = f.read()

    finally:
        for path in [output_path, h264_path]:
            if os.path.exists(path):
                os.remove(path)

    return df, video_bytes


# =====================================================
# DASHBOARD ANALYTICS
# =====================================================

def show_dashboard(df, video_bytes=None):

    missing = [
        col for col in RESULT_COLUMNS
        if col not in df.columns
    ]

    if missing:
        st.error("Missing data columns: " + ", ".join(missing))
        return

    if df.empty:
        st.warning("No traffic records available.")
        return

    df = df.copy()

    total_frames = len(df)
    total_detections = int(df["Total_Vehicles"].sum())
    average = df["Total_Vehicles"].mean()
    maximum = int(df["Total_Vehicles"].max())

    congestion = (
        df["Congestion_Level"]
        .value_counts()
        .reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0)
    )

    high_frames = int(congestion["HIGH"])

    st.markdown(
        '<div class="section-title">Traffic Performance Overview</div>',
        unsafe_allow_html=True
    )

    metrics = [
        ("Frames Analysed", f"{total_frames:,}"),
        ("Total Detections", f"{total_detections:,}"),
        ("Average Vehicles / Frame", f"{average:.2f}"),
        ("High Congestion Frames", f"{high_frames:,}")
    ]

    cols = st.columns(4)

    for col, (label, value) in zip(cols, metrics):
        col.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title">Congestion Analysis</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:
        congestion_df = congestion.rename_axis(
            "Congestion Level"
        ).reset_index(name="Frames")

        fig = px.pie(
            congestion_df,
            names="Congestion Level",
            values="Frames",
            hole=0.55,
            title="Congestion Distribution",
            color="Congestion Level",
            color_discrete_map={
                "LOW": "#19A974",
                "MEDIUM": "#F5A623",
                "HIGH": "#E34850"
            }
        )

        fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        vehicle_totals = df[VEHICLE_COLUMNS].sum().reset_index()
        vehicle_totals.columns = ["Vehicle", "Detections"]

        fig = px.bar(
            vehicle_totals,
            x="Vehicle",
            y="Detections",
            title="Vehicle Category Analysis",
            color="Vehicle",
            color_discrete_sequence=[
                "#2368A0", "#42A5F5", "#E9A23B", "#536D8A"
            ]
        )

        fig.update_layout(
            showlegend=False,
            paper_bgcolor="white",
            plot_bgcolor="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        '<div class="section-title">Vehicle Count Over Time</div>',
        unsafe_allow_html=True
    )

    fig = px.line(
        df,
        x="Frame",
        y="Total_Vehicles",
        title="Frame-wise Vehicle Detection",
        markers=False
    )

    fig.update_traces(line_color="#2368A0")
    fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        '<div class="section-title">Frame-by-Frame Records</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        df.head(100),
        use_container_width=True,
        hide_index=True
    )

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Traffic Analysis CSV",
        data=csv_data,
        file_name="traffic_analysis_report.csv",
        mime="text/csv"
    )

    if video_bytes:
        st.markdown(
            '<div class="section-title">AI Detection Output</div>',
            unsafe_allow_html=True
        )

        st.video(video_bytes)

        st.download_button(
            "Download Annotated Video",
            data=video_bytes,
            file_name="detected_traffic.mp4",
            mime="video/mp4"
        )

    st.caption(
        "Congestion thresholds: LOW (0–7), MEDIUM (8–14), "
        "HIGH (15+). These are configurable prototype thresholds, "
        "not official road-capacity standards."
    )


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>🚦 Traffic Intelligence Dashboard</h1>
    <p>
        Intelligent Traffic Congestion Detection and Monitoring System
        <br>
        AI-powered vehicle detection using YOLOv8 and OpenCV
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🚦 TRAFFIC AI")
    st.caption("HCLTech Project Dashboard")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard Overview",
            "Video Analysis",
            "Existing Results",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("**Technology Stack**")
    st.caption("Python • YOLOv8 • OpenCV")
    st.caption("Streamlit • Pandas • Plotly")


# =====================================================
# SESSION STATE
# =====================================================

if "manual_df" not in st.session_state:
    st.session_state.manual_df = None

if "manual_video" not in st.session_state:
    st.session_state.manual_video = None


# =====================================================
# DASHBOARD OVERVIEW
# =====================================================

if page == "Dashboard Overview":

    st.subheader("Welcome to Traffic Intelligence")

    st.write(
        "Analyse recorded traffic videos, identify vehicles, "
        "estimate congestion and explore traffic statistics."
    )

    st.info(
        "This prototype analyses recorded traffic videos. "
        "It does not currently connect to live CCTV cameras."
    )

    if st.session_state.manual_df is not None:
        show_dashboard(
            st.session_state.manual_df,
            st.session_state.manual_video
        )
    elif os.path.exists(CSV_PATH):
        existing_df = pd.read_csv(CSV_PATH)
        show_dashboard(existing_df)
    else:
        st.warning(
            "No analysis is available yet. "
            "Go to Video Analysis to upload a traffic video."
        )


# =====================================================
# VIDEO ANALYSIS
# =====================================================

elif page == "Video Analysis":

    st.subheader("Manual Traffic Video Analysis")

    uploaded_video = st.file_uploader(
        "Upload a recorded traffic video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05
    )

    max_frames = st.number_input(
        "Maximum Frames (0 = entire video)",
        min_value=0,
        max_value=10000,
        value=0,
        step=100
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button("▶ Start AI Detection", type="primary"):

            input_temp = tempfile.NamedTemporaryFile(
                suffix=os.path.splitext(uploaded_video.name)[1],
                delete=False
            )

            input_path = input_temp.name
            input_temp.write(uploaded_video.getbuffer())
            input_temp.close()

            try:
                with st.spinner("Loading AI model and analysing video..."):

                    result_df, result_video = process_video(
                        input_path,
                        confidence,
                        int(max_frames)
                    )

                st.session_state.manual_df = result_df
                st.session_state.manual_video = result_video

                st.success("Traffic analysis completed successfully!")

            except Exception as e:
                st.error(f"Processing failed: {e}")

            finally:
                if os.path.exists(input_path):
                    os.remove(input_path)

    if st.session_state.manual_df is not None:
        show_dashboard(
            st.session_state.manual_df,
            st.session_state.manual_video
        )


# =====================================================
# EXISTING RESULTS
# =====================================================

elif page == "Existing Results":

    st.subheader("Previously Generated Traffic Results")

    if os.path.exists(CSV_PATH):

        existing_df = pd.read_csv(CSV_PATH)
        show_dashboard(existing_df)

        if os.path.exists(VIDEO_PATH):
            st.subheader("Previously Annotated Traffic Video")
            st.video(VIDEO_PATH)

    else:
        st.warning(
            "No existing CSV results found. "
            "Upload a video to generate new results."
        )


# =====================================================
# ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.subheader("About the Project")

    st.write("""
    The Intelligent Traffic Congestion Detection and Monitoring
    System uses computer vision to analyse recorded traffic videos.

    **Core functionalities**

    - Vehicle detection using YOLOv8n.
    - Detection of cars, motorcycles, buses and trucks.
    - Frame-level vehicle counting.
    - LOW, MEDIUM and HIGH congestion classification.
    - Traffic analytics and visualisation.
    - Annotated video and CSV report generation.

    **Future Enhancements**

    - Real-time CCTV integration.
    - Vehicle tracking and unique vehicle counting.
    - Traffic speed estimation.
    - Intelligent traffic signal integration.
    """)

    st.info(
        "Developed as an AI and computer vision based "
        "traffic monitoring prototype."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Traffic Intelligence Dashboard | "
    "YOLOv8 • OpenCV • Streamlit | Academic Project Prototype"
)
