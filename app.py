
import os
import tempfile
import subprocess

import cv2
import pandas as pd
import streamlit as st
import plotly.express as px
import imageio_ffmpeg
from ultralytics import YOLO


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="TrafficVision | Himali Yadav",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

RESULTS_DIR = "results"
CSV_PATH = os.path.join(RESULTS_DIR, "traffic_data.csv")
VIDEO_PATH = os.path.join(RESULTS_DIR, "detected_traffic.mp4")

os.makedirs(RESULTS_DIR, exist_ok=True)


# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #0b1120;
        color: #edf3ff;
    }

    [data-testid="stSidebar"] {
        background: #101a2d;
        border-right: 1px solid #24334d;
    }

    [data-testid="stSidebar"] * {
        color: #e8efff;
    }

    .hero {
        background: linear-gradient(115deg, #142d50, #123e68, #12618a);
        padding: 30px;
        border-radius: 18px;
        border: 1px solid #28547b;
        margin-bottom: 24px;
    }

    .hero h1 {
        color: white;
        font-size: 34px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #d3e8ff;
        margin-bottom: 0;
    }

    .metric-card {
        background: #131f33;
        border: 1px solid #263b58;
        border-radius: 14px;
        padding: 20px;
        min-height: 118px;
    }

    .metric-label {
        color: #9eb2cc;
        font-size: 13px;
        margin-bottom: 9px;
    }

    .metric-value {
        color: #ffffff;
        font-size: 29px;
        font-weight: 700;
    }

    .section-title {
        color: #f0f5ff;
        font-size: 21px;
        font-weight: 700;
        margin-top: 20px;
        margin-bottom: 12px;
    }

    .muted {
        color: #9eb2cc;
    }

    div[data-testid="stMetric"] {
        background: #131f33;
        border: 1px solid #263b58;
        border-radius: 14px;
        padding: 15px;
    }

    div[data-testid="stMetricLabel"] {
        color: #a9bdd7;
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff;
    }

    .stButton > button {
        background: #1685d5;
        color: white;
        border: 0;
        border-radius: 9px;
        font-weight: 700;
        min-height: 44px;
    }

    .stButton > button:hover {
        background: #2499eb;
        color: white;
    }

    .stDownloadButton > button {
        background: #183452;
        color: white;
        border: 1px solid #37628a;
        border-radius: 9px;
    }

    h1, h2, h3 {
        color: #f2f6ff;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL AND ANALYSIS FUNCTIONS
# =========================================================

VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}


def congestion_level(total):
    if total <= 7:
        return "LOW"
    elif total <= 14:
        return "MEDIUM"
    return "HIGH"


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


def prepare_dataframe(df):
    """Make existing result files compatible with the dashboard."""

    aliases = {
        "frame": "Frame",
        "frame_number": "Frame",
        "car": "Car",
        "motorcycle": "Motorcycle",
        "bus": "Bus",
        "truck": "Truck",
        "total_vehicles": "Total_Vehicles",
        "total": "Total_Vehicles",
        "congestion": "Congestion_Level",
        "congestion_level": "Congestion_Level"
    }

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    rename = {}
    for column in df.columns:
        key = column.lower().replace(" ", "_")
        if key in aliases:
            rename[column] = aliases[key]

    df = df.rename(columns=rename)

    for col in ["Car", "Motorcycle", "Bus", "Truck"]:
        if col not in df.columns:
            df[col] = 0

    if "Frame" not in df.columns:
        df["Frame"] = range(len(df))

    if "Total_Vehicles" not in df.columns:
        df["Total_Vehicles"] = df[
            ["Car", "Motorcycle", "Bus", "Truck"]
        ].sum(axis=1)

    if "Congestion_Level" not in df.columns:
        df["Congestion_Level"] = df["Total_Vehicles"].apply(
            congestion_level
        )

    return df


def convert_to_browser_video(source_path):
    """Convert generated video to browser-friendly H.264 MP4."""

    output_path = source_path.replace(".mp4", "_h264.mp4")

    try:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        command = [
            ffmpeg, "-y",
            "-i", source_path,
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            output_path
        ]

        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=300
        )

        if os.path.exists(output_path):
            return output_path

    except Exception:
        pass

    return source_path


def process_video(video_bytes, confidence, max_frames):
    model = load_model()

    input_file = tempfile.NamedTemporaryFile(
        delete=False, suffix=".mp4"
    )
    input_file.write(video_bytes)
    input_file.close()

    raw_output = tempfile.NamedTemporaryFile(
        delete=False, suffix=".mp4"
    )
    raw_output.close()

    cap = cv2.VideoCapture(input_file.name)

    if not cap.isOpened():
        raise RuntimeError("The uploaded video could not be opened.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        raw_output.name,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the output video.")

    records = []
    frame_no = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    progress = st.progress(0)
    status = st.empty()

    while True:
        success, frame = cap.read()

        if not success:
            break

        if max_frames > 0 and frame_no >= max_frames:
            break

        predictions = model.predict(
            frame,
            conf=confidence,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False
        )

        counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0
        }

        for prediction in predictions:
            for box in prediction.boxes:
                class_id = int(box.cls[0])
                if class_id in VEHICLE_CLASSES:
                    name = VEHICLE_CLASSES[class_id]
                    counts[name] += 1

        total = sum(counts.values())
        level = congestion_level(total)

        annotated = predictions[0].plot()

        cv2.rectangle(
            annotated, (10, 10), (440, 65),
            (18, 35, 58), -1
        )

        cv2.putText(
            annotated,
            f"Vehicles: {total} | Traffic: {level}",
            (22, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        writer.write(annotated)

        records.append({
            "Frame": frame_no,
            **counts,
            "Total_Vehicles": total,
            "Congestion_Level": level
        })

        frame_no += 1

        if total_frames > 0:
            progress.progress(
                min(frame_no / total_frames, 1.0)
            )

        status.caption(
            f"Analysing frame {frame_no}"
            + (f" of {total_frames}" if total_frames else "")
        )

    cap.release()
    writer.release()
    progress.empty()
    status.empty()

    if not records:
        raise RuntimeError("No video frames could be processed.")

    df = pd.DataFrame(records)
    browser_video = convert_to_browser_video(raw_output.name)

    with open(browser_video, "rb") as file:
        video_data = file.read()

    try:
        os.remove(input_file.name)
    except OSError:
        pass

    return df, video_data


# =========================================================
# REUSABLE DASHBOARD COMPONENTS
# =========================================================

def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="muted">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_metrics(df):
    total_detections = int(df["Total_Vehicles"].sum())
    avg = df["Total_Vehicles"].mean()
    peak = int(df["Total_Vehicles"].max())
    high_frames = int(
        (df["Congestion_Level"] == "HIGH").sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL DETECTIONS", f"{total_detections:,}",
                    "Across analysed frames")

    with c2:
        metric_card("AVERAGE PER FRAME", f"{avg:.1f}",
                    "Vehicle detections")

    with c3:
        metric_card("PEAK VEHICLES", str(peak),
                    "Maximum in one frame")

    with c4:
        metric_card("HIGH TRAFFIC FRAMES", str(high_frames),
                    "Frames classified HIGH")


def show_analytics(df):
    st.markdown('<div class="section-title">Traffic analytics</div>',
                unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:
        congestion = (
            df["Congestion_Level"]
            .value_counts()
            .reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0)
            .reset_index()
        )
        congestion.columns = ["Congestion", "Frames"]

        fig = px.pie(
            congestion,
            names="Congestion",
            values="Frames",
            hole=0.58,
            title="Congestion distribution",
            color="Congestion",
            color_discrete_map={
                "LOW": "#22c55e",
                "MEDIUM": "#f59e0b",
                "HIGH": "#ef4444"
            }
        )
        fig.update_layout(
            paper_bgcolor="#131f33",
            plot_bgcolor="#131f33",
            font_color="#edf3ff",
            legend_title_text=""
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        vehicle_totals = pd.DataFrame({
            "Vehicle": ["Car", "Motorcycle", "Bus", "Truck"],
            "Detections": [
                int(df["Car"].sum()),
                int(df["Motorcycle"].sum()),
                int(df["Bus"].sum()),
                int(df["Truck"].sum())
            ]
        })

        fig = px.bar(
            vehicle_totals,
            x="Vehicle",
            y="Detections",
            title="Vehicle category distribution",
            color="Vehicle",
            color_discrete_sequence=[
                "#38bdf8", "#818cf8", "#f59e0b", "#34d399"
            ]
        )
        fig.update_layout(
            paper_bgcolor="#131f33",
            plot_bgcolor="#131f33",
            font_color="#edf3ff",
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    trend = px.line(
        df,
        x="Frame",
        y="Total_Vehicles",
        title="Vehicle detections across video frames",
        labels={
            "Frame": "Video frame",
            "Total_Vehicles": "Vehicle detections"
        }
    )
    trend.update_traces(line=dict(color="#38bdf8", width=2))
    trend.update_layout(
        paper_bgcolor="#131f33",
        plot_bgcolor="#131f33",
        font_color="#edf3ff"
    )
    st.plotly_chart(trend, use_container_width=True)


def show_results(df, video_bytes=None):
    show_metrics(df)
    show_analytics(df)

    st.markdown(
        '<div class="section-title">Frame-by-frame report</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇ Download traffic analysis CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="traffic_analysis_report.csv",
        mime="text/csv",
        use_container_width=True
    )

    if video_bytes:
        st.markdown(
            '<div class="section-title">Processed traffic video</div>',
            unsafe_allow_html=True
        )
        st.video(video_bytes)

        st.download_button(
            "⬇ Download annotated video",
            data=video_bytes,
            file_name="detected_traffic.mp4",
            mime="video/mp4",
            use_container_width=True
        )


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("## 🚦 TrafficVision")
    st.caption("INTELLIGENT TRAFFIC MONITORING")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Video Analysis",
            "Traffic Reports",
            "About Project"
        ]
    )

    st.divider()
    st.markdown("**PROJECT DETAILS**")
    st.caption("HCLTech B.Tech Project")
    st.caption("Himali Yadav")
    st.caption("ABES Engineering College")
    st.divider()
    st.caption("Computer Vision • YOLOv8 • OpenCV")


# =========================================================
# LOAD SAVED RESULTS
# =========================================================

saved_df = None

if os.path.exists(CSV_PATH):
    try:
        saved_df = prepare_dataframe(
            pd.read_csv(CSV_PATH)
        )
    except Exception:
        saved_df = None


# =========================================================
# OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <h1>Intelligent Traffic Monitoring</h1>
        <p>
            Computer vision based vehicle detection and
            congestion analysis for recorded traffic videos.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("System overview")

    if saved_df is not None and not saved_df.empty:
        show_metrics(saved_df)
        show_analytics(saved_df)

        st.info(
            "These statistics are based on the latest saved "
            "traffic analysis report."
        )
    else:
        st.info(
            "No traffic analysis is available yet. "
            "Open Video Analysis to upload a traffic video "
            "and generate your first report."
        )

    st.markdown("### How the system works")

    a, b, c = st.columns(3)

    with a:
        st.markdown("#### 01 · Input")
        st.write("Upload a recorded road traffic video.")

    with b:
        st.markdown("#### 02 · Detection")
        st.write("YOLOv8 detects cars, motorcycles, buses and trucks.")

    with c:
        st.markdown("#### 03 · Analysis")
        st.write("The system calculates vehicle counts and congestion levels.")


# =========================================================
# VIDEO ANALYSIS PAGE
# =========================================================

elif page == "Video Analysis":

    st.markdown("""
    <div class="hero">
        <h1>Video Analysis Centre</h1>
        <p>Upload a traffic video and run automated vehicle detection.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_video = st.file_uploader(
        "Upload traffic video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Select a recorded traffic video from your device."
    )

    col1, col2 = st.columns(2)

    with col1:
        confidence = st.slider(
            "Detection confidence",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05
        )

    with col2:
        max_frames = st.number_input(
            "Maximum frames to process (0 = all)",
            min_value=0,
            max_value=100000,
            value=300,
            step=50
        )

    if uploaded_video:
        st.video(uploaded_video)

        if st.button("🚀 Run Vehicle Detection", use_container_width=True):
            try:
                with st.spinner(
                    "Loading YOLOv8n and analysing video. Please wait..."
                ):
                    df, video_bytes = process_video(
                        uploaded_video.getvalue(),
                        confidence,
                        int(max_frames)
                    )

                df.to_csv(CSV_PATH, index=False)

                st.session_state["analysis_df"] = df
                st.session_state["analysis_video"] = video_bytes

                st.success("Traffic video analysis completed!")

            except Exception as error:
                st.error(f"Processing failed: {error}")

    if "analysis_df" in st.session_state:
        st.divider()
        st.subheader("Latest analysis results")

        show_results(
            st.session_state["analysis_df"],
            st.session_state.get("analysis_video")
        )


# =========================================================
# TRAFFIC REPORTS PAGE
# =========================================================

elif page == "Traffic Reports":

    st.markdown("""
    <div class="hero">
        <h1>Traffic Reports</h1>
        <p>Review previously generated traffic analysis data.</p>
    </div>
    """, unsafe_allow_html=True)

    if saved_df is not None and not saved_df.empty:
        show_results(saved_df)

        if os.path.exists(VIDEO_PATH):
            st.subheader("Previously saved annotated video")
            st.video(VIDEO_PATH)
    else:
        st.warning(
            "No saved report found. Run a video analysis first."
        )


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <h1>About the Project</h1>
        <p>Intelligent Traffic Congestion Detection and Monitoring
        System Using Computer Vision</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project information")

    st.write("**Student:** Himali Yadav")
    st.write("**Roll Number:** 2300320210024")
    st.write("**Department:** Electrical and Electronics Engineering")
    st.write("**Institution:** ABES Engineering College, Ghaziabad")
    st.write("**Project Mentor:** Dr. Pavan Khetrapal")

    st.subheader("Technology stack")

    st.write("""
    - Python for application development
    - YOLOv8n for vehicle object detection
    - OpenCV for video processing
    - Pandas for traffic data processing
    - Streamlit for the interactive dashboard
    - Plotly for data visualization
    """)

    st.subheader("Current scope")

    st.write("""
    The current prototype analyses recorded traffic videos.
    It detects cars, motorcycles, buses and trucks, calculates
    frame-level vehicle counts, classifies congestion and
    generates traffic reports.

    Congestion thresholds are configurable prototype values.
    The current implementation does not provide live CCTV
    monitoring, unique vehicle tracking or speed estimation.
    """)

    st.subheader("Congestion classification")

    st.table(pd.DataFrame({
        "Vehicle detections per frame": ["0–7", "8–14", "15 or more"],
        "Congestion level": ["LOW", "MEDIUM", "HIGH"]
    }))


# =========================================================
# FOOTER
# =========================================================

st.divider()
st.caption(
    "TrafficVision | Intelligent Traffic Congestion Detection "
    "and Monitoring System | HCLTech B.Tech Project"
)

df.to_csv(CSV_PATH, index=False)

with open(VIDEO_PATH, "wb") as output:
    output.write(video_bytes)
    
