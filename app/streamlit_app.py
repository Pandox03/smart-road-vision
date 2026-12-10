"""Smart Road Vision — Streamlit demo: upload a video, get detections."""

from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models" / "best_traffic_violation_yolo11n.pt"
OUTPUT_DIR = ROOT / "outputs" / "streamlit_runs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Smart Road Vision",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(180deg, #f4f8f5 0%, #eef2f0 100%); }
      h1, h2, h3 { color: #164d2a !important; }
      div[data-testid="stMetricValue"] { color: #1f6b3a; }
      .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading YOLO model…")
def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def process_video(
    model: YOLO,
    video_path: Path,
    conf: float,
    vid_stride: int,
    max_preview_frames: int = 12,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 640)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    out_name = f"annotated_{video_path.stem}.mp4"
    out_path = OUTPUT_DIR / out_name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, max(fps / max(vid_stride, 1), 1.0), (width, height))

    class_counts: Counter = Counter()
    preview_frames: list = []
    frame_idx = 0
    processed = 0
    frames_with_det = 0
    progress = st.progress(0.0, text="Running detection…")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % vid_stride != 0:
            frame_idx += 1
            continue

        results = model.predict(
            source=frame,
            conf=conf,
            imgsz=640,
            device="cpu",
            verbose=False,
        )
        r = results[0]
        plotted = r.plot()
        writer.write(plotted)

        nbox = 0 if r.boxes is None else len(r.boxes)
        if nbox:
            frames_with_det += 1
            for b in r.boxes:
                name = r.names[int(b.cls.item())]
                class_counts[name] += 1
            if len(preview_frames) < max_preview_frames:
                rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
                preview_frames.append((frame_idx, rgb, nbox))

        processed += 1
        frame_idx += 1
        if total_frames > 0:
            progress.progress(min(frame_idx / total_frames, 1.0), text=f"Frame {frame_idx}/{total_frames}")

    progress.progress(1.0, text="Done")
    cap.release()
    writer.release()

    df = (
        pd.DataFrame(
            [{"class": k, "detections": v} for k, v in class_counts.most_common()]
        )
        if class_counts
        else pd.DataFrame(columns=["class", "detections"])
    )

    return {
        "out_path": out_path,
        "fps": fps,
        "size": (width, height),
        "total_frames": total_frames,
        "processed": processed,
        "frames_with_det": frames_with_det,
        "class_counts": class_counts,
        "df": df,
        "preview_frames": preview_frames,
    }


def main() -> None:
    st.title("Smart Road Vision")
    st.caption(
        "Upload a road video → YOLO detects vehicles, lights and traffic signs. "
        "PFA EMSI — offline detection demo."
    )

    with st.sidebar:
        st.header("Settings")
        weights = st.text_input("Model weights", str(DEFAULT_WEIGHTS))
        conf = st.slider("Confidence threshold", 0.1, 0.9, 0.25, 0.05)
        vid_stride = st.slider(
            "Frame stride",
            1,
            10,
            2,
            help="Process every Nth frame (2 = faster on CPU)",
        )
        max_preview = st.slider("Preview frames to show", 4, 24, 12)
        st.markdown("---")
        st.markdown("**Tips**")
        st.markdown("- Prefer short clips first (10–60s) on CPU")
        st.markdown("- Lower stride = denser detections, slower")

    if not Path(weights).exists():
        st.error(f"Weights not found: `{weights}`")
        st.stop()

    model = load_model(weights)

    uploaded = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv", "webm"],
    )

    col_a, col_b = st.columns([1, 1])
    with col_a:
        run = st.button("Run detection", type="primary", use_container_width=True)
    with col_b:
        clear = st.button("Clear results", use_container_width=True)

    if clear and "last_result" in st.session_state:
        del st.session_state["last_result"]

    if run:
        if uploaded is None:
            st.warning("Please upload a video first.")
            st.stop()

        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = Path(tmp.name)

        with st.spinner("Detecting objects in video…"):
            try:
                result = process_video(
                    model=model,
                    video_path=tmp_path,
                    conf=conf,
                    vid_stride=vid_stride,
                    max_preview_frames=max_preview,
                )
                st.session_state["last_result"] = result
                st.session_state["source_name"] = uploaded.name
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    if "last_result" not in st.session_state:
        st.info("Upload a video and click **Run detection**.")
        return

    result = st.session_state["last_result"]
    source_name = st.session_state.get("source_name", "video")

    st.subheader("Results summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Processed frames", result["processed"])
    m2.metric("Frames with detections", result["frames_with_det"])
    m3.metric("Total detections", int(sum(result["class_counts"].values())))
    m4.metric("Unique classes", len(result["class_counts"]))

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Annotated video")
        if result["out_path"].exists():
            st.video(str(result["out_path"]))
            with open(result["out_path"], "rb") as f:
                st.download_button(
                    "Download annotated video",
                    data=f.read(),
                    file_name=f"detected_{Path(source_name).stem}.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )
        else:
            st.warning("Annotated video file not found.")

    with right:
        st.subheader("Detections by class")
        if result["df"].empty:
            st.write("No detections above the confidence threshold.")
        else:
            st.dataframe(result["df"], use_container_width=True, hide_index=True)
            st.bar_chart(result["df"].set_index("class"))

    st.subheader("Detected frames preview")
    if not result["preview_frames"]:
        st.write("No preview frames available.")
    else:
        cols = st.columns(3)
        for i, (fi, rgb, nbox) in enumerate(result["preview_frames"]):
            with cols[i % 3]:
                st.image(rgb, caption=f"Frame {fi} — {nbox} object(s)", use_container_width=True)


if __name__ == "__main__":
    main()
