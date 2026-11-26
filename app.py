"""
AI-Based Student Attention Monitoring System  (local / PyCharm version)

Run from the PyCharm terminal:   streamlit run app.py

How the model works
-------------------
1. If models/ contains a file named  combined*.pt  (one YOLO model trained on
   all 3 datasets) it is used on its own.   <- best and fastest
2. Otherwise every  dataset*.pt  file in models/ is run on each frame and the
   detections are FUSED into one result (all 3 datasets "think together").
There is no model selector: the system always uses everything it has.
"""

import re
import sqlite3
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from docx import Document
from ultralytics import YOLO

st.set_page_config(
    page_title="Student Attention Monitoring",
    page_icon="🎓",
    layout="wide",
)

# ======================================================================
# PATHS AND SETTINGS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
TEMP_DIR = BASE_DIR / "temp"
DB_PATH = DATA_DIR / "attention_monitoring.db"

for _folder in (MODELS_DIR, DATA_DIR, TEMP_DIR):
    _folder.mkdir(exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = DEVICE != "cpu"

CONFIDENCE = 0.25          # detection confidence threshold
MAX_SIDE = 1280            # big (4K) frames are shrunk to this before detection
FUSION_IOU = 0.45          # boxes overlapping more than this = same student
FUSION_CONTAIN = 0.90      # small box almost fully inside a bigger one = same student
MIN_DETECTIONS = 3         # a tracked "student" needs at least this many detections

RATE_OPTIONS = {
    "1 FPS": 1,
    "2 FPS": 2,
    "5 FPS": 5,
    "10 FPS": 10,
    "15 FPS": 15,
    "30 FPS (every frame, slowest)": 30,
}

QUALITY_OPTIONS = {
    "Fast (640)": 640,
    "Balanced (800)": 800,
    "Detailed (960)": 960,
}

PORTION_OPTIONS = {
    "Full video": 0,
    "First 30 seconds": 30,
    "First 60 seconds": 60,
    "First 2 minutes": 120,
}

# ======================================================================
# LABELS, SCORING
# ======================================================================

BEHAVIOR_MAP = {
    # Dataset 1
    "focused": "Focused",
    "distracted": "Distracted",
    "sleep": "Sleeping",
    "using_phone": "Using Phone",
    "raising_hand": "Hand Raised",
    # Dataset 2
    "Attentive": "Focused",
    "Distracted": "Distracted",
    "Sleepy": "Sleeping",
    "phone_use": "Using Phone",
    "hand_rising": "Hand Raised",
    "daydreaming": "Distracted",
    # Dataset 3
    "Sleeping": "Sleeping",
    "Using Phone": "Using Phone",
    "Hand Rising": "Hand Raised",
    "Reading": "Reading",
    "Writing": "Writing",
    # generic labels
    "human": "Person",
    "bullying": "Bullying",
    "Classroom-Students-Behavior": "Student",
    "U": "Unknown",
}

# Weight of each detected behaviour (0-100).  A student's attention % is the
# average weight of everything detected on that student.
# "Distracted" used to be exactly 50, which is also the lowest score of
# "Needs Attention", so a fully distracted student never showed as Distracted.
ATTENTION_WEIGHTS = {
    "Focused": 100,
    "Reading": 90,
    "Writing": 90,
    "Hand Raised": 90,
    "Student": 70,      # detected, but no specific behaviour = neutral
    "Unknown": 50,
    "Distracted": 30,
    "Bullying": 30,
    "Using Phone": 20,
    "Sleeping": 10,
}

ATTENTIVE_MIN = 75      # attention % at or above this  = Attentive
DISTRACTED_BELOW = 50   # attention % below this        = Distracted

DISTRACTION_BEHAVIORS = {"Distracted", "Using Phone", "Sleeping", "Bullying"}
GENERIC_LABELS = {"Person", "Student", "Unknown"}

STATUS_COLORS = {
    "Attentive": "#22c55e",
    "Needs Attention": "#f59e0b",
    "Distracted": "#ef4444",
}
STATUS_ICONS = {"Attentive": "🟢", "Needs Attention": "🟠", "Distracted": "🔴"}


def normalize_behavior(label):
    return BEHAVIOR_MAP.get(label, label)


def get_status(attention):
    if attention >= ATTENTIVE_MIN:
        return "Attentive"
    if attention >= DISTRACTED_BELOW:
        return "Needs Attention"
    return "Distracted"


def get_attendance_score(status):
    return {"Attentive": 100, "Needs Attention": 98}.get(status, 95)


def get_location(x_center, y_center, width, height):
    column = int(x_center / (width / 4)) + 1
    row = int(y_center / (height / 3)) + 1
    return f"Row {max(1, min(row, 3))}, Seat {max(1, min(column, 4))}"


def parse_location(text):
    match = re.search(r"Row (\d+), Seat (\d+)", str(text))
    if not match:
        return 1, 1
    return int(match.group(1)), int(match.group(2))


def create_profile(student_df):
    if student_df.empty:
        return "No behavior data available."
    counts = student_df["behavior"].value_counts()
    total = counts.sum()
    parts = [f"{b} ({(c / total) * 100:.1f}%)" for b, c in counts.items()]
    return "The student was mainly observed as " + ", ".join(parts) + "."


def fmt_time(seconds):
    seconds = int(max(0, seconds))
    minutes, secs = divmod(seconds, 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


# ======================================================================
# DATABASE
# ======================================================================


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS student_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_name TEXT,
            model_name TEXT,
            tracking_id INTEGER,
            attention_percentage REAL,
            distraction_frequency INTEGER,
            overall_status TEXT,
            attendance_score INTEGER,
            recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()


def save_to_db(summary_df, video_name, model_name):
    rows = [
        (
            video_name,
            model_name,
            int(r["_tracking_id"]),
            float(r["Attention Percentage"]),
            int(r["Distraction Frequency"]),
            r["Overall Status"],
            int(r["Attendance Score"]),
        )
        for _, r in summary_df.iterrows()
    ]
    conn = sqlite3.connect(DB_PATH)
    conn.executemany(
        """
        INSERT INTO student_analysis
        (video_name, model_name, tracking_id, attention_percentage,
         distraction_frequency, overall_status, attendance_score)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()


def load_history(limit=100):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM student_analysis ORDER BY id DESC LIMIT ?",
        conn,
        params=(limit,),
    )
    conn.close()
    return df


# ======================================================================
# MODELS (combined model, or fusion of the 3 dataset models)
# ======================================================================


def discover_models():
    """Returns (mode, [paths]).  mode is 'combined', 'ensemble' or None."""
    combined = sorted(MODELS_DIR.glob("combined*.pt"))
    if combined:
        return "combined", [combined[0]]
    parts = sorted(MODELS_DIR.glob("dataset*.pt"))
    if parts:
        return "ensemble", parts
    return None, []


@st.cache_resource(show_spinner="Loading AI model(s)...")
def load_models(path_strings):
    return [YOLO(p) for p in path_strings]


# ======================================================================
# DETECTION, FUSION, TRACKING
# ======================================================================


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_overlap(a, b):
    """Returns (IoU, intersection / smaller-box-area)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0, 0.0
    union = box_area(a) + box_area(b) - inter
    iou = inter / union if union > 0 else 0.0
    iomin = inter / max(min(box_area(a), box_area(b)), 1e-9)
    return iou, iomin


def fuse_detections(dets):
    """
    Merge detections from several models into one clean list.
    Boxes on the same student are merged; a specific behaviour
    (Sleeping, Using Phone ...) beats a generic one (Person, Student),
    and between equals the higher confidence wins.
    """
    ordered = sorted(
        dets,
        key=lambda d: (d["label"] not in GENERIC_LABELS, d["conf"]),
        reverse=True,
    )
    kept = []
    for d in ordered:
        duplicate = False
        for k in kept:
            iou, iomin = box_overlap(d["box"], k["box"])
            if iou >= FUSION_IOU or iomin >= FUSION_CONTAIN:
                duplicate = True
                break
        if not duplicate:
            kept.append(d)
    return kept


class SimpleTracker:
    """
    Lightweight tracker for a classroom (students mostly stay in their seat).
    Matches boxes frame-to-frame by overlap and keeps IDs stable.
    """

    def __init__(self, max_age=10, iou_thr=0.2):
        self.max_age = max_age
        self.iou_thr = iou_thr
        self.tracks = {}
        self.next_id = 1

    @staticmethod
    def _centre_inside(a, b):
        def centre(box):
            return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

        def inside(point, box):
            return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]

        return inside(centre(b), a) or inside(centre(a), b)

    def update(self, dets):
        candidates = []
        for tid, track in self.tracks.items():
            for di, d in enumerate(dets):
                iou, _ = box_overlap(track["box"], d["box"])
                if iou >= self.iou_thr:
                    score = iou
                elif self._centre_inside(track["box"], d["box"]):
                    score = 0.1
                else:
                    continue
                candidates.append((score, tid, di))

        candidates.sort(reverse=True)
        used_tracks, used_dets = set(), set()

        for _, tid, di in candidates:
            if tid in used_tracks or di in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(di)
            self.tracks[tid]["box"] = dets[di]["box"]
            self.tracks[tid]["missed"] = 0
            dets[di]["track_id"] = tid

        for di, d in enumerate(dets):
            if di in used_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"box": d["box"], "missed": 0}
            d["track_id"] = tid
            used_tracks.add(tid)

        for tid in list(self.tracks):
            if tid not in used_tracks:
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > self.max_age:
                    del self.tracks[tid]

        return dets


def detect(models, frame, imgsz):
    dets = []
    kwargs = dict(
        source=frame, imgsz=imgsz, conf=CONFIDENCE, device=DEVICE, verbose=False
    )
    if USE_HALF:
        kwargs["half"] = True

    for model in models:
        result = model.predict(**kwargs)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        for box, cls, conf in zip(xyxy, classes, confs):
            dets.append(
                {
                    "box": [float(v) for v in box],
                    "label": normalize_behavior(result.names[int(cls)]),
                    "conf": float(conf),
                }
            )
    return fuse_detections(dets)


def shrink(frame, max_side=MAX_SIDE):
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        frame = cv2.resize(
            frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    return frame


def draw_preview(frame, dets):
    img = frame.copy()
    h, w = img.shape[:2]
    thickness = max(2, w // 500)
    font_scale = max(0.5, w / 1600)

    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        label = d["label"]
        if label in GENERIC_LABELS:
            color = (160, 160, 160)
        else:
            weight = ATTENTION_WEIGHTS.get(label, 50)
            if weight >= 80:
                color = (94, 197, 34)
            elif weight >= 50:
                color = (11, 158, 245)
            else:
                color = (68, 68, 239)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            img,
            f"S{d.get('track_id', '?')} {label}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
        )

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if w > 960:
        img = cv2.resize(img, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)
    return img


def probe_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {
        "fps": float(fps),
        "frames": frames,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "duration": frames / fps if frames > 0 else 0.0,
    }
    cap.release()
    return info


def analyze_video(video_path, models, target_fps, imgsz, max_seconds):
    info = probe_video(video_path)
    if info is None:
        raise RuntimeError("Could not open the uploaded video.")

    fps = info["fps"]
    step = max(1, int(round(fps / target_fps)))
    total = info["frames"]

    last_frame = total if total > 0 else 10**9
    if max_seconds:
        last_frame = min(last_frame, int(max_seconds * fps))

    expected = max(1, last_frame // step) if total > 0 else 0
    preview_targets = {max(1, int(expected * p)) for p in (0.25, 0.5, 0.75)}

    # keep a student's ID for about 3 seconds of missed detections
    tracker = SimpleTracker(max_age=max(3, int(3 * fps / step)))

    cap = cv2.VideoCapture(str(video_path))
    records, previews = [], []
    frame_idx = 0
    processed = 0
    started = time.time()

    progress = st.progress(0)
    status_text = st.empty()

    while frame_idx < last_frame:
        if not cap.grab():
            break
        frame_idx += 1
        if frame_idx % step != 0:
            continue

        ok, frame = cap.retrieve()
        if not ok:
            continue

        frame = shrink(frame)
        h, w = frame.shape[:2]

        dets = tracker.update(detect(models, frame, imgsz))
        processed += 1

        for d in dets:
            x1, y1, x2, y2 = d["box"]
            records.append(
                {
                    "frame": frame_idx,
                    "time_seconds": frame_idx / fps,
                    "tracking_id": int(d["track_id"]),
                    "behavior": d["label"],
                    "confidence": d["conf"],
                    "location": get_location(
                        (x1 + x2) / 2, (y1 + y2) / 2, w, h
                    ),
                }
            )

        if processed in preview_targets:
            previews.append(
                (f"{frame_idx / fps:.1f}s", draw_preview(frame, dets))
            )

        if total > 0:
            progress.progress(min(frame_idx / last_frame, 1.0))
            per_frame = (time.time() - started) / processed
            remaining = per_frame * max(expected - processed, 0)
            status_text.text(
                f"Analysing frame {processed}/{expected}  |  "
                f"about {fmt_time(remaining)} left"
            )

    cap.release()
    progress.empty()
    status_text.empty()

    meta = {
        "fps": fps,
        "step": step,
        "processed": processed,
        "analysed_seconds": frame_idx / fps,
        "elapsed": time.time() - started,
        "width": info["width"],
        "height": info["height"],
    }
    return pd.DataFrame(records), previews, meta


# ======================================================================
# SUMMARY TABLES
# ======================================================================


def build_summary(behavior_df):
    # Ignore ghost tracks that appear only once or twice.
    counts = behavior_df.groupby("tracking_id").size()
    valid = counts[counts >= MIN_DETECTIONS].index
    if len(valid) == 0:
        valid = counts.index
    behavior_df = behavior_df[behavior_df["tracking_id"].isin(valid)].copy()

    rows = []
    for student_id, data in behavior_df.groupby("tracking_id"):
        weights = [ATTENTION_WEIGHTS.get(b, 50) for b in data["behavior"]]
        attention = float(np.mean(weights))
        status = get_status(attention)
        rows.append(
            {
                "Student ID": f"Student {student_id}",
                "Location": data["location"].mode().iloc[0],
                "Attention Percentage": round(attention, 2),
                "Distraction Frequency": int(
                    data["behavior"].isin(DISTRACTION_BEHAVIORS).sum()
                ),
                "Overall Status": status,
                "Attendance Score": get_attendance_score(status),
                "_tracking_id": int(student_id),
            }
        )
    return pd.DataFrame(rows), behavior_df


def build_timeline(behavior_df):
    df = behavior_df.copy()
    df["score"] = df["behavior"].map(ATTENTION_WEIGHTS).fillna(50)
    duration = max(float(df["time_seconds"].max()), 1.0)
    bucket = max(2, int(np.ceil(duration / 20)))
    df["bucket"] = (df["time_seconds"] // bucket).astype(int) * bucket
    timeline = df.groupby("bucket")["score"].mean().reset_index()
    return timeline, bucket


# ======================================================================
# WORD REPORT
# ======================================================================


def build_word_report(summary_df, behavior_df, model_label, video_name):
    document = Document()
    document.add_heading("AI-Based Student Attention Monitoring Report", level=1)
    document.add_paragraph(
        f"Video: {video_name}\nModel: {model_label}\n"
        "Generated using YOLO-based student behavior detection and tracking."
    )

    document.add_heading("Student Summary", level=2)
    table = document.add_table(rows=1, cols=6)
    table.style = "Table Grid"
    headers = [
        "Student ID",
        "Location",
        "Attention %",
        "Distraction Frequency",
        "Status",
        "Attendance Score",
    ]
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = header

    for _, row in summary_df.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(row["Student ID"])
        cells[1].text = str(row["Location"])
        cells[2].text = f"{row['Attention Percentage']:.2f}%"
        cells[3].text = str(row["Distraction Frequency"])
        cells[4].text = str(row["Overall Status"])
        cells[5].text = str(row["Attendance Score"])

    document.add_heading("Individual Student Behavior Profiles", level=2)
    for student_id, data in behavior_df.groupby("tracking_id"):
        row = summary_df[summary_df["_tracking_id"] == student_id].iloc[0]
        document.add_heading(row["Student ID"], level=3)
        document.add_paragraph(
            f"{row['Student ID']} was detected at {row['Location']}. "
            f"The calculated attention percentage was "
            f"{row['Attention Percentage']:.2f}%, with an overall status of "
            f"{row['Overall Status']}. The project-defined attendance score "
            f"was {row['Attendance Score']} out of 100. "
            f"{create_profile(data)}"
        )

    document.add_paragraph(
        "Note: Attention percentage, engagement status and attendance score "
        "are project-defined metrics based on detected behavior. They should "
        "not be treated as scientifically validated measures of student "
        "attendance or personality."
    )

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


# ======================================================================
# CHARTS
# ======================================================================


def style_fig(fig, height=360, title=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        font=dict(color="#e5e7eb"),
        title=dict(text=title, font=dict(size=16)) if title else None,
    )
    return fig


def show_chart(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


def show_image(img, caption):
    try:
        st.image(img, caption=caption, width="stretch")
    except Exception:
        st.image(img, caption=caption, use_container_width=True)


def fig_status(summary_df):
    counts = summary_df["Overall Status"].value_counts()
    fig = go.Figure(
        go.Pie(
            labels=list(counts.index),
            values=[int(v) for v in counts.values],
            hole=0.62,
            marker=dict(colors=[STATUS_COLORS[s] for s in counts.index]),
            textinfo="label+value",
        )
    )
    fig.update_layout(showlegend=False)
    return style_fig(fig, 340, "Engagement status")


def fig_students(summary_df):
    fig = go.Figure(
        go.Bar(
            x=list(summary_df["Student ID"]),
            y=[float(v) for v in summary_df["Attention Percentage"]],
            marker_color=[STATUS_COLORS[s] for s in summary_df["Overall Status"]],
            text=[f"{v:.0f}" for v in summary_df["Attention Percentage"]],
            textposition="outside",
        )
    )
    fig.add_hline(y=ATTENTIVE_MIN, line_dash="dot", line_color="#22c55e")
    fig.add_hline(y=DISTRACTED_BELOW, line_dash="dot", line_color="#ef4444")
    fig.update_yaxes(range=[0, 110], title="Attention %")
    return style_fig(fig, 340, "Attention by student")


def fig_behaviors(behavior_df):
    counts = behavior_df["behavior"].value_counts().sort_values()
    share = counts / counts.sum() * 100
    fig = go.Figure(
        go.Bar(
            x=[float(v) for v in share.values],
            y=list(share.index),
            orientation="h",
            marker_color="#6366f1",
            text=[f"{v:.0f}%" for v in share.values],
            textposition="outside",
        )
    )
    fig.update_xaxes(
        range=[0, min(100.0, float(share.max()) + 15)],
        title="Share of all detections (%)",
    )
    return style_fig(fig, 320, "Detected behaviours")


def fig_seat_map(summary_df):
    z = [[None] * 4 for _ in range(3)]
    text = [[""] * 4 for _ in range(3)]
    groups = {}
    for _, r in summary_df.iterrows():
        groups.setdefault(parse_location(r["Location"]), []).append(r)

    for (row, seat), members in groups.items():
        z[row - 1][seat - 1] = float(
            np.mean([m["Attention Percentage"] for m in members])
        )
        text[row - 1][seat - 1] = "<br>".join(
            f"{m['Student ID'].replace('Student ', 'S')}: "
            f"{m['Attention Percentage']:.0f}%"
            for m in members
        )

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Seat 1", "Seat 2", "Seat 3", "Seat 4"],
            y=["Row 1", "Row 2", "Row 3"],
            text=text,
            texttemplate="%{text}",
            colorscale=[[0, "#ef4444"], [0.5, "#f59e0b"], [1, "#22c55e"]],
            zmin=0,
            zmax=100,
            xgap=6,
            ygap=6,
            hoverongaps=False,
            colorbar=dict(title="Attention %"),
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style_fig(fig, 380, "Classroom attention map (camera view)")


def fig_timeline(timeline, bucket):
    fig = go.Figure(
        go.Scatter(
            x=[int(v) for v in timeline["bucket"]],
            y=[float(v) for v in timeline["score"]],
            mode="lines+markers",
            fill="tozeroy",
            line=dict(color="#6366f1", width=3),
            fillcolor="rgba(99,102,241,0.18)",
        )
    )
    fig.add_hline(y=ATTENTIVE_MIN, line_dash="dot", line_color="#22c55e")
    fig.add_hline(y=DISTRACTED_BELOW, line_dash="dot", line_color="#ef4444")
    fig.update_yaxes(range=[0, 105], title="Class attention %")
    fig.update_xaxes(title=f"Time (seconds, {bucket}s intervals)")
    return style_fig(fig, 380, "Class attention over time")


# ======================================================================
# STYLE
# ======================================================================

CSS = """
<style>
.stApp {
    background: radial-gradient(1200px 600px at 10% -10%, #1b2250 0%, transparent 60%),
                radial-gradient(900px 500px at 100% 0%, #2a1850 0%, transparent 55%),
                #0b1020;
    color: #e5e7eb;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    background: rgba(15, 21, 40, 0.92);
    border-right: 1px solid #243055;
}
.block-container { padding-top: 2rem; max-width: 1250px; }

.hero {
    padding: 34px 38px;
    border-radius: 22px;
    background: linear-gradient(135deg, rgba(37,99,235,0.28), rgba(124,58,237,0.28));
    border: 1px solid rgba(147,197,253,0.25);
    box-shadow: 0 12px 40px rgba(0,0,0,0.35);
    margin-bottom: 26px;
}
.hero-badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    background: rgba(99,102,241,0.25);
    border: 1px solid rgba(165,180,252,0.45);
    color: #c7d2fe;
    font-size: 12.5px;
    font-weight: 600;
    letter-spacing: .6px;
    margin-bottom: 14px;
}
.hero h1 {
    margin: 0 0 8px 0;
    font-size: 2.3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ffffff, #a5b4fc 60%, #67e8f9);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}
.hero p { margin: 0; color: #cbd5e1; font-size: 1.02rem; max-width: 820px; }

.kpi {
    background: linear-gradient(160deg, #18213f, #121a33);
    border: 1px solid #27345f;
    border-top: 4px solid var(--accent);
    border-radius: 16px;
    padding: 18px 18px 16px 18px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.28);
}
.kpi-icon { font-size: 22px; margin-bottom: 4px; }
.kpi-value { font-size: 2rem; font-weight: 800; color: var(--accent); line-height: 1.1; }
.kpi-label { color: #aab4cf; font-size: 0.86rem; margin-top: 4px; }

.model-card {
    background: rgba(99,102,241,0.14);
    border: 1px solid rgba(129,140,248,0.4);
    border-radius: 14px;
    padding: 14px 16px;
    font-size: 0.9rem;
    color: #dbe2ff;
}
.model-card b { color: #ffffff; }

.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: #ffffff;
    border: none;
    border-radius: 12px;
    padding: 11px 26px;
    font-weight: 700;
    transition: all .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(99,102,241,0.45);
    color: #ffffff;
}

h2, h3 { color: #c7d2fe !important; font-weight: 700 !important; }

.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background: #131b36;
    border-radius: 10px 10px 0 0;
    padding: 10px 18px;
    color: #aab4cf;
}
.stTabs [aria-selected="true"] {
    background: #1e2a55;
    color: #ffffff;
}

[data-testid="stFileUploader"] section {
    background: rgba(19, 27, 54, 0.85);
    border: 1.5px dashed #4f5fb0;
    border-radius: 16px;
}
[data-testid="stDataFrame"] {
    border: 1px solid #27345f;
    border-radius: 12px;
}
[data-testid="stExpander"] {
    border: 1px solid #27345f;
    border-radius: 12px;
    background: rgba(19, 27, 54, 0.6);
}
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
</style>
"""


def kpi_card(column, icon, label, value, accent):
    column.markdown(
        f'<div class="kpi" style="--accent:{accent}">'
        f'<div class="kpi-icon">{icon}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div></div>',
        unsafe_allow_html=True,
    )


# ======================================================================
# RESULTS PAGE
# ======================================================================


def render_results(res):
    summary_df = res["summary_df"]
    behavior_df = res["behavior_df"]
    meta = res["meta"]

    st.markdown("### 📊 Results")
    st.caption(
        f"Video: **{res['video_name']}**  ·  Model: **{res['model_label']}**  ·  "
        f"Analysed {fmt_time(meta['analysed_seconds'])} of video "
        f"({meta['processed']} frames, every {meta['step']} frame(s)) "
        f"in {fmt_time(meta['elapsed'])}"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    kpi_card(c1, "👥", "Students detected", len(summary_df), "#60a5fa")
    kpi_card(
        c2,
        "📈",
        "Average attention",
        f"{summary_df['Attention Percentage'].mean():.1f}%",
        "#a78bfa",
    )
    kpi_card(
        c3,
        "🟢",
        "Attentive",
        int((summary_df["Overall Status"] == "Attentive").sum()),
        STATUS_COLORS["Attentive"],
    )
    kpi_card(
        c4,
        "🟠",
        "Needs attention",
        int((summary_df["Overall Status"] == "Needs Attention").sum()),
        STATUS_COLORS["Needs Attention"],
    )
    kpi_card(
        c5,
        "🔴",
        "Distracted",
        int((summary_df["Overall Status"] == "Distracted").sum()),
        STATUS_COLORS["Distracted"],
    )

    st.write("")
    tab_over, tab_map, tab_time, tab_students, tab_report = st.tabs(
        ["Overview", "Classroom map", "Timeline", "Students", "Report & data"]
    )

    with tab_over:
        left, right = st.columns([1, 1.5])
        with left:
            show_chart(fig_status(summary_df))
        with right:
            show_chart(fig_students(summary_df))

        left, right = st.columns([1, 1.5])
        with left:
            show_chart(fig_behaviors(behavior_df))
        with right:
            if res["previews"]:
                st.markdown("**Detection preview**")
                for caption, img in res["previews"][:1]:
                    show_image(img, f"Frame at {caption}")

        if len(res["previews"]) > 1:
            with st.expander("More preview frames"):
                for caption, img in res["previews"][1:]:
                    show_image(img, f"Frame at {caption}")

    with tab_map:
        show_chart(fig_seat_map(summary_df))
        st.caption(
            "Seat positions are approximate camera-grid cells (3 rows × 4 seats), "
            "not real seat numbers."
        )

    with tab_time:
        timeline, bucket = build_timeline(behavior_df)
        show_chart(fig_timeline(timeline, bucket))

    with tab_students:
        table = summary_df.drop(columns=["_tracking_id"]).copy()
        table["Overall Status"] = table["Overall Status"].map(
            lambda s: f"{STATUS_ICONS[s]} {s}"
        )
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "Attention Percentage": st.column_config.ProgressColumn(
                    "Attention %", min_value=0, max_value=100, format="%.1f"
                ),
            },
        )

        with st.expander("How the score is calculated"):
            st.write(
                "Every detection gets a weight. A student's attention % is the "
                f"average weight. Attentive: {ATTENTIVE_MIN}% or more. Needs "
                f"attention: {DISTRACTED_BELOW}% to {ATTENTIVE_MIN - 1}%. "
                f"Distracted: below {DISTRACTED_BELOW}%."
            )
            st.dataframe(
                pd.DataFrame(
                    {
                        "Behavior": list(ATTENTION_WEIGHTS.keys()),
                        "Weight": list(ATTENTION_WEIGHTS.values()),
                    }
                ),
                hide_index=True,
            )

        st.markdown("#### Individual behavior profiles")
        for student_id, data in behavior_df.groupby("tracking_id"):
            row = summary_df[summary_df["_tracking_id"] == student_id].iloc[0]
            title = (
                f"{STATUS_ICONS[row['Overall Status']]} {row['Student ID']} — "
                f"{row['Overall Status']} ({row['Attention Percentage']:.1f}%)"
            )
            with st.expander(title):
                st.write(f"**Location:** {row['Location']}")
                st.write(
                    f"**Distraction frequency:** {row['Distraction Frequency']}  ·  "
                    f"**Attendance score:** {row['Attendance Score']}/100"
                )
                st.write(create_profile(data))
                counts = data["behavior"].value_counts().reset_index()
                counts.columns = ["Behavior", "Count"]
                st.dataframe(counts, hide_index=True)

    with tab_report:
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "⬇️ Word report",
            data=res["word_report"],
            file_name="student_attention_report.docx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
        )
        d2.download_button(
            "⬇️ Summary (CSV)",
            data=summary_df.drop(columns=["_tracking_id"]).to_csv(index=False),
            file_name="student_summary.csv",
            mime="text/csv",
        )
        d3.download_button(
            "⬇️ All detections (CSV)",
            data=res["detection_df"].to_csv(index=False),
            file_name="all_detections.csv",
            mime="text/csv",
        )
        with st.expander("🔍 Raw detection data"):
            st.dataframe(res["detection_df"], hide_index=True)

    st.caption(
        "Attention percentage, engagement status and attendance score are "
        "project-defined metrics based on detected behavior, not scientifically "
        "validated measures."
    )


# ======================================================================
# MAIN
# ======================================================================


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    init_db()

    st.markdown(
        '<div class="hero">'
        '<div class="hero-badge">AI · COMPUTER VISION · CLASSROOM ANALYTICS</div>'
        "<h1>🎓 Student Attention Monitoring</h1>"
        "<p>Upload a classroom video. The system detects each student, tracks "
        "them over time and scores attention, distraction and engagement.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    mode, model_paths = discover_models()
    if not model_paths:
        st.error("❌ No trained YOLO models were found.")
        st.info(
            f"Copy your trained .pt files into:\n\n`{MODELS_DIR}`\n\n"
            "Best: one file named `combined_best.pt` (trained on all 3 datasets).\n\n"
            "Or: the 3 files `dataset1_yolo26m_best.pt`, "
            "`dataset2_yolo26m_best.pt`, `dataset3_yolo26m_best.pt`."
        )
        st.stop()

    if mode == "combined":
        model_label = "Combined model (all 3 datasets)"
        model_note = "One model trained on all 3 datasets. Fastest option."
    else:
        model_label = f"Fused ensemble of {len(model_paths)} models (all 3 datasets)"
        model_note = (
            f"{len(model_paths)} models run on every frame and their results are "
            "merged. Add a combined_best.pt for 3x faster analysis."
        )

    # ---------------- sidebar ----------------
    st.sidebar.header("⚙️ Analysis settings")

    rate_labels = list(RATE_OPTIONS.keys())
    rate_label = st.sidebar.selectbox(
        "Analysis speed (frames per second of video)",
        rate_labels,
        index=2 if DEVICE == "cpu" else 3,
        help="Higher = more detail but much slower. 30 FPS analyses every "
        "frame of a 30 FPS video.",
    )
    quality_label = st.sidebar.selectbox(
        "Detection detail", list(QUALITY_OPTIONS.keys()), index=0
    )
    portion_label = st.sidebar.selectbox("Analyse", list(PORTION_OPTIONS.keys()))

    short_label = (
        "Combined model"
        if mode == "combined"
        else f"{len(model_paths)}-model ensemble"
    )
    st.sidebar.caption(f"🧠 {short_label} · {'GPU' if DEVICE != 'cpu' else 'CPU'}")
    with st.sidebar.expander("Model details"):
        st.write(f"**{model_label}**")
        st.write(model_note)

    # ---------------- upload ----------------
    uploaded = st.file_uploader(
        "📹 Upload classroom video", type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded is None:
        st.info("Upload a classroom video to begin.")
    else:
        video_path = TEMP_DIR / f"uploaded_video{Path(uploaded.name).suffix}"
        signature = (uploaded.name, uploaded.size)
        if st.session_state.get("video_sig") != signature or not video_path.exists():
            with open(video_path, "wb") as f:
                f.write(uploaded.getbuffer())
            st.session_state["video_sig"] = signature

        info = probe_video(video_path)
        if info is None:
            st.error("Could not read this video file.")
        else:
            target_fps = RATE_OPTIONS[rate_label]
            step = max(1, int(round(info["fps"] / target_fps)))
            seconds = info["duration"]
            limit = PORTION_OPTIONS[portion_label]
            if limit:
                seconds = min(seconds, limit)
            frames_to_run = int(seconds * info["fps"] / step)

            st.success(
                f"✅ {uploaded.name}  ·  {info['width']}×{info['height']}  ·  "
                f"{info['fps']:.0f} FPS  ·  {fmt_time(info['duration'])}"
            )
            st.caption(
                f"This run will analyse about {frames_to_run} frames "
                f"× {len(model_paths)} model(s)."
            )

            if st.button("🚀 Analyze video", type="primary"):
                try:
                    models = load_models(tuple(str(p) for p in model_paths))
                    with st.spinner("Analyzing video..."):
                        detection_df, previews, meta = analyze_video(
                            video_path,
                            models,
                            target_fps,
                            QUALITY_OPTIONS[quality_label],
                            limit,
                        )
                except Exception as error:
                    st.session_state.pop("results", None)
                    st.error(f"Analysis failed: {error}")
                else:
                    behavior_df = (
                        detection_df[detection_df["behavior"] != "Person"]
                        if not detection_df.empty
                        else detection_df
                    )
                    if behavior_df.empty:
                        st.session_state.pop("results", None)
                        st.warning(
                            "⚠️ No students/behaviors were detected in this video."
                        )
                    else:
                        summary_df, behavior_df = build_summary(behavior_df)
                        save_to_db(summary_df, uploaded.name, model_label)
                        st.session_state["results"] = {
                            "video_name": uploaded.name,
                            "model_label": model_label,
                            "detection_df": detection_df,
                            "behavior_df": behavior_df,
                            "summary_df": summary_df,
                            "previews": previews,
                            "meta": meta,
                            "word_report": build_word_report(
                                summary_df, behavior_df, model_label, uploaded.name
                            ),
                        }

    # Results stay on screen after clicking a download button.
    if "results" in st.session_state:
        st.write("")
        render_results(st.session_state["results"])

    with st.expander("🗂️ Past analyses (saved in database)"):
        history = load_history()
        if history.empty:
            st.write("No saved analyses yet.")
        else:
            st.dataframe(history, hide_index=True)


if __name__ == "__main__":
    main()
