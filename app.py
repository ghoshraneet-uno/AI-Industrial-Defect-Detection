
# ============================================================
# AI-POWERED INDUSTRIAL DEFECT DETECTION SYSTEM
# STAGE 8 - COMPLETE PROFESSIONAL APPLICATION
# YOLOv8 + SQLITE + STREAMLIT + PDF REPORT GENERATION
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import cv2
import io
import uuid

from pathlib import Path
from datetime import datetime
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

# ============================================================
# 1. DATABASE IMPORTS
# ============================================================

from database.db import (
    init_db,
    save_inspection,
    save_inspection_assets,
    get_inspection_assets,
    get_inspections,
    get_defects,
    get_dashboard_summary,
    delete_inspection
)

# ============================================================
# 2. PDF IMPORTS
# ============================================================

from reports.pdf_generator import generate_inspection_pdf


# ============================================================
# 3. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Industrial Defect Detection",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 4. PROJECT PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent


MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}

def validate_uploaded_image(uploaded_file):
    """Validate size, actual file format and image integrity before inference."""
    raw = uploaded_file.getvalue()
    if not raw:
        raise ValueError("The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Image is too large. Please upload an image smaller than 15 MB.")

    try:
        with Image.open(io.BytesIO(raw)) as check_image:
            actual_format = (check_image.format or "").upper()
            if actual_format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Only genuine JPG/JPEG and PNG images are supported.")
            check_image.verify()

        with Image.open(io.BytesIO(raw)) as loaded_image:
            image = ImageOps.exif_transpose(loaded_image).convert("RGB")

        if image.width < 16 or image.height < 16:
            raise ValueError("Image dimensions are too small. Upload an image at least 16 × 16 pixels.")
        return image

    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The image is corrupted or cannot be decoded.") from error

def safe_remove_file(path):
    """Remove a file only when it is inside one of this app's storage folders."""
    candidate = Path(path).resolve()
    allowed_roots = [IMAGE_DIR.resolve()]
    if any(candidate.is_relative_to(root) for root in allowed_roots):
        if candidate.is_file():
            candidate.unlink()

MODEL_CANDIDATES = [
    ROOT / "models" / "best_improved.pt",
    ROOT / "models" / "best.pt"
]

MODEL_PATH = next(
    (path for path in MODEL_CANDIDATES if path.is_file()),
    None
)

# ============================================================
# 5. SAFE IMAGE DIRECTORY CREATION
# ============================================================

def create_image_directory():

    preferred_base = ROOT / "inspection_reports"

    # If inspection_reports is a file, use another safe location.
    if preferred_base.exists() and not preferred_base.is_dir():

        preferred_base = ROOT / "inspection_reports_storage"

    image_directory = preferred_base / "images"

    # If images already exists as a file, use another folder.
    if image_directory.exists() and not image_directory.is_dir():

        image_directory = preferred_base / "images_storage"

    image_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    if not image_directory.is_dir():

        raise RuntimeError(
            f"Image storage path is not a directory: {image_directory}"
        )

    return image_directory


try:

    IMAGE_DIR = create_image_directory()

except Exception as error:

    st.error(f"Image storage initialization failed: {error}")
    st.stop()


def create_pdf_report_directory():
    """Create a safe folder for generated PDF inspection reports."""
    base = ROOT / "inspection_reports"
    if base.exists() and not base.is_dir():
        base = ROOT / "inspection_reports_storage"

    folder = base / "pdf_reports"
    if folder.exists() and not folder.is_dir():
        folder = base / "pdf_reports_storage"

    folder.mkdir(parents=True, exist_ok=True)
    if not folder.is_dir():
        raise RuntimeError(f"PDF report path is not a directory: {folder}")
    return folder


try:
    PDF_REPORT_DIR = create_pdf_report_directory()
except Exception as error:
    st.error(f"PDF report storage initialization failed: {error}")
    st.stop()


# ============================================================
# 6. INITIALIZE DATABASE
# ============================================================

try:

    init_db()

except Exception as error:

    st.error(f"Database initialization failed: {error}")
    st.stop()


# ============================================================
# 7. PROFESSIONAL INDUSTRIAL DASHBOARD THEME
# ============================================================

st.markdown("""
<style>
:root {
    --navy: #142b4a;
    --blue: #2563eb;
    --muted: #64748b;
    --border: #e5eaf2;
}

.stApp {
    background: linear-gradient(180deg, #f5f8fc 0%, #eef3f9 100%);
}

[data-testid="stAppViewContainer"] .main .block-container {
    max-width: 1500px;
    padding-top: 1.7rem;
    padding-bottom: 2.5rem;
}

[data-testid="stSidebar"] {
    background: #10243e;
    border-right: 1px solid rgba(255,255,255,0.08);
}

[data-testid="stSidebar"] * {
    color: #edf4ff;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.18);
}

.dashboard-title {
    color: var(--navy);
    font-size: clamp(1.55rem, 2.5vw, 2.15rem);
    line-height: 1.2;
    font-weight: 850;
    letter-spacing: -0.7px;
    margin-bottom: 0.35rem;
}

.dashboard-subtitle {
    color: var(--muted);
    font-size: 0.96rem;
    margin-bottom: 0.65rem;
}

.section-header {
    color: var(--navy);
    font-size: 1.45rem;
    font-weight: 800;
    margin: 0.25rem 0 0.75rem 0;
}

div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 1.05rem 1.15rem;
    box-shadow: 0 5px 18px rgba(20, 43, 74, 0.055);
    min-height: 112px;
}

div[data-testid="stMetricLabel"] {
    color: #64748b;
    font-weight: 650;
}

div[data-testid="stMetricValue"] {
    color: var(--navy);
    font-weight: 800;
}

[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

.stButton > button, .stDownloadButton > button {
    border-radius: 9px;
    font-weight: 700;
    min-height: 2.65rem;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #1d4ed8, #0f766e);
    border: 0;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #dfe7f1;
}

.small-muted {
    color: #64748b;
    font-size: 0.82rem;
}

@media (max-width: 768px) {
    [data-testid="stAppViewContainer"] .main .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .dashboard-title {
        font-size: 1.45rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 8. LOAD YOLO MODEL
# ============================================================

@st.cache_resource
def load_model():

    if MODEL_PATH is None:

        raise FileNotFoundError(
            "Trained model not found. Place best_improved.pt "
            "or best.pt inside the models folder."
        )

    return YOLO(str(MODEL_PATH))


try:

    model = load_model()

except Exception as error:

    st.error(f"AI Model Loading Failed: {error}")
    st.stop()


# ============================================================
# 9. SESSION STATE
# ============================================================

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ============================================================
# 10. HELPER FUNCTIONS
# ============================================================

def get_history_dataframe():

    return pd.DataFrame(get_inspections())


def get_detection_dataframe():

    return pd.DataFrame(get_defects())


def get_statistics():

    return get_dashboard_summary()


def create_downloadable_image(image_array):

    buffer = io.BytesIO()

    Image.fromarray(image_array).save(
        buffer,
        format="PNG"
    )

    buffer.seek(0)

    return buffer.getvalue()


def create_pdf(record, detections, original_path, annotated_path):

    return generate_inspection_pdf(
        record,
        detections,
        original_path,
        annotated_path
    )


# ============================================================
# 11. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    """
    <div style="padding:0.4rem 0 0.8rem 0;">
        <div style="font-size:1.55rem;font-weight:850;letter-spacing:0.3px;">
            🏭 INDUSTRIAL AI
        </div>
        <div style="font-size:0.82rem;color:#b9c9df;margin-top:0.25rem;">
            Intelligent Quality Inspection Platform
        </div>
        <div style="display:inline-block;margin-top:0.8rem;padding:0.25rem 0.6rem;
                    border:1px solid rgba(45,212,191,0.45);border-radius:20px;
                    color:#99f6e4;font-size:0.72rem;font-weight:700;">
            ● SYSTEM ONLINE
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "New Inspection",
        "Analytics",
        "Inspection History",
        "PDF Reports"
    ],
    key="navigation"
)

st.sidebar.divider()

st.sidebar.markdown("### 🤖 AI MODEL")

st.sidebar.write("**Architecture:** YOLOv8")
st.sidebar.write("**Model:** Improved YOLO")
st.sidebar.write("**Inference device:** CPU")
st.sidebar.success("Model loaded successfully")

st.sidebar.divider()

st.sidebar.markdown("### ⚙️ PLATFORM")

st.sidebar.write("**Database:** SQLite")
st.sidebar.write("**PDF engine:** ReportLab")
st.sidebar.write("**Image archive:** Enabled")

st.sidebar.divider()

st.sidebar.caption(
    "AI-Powered Industrial Defect Detection System"
)


# ============================================================
# 12. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="dashboard-title">'
    '🏭 AI INDUSTRIAL DEFECT DETECTION SYSTEM'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Automated Surface Inspection and Manufacturing Quality Analytics'
    '</div>',
    unsafe_allow_html=True
)

header_left, header_right = st.columns([3, 1])
with header_left:
    st.markdown(
        '<div class="small-muted">COMPUTER VISION  •  QUALITY CONTROL  •  INSPECTION ANALYTICS</div>',
        unsafe_allow_html=True
    )
with header_right:
    st.markdown(
        '<div style="text-align:right;color:#0f766e;font-weight:750;font-size:0.82rem;">'
        '● APPLICATION OPERATIONAL</div>',
        unsafe_allow_html=True
    )

st.divider()


# ============================================================
# PAGE 1 - DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-header">'
        '📊 Inspection Overview'
        '</div>',
        unsafe_allow_html=True
    )

    summary = get_statistics()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Inspections",
        summary["total_inspections"]
    )

    col2.metric(
        "Total Defects",
        summary["total_defects"]
    )

    col3.metric(
        "Average Confidence",
        f'{summary["average_confidence"]:.2f}%'
    )

    col4.metric(
        "No Detections",
        summary["no_detections"]
    )

    st.divider()

    st.markdown("### Recent Inspection Activity")

    history = get_history_dataframe()

    if not history.empty:

        recent = history.head(10).copy()

        recent.columns = [
            "Inspection ID",
            "Date",
            "Filename",
            "Total Defects",
            "Status"
        ]

        st.dataframe(
            recent,
            width="stretch",
            hide_index=True
        )

    else:

        st.info("No inspection records available.")

    st.divider()

    st.markdown("### System Information")

    col1, col2 = st.columns(2)

    with col1:
        st.info("AI Model: Improved YOLOv8")

    with col2:
        st.success("Application Status: Operational")

    col3, col4 = st.columns(2)

    with col3:
        st.info("Database: SQLite Permanent Storage")

    with col4:
        st.success("PDF Reporting: Available")


# ============================================================
# PAGE 2 - NEW INDUSTRIAL INSPECTION
# ============================================================

elif page == "New Inspection":

    st.markdown(
        '<div class="section-header">'
        '🔍 New Industrial Inspection'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload an industrial metal surface image "
        "to identify defects using the trained YOLO model."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        confidence = st.slider(
            "Detection Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05
        )

    with col2:

        image_size = st.selectbox(
            "Image Processing Size",
            [320, 416, 640, 800],
            index=2
        )

    uploaded_file = st.file_uploader(
        "Upload Industrial Surface Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:
            image = validate_uploaded_image(uploaded_file)
            image_array = np.array(image)
        except ValueError as error:
            st.error(f"Invalid image: {error}")
            st.stop()
        except Exception as error:
            st.error(f"Unexpected image validation error: {error}")
            st.stop()

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Original Image")

            st.image(
                image,
                width="stretch"
            )

        with col2:

            st.markdown("### Image Information")

            st.write("Filename:", uploaded_file.name)
            st.write("Width:", image.width, "pixels")
            st.write("Height:", image.height, "pixels")
            st.write("Format:", uploaded_file.type)

        st.divider()

        if st.button(
            "🔍 RUN AI INSPECTION",
            type="primary",
            width="stretch"
        ):

            try:

                with st.spinner(
                    "AI model is analyzing the industrial image..."
                ):

                    results = model.predict(
                        source=image_array,
                        conf=confidence,
                        imgsz=image_size,
                        device="cpu",
                        verbose=False
                    )

                if not results:
                    raise RuntimeError("The AI model returned no prediction result.")

                result = results[0]

                # ----------------------------------------
                # EXTRACT DEFECT INFORMATION
                # ----------------------------------------

                current_detections = []

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(box.cls[0].item())

                        class_name = model.names[class_id]

                        confidence_score = float(
                            box.conf[0].item()
                        )

                        coordinates = (
                            box.xyxy[0]
                            .cpu()
                            .numpy()
                            .astype(int)
                        )

                        x1, y1, x2, y2 = coordinates

                        current_detections.append({

                            "Defect Category": str(class_name),

                            "Confidence": round(
                                confidence_score * 100,
                                2
                            ),

                            "X1": int(x1),
                            "Y1": int(y1),
                            "X2": int(x2),
                            "Y2": int(y2)

                        })

                # ----------------------------------------
                # CREATE ANNOTATED IMAGE
                # ----------------------------------------

                annotated_image = result.plot()

                annotated_image = cv2.cvtColor(
                    annotated_image,
                    cv2.COLOR_BGR2RGB
                )

                # ----------------------------------------
                # GENERATE INSPECTION ID
                # ----------------------------------------

                inspection_id = uuid.uuid4().hex[:8].upper()

                current_time = datetime.now()

                total_defects = len(current_detections)

                status = (
                    "Defects Detected"
                    if total_defects > 0
                    else "No Detections"
                )

                # ----------------------------------------
                # CREATE DATABASE RECORD
                # ----------------------------------------

                record = {

                    "Inspection ID": inspection_id,

                    "Date": current_time.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),

                    "Filename": uploaded_file.name,

                    "Total Defects": total_defects,

                    "Status": status

                }

                # ----------------------------------------
                # PREPARE IMAGE PATHS
                # ----------------------------------------

                original_path = (
                    IMAGE_DIR /
                    f"{inspection_id}_original.png"
                )

                annotated_path = (
                    IMAGE_DIR /
                    f"{inspection_id}_annotated.png"
                )

                # ----------------------------------------
                # SAVE IMAGES
                # ----------------------------------------

                database_saved = False
                try:
                    image.save(original_path, format="PNG")
                    Image.fromarray(annotated_image).save(annotated_path, format="PNG")

                    # Save database records only after both image files are written.
                    save_inspection(record, current_detections)
                    database_saved = True
                    save_inspection_assets(inspection_id, original_path, annotated_path)

                except Exception:
                    # Avoid leaving orphaned image files if persistence fails.
                    for saved_path in (original_path, annotated_path):
                        try:
                            if saved_path.is_file():
                                saved_path.unlink()
                        except OSError:
                            pass
                    raise

                # PDF generation is a separate step: a PDF problem must not
                # invalidate an inspection that has already been saved.
                pdf_bytes = None
                pdf_error = None
                try:
                    pdf_bytes = create_pdf(
                        record,
                        current_detections,
                        original_path,
                        annotated_path
                    )
                    archived_pdf = PDF_REPORT_DIR / f"Inspection_Report_{inspection_id}.pdf"
                    archived_pdf.write_bytes(pdf_bytes)
                except Exception as report_error:
                    pdf_error = str(report_error)

                # ----------------------------------------
                # SAVE SESSION RESULT
                # ----------------------------------------

                st.session_state.last_result = {

                    "inspection_id": inspection_id,

                    "filename": uploaded_file.name,

                    "image": annotated_image,

                    "detections": current_detections,

                    "total_defects": total_defects,

                    "status": status,

                    "date": record["Date"],

                    "pdf_bytes": pdf_bytes

                }

                st.success("Inspection completed and saved successfully.")
                if pdf_error:
                    st.warning(
                        "The inspection was saved, but PDF generation failed. "
                        f"You can retry from PDF Reports. Details: {pdf_error}"
                    )
                else:
                    st.success("PDF report generated and archived successfully.")

            except Exception as error:

                st.error(
                    f"Inspection failed: {error}"
                )

    # ----------------------------------------
    # DISPLAY LATEST INSPECTION
    # ----------------------------------------

    if st.session_state.last_result is not None:

        result_data = st.session_state.last_result

        st.divider()

        st.markdown("### 📊 AI Detection Results")

        detections = result_data["detections"]

        total = result_data["total_defects"]

        average = (
            np.mean([d["Confidence"] for d in detections])
            if detections else 0
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Defects", total)

        col2.metric(
            "Average Confidence",
            f"{average:.2f}%"
        )

        col3.metric(
            "Inspection ID",
            result_data["inspection_id"]
        )

        if total > 0:

            st.error(
                f"⚠️ {total} potential defect(s) detected."
            )

        else:

            st.success(
                "No defects detected at the selected threshold."
            )

            st.warning(
                "This does not guarantee that the surface "
                "is defect-free. Manual inspection is recommended."
            )

        st.markdown("### AI Detection Visualization")

        st.image(
            result_data["image"],
            width="stretch"
        )

        if detections:

            st.markdown("### Detected Defect Details")

            detection_df = pd.DataFrame(detections)

            st.dataframe(
                detection_df,
                width="stretch",
                hide_index=True
            )

            category_summary = (
                detection_df.groupby("Defect Category")
                .size()
                .reset_index(name="Count")
            )

            fig = px.bar(
                category_summary,
                x="Defect Category",
                y="Count",
                color="Defect Category",
                title="Detected Defects by Category"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        # ----------------------------------------
        # DOWNLOAD ANNOTATED IMAGE
        # ----------------------------------------

        st.download_button(
            label="⬇️ DOWNLOAD ANNOTATED IMAGE",
            data=create_downloadable_image(
                result_data["image"]
            ),
            file_name=(
                f"Inspection_{result_data['inspection_id']}.png"
            ),
            mime="image/png",
            width="stretch"
        )

        # ----------------------------------------
        # DOWNLOAD PDF REPORT
        # ----------------------------------------

        st.divider()

        st.markdown("### 📄 Professional Inspection Report")

        if result_data.get("pdf_bytes"):
            st.download_button(
                label="⬇️ DOWNLOAD PDF INSPECTION REPORT",
                data=result_data["pdf_bytes"],
                file_name=f"Inspection_Report_{result_data['inspection_id']}.pdf",
                mime="application/pdf",
                width="stretch"
            )
        else:
            st.info("PDF report is not currently available. Generate it from the PDF Reports page.")


# ============================================================
# PAGE 3 - INDUSTRIAL ANALYTICS
# ============================================================

elif page == "Analytics":

    st.markdown(
        '<div class="section-header">'
        '📈 Industrial Inspection Analytics'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Analyze historical inspection records "
        "and industrial defect statistics."
    )

    st.divider()

    history = get_history_dataframe()

    detections = get_detection_dataframe()

    if history.empty:

        st.info("No inspection data available.")

    else:

        summary = get_statistics()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Inspections",
            summary["total_inspections"]
        )

        col2.metric(
            "Total Defects",
            summary["total_defects"]
        )

        col3.metric(
            "Average Confidence",
            f'{summary["average_confidence"]:.2f}%'
        )

        st.divider()

        if not detections.empty:

            # DEFECT CATEGORY DISTRIBUTION

            st.markdown("### Defect Category Distribution")

            distribution = (
                detections.groupby("Defect Category")
                .size()
                .reset_index(name="Count")
            )

            fig1 = px.bar(
                distribution,
                x="Defect Category",
                y="Count",
                color="Defect Category",
                title="Detected Defects by Category"
            )

            st.plotly_chart(
                fig1,
                width="stretch"
            )

            # DEFECT COMPOSITION

            st.markdown("### Defect Composition")

            fig2 = px.pie(
                distribution,
                names="Defect Category",
                values="Count",
                hole=0.45,
                title="Defect Category Composition"
            )

            st.plotly_chart(
                fig2,
                width="stretch"
            )

            # CONFIDENCE DISTRIBUTION

            st.markdown("### Detection Confidence Distribution")

            fig3 = px.histogram(
                detections,
                x="Confidence",
                nbins=10,
                title="Confidence Score Distribution"
            )

            fig3.update_layout(
                xaxis_title="Confidence (%)",
                yaxis_title="Number of Detections"
            )

            st.plotly_chart(
                fig3,
                width="stretch"
            )

            st.markdown("### Defect Statistics")

            st.dataframe(
                distribution,
                width="stretch",
                hide_index=True
            )

        else:

            st.info("No defect detections available.")

        # INSPECTION ACTIVITY TREND

        st.divider()

        st.markdown("### Inspection Activity Trend")

        trend = history.copy()

        trend["date"] = pd.to_datetime(
            trend["date"],
            errors="coerce"
        )

        trend = trend.dropna(subset=["date"])

        if not trend.empty:

            trend["Inspection Date"] = trend["date"].dt.date

            daily = (
                trend.groupby("Inspection Date")
                .size()
                .reset_index(name="Inspections")
            )

            fig4 = px.line(
                daily,
                x="Inspection Date",
                y="Inspections",
                markers=True,
                title="Daily Inspection Activity"
            )

            st.plotly_chart(
                fig4,
                width="stretch"
            )


# ============================================================
# PAGE 4 - INSPECTION HISTORY
# ============================================================

elif page == "Inspection History":

    st.markdown(
        '<div class="section-header">'
        '📋 Inspection History'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Search, filter and manage permanently stored "
        "industrial inspection records."
    )

    st.divider()

    # SEARCH AND FILTER

    col1, col2 = st.columns(2)

    with col1:

        search = st.text_input(
            "🔎 Search by image filename",
            placeholder="Enter filename..."
        )

    with col2:

        status_filter = st.selectbox(
            "Filter by Inspection Status",
            [
                "All",
                "Defects Detected",
                "No Detections"
            ]
        )

    # FETCH RECORDS

    history = pd.DataFrame(
        get_inspections(
            search=search,
            status=status_filter
        )
    )

    if history.empty:

        st.info("No matching inspection records found.")

    else:

        st.markdown("### Stored Inspection Records")

        display_history = history.copy()

        display_history.columns = [
            "Inspection ID",
            "Date",
            "Filename",
            "Total Defects",
            "Status"
        ]

        st.dataframe(
            display_history,
            width="stretch",
            hide_index=True
        )

        # CSV EXPORT

        csv_data = history.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ DOWNLOAD INSPECTION HISTORY",
            data=csv_data,
            file_name="inspection_history.csv",
            mime="text/csv"
        )

        st.divider()

        # SELECT INSPECTION

        st.markdown("### Individual Inspection Details")

        inspection_ids = history["inspection_id"].tolist()

        selected_id = st.selectbox(
            "Select Inspection ID",
            inspection_ids
        )

        defect_records = pd.DataFrame(
            get_defects(selected_id)
        )

        if defect_records.empty:

            st.info(
                "No defects were recorded for this inspection."
            )

        else:

            st.markdown("#### Detected Defect Information")

            st.dataframe(
                defect_records,
                width="stretch",
                hide_index=True
            )

        # SELECTED RECORD

        selected_record = history[
            history["inspection_id"] == selected_id
        ].iloc[0]

        st.markdown("#### Inspection Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Defects",
            selected_record["total_defects"]
        )

        col2.metric(
            "Inspection Status",
            selected_record["status"]
        )

        col3.metric(
            "Inspection ID",
            selected_id
        )

        # ----------------------------------------
        # HISTORICAL PDF
        # ----------------------------------------

        st.divider()

        st.markdown("### 📄 Historical PDF Inspection Report")

        assets = get_inspection_assets(selected_id)

        original_path = None
        annotated_path = None

        if assets:

            original_path = assets.get("original_image")

            annotated_path = assets.get("annotated_image")

        historical_record = {
            "Inspection ID": selected_record["inspection_id"],
            "Date": selected_record["date"],
            "Filename": selected_record["filename"],
            "Total Defects": selected_record["total_defects"],
            "Status": selected_record["status"]
        }

        historical_detections = (
            defect_records.to_dict("records")
            if not defect_records.empty
            else []
        )

        try:

            historical_pdf = create_pdf(
                historical_record,
                historical_detections,
                original_path,
                annotated_path
            )

            st.download_button(
                label="⬇️ DOWNLOAD HISTORICAL PDF REPORT",
                data=historical_pdf,
                file_name=f"Inspection_Report_{selected_id}.pdf",
                mime="application/pdf",
                width="stretch"
            )

            if not assets:

                st.info(
                    "This is an older inspection record. "
                    "Its original and annotated images were not "
                    "saved by the previous application version. "
                    "The PDF contains available database information."
                )

        except Exception as error:

            st.error(
                f"Historical PDF generation failed: {error}"
            )

        # ----------------------------------------
        # DELETE INSPECTION
        # ----------------------------------------

        st.divider()

        with st.expander("🗑️ Delete Inspection Record"):

            st.warning(
                "Deleting this inspection also deletes "
                "its associated database records and saved images."
            )

            confirm = st.checkbox(
                "I confirm that I want to delete this inspection.",
                key=f"confirm_delete_{selected_id}"
            )

            if st.button(
                "DELETE SELECTED INSPECTION",
                type="primary"
            ):

                if confirm:

                    try:

                        delete_inspection(selected_id)

                        if assets:

                            for image_key in [
                                "original_image",
                                "annotated_image"
                            ]:

                                image_path = assets.get(image_key)

                                if image_path:

                                    safe_remove_file(image_path)

                        st.success(
                            "Inspection deleted successfully."
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Deletion failed: {error}"
                        )

                else:

                    st.warning(
                        "Please confirm before deleting."
                    )


# ============================================================
# PAGE 5 - PROFESSIONAL PDF REPORT MANAGEMENT
# ============================================================

elif page == "PDF Reports":

    st.markdown(
        '<div class="section-header">📄 Professional PDF Report Management</div>',
        unsafe_allow_html=True
    )
    st.write(
        "Find an inspection, generate its PDF report, and download or save a copy "
        "in the project's report archive."
    )
    st.divider()

    report_search = st.text_input(
        "🔎 Search reports by filename or Inspection ID",
        placeholder="Enter a filename or inspection ID...",
        key="report_search"
    )
    report_records = pd.DataFrame(get_inspections())
    if not report_records.empty and report_search.strip():
        term = report_search.strip().lower()
        matching_rows = (
            report_records["filename"].astype(str).str.lower().str.contains(term, na=False)
            | report_records["inspection_id"].astype(str).str.lower().str.contains(term, na=False)
        )
        report_records = report_records[matching_rows]

    if report_records.empty:
        st.info("No inspection records match your search. Complete an inspection first.")
    else:
        st.markdown("### Available Inspection Reports")
        report_view = report_records.copy()
        report_view.columns = ["Inspection ID", "Date", "Filename", "Total Defects", "Status"]
        st.dataframe(report_view, width="stretch", hide_index=True)

        chosen_report_id = st.selectbox(
            "Select an inspection to manage its PDF report",
            report_records["inspection_id"].tolist(),
            format_func=lambda value: (
                f"{value} — "
                f"{report_records.loc[report_records['inspection_id'] == value, 'filename'].iloc[0]}"
            ),
            key="chosen_report_id"
        )

        chosen_record = report_records[
            report_records["inspection_id"] == chosen_report_id
        ].iloc[0]
        report_detections_df = pd.DataFrame(get_defects(chosen_report_id))
        report_detections = (
            report_detections_df.to_dict("records")
            if not report_detections_df.empty else []
        )
        report_assets = get_inspection_assets(chosen_report_id) or {}
        report_original = report_assets.get("original_image")
        report_annotated = report_assets.get("annotated_image")

        report_record = {
            "Inspection ID": chosen_record["inspection_id"],
            "Date": chosen_record["date"],
            "Filename": chosen_record["filename"],
            "Total Defects": chosen_record["total_defects"],
            "Status": chosen_record["status"]
        }

        report_col1, report_col2, report_col3 = st.columns(3)
        report_col1.metric("Total Defects", int(chosen_record["total_defects"]))
        report_col2.metric("Status", chosen_record["status"])
        report_col3.metric("Inspection ID", chosen_report_id)

        if st.button("⚙️ GENERATE PDF REPORT", type="primary", width="stretch"):
            try:
                generated_pdf = create_pdf(
                    report_record, report_detections, report_original, report_annotated
                )
                saved_report_path = PDF_REPORT_DIR / f"Inspection_Report_{chosen_report_id}.pdf"
                saved_report_path.write_bytes(generated_pdf)
                st.session_state["managed_pdf_report"] = {
                    "inspection_id": chosen_report_id,
                    "bytes": generated_pdf,
                    "path": str(saved_report_path)
                }
                st.success(f"PDF report generated and saved: {saved_report_path.name}")
            except Exception as error:
                st.error(f"PDF report generation failed: {error}")

        managed_report = st.session_state.get("managed_pdf_report")
        if managed_report and managed_report.get("inspection_id") == chosen_report_id:
            st.download_button(
                "⬇️ DOWNLOAD PDF REPORT",
                data=managed_report["bytes"],
                file_name=f"Inspection_Report_{chosen_report_id}.pdf",
                mime="application/pdf",
                width="stretch"
            )
            st.caption(f"Archived at: {managed_report['path']}")
        else:
            expected_path = PDF_REPORT_DIR / f"Inspection_Report_{chosen_report_id}.pdf"
            if expected_path.is_file():
                st.info("A previously generated PDF exists in the report archive. Generate it again to enable a fresh download in this session.")
            else:
                st.info("No archived PDF exists for this inspection yet. Select Generate PDF Report to create one.")

        if not report_assets:
            st.caption(
                "This inspection has no saved image attachments. Its PDF will include the "
                "available inspection and defect information from the database."
            )


# ============================================================
# 14. APPLICATION FOOTER
# ============================================================

st.divider()

st.markdown("""
<div style="text-align:center;color:#718096;">

<b>AI-Powered Industrial Defect Detection System</b>

<br>

Automated Surface Inspection and Manufacturing Quality Analytics

<br><br>

Developed using Python, YOLOv8, OpenCV, SQLite,
Streamlit and ReportLab

<br>

Intelligent Manufacturing Quality Inspection Platform

</div>
""", unsafe_allow_html=True)
