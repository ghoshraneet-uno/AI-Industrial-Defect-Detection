# AI-Powered Industrial Defect Detection System

An image-based industrial surface inspection application using a trained YOLOv8 model, Streamlit, SQLite, Plotly, and ReportLab.

## Features

- Upload JPG/JPEG and PNG industrial surface images.
- Validate uploaded images before inference (maximum 15 MB; minimum dimensions 16 × 16).
- Run YOLOv8 detection on CPU with a configurable confidence threshold and image size.
- View inspection activity through Dashboard and Analytics pages.
- Store inspection records, defect categories, confidence values, and bounding-box coordinates in SQLite.
- Review inspection history and manage records.
- Generate, archive, and download PDF inspection reports.

## Technology Stack

- Python
- Ultralytics YOLOv8
- Streamlit
- OpenCV
- Pillow
- NumPy and Pandas
- Plotly
- SQLite
- ReportLab

## Project Structure

```text
AI_Industrial_Defect_Detection/
├── app.py
├── database/
│   ├── db.py
│   └── inspection.db
├── reports/
│   └── pdf_generator.py
├── models/
│   ├── best_improved.pt
│   └── best.pt
└── inspection_reports/
    ├── images/
    └── Inspection_Report_*.pdf
```

The model file `models/best_improved.pt` is preferred. If it is not present, the application checks for `models/best.pt`. At least one compatible trained model file must be supplied.

## Requirements

Recommended: Windows 10/11 and Python 3.11 or 3.12. A virtual environment is recommended.

## Installation

Open PowerShell in the project directory:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If the project has a `requirements.txt` file:

```powershell
python -m pip install -r requirements.txt
```

Otherwise install the packages used by the application:

```powershell
python -m pip install streamlit ultralytics opencv-python pillow numpy pandas plotly reportlab
```

## Run the Application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## Application Pages

1. **Dashboard** – inspection summary and key information.
2. **New Inspection** – upload an image, choose confidence and image size, and run detection.
3. **Analytics** – visualize inspection and defect data.
4. **Inspection History** – review and manage previous inspections.
5. **PDF Reports** – search inspections, generate PDF reports, and download them.

## Database

The SQLite database contains the following main tables:

- `inspections`: inspection ID, date, filename, total defect count, and status.
- `defect_details`: detected category, confidence, and bounding-box coordinates.
- `inspection_assets`: paths to original and annotated inspection images.

## Input Validation

The current upload validation accepts genuine JPEG and PNG images up to 15 MB and rejects empty, corrupted, or undersized images. Minimum dimensions are 16 × 16 pixels.

## Important Notes

- The trained YOLO weights are required and are not created by running the Streamlit app.
- Detection classes are determined by the trained model's class labels.
- Detection quality depends on the training dataset and real-world image conditions.
- The current implementation uses CPU inference and uploaded images; do not describe it as a live production-line system unless that functionality is separately implemented and tested.
- Use measured evaluation metrics from the final model evaluation output. Do not invent accuracy or mAP values.

## Academic Project Customization

Before submission, add your name, roll number, department, institution, supervisor, academic year, actual dataset details, verified model metrics, and screenshots from the running application.
