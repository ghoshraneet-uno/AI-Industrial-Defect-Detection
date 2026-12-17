# ============================================================
# INDUSTRIAL DEFECT INSPECTION PDF REPORT GENERATOR
# ============================================================

from reportlab.lib import colors

from reportlab.lib.pagesizes import A4

from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from reportlab.lib.enums import TA_CENTER, TA_LEFT

from reportlab.lib.units import mm

from reportlab.platypus import (

    SimpleDocTemplate,

    Paragraph,

    Spacer,

    Table,

    TableStyle,

    Image as RLImage,

    HRFlowable

)

from PIL import Image

from io import BytesIO

from pathlib import Path
from xml.sax.saxutils import escape

from datetime import datetime


# ============================================================
# GENERATE PDF REPORT
# ============================================================

def generate_inspection_pdf(

    record,

    detections,

    original_image_path=None,

    annotated_image_path=None

):

    buffer = BytesIO()


    # ==========================================
    # PDF CONFIGURATION
    # ==========================================

    doc = SimpleDocTemplate(

        buffer,

        pagesize=A4,

        rightMargin=18 * mm,

        leftMargin=18 * mm,

        topMargin=18 * mm,

        bottomMargin=18 * mm

    )


    styles = getSampleStyleSheet()


    title_style = ParagraphStyle(

        "ReportTitle",

        parent=styles["Title"],

        fontSize=20,

        textColor=colors.HexColor("#17324D"),

        alignment=TA_CENTER,

        spaceAfter=8

    )


    heading_style = ParagraphStyle(

        "SectionHeading",

        parent=styles["Heading2"],

        fontSize=13,

        textColor=colors.HexColor("#17324D"),

        spaceBefore=12,

        spaceAfter=8

    )


    normal_style = ParagraphStyle(

        "ReportText",

        parent=styles["Normal"],

        fontSize=9,

        leading=14

    )


    # ==========================================
    # DOCUMENT CONTENT
    # ==========================================

    story = []


    # REPORT HEADER

    story.append(

        Paragraph(

            "AI INDUSTRIAL DEFECT DETECTION SYSTEM",

            title_style

        )

    )


    story.append(

        Paragraph(

            "INDUSTRIAL QUALITY INSPECTION REPORT",

            ParagraphStyle(

                "Subtitle",

                parent=styles["Normal"],

                alignment=TA_CENTER,

                fontSize=12,

                textColor=colors.HexColor("#64748B")

            )

        )

    )


    story.append(Spacer(1, 12))


    story.append(

        HRFlowable(

            width="100%",

            thickness=1,

            color=colors.HexColor("#CBD5E1")

        )

    )


    # ==========================================
    # INSPECTION INFORMATION
    # ==========================================

    story.append(

        Paragraph(

            "1. INSPECTION INFORMATION",

            heading_style

        )

    )


    inspection_id = record.get(

        "Inspection ID",

        record.get("inspection_id", "N/A")

    )


    date = record.get(

        "Date",

        record.get("date", "N/A")

    )


    filename = record.get(

        "Filename",

        record.get("filename", "N/A")

    )


    total_defects = record.get(

        "Total Defects",

        record.get("total_defects", len(detections))

    )


    status = record.get(

        "Status",

        record.get("status", "N/A")

    )


    info_data = [

        ["Inspection ID", escape(str(inspection_id))],

        ["Inspection Date", escape(str(date))],

        ["Image Filename", escape(str(filename))],

        ["Total Defects", escape(str(total_defects))],

        ["Inspection Status", escape(str(status))]

    ]


    info_table = Table(

        info_data,

        colWidths=[55 * mm, 115 * mm]

    )


    info_table.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (0, -1),

         colors.HexColor("#EAF0F8")),

        ("TEXTCOLOR", (0, 0), (0, -1),

         colors.HexColor("#17324D")),

        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),

        ("FONTSIZE", (0, 0), (-1, -1), 9),

        ("GRID", (0, 0), (-1, -1), 0.5,

         colors.HexColor("#CBD5E1")),

        ("PADDING", (0, 0), (-1, -1), 8),

        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")

    ]))


    story.append(info_table)


    story.append(Spacer(1, 12))


    # ==========================================
    # INSPECTION IMAGES
    # ==========================================

    story.append(

        Paragraph(

            "2. INSPECTION IMAGE ANALYSIS",

            heading_style

        )

    )


    def create_report_image(path):

        if not path:

            return Paragraph(

                "Image unavailable",

                normal_style

            )


        image_path = Path(path)


        if not image_path.exists():

            return Paragraph(

                "Image unavailable",

                normal_style

            )


        with Image.open(image_path) as img:

            width, height = img.size


        max_width = 78 * mm

        max_height = 65 * mm


        scale = min(

            max_width / width,

            max_height / height

        )


        return RLImage(

            str(image_path),

            width=width * scale,

            height=height * scale

        )


    original = create_report_image(

        original_image_path

    )


    annotated = create_report_image(

        annotated_image_path

    )


    image_table = Table(

        [

            [

                original,

                annotated

            ],

            [

                Paragraph(

                    "Original Industrial Image",

                    normal_style

                ),

                Paragraph(

                    "AI Annotated Image",

                    normal_style

                )

            ]

        ],

        colWidths=[85 * mm, 85 * mm]

    )


    image_table.setStyle(TableStyle([

        ("ALIGN", (0, 0), (-1, -1), "CENTER"),

        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),

        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),

        ("TOPPADDING", (0, 0), (-1, -1), 8)

    ]))


    story.append(image_table)


    story.append(Spacer(1, 10))


    # ==========================================
    # DEFECT INFORMATION
    # ==========================================

    story.append(

        Paragraph(

            "3. DETECTED DEFECT DETAILS",

            heading_style

        )

    )


    defect_data = [

        [

            "Category",

            "Confidence",

            "X1",

            "Y1",

            "X2",

            "Y2"

        ]

    ]


    confidence_values = []


    for defect in detections:

        category = defect.get(

            "Defect Category",

            defect.get("defect_category", "Unknown")

        )


        confidence = float(

            defect.get(

                "Confidence",

                defect.get("confidence", 0)

            )

        )


        confidence_values.append(confidence)


        defect_data.append([

            escape(str(category)),

            f"{confidence:.2f}%",

            str(defect.get("X1", defect.get("x1", ""))),

            str(defect.get("Y1", defect.get("y1", ""))),

            str(defect.get("X2", defect.get("x2", ""))),

            str(defect.get("Y2", defect.get("y2", "")))

        ])


    if len(defect_data) == 1:

        defect_data.append([

            "No defects",

            "-",

            "-",

            "-",

            "-",

            "-"

        ])


    defect_table = Table(

        defect_data,

        colWidths=[48 * mm, 30 * mm, 20 * mm,

                   20 * mm, 20 * mm, 20 * mm],

        repeatRows=1

    )


    defect_table.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (-1, 0),

         colors.HexColor("#17324D")),

        ("TEXTCOLOR", (0, 0), (-1, 0),

         colors.white),

        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),

        ("FONTSIZE", (0, 0), (-1, -1), 8),

        ("GRID", (0, 0), (-1, -1), 0.5,

         colors.HexColor("#CBD5E1")),

        ("ALIGN", (1, 0), (-1, -1), "CENTER"),

        ("PADDING", (0, 0), (-1, -1), 6),

        ("ROWBACKGROUNDS", (0, 1), (-1, -1),

         [colors.white, colors.HexColor("#F1F5F9")])

    ]))


    story.append(defect_table)


    # ==========================================
    # INSPECTION SUMMARY
    # ==========================================

    story.append(

        Paragraph(

            "4. INSPECTION SUMMARY",

            heading_style

        )

    )


    if confidence_values:

        average_confidence = (

            sum(confidence_values)

            / len(confidence_values)

        )

    else:

        average_confidence = 0


    summary_data = [

        ["Total Detected Defects", escape(str(total_defects))],

        [

            "Average Detection Confidence",

            f"{average_confidence:.2f}%"

        ],

        ["Final Inspection Status", escape(str(status))]

    ]


    summary_table = Table(

        summary_data,

        colWidths=[85 * mm, 85 * mm]

    )


    summary_table.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (0, -1),

         colors.HexColor("#EAF0F8")),

        ("GRID", (0, 0), (-1, -1), 0.5,

         colors.HexColor("#CBD5E1")),

        ("FONTSIZE", (0, 0), (-1, -1), 9),

        ("PADDING", (0, 0), (-1, -1), 8)

    ]))


    story.append(summary_table)


    # ==========================================
    # DISCLAIMER
    # ==========================================

    story.append(Spacer(1, 20))


    story.append(

        Paragraph(

            "Note: This report is generated automatically "
            "using the trained YOLOv8 industrial defect "
            "detection model. AI predictions should be "
            "verified by qualified inspection personnel.",

            normal_style

        )

    )


    story.append(Spacer(1, 15))


    story.append(

        Paragraph(

            "Generated on: "

            + datetime.now().strftime(

                "%Y-%m-%d %H:%M:%S"

            ),

            ParagraphStyle(

                "Footer",

                parent=styles["Normal"],

                fontSize=8,

                alignment=TA_CENTER,

                textColor=colors.grey

            )

        )

    )


    # ==========================================
    # BUILD PDF
    # ==========================================

    doc.build(story)


    buffer.seek(0)


    return buffer.getvalue()
