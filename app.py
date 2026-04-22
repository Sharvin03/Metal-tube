import io

import numpy as np
import streamlit as st
from PIL import Image
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage

from tube_measure import measure_tube_from_bgr


st.set_page_config(page_title="Tube Diameter & Thickness", layout="wide")

st.title("Tube diameter & thickness measurement")
st.caption(
    "Upload an image of the tube cross-section. Readings are in image pixels only — "
    "there is no physical scale without a known reference in the photo."
)

with st.sidebar:
    st.subheader("Detection settings")
    st.caption(
        "These only affect the Hough circle detector. If the result says contour/radial fallback, "
        "changing these sliders may not change the reading."
    )
    dp = st.slider("dp", 1.0, 3.0, 1.2, 0.1, key="det_dp")
    min_dist = st.slider("minDist", 10, 300, 80, 5, key="det_min_dist")
    param1 = st.slider("Canny param1", 50, 300, 120, 5, key="det_param1")
    param2 = st.slider("Hough param2 (threshold)", 10, 100, 30, 1, key="det_param2")
    min_radius = st.slider("minRadius", 0, 500, 30, 5, key="det_min_radius")
    max_radius = st.slider("maxRadius (0 = auto)", 0, 1500, 0, 10, key="det_max_radius")


uploaded_files = st.file_uploader(
    "Upload tube image(s)",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload one or more images to get started.")
    st.stop()

summary_rows: list[dict[str, str | float]] = []
excel_rows: list[dict[str, object]] = []

for idx, uploaded in enumerate(uploaded_files, start=1):
    raw = uploaded.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    rgb = np.array(img)
    bgr = rgb[:, :, ::-1].copy()

    measurement, overlay_bgr = measure_tube_from_bgr(
        bgr,
        dp=float(dp),
        min_dist=float(min_dist),
        param1=float(param1),
        param2=float(param2),
        min_radius=int(min_radius),
        max_radius=int(max_radius),
    )

    overlay_rgb = overlay_bgr[:, :, ::-1]

    st.divider()
    st.subheader(f"Image {idx}: {uploaded.name}")
    col1, col2 = st.columns(2)
    with col1:
        st.caption("Input")
        st.image(rgb, use_container_width=True)
    with col2:
        st.caption("Detection overlay")
        st.image(overlay_rgb, use_container_width=True)

    st.caption("Readings")
    if measurement is None:
        st.error(
            "No reliable inner/outer circles found for this image. "
            "Try adjusting settings (especially minRadius/param2) or use a clearer image."
        )
        summary_rows.append(
            {
                "image_index": idx,
                "filename": uploaded.name,
                "status": "failed",
                "geometry_source": "n/a",
                "outer_diameter_px": "",
                "inner_diameter_px": "",
                "wall_thickness_px": "",
            }
        )
        excel_rows.append(
            {
                "filename": uploaded.name,
                "original_image": rgb.copy(),
                "detection_overlay": overlay_rgb.copy(),
                "status": "failed",
                "geometry_source": "n/a",
                "outer_diameter_px": "",
                "inner_diameter_px": "",
                "wall_thickness_px": "",
            }
        )
        continue

    outer_d_px = measurement.outer_diameter_px
    inner_d_px = measurement.inner_diameter_px
    thickness_px = measurement.thickness_px

    metrics = st.columns(3)
    metrics[0].metric("Outer diameter (px)", f"{outer_d_px:.2f}")
    metrics[1].metric("Inner diameter (px)", f"{inner_d_px:.2f}")
    metrics[2].metric("Wall thickness (px)", f"{thickness_px:.2f}")

    method_label = {"hough": "Hough circles", "contour": "Contour + radial edge"}.get(
        measurement.method, measurement.method
    )
    st.caption(f"Geometry source: {method_label}")

    summary_rows.append(
        {
            "image_index": idx,
            "filename": uploaded.name,
            "status": "ok",
            "geometry_source": method_label,
            "outer_diameter_px": round(outer_d_px, 2),
            "inner_diameter_px": round(inner_d_px, 2),
            "wall_thickness_px": round(thickness_px, 2),
        }
    )
    excel_rows.append(
        {
            "filename": uploaded.name,
            "original_image": rgb.copy(),
            "detection_overlay": overlay_rgb.copy(),
            "status": "ok",
            "geometry_source": method_label,
            "outer_diameter_px": round(outer_d_px, 2),
            "inner_diameter_px": round(inner_d_px, 2),
            "wall_thickness_px": round(thickness_px, 2),
        }
    )

if summary_rows:
    st.divider()
    st.subheader("Summary")
    st.dataframe(summary_rows, use_container_width=True)

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Tube Measurements"
    headers = [
        "filename",
        "original_image",
        "detection_overlay",
        "status",
        "geometry_source",
        "outer_diameter_px",
        "inner_diameter_px",
        "wall_thickness_px",
    ]
    sheet.append(headers)

    # Layout tuned so thumbnails are easy to inspect in Excel.
    sheet.column_dimensions["A"].width = 32
    sheet.column_dimensions["B"].width = 24
    sheet.column_dimensions["C"].width = 24
    sheet.column_dimensions["D"].width = 12
    sheet.column_dimensions["E"].width = 24
    sheet.column_dimensions["F"].width = 20
    sheet.column_dimensions["G"].width = 20
    sheet.column_dimensions["H"].width = 20

    thumb_size = (160, 160)
    for row_idx, row in enumerate(excel_rows, start=2):
        sheet.row_dimensions[row_idx].height = 120
        sheet[f"A{row_idx}"] = row["filename"]
        sheet[f"D{row_idx}"] = row["status"]
        sheet[f"E{row_idx}"] = row["geometry_source"]
        sheet[f"F{row_idx}"] = row["outer_diameter_px"]
        sheet[f"G{row_idx}"] = row["inner_diameter_px"]
        sheet[f"H{row_idx}"] = row["wall_thickness_px"]

        for col, key in (("B", "original_image"), ("C", "detection_overlay")):
            pil_img = Image.fromarray(row[key]).copy()
            pil_img.thumbnail(thumb_size)
            img_buffer = io.BytesIO()
            pil_img.save(img_buffer, format="PNG")
            img_buffer.seek(0)
            xl_img = XLImage(img_buffer)
            xl_img.anchor = f"{col}{row_idx}"
            sheet.add_image(xl_img)

    excel_buffer = io.BytesIO()
    workbook.save(excel_buffer)
    excel_buffer.seek(0)

    st.download_button(
        "Download summary Excel",
        data=excel_buffer.getvalue(),
        file_name="tube_measurement_summary.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

