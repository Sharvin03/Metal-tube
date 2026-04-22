import io
import csv

import numpy as np
import streamlit as st
from PIL import Image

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

if summary_rows:
    st.divider()
    st.subheader("Summary")
    st.dataframe(summary_rows, use_container_width=True)

    csv_buffer = io.StringIO()
    writer = csv.DictWriter(
        csv_buffer,
        fieldnames=[
            "image_index",
            "filename",
            "status",
            "geometry_source",
            "outer_diameter_px",
            "inner_diameter_px",
            "wall_thickness_px",
        ],
    )
    writer.writeheader()
    writer.writerows(summary_rows)

    st.download_button(
        "Download summary CSV",
        data=csv_buffer.getvalue(),
        file_name="tube_measurement_summary.csv",
        mime="text/csv",
    )

