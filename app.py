import io

import numpy as np
import streamlit as st
from PIL import Image

from tube_measure import measure_tube_from_bgr


st.set_page_config(page_title="Tube Diameter & Thickness", layout="wide")

st.title("Tube diameter & thickness measurement")
st.caption("Upload an image of the tube cross-section. The backend detects inner/outer circles and reports diameters and wall thickness.")

with st.sidebar:
    st.subheader("Calibration (optional)")
    px_per_mm = st.number_input("Pixels per mm", min_value=0.0, value=0.0, step=0.1, help="If set > 0, results are also shown in mm.")

    st.subheader("Detection settings")
    dp = st.slider("dp", 1.0, 3.0, 1.2, 0.1)
    min_dist = st.slider("minDist", 10, 300, 80, 5)
    param1 = st.slider("Canny param1", 50, 300, 120, 5)
    param2 = st.slider("Hough param2 (threshold)", 10, 100, 30, 1)
    min_radius = st.slider("minRadius", 0, 500, 30, 5)
    max_radius = st.slider("maxRadius (0 = auto)", 0, 1500, 0, 10)


uploaded = st.file_uploader("Upload tube image", type=["png", "jpg", "jpeg", "webp"])

if uploaded is None:
    st.info("Upload an image to get started.")
    st.stop()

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

col1, col2 = st.columns(2)
with col1:
    st.subheader("Input")
    st.image(rgb, use_container_width=True)
with col2:
    st.subheader("Detection overlay")
    st.image(overlay_rgb, use_container_width=True)

st.divider()
st.subheader("Readings")

if measurement is None:
    st.error("No reliable inner/outer circles found. Try adjusting settings (especially minRadius/param2) or use a clearer image.")
    st.stop()

outer_d_px = measurement.outer_diameter_px
inner_d_px = measurement.inner_diameter_px
thickness_px = measurement.thickness_px

metrics = st.columns(3)
metrics[0].metric("Outer diameter (px)", f"{outer_d_px:.2f}")
metrics[1].metric("Inner diameter (px)", f"{inner_d_px:.2f}")
metrics[2].metric("Wall thickness (px)", f"{thickness_px:.2f}")

if px_per_mm and px_per_mm > 0:
    outer_d_mm = outer_d_px / px_per_mm
    inner_d_mm = inner_d_px / px_per_mm
    thickness_mm = thickness_px / px_per_mm

    metrics2 = st.columns(3)
    metrics2[0].metric("Outer diameter (mm)", f"{outer_d_mm:.3f}")
    metrics2[1].metric("Inner diameter (mm)", f"{inner_d_mm:.3f}")
    metrics2[2].metric("Wall thickness (mm)", f"{thickness_mm:.3f}")

