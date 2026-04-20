# Tube diameter & thickness dashboard

Small dashboard that measures **outer diameter**, **inner diameter**, and **wall thickness** from a tube cross-section image.

## Run

```bash
cd "C:\Users\User\Documents\PoC"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- Results are always shown in **pixels**.
- To get **mm**, enter a **Pixels per mm** calibration value (e.g., from a reference ruler/target in the same imaging setup).
- Current backend uses **circle detection** (OpenCV HoughCircles). If you want a true deep-learning model, the same UI can call a trained segmentation/regression model instead.

