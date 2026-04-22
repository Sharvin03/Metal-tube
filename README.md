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

- Results are shown in **image pixels** only (no physical units without a known reference in the image).
- Current backend uses **circle detection** (OpenCV HoughCircles). If you want a true deep-learning model, the same UI can call a trained segmentation/regression model instead.

