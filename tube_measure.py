from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class TubeMeasurement:
    center_xy: tuple[float, float]
    outer_radius_px: float
    inner_radius_px: float
    """How the geometry was estimated (for UI hints)."""
    method: str = "unknown"

    @property
    def outer_diameter_px(self) -> float:
        return 2.0 * self.outer_radius_px

    @property
    def inner_diameter_px(self) -> float:
        return 2.0 * self.inner_radius_px

    @property
    def thickness_px(self) -> float:
        return max(0.0, self.outer_radius_px - self.inner_radius_px)


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _preprocess(gray: np.ndarray) -> np.ndarray:
    gray = cv2.equalizeHist(gray)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    return gray


def _contour_with_max_enclosing_radius(mask: np.ndarray) -> Optional[np.ndarray]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    best = None
    best_r = -1.0
    for cnt in contours:
        (_, _), r = cv2.minEnclosingCircle(cnt)
        if r > best_r:
            best = cnt
            best_r = float(r)
    return best


def _select_hole_contour(gray_blur: np.ndarray, hole_mask: np.ndarray) -> Optional[np.ndarray]:
    contours, _ = cv2.findContours(hole_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    h, w = gray_blur.shape[:2]
    img_cx, img_cy = w / 2.0, h / 2.0

    best = None
    best_score = -1e18
    for cnt in contours:
        (x, y), r = cv2.minEnclosingCircle(cnt)
        r = float(r)
        if r < 10:
            continue
        # The hole should be well inside the tube; avoid selecting the outer ring.
        if r > min(h, w) * 0.30:
            continue

        center_dist = float(np.hypot(x - img_cx, y - img_cy))

        # Prefer being near image center and being "dark" in the underlying grayscale.
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        mean_intensity = float(cv2.mean(gray_blur, mask=mask)[0])

        score = -(center_dist * 2.0) - mean_intensity + (r * 0.5)
        if score > best_score:
            best_score = score
            best = cnt

    return best


def _measure_by_contours(bgr: np.ndarray) -> tuple[Optional[TubeMeasurement], np.ndarray]:
    """
    Fallback method:
    - Outer circle: edges -> largest contour -> minEnclosingCircle
    - Inner circle: dark threshold -> largest contour -> minEnclosingCircle
    """
    overlay = bgr.copy()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Inner hole: pick "very dark" region near center.
    # Using a percentile-based threshold is more stable than Otsu when the metal is very bright.
    p10 = float(np.percentile(gray_blur, 10))
    hole_thr = min(60.0, p10 + 20.0)
    hole_mask = (gray_blur <= hole_thr).astype(np.uint8) * 255
    hole_mask = cv2.morphologyEx(hole_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
    hole_mask = cv2.morphologyEx(hole_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=1)
    hole_cnt = _select_hole_contour(gray_blur, hole_mask)
    if hole_cnt is None:
        return None, overlay

    (cx, cy), inner_r = cv2.minEnclosingCircle(hole_cnt)
    cx, cy, inner_r = float(cx), float(cy), float(inner_r)

    # Outer radius: radial search for rim->background transition (dark->bright) near the outside.
    gray_f = gray_blur.astype(np.float32)
    h, w = gray_f.shape[:2]
    r_max = int(min(cx, cy, w - 1 - cx, h - 1 - cy))
    if r_max < int(inner_r) + 30:
        return None, overlay

    rs = np.arange(1, r_max, dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    outer_rs: list[float] = []

    for a in angles:
        xs = cx + rs * np.cos(a)
        ys = cy + rs * np.sin(a)
        vals = cv2.remap(
            gray_f,
            xs.reshape(-1, 1).astype(np.float32),
            ys.reshape(-1, 1).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        ).reshape(-1)

        diff = vals[1:] - vals[:-1]  # signed

        start = int(max(inner_r + 20, 10))
        end = int(min(r_max - 10, max(inner_r + 60.0, inner_r * 3.0)))
        if end - start < 30:
            continue

        d = diff[start:end]
        v = vals[start:end]

        # We want a strong positive jump (rim/background transition).
        score = np.maximum(d, 0.0)

        k = int(np.argmax(score))
        if float(score[k]) < 5.0:
            continue

        outer_r = float(start + k + 1)
        if outer_r > inner_r + 10:
            outer_rs.append(outer_r)

    if len(outer_rs) < 30:
        return None, overlay

    outer_r = float(np.median(np.array(outer_rs, dtype=np.float32)))
    if outer_r <= inner_r:
        return None, overlay

    measurement = TubeMeasurement(center_xy=(cx, cy), outer_radius_px=outer_r, inner_radius_px=inner_r, method="contour")

    cv2.circle(overlay, (int(round(cx)), int(round(cy))), int(round(outer_r)), (0, 255, 0), 3, cv2.LINE_AA)
    cv2.circle(overlay, (int(round(cx)), int(round(cy))), int(round(inner_r)), (255, 0, 0), 3, cv2.LINE_AA)
    cv2.circle(overlay, (int(round(cx)), int(round(cy))), 2, (255, 255, 255), 3, cv2.LINE_AA)

    return measurement, overlay


def _measure_by_radial_edges(*args, **kwargs):
    raise NotImplementedError


def _pick_inner_outer(circles: np.ndarray) -> Optional[TubeMeasurement]:
    """
    circles: shape (N, 3) = (x, y, r) from HoughCircles, float32.
    Picks two circles with near-identical centers and most-separated radii.
    """
    if circles.size == 0:
        return None

    circles = circles.astype(np.float32)
    circles = circles[np.argsort(circles[:, 2])]  # sort by radius

    # Cluster by center proximity and choose best pair inside same cluster.
    best: Optional[TubeMeasurement] = None
    best_score = -1.0

    for i in range(len(circles)):
        xi, yi, ri = circles[i]
        for j in range(i + 1, len(circles)):
            xj, yj, rj = circles[j]
            center_dist = float(np.hypot(xi - xj, yi - yj))
            if center_dist > 10.0:
                continue
            # radii separation as objective
            sep = float(abs(rj - ri))
            if sep > best_score:
                inner_r, outer_r = (ri, rj) if ri < rj else (rj, ri)
                cx, cy = (xi + xj) / 2.0, (yi + yj) / 2.0
                best = TubeMeasurement(
                    center_xy=(cx, cy),
                    outer_radius_px=float(outer_r),
                    inner_radius_px=float(inner_r),
                    method="hough",
                )
                best_score = sep

    return best


def measure_tube_from_bgr(
    bgr: np.ndarray,
    *,
    dp: float = 1.2,
    min_dist: float = 50.0,
    param1: float = 120.0,
    param2: float = 30.0,
    min_radius: int = 10,
    max_radius: int = 0,
) -> tuple[Optional[TubeMeasurement], np.ndarray]:
    """
    Returns (measurement or None, overlay_bgr).
    """
    bgr = _ensure_bgr(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    proc = _preprocess(gray)

    circles = cv2.HoughCircles(
        proc,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    overlay = bgr.copy()
    measurement: Optional[TubeMeasurement] = None

    if circles is not None and len(circles) > 0:
        c = circles[0]  # (N, 3)
        measurement = _pick_inner_outer(c)

        # Draw all candidate circles lightly.
        for (x, y, r) in c:
            cv2.circle(overlay, (int(round(x)), int(round(y))), int(round(r)), (0, 255, 255), 1, cv2.LINE_AA)

        # Draw selected inner/outer strongly.
        if measurement is not None:
            cx, cy = measurement.center_xy
            cv2.circle(
                overlay,
                (int(round(cx)), int(round(cy))),
                int(round(measurement.outer_radius_px)),
                (0, 255, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.circle(
                overlay,
                (int(round(cx)), int(round(cy))),
                int(round(measurement.inner_radius_px)),
                (255, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.circle(overlay, (int(round(cx)), int(round(cy))), 2, (255, 255, 255), 3, cv2.LINE_AA)

    if measurement is None:
        measurement, overlay = _measure_by_contours(bgr)

    return measurement, overlay

