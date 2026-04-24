"""
Warehouse Blueprint → Logical Grid Converter  v3.0
===================================================
Identical pipeline to v2 — zero OpenCV.
Image I/O and debug drawing → Pillow
Morphology + connected-components  → scipy.ndimage
Array maths                        → numpy

Grid values:
  0 = Navigable Aisle / Background
  1 = Solid Shelf Rack
  2 = Gate (Gap in outer boundary wall)
"""

import io
import csv
import colorsys
import json
import subprocess
import sys
import os

import streamlit as st
import numpy as np
from PIL import Image, ImageFilter, ImageDraw
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

# page config
st.set_page_config(page_title="Warehouse Blueprint to Grid", layout="wide")

# styling
st.markdown("""
<style>
.main-title{font-size:2.2rem;font-weight:800;
  background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:.2rem}
.subtitle{color:#6b7280;font-size:1rem;margin-bottom:1.5rem}
.metric-card{background:#1e1e2e;border:1px solid #313244;border-radius:12px;
  padding:1rem 1.4rem;text-align:center}
.metric-label{color:#a6adc8;font-size:.75rem;text-transform:uppercase;letter-spacing:.08em}
.metric-value{color:#cdd6f4;font-size:1.8rem;font-weight:700}
.step-badge{display:inline-block;background:linear-gradient(135deg,#667eea,#764ba2);
  color:white;border-radius:20px;padding:2px 10px;font-size:.72rem;
  font-weight:600;margin-bottom:4px}
.stExpander{border:1px solid #313244 !important;border-radius:10px !important}
[data-testid="stSidebar"]{background:#12121e}
</style>
""", unsafe_allow_html=True)

# sidebar controls
with st.sidebar:
    st.markdown("## Controls")
    st.markdown("---")

    unit_size = st.slider(
        "Grid Unit Size (pixels)", 5, 100, 20, 5,
        help="Source pixels per grid cell. Smaller = finer resolution.")

    st.markdown("### Morphology")
    close_ksize = st.slider("Close Kernel (fuse hatching)", 3, 21, 5, 1,
        help="Fuses hatch lines inside each shelf into one solid blob.")
    open_ksize  = st.slider("Open Kernel (snap thin lines)", 3, 21, 5, 1,
        help="Removes thin dimension arrows that may bridge two shelves.")

    st.markdown("### Contour Filters")
    min_area_pct = st.slider("Min contour area (% of image)", 0.01, 2.0, 0.05, 0.01)
    max_area_pct = st.slider("Max contour area (% of image)", 5.0, 95.0, 40.0, 1.0)

    st.markdown("### Shelf Fit")
    shelf_shrink = st.slider(
        "Shelf inset (grid cells)", 0, 3, 0, 1,
        help="Shrink every shelf by N grid cells on all four sides. "
             "0 = exact morphology bounds. 1–3 = extra breathing room.")

    st.markdown("### Gate Detection")
    gate_empty_thresh = st.slider("Gate emptiness threshold", 0.1, 0.95, 0.6, 0.05)

    st.markdown("---")
    st.caption("Blueprint Grid Converter v3.0 — Pillow edition")


st.markdown('<div class="main-title">Warehouse Blueprint to Grid Environment</div>',
            unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload a warehouse blueprint to generate a '
            'navigable 2D grid for robotic pathfinding</div>', unsafe_allow_html=True)

script_dir = os.path.dirname(os.path.abspath(__file__))
example_dir = os.path.join(script_dir, "example_images")

example_paths = []
if os.path.isdir(example_dir):
    allowed_ext = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    for name in sorted(os.listdir(example_dir)):
        path = os.path.join(example_dir, name)
        _, ext = os.path.splitext(name.lower())
        if os.path.isfile(path) and ext in allowed_ext:
            example_paths.append(path)

st.markdown("#### Or Choose an Example Image")
if example_paths:
    n_cols = min(3, len(example_paths))
    ex_cols = st.columns(n_cols)
    for i, path in enumerate(example_paths):
        with ex_cols[i % n_cols]:
            st.image(path, use_container_width=True, caption=os.path.basename(path))
            if st.button("Use Example", key=f"use_example_{i}", use_container_width=True):
                st.session_state["selected_example_path"] = path

    selected_example = st.session_state.get("selected_example_path")
    if selected_example:
        st.success(f"Using example image: {os.path.basename(selected_example)}")
        if st.button("Clear Example Selection", use_container_width=False):
            st.session_state.pop("selected_example_path", None)
            st.rerun()
else:
    st.caption("No example images found in the example_images folder.")

uploaded = st.file_uploader(
    "Upload Blueprint Image", type=["png","jpg","jpeg","bmp","tif","tiff"],
    help="Supports dark-mode CAD exports and light-mode paper sketches.")

selected_example_path = st.session_state.get("selected_example_path")
active_image_bytes = None
if selected_example_path and os.path.isfile(selected_example_path):
    with open(selected_example_path, "rb") as f:
        active_image_bytes = f.read()
elif uploaded is not None:
    active_image_bytes = uploaded.getvalue()

# utils

def _otsu_threshold(gray_arr: np.ndarray) -> int:
    hist, _ = np.histogram(gray_arr.flatten(), bins=256, range=(0, 256))
    total      = gray_arr.size
    sum_total = float(np.dot(np.arange(256, dtype=np.float64), hist))

    best_t, best_bcv = 0, 0.0
    sum_bg = weight_bg = 0

    for t in range(256):
        weight_bg += int(hist[t])
        if weight_bg == 0: continue
        weight_fg = total - weight_bg
        if weight_fg == 0: break
        sum_bg   += t * int(hist[t])
        mean_bg   = sum_bg / weight_bg
        mean_fg   = (sum_total - sum_bg) / weight_fg
        bcv       = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if bcv > best_bcv:
            best_bcv = bcv
            best_t   = t
    return best_t




def detect_mode_and_threshold(img_pil: Image.Image) -> tuple[np.ndarray, str]:
    gray     = img_pil.convert("L")
    gray_arr = np.array(gray, dtype=np.uint8)
    H, W     = gray_arr.shape
    m        = max(5, min(30, H // 20, W // 20))

    bg = np.mean([
        gray_arr[:m, :m].mean(),
        gray_arr[:m, -m:].mean(),
        gray_arr[-m:, :m].mean(),
        gray_arr[-m:, -m:].mean(),
    ])
    mode = "dark" if bg < 128 else "light"

    blurred     = np.array(gray.filter(ImageFilter.GaussianBlur(radius=2)), dtype=np.uint8)
    t           = _otsu_threshold(blurred)
    thresh      = ((blurred > t).astype(np.uint8)) * 255

    if mode == "light":
        thresh = (255 - thresh).astype(np.uint8)

    return thresh, mode

def rough_morphology(thresh: np.ndarray, close_k: int, open_k: int) -> np.ndarray:
    binary = thresh > 127
    sc = np.ones((close_k, close_k), dtype=bool)
    so = np.ones((open_k,  open_k),  dtype=bool)

    fused = ndi.binary_dilation(binary, structure=sc, iterations=2)
    fused = ndi.binary_erosion (fused,  structure=sc, iterations=2)

    snapped = ndi.binary_erosion (fused,   structure=so, iterations=1)
    snapped = ndi.binary_dilation(snapped,  structure=so, iterations=1)

    return (snapped.astype(np.uint8) * 255)

def find_valid_contours(morph: np.ndarray, min_pct: float, max_pct: float) -> list[dict]:
    binary   = morph > 127
    img_area = morph.shape[0] * morph.shape[1]
    min_a    = (min_pct / 100.0) * img_area
    max_a    = (max_pct / 100.0) * img_area

    labeled, _ = ndi.label(binary)
    slices     = ndi.find_objects(labeled)

    valid = []
    for i, sl in enumerate(slices):
        if sl is None: continue
        y_sl, x_sl = sl
        y     = y_sl.start
        x     = x_sl.start
        h     = y_sl.stop - y_sl.start
        w     = x_sl.stop - x_sl.start
        area  = float(np.sum(labeled == (i + 1)))

        if not (min_a <= area <= max_a): continue

        valid.append(dict(
            x=x, y=y, w=w, h=h,
            cx=x + w // 2, cy=y + h // 2,
            area=area,
            orientation="horizontal" if w >= h else "vertical",
        ))
    return valid

def map_boxes_to_grid(
    boxes:             list[dict],
    thresh:            np.ndarray,
    unit_size:         int,
    gate_empty_thresh: float,
    shelf_shrink:      int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    H, W   = thresh.shape
    grid_h = H // unit_size + 1
    grid_w = W // unit_size + 1

    label_grid = np.zeros((grid_h, grid_w), dtype=np.int32)

    for idx, b in enumerate(boxes, start=1):
        gx1 =  b["x"]            // unit_size
        gy1 =  b["y"]            // unit_size
        gx2 = (b["x"] + b["w"]) // unit_size
        gy2 = (b["y"] + b["h"]) // unit_size

        gx1 += shelf_shrink;  gy1 += shelf_shrink
        gx2 -= shelf_shrink;  gy2 -= shelf_shrink

        gx1 = max(0, gx1);  gy1 = max(0, gy1)
        gx2 = min(gx2, grid_w - 1)
        gy2 = min(gy2, grid_h - 1)

        if gx2 >= gx1 and gy2 >= gy1:
            label_grid[gy1 : gy2 + 1, gx1 : gx2 + 1] = idx

    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.roll(label_grid, shift=(dy, dx), axis=(0, 1))
        if dy == -1: shifted[-1, :] = 0
        if dy ==  1: shifted[ 0, :] = 0
        if dx == -1: shifted[:, -1] = 0
        if dx ==  1: shifted[:,  0] = 0
        inter = (label_grid > 0) & (shifted > 0) & (label_grid != shifted)
        label_grid[inter] = 0

    grid = (label_grid > 0).astype(np.uint8)

    ink = np.argwhere(thresh > 0)
    if len(ink):
        iy1, ix1 = ink.min(axis=0)
        iy2, ix2 = ink.max(axis=0)
        gbx1 = ix1 // unit_size
        gby1 = iy1 // unit_size
        gbx2 = min(ix2 // unit_size, grid_w - 1)
        gby2 = min(iy2 // unit_size, grid_h - 1)

        def cell_empty(gc_x: int, gc_y: int) -> bool:
            px1 = gc_x * unit_size
            py1 = gc_y * unit_size
            patch = thresh[py1 : min(py1 + unit_size, H),
                           px1 : min(px1 + unit_size, W)]
            return patch.size > 0 and (patch == 0).sum() / patch.size > gate_empty_thresh

        perimeter: set[tuple[int, int]] = set()
        for gx in range(gbx1, gbx2 + 1):
            perimeter.add((gby1, gx)); perimeter.add((gby2, gx))
        for gy in range(gby1, gby2 + 1):
            perimeter.add((gy, gbx1)); perimeter.add((gy, gbx2))

        for (gy, gx) in perimeter:
            if grid[gy, gx] == 0 and cell_empty(gx, gy):
                grid[gy, gx] = 2

    return grid, label_grid

def contour_overlay(img_pil: Image.Image, boxes: list[dict]) -> np.ndarray:
    dbg  = img_pil.convert("RGB").copy()
    draw = ImageDraw.Draw(dbg)
    for b in boxes:
        color = (0, 200, 255) if b["orientation"] == "horizontal" else (255, 100, 0)
        draw.rectangle([(b["x"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"])], outline=color, width=2)
        r  = 5
        cx, cy = b["cx"], b["cy"]
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=(255, 255, 0))
    return np.array(dbg)

def labeled_grid_image(label_grid: np.ndarray) -> np.ndarray:
    n = int(label_grid.max())
    if n == 0: return np.zeros((*label_grid.shape, 3), dtype=np.uint8)

    rng  = np.random.default_rng(42)
    hues = np.linspace(0.0, 1.0, n + 1, endpoint=False)[1:]
    rng.shuffle(hues)

    palette = np.zeros((n + 1, 3), dtype=np.uint8)
    for i, h in enumerate(hues, start=1):
        r, g, b   = colorsys.hsv_to_rgb(float(h), 200 / 255, 220 / 255)
        palette[i] = (int(r * 255), int(g * 255), int(b * 255))

    img_arr = palette[label_grid]
    scale   = max(1, min(8, 600 // max(label_grid.shape)))
    pil_up  = Image.fromarray(img_arr).resize(
        (img_arr.shape[1] * scale, img_arr.shape[0] * scale), Image.NEAREST)
    return np.array(pil_up)

def render_grid(grid: np.ndarray) -> plt.Figure:
    H, W  = grid.shape
    cmap  = ListedColormap(["#f8f9fa", "#e63946", "#4895ef"])
    fig, ax = plt.subplots(figsize=(max(8, W * 0.18), max(6, H * 0.18)))
    fig.patch.set_facecolor("#0d0d1a"); ax.set_facecolor("#0d0d1a")
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, origin="upper",
              interpolation="nearest", aspect="equal")
    ax.set_xticks(np.arange(-0.5, W, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, H, 1), minor=True)
    ax.grid(which="minor", color="#2a2a3e", linewidth=0.4, alpha=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xticks(np.arange(0, W, 5)); ax.set_yticks(np.arange(0, H, 5))
    ax.tick_params(colors="#6b7280", labelsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor("#313244")
    ax.legend(handles=[
        mpatches.Patch(color="#f8f9fa", label="0 – Aisle / Free"),
        mpatches.Patch(color="#e63946", label="1 – Shelf Rack"),
        mpatches.Patch(color="#4895ef", label="2 – Gate"),
    ], loc="lower right", fontsize=8, framealpha=0.85,
       facecolor="#1e1e2e", labelcolor="#cdd6f4", edgecolor="#313244")
    ax.set_title(f"Logical Grid  ({H} × {W} cells)",
                 color="#cdd6f4", fontsize=11, pad=10, fontweight="bold")
    ax.set_xlabel("Grid X", color="#6b7280", fontsize=8)
    ax.set_ylabel("Grid Y", color="#6b7280", fontsize=8)
    plt.tight_layout()
    return fig

# main app

if active_image_bytes is None:
    st.info("Upload a warehouse blueprint image")

    with st.expander("How it works — Pillow edition (v3, zero OpenCV)", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
**Step 1 — Background Detection + Threshold**
`PIL.Image.convert('L')` for greyscale. `ImageFilter.GaussianBlur(radius=2)` for pre-blur. A pure-numpy Otsu implementation (between-class variance) for thresholding. Array inversion (`255 - arr`) for light-mode blueprints.


**Step 2 — Morphological Fusion**
`scipy.ndimage.binary_dilation` + `binary_erosion` for CLOSE.
`scipy.ndimage.binary_erosion` + `binary_dilation` for OPEN.
""")
        with c2:
            st.markdown("""
**Step 3 — Contour Detection**
`scipy.ndimage.label` finds all connected components (no hierarchy — equivalent to `RETR_LIST`). `ndi.find_objects` returns per-component bounding slices. Pixel-count area replaces `cv2.contourArea`.

**Step 4 — Direct Grid Mapping**
Each clean bounding box maps directly to grid coordinates. No prototype stamping.

**Step 5 — Vectorised Boundary Clearing**
`np.roll` shift-and-compare in four directions. No OpenCV required.

**Debug Drawing**
`PIL.ImageDraw.rectangle` + `ellipse` replace `cv2.rectangle` + `cv2.circle`.
`Image.resize(NEAREST)` replaces `cv2.resize(INTER_NEAREST)`.
""")

    with st.expander("Grid Value Reference"):
        st.markdown("""
| Value | Colour | Meaning |
|-------|--------|---------|
| `0` | ⬜ White | Navigable Aisle / Free Space |
| `1` | 🟥 Red | Solid Shelf Rack |
| `2` | 🟦 Blue | Gate (Entry / Exit Gap) |
""")

else:
    img_pil = Image.open(io.BytesIO(active_image_bytes)).convert("RGB")
    W_img, H_img = img_pil.size

    with st.spinner("Running CV pipeline…"):
        thresh, mode     = detect_mode_and_threshold(img_pil)
        thresh_clean     = thresh 
        morph            = rough_morphology(thresh_clean, close_ksize, open_ksize)
        boxes            = find_valid_contours(morph, min_area_pct, max_area_pct)

        if not boxes:
            st.warning("No valid shelf contours detected. Try adjusting the contour area sliders.")
            st.stop()

        grid, label_grid = map_boxes_to_grid(boxes, thresh_clean, unit_size, gate_empty_thresh, shelf_shrink)
        dbg_overlay = contour_overlay(img_pil, boxes)
        dbg_labels  = labeled_grid_image(label_grid)

    n_a = int((grid == 0).sum())
    n_s = int((grid == 1).sum())
    n_g = int((grid == 2).sum())

    cols = st.columns(5)
    for col, label, val in [
        (cols[0], "Grid Size",       f"{grid.shape[0]}×{grid.shape[1]}"),
        (cols[1], "Aisles (0)",      f"{n_a:,}"),
        (cols[2], "Shelf Cells (1)", f"{n_s:,}"),
        (cols[3], "Gates (2)",       f"{n_g:,}"),
        (cols[4], "Shelves Found",   f"{len(boxes)}"),
    ]:
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{val}</div></div>',
                unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    vc1, vc2 = st.columns(2, gap="medium")
    with vc1:
        st.markdown("#### Original Blueprint")
        st.image(img_pil, use_container_width=True, caption=f"{W_img}×{H_img}px · {mode}-mode · {len(boxes)} shelves")
    with vc2:
        st.markdown("#### Map")
        fig = render_grid(grid)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Visual Debugger 
    with st.expander("Visual Debugger — Intermediate Pipeline Steps", expanded=False):
        d1, d2, d3 = st.columns(3, gap="small")
        with d1:
            st.markdown('<div class="step-badge">STEP 1 · Threshold + Forklift Erase</div>', unsafe_allow_html=True)
            st.image(thresh_clean, use_container_width=True, caption=f"Ink=white. Mode: {mode}")
        with d2:
            st.markdown('<div class="step-badge">STEP 2 · Morphological Fusion</div>', unsafe_allow_html=True)
            st.image(morph, use_container_width=True, caption=f"CLOSE({close_ksize}) + OPEN({open_ksize})")
        with d3:
            st.markdown('<div class="step-badge">STEP 3 · Labeled Grid (post-boundary-clear)</div>', unsafe_allow_html=True)
            st.image(dbg_labels, use_container_width=True, caption=f"{len(boxes)} shelves · each colour = unique ID · black = aisle")

        st.markdown("---")
        st.markdown("**Detected Contours** · 🔵 Horizontal · 🟠 Vertical · 🟡 Centroid")
        st.image(dbg_overlay, use_container_width=True, caption=f"{len(boxes)} contours ({min_area_pct:.2f}% – {max_area_pct:.1f}% area filter)")

        n_h = sum(1 for b in boxes if b["orientation"] == "horizontal")
        st.markdown(f"**Orientation:** {n_h} horizontal · {len(boxes) - n_h} vertical  |  **Inset:** {shelf_shrink} grid cell(s) per side")

    # Raw matrix preview 
    with st.expander("Raw Grid Matrix Preview (first 20×20)", expanded=False):
        pv       = grid[:20, :20]
        rp, cp   = pv.shape
        fig2, ax2 = plt.subplots(figsize=(7, 7))
        fig2.patch.set_facecolor("#0d0d1a"); ax2.set_facecolor("#0d0d1a")
        ax2.imshow(pv, cmap=ListedColormap(["#f8f9fa","#e63946","#4895ef"]),
                   vmin=0, vmax=2, aspect="equal", interpolation="nearest")
        for r in range(rp):
            for c in range(cp):
                v = pv[r, c]
                ax2.text(c, r, str(v), ha="center", va="center", fontsize=7,
                         color="#111" if v == 0 else "#fff", fontweight="bold")
        ax2.set_xticks(np.arange(-0.5, cp, 1), minor=True)
        ax2.set_yticks(np.arange(-0.5, rp, 1), minor=True)
        ax2.grid(which="minor", color="#2a2a3e", linewidth=0.8)
        ax2.tick_params(which="minor", bottom=False, left=False)
        ax2.tick_params(colors="#6b7280", labelsize=7)
        ax2.set_title("Grid Preview (top-left 20×20)", color="#cdd6f4", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

    # Download & Pygame Integration
    st.markdown("---")
    dc1, dc2 = st.columns([1, 1])
    with dc1:
        buf = io.StringIO()
        for row in grid:
            csv.writer(buf).writerow(row.tolist())
        st.download_button("Download Grid CSV", data=buf.getvalue().encode(),
                           file_name="warehouse_grid.csv", mime="text/csv", use_container_width=True)
    with dc2:
        if st.button("Run Pygame Simulation", use_container_width=True):
            grid_path = "temp_grid.json"
            with open(grid_path, "w") as f:
                json.dump(grid.tolist(), f)
            
            # Look for pygame_app.py in the same directory
            pygame_script = os.path.join(script_dir, "pygame_app.py")
            
            if os.path.exists(pygame_script):
                subprocess.Popen([sys.executable, pygame_script, grid_path])
                st.success("Pygame simulation launched in a new window!")
            else:
                st.error("Could not find 'pygame_app.py' in the same directory. Please ensure it is saved with that exact name.")