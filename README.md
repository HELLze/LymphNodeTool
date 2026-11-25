# WSI Lymph Node Analysis Tool

Deep learning-based analysis of metastasis-free H&E-stained lymph node whole-slide images (WSIs), with a local point-and-click interface: no coding required.

| Step | What it does | Magnification |
|------|--------------|---------------|
| 1. **Lymph node (LN) segmentation** | Outlines every lymph node on the slide | 0.625x |
| 2. **Germinal center (GC) segmentation** | Finds germinal centers inside the lymph nodes | 5x |
| 3. **Histiocyte / vessel segmentation** | Finds histiocytes and vessels inside the lymph nodes | 10x |

Steps 2 and 3 only process tissue inside the segmented lymph nodes, saving inference time.

> **Status:** research software. Not a medical device and not for clinical decision-making.

<img src="docs/appoverview.png" width="800">

## Features

- **Zoomable slide viewer** (pan / zoom like QuPath) for `.svs`, `.tif` and `.tiff` slides
- **Simple file selection:** click *Browse…*, pick your slides, tick the ones to analyze
- **Overlays** for lymph nodes, germinal centers and histiocytes/vessels, with adjustable colors
- **Lymph node analytics** per node (see [Outputs](#outputs))
- **QuPath round trip:** export lymph node outlines as GeoJSON, correct them in QuPath, re-import them; analytics are recomputed
- Runs **locally** on your own (GPU) machine: slides never leave your computer

## Installation

Requires Python 3.13+ and NVIDIA GPU.

```bash
git clone <GITHUB LINK>
cd <repo>
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate

# 1. PyTorch: pick the CUDA build for your machine from https://pytorch.org
pip install torch

# 2. Everything else
pip install -r requirements.txt
```

### Model weights

Download the trained weights from `<LINK TO WEIGHTS>` and place them as follows (paths are set at the top of `app.py`):

```
DL_models/
├── nnunet_LN/      # LN segmentation (nnU-Net, 5 folds)
├── GC/             # germinal center U-Net
└── HistioVess/     # histiocyte / vessel U-Net
```

## Usage

```bash
python app.py
```

Open <http://127.0.0.1:7860> in your browser.

1. Under **Select your files**, click **Browse…** and choose a slide.
2. Click **Run LN segmentation**, then **Run GermC segmentation** and/or **Run Histiocyte/Vessel segmentation**. GC and histiocyte/vessel analyses run faster with LN result - only predicted LN areas will be analyzed.
4. Previously processed slides are listed under **Analyzed slides**. Clicking one opens it in the viewer and makes it the only ticked slide.

The **Activity log** shows progress and any problems.

### Correcting lymph nodes in QuPath

1. Export the lymph node GeoJSON from the app.
2. Edit the annotation in QuPath, and export them as GeoJSON again.
3. Import the edited file in the app. Analytics are recomputed from the new outlines.

## Outputs

Every slide gets its own project folder under `slide_projects/<slide name>/`, containing:

- the lymph node outlines as **GeoJSON**: a QuPath-compatible file
- the germinal center and histiocyte/vessel results
- the lymph node analytics (per-node metrics) exportable as CSV

## Repository layout

| File | Purpose |
|------|---------|
| `app.py` | Gradio + FastAPI + OpenSeadragon application |
| `inferLN.py` | Lymph node segmentation (nnU-Net) |
| `inferGC.py` | Germinal center segmentation |
| `inferHistioVess.py` | Histiocyte / vessel segmentation |
| `ln_analytics.py` | Per-lymph-node metrics |
| `ln_geojson.py` | GeoJSON read/write, rasterizing, contour rendering |
| `requirements.txt` | Python dependencies |

## Citation

If you use this tool, please cite:

```
<manuscript in preparation>
```

