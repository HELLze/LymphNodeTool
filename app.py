"""
WSI Project Manager + Zoomable Viewer.
FastAPI (tile server) + Gradio (UI, file navigation) + OpenSeadragon (JS viewer).

Install:
    pip install gradio fastapi uvicorn openslide-python pillow
    # + system lib: apt-get install openslide-tools  (Linux)
    #               brew install openslide            (Mac)

Run:
    python app.py
Then open the printed local URL in a browser.
"""

import html
import io
import os
import threading
from functools import lru_cache
from pathlib import Path

import gradio as gr

openslide_path = "D:\\Experiments\\openslide-win64-20221217\\bin"
if hasattr(os, "add_dll_directory"):
    with os.add_dll_directory(openslide_path):
        import openslide
else:
    import openslide

from openslide.deepzoom import DeepZoomGenerator
from fastapi import FastAPI, Response
import uvicorn

import json
import time
import csv
import numpy as np
import cv2
import inferLN as ln  # LN segmentation module (architecture, checkpoint loading, sliding-window predict)
import inferGC as gc  # GC/histio segmentation module (Keras tile-based tissue-type model)
import inferHistioVess as hv  # Histio-vessel segmentation module (Keras tile-based tissue-type model)
import ln_analytics as lna  # per-lymph-node component detection + metrics
import ln_geojson as lg  # LN GeoJSON (level-0 coords): load / rasterize / contour rendering
import shutil

VALID_EXTS = {".svs", ".tif", ".tiff"}
OUTPUT_ROOT = Path("./slide_projects")   # where per-slide project folders get created
MODULES = ["germc", "histovessel", "lymphnode"]  # subfolders per slide; each hosts its own model later

# ---- LN model config (mirrors inferLN.py's __main__ block) ----
LN_MODEL_DIR = "DL_models/nnunet_LN/"
LN_PLANS_PATH = os.path.join(LN_MODEL_DIR, "plans.json")
LN_FOLDS = (0, 1, 2, 3, 4)
LN_CHECKPOINT_NAME = "checkpoint_best.pth"
LN_NUM_CLASSES = 2
LN_TISSUE_LABEL = 1
LN_TARGET_POWER = 0.5
LN_TILE_STEP_SIZE = 0.5
LN_USE_MIRRORING = True
LN_OVERLAY_COLOR_RGB = (255, 128, 0)  # default LN contour color (grey); changeable at runtime via "Mask colors"
LN_OVERLAY_THICKNESS = 2                # contour line width in overlay (thumbnail) pixels

# ---- GC model config (mirrors inferGC.py's __main__ block) ----
GC_MODEL_PATH = gc.DEFAULT_MODEL_PATH
GC_TILEDIMS = (1024, 512)
GC_STRIDE_OVERLAP_PX = 64
GC_BATCH_SIZE = None  # None = auto-detect the largest safe batch size for the available GPU(s)
GC_USE_MULTI_GPU = True
GC_TARGET_MPP = 8  # microns/pixel used by postproc_gcmask's small-object area threshold
GC_BACKGROUND_CLASS = 1  # class assigned to pixels never written to (padding fringe / outside LN mask)
GC_FOREGROUND_CLASS = 0  # class postproc_gcmask treats as "GC" when removing small connected components

# ---- Histio-vessel model config (mirrors inferHistioVess.py's __main__ block) ----
HV_MODEL_PATH = hv.DEFAULT_MODEL_PATH
HV_TILEDIMS = (1024, 512)
HV_STRIDE_OVERLAP_PX = 64
HV_BATCH_SIZE = None  # None = auto-detect the largest safe batch size for the available GPU(s)
HV_USE_MULTI_GPU = True
HV_UNPROCESSED_CLASS = 255  # sentinel for pixels never predicted (padding fringe / outside LN mask)

# Which of HistioVessel's 3 output classes represents each tissue type, for the
# per-lymph-node analytics below. These are assumptions about the model's class
# ordering (0/1/2) — not something the model itself labels — so double check
# against DEFAULT_CHANCOLORS in inferHistioVess.py / how the model was trained,
# and adjust here if they don't match.
HV_HISTIOCYTE_CLASS = 0
HV_VESSEL_CLASS = 1
HV_OTHER_CLASS = 2  # the third HistioVessel class — not used in analytics, but still colorable

state = {
    "slide": None, "dz": None, "generation": 0, "tracked": {},
    "ln_models": None, "ln_patch_size": None,
    "gc_model": None,
    "hv_model": None,
    "slide_path": None,             # path of the slide currently loaded in the viewer
    "ln_geojson_path": None,        # LN GeoJSON (level-0 coordinates) for the currently loaded slide, if any
    "ln_features": [],              # that file's features, held in memory (overlay + analytics are derived from these)
    "ln_mask_generation": 0,        # bumped whenever the LN features change, for cache-busting
    "ln_overlay_cache": (None, None),  # (generation, PNG bytes) of the rendered LN contour overlay
    "ln_color": list(LN_OVERLAY_COLOR_RGB),   # user-customizable [R,G,B] of the LN contour overlay
    "show_ln_overlay": False,       # whether the LN overlay checkbox is currently ticked
    "ln_overlay_opacity": 1.0,       # current LN overlay opacity slider value (contour-only, so default fully opaque)
    "gc_mask_path": None,           # GC mask PNG for the currently loaded slide, if any
    "gc_mask_generation": 0,        # bumped whenever the GC mask file changes, for cache-busting
    "show_gc_overlay": False,       # whether the GC overlay checkbox is currently ticked
    "gc_overlay_opacity": 0.15,      # current GC overlay opacity slider value
    "hv_mask_path": None,           # histio-vessel mask PNG for the currently loaded slide, if any
    "hv_mask_generation": 0,        # bumped whenever the HV mask file changes, for cache-busting
    "show_hv_overlay": False,       # whether the HV overlay checkbox is currently ticked
    "hv_overlay_opacity": 0.15,      # current HV overlay opacity slider value
    "activity_log": [],             # rolling list of log lines shown in the compact activity box
    "gc_colors": dict(gc.DEFAULT_CHANCOLORS),   # user-customizable {class: [R,G,B]} for the GC overlay
    "hv_colors": dict(hv.DEFAULT_CHANCOLORS),   # user-customizable {class: [R,G,B]} for the HV overlay
    "ln_components": [],             # detected LN components + metrics for the currently loaded slide
    "ln_highlight_bytes": None,       # in-memory PNG bytes for the currently selected LN's highlight overlay
    "ln_highlight_generation": 0,     # bumped whenever the highlight changes, for cache-busting
    "last_browse_dir": None,          # folder the 'Browse files' dialog opens in next time
}


def _ln_geojson_path_for(file_path: str):
    """Returns the Path to this slide's LN GeoJSON, if one exists on disk."""
    stem = Path(file_path).stem
    candidate = OUTPUT_ROOT / stem / "lymphnode" / f"{stem}_LN.geojson"
    return candidate if candidate.is_file() else None


def _ln_thumb_shape():
    """(H, W) of the small raster the LN overlay and the per-LN analytics are computed at: the
    same thumbnail size the LN model predicts on (see inferLN.thumbnail_size). The GeoJSON itself
    is level-0, so this is only a rendering/analysis resolution, not a property of the file."""
    w, h = ln.thumbnail_size(state["slide"], LN_TARGET_POWER)
    return h, w


def _load_ln_features(path) -> list:
    try:
        return lg.load_geojson(str(path))
    except Exception as e:
        _log("LN", f"Could not read {Path(path).name}: {e}")
        return []


def _gc_mask_path_for(file_path: str):
    """Returns the Path to an already-generated GC mask for this slide, if one exists on disk."""
    stem = Path(file_path).stem
    candidate = OUTPUT_ROOT / stem / "germc" / f"{stem}_GC_mask.png"
    return candidate if candidate.is_file() else None


def _hv_mask_path_for(file_path: str):
    """Returns the Path to an already-generated HV mask for this slide, if one exists on disk."""
    stem = Path(file_path).stem
    candidate = OUTPUT_ROOT / stem / "histovessel" / f"{stem}_HistioVess_mask.png"
    return candidate if candidate.is_file() else None


def _gc_labels_path_for(stem: str):
    """Path to the raw GC class-label PNG (not the colorized mask), if it exists."""
    candidate = OUTPUT_ROOT / stem / "germc" / f"{stem}_GC_labels.png"
    return candidate if candidate.is_file() else None


def _hv_labels_path_for(stem: str):
    """Path to the raw HistioVessel class-label PNG (not the colorized mask), if it exists."""
    candidate = OUTPUT_ROOT / stem / "histovessel" / f"{stem}_HistioVess_labels.png"
    return candidate if candidate.is_file() else None


def _rgb_to_hex(rgb) -> str:
    r, g, b = rgb
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"


def _hex_to_rgb(hex_str: str) -> list:
    hex_str = hex_str.lstrip("#")
    return [int(hex_str[i:i + 2], 16) for i in (0, 2, 4)]


def _progress_reporter(progress_ui, label: str):
    """
    Returns a progress_cb(done, total) closure that reports fraction-complete and an
    ETA string to a Gradio Progress object. Timing starts the moment this is created,
    so create one fresh per slide/run rather than reusing across multiple items.
    """
    start = time.time()

    def _cb(done, total):
        if not total:
            return
        frac = done / total
        elapsed = time.time() - start
        rate = elapsed / done if done else 0
        remaining = rate * (total - done)
        desc = f"{label}: {done}/{total} tiles — ~{remaining:.0f}s remaining"
        progress_ui(frac, desc=desc)

    return _cb


ACTIVITY_LOG_MAX_LINES = 300     # full history kept in memory (cheap; just strings)
ACTIVITY_LOG_DISPLAY_LINES = 10  # how many of the most recent lines the compact box shows


def _log(prefix: str, msg: str) -> str:
    """Appends one line to the shared activity log (used by every handler below
    instead of each keeping its own status box) and returns the text to show in
    the compact activity-log textbox."""
    ts = time.strftime("%H:%M:%S")
    state["activity_log"].append(f"[{ts}] {prefix}: {msg}")
    state["activity_log"] = state["activity_log"][-ACTIVITY_LOG_MAX_LINES:]
    return _activity_log_text()


def _activity_log_text() -> str:
    lines = state["activity_log"][-ACTIVITY_LOG_DISPLAY_LINES:]
    return "\n".join(lines) if lines else "No activity yet."


swap_lock = threading.Lock()

app = FastAPI()
NO_CACHE = {"Cache-Control": "no-store"}


# ---------------- tile server ----------------

@lru_cache(maxsize=2048)
def _read_tile_bytes(generation: int, level: int, col: int, row: int) -> bytes:
    # `generation` is part of the cache key purely so switching slides invalidates old
    # entries (an lru_cache keyed only on level/col/row would otherwise hand back stale
    # tiles from a previously loaded slide). Re-panning over the same region becomes
    # instant instead of re-reading + re-encoding from the slide every time.
    dz = state["dz"]
    tile = dz.get_tile(level, (col, row))
    if tile.mode != "RGB":
        tile = tile.convert("RGB")
    buf = io.BytesIO()
    tile.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@app.get("/dzi/slide.dzi")
def get_dzi():
    # NOTE: this URL must stay query-string-free. OpenSeadragon derives the tile
    # folder URL ("slide_files/{level}/{col}_{row}.jpeg") by string-manipulating
    # this exact URL, and that derivation breaks if a "?..." is appended to it.
    if state["dz"] is None:
        return Response("No slide loaded", status_code=404, headers=NO_CACHE)
    dzi_xml = state["dz"].get_dzi("jpeg")
    return Response(dzi_xml, media_type="application/xml", headers=NO_CACHE)


@app.get("/dzi/slide_files/{level}/{col}_{row}.jpeg")
def get_tile(level: int, col: int, row: int):
    if state["dz"] is None:
        return Response(status_code=404, headers=NO_CACHE)
    try:
        data = _read_tile_bytes(state["generation"], level, col, row)
    except ValueError as e:
        print(f"[tile error] level={level} col={col} row={row}: {e}")
        return Response(status_code=404, headers=NO_CACHE)
    return Response(data, media_type="image/jpeg", headers=NO_CACHE)


@app.get("/mask/ln_contour.png")
def get_ln_contour():
    """Serves the LN overlay for whichever slide is currently loaded: a transparent,
    contour-only (unfilled, grey) PNG rendered on the fly from the slide's LN GeoJSON at
    LN-thumbnail resolution. No PNG artefact is ever stored for it; the rendered bytes are
    only memoized per generation. 404 if the current slide has no LN GeoJSON."""
    slide = state["slide"]
    if slide is None or state["ln_geojson_path"] is None:
        return Response(status_code=404, headers=NO_CACHE)
    gen = state["ln_mask_generation"]
    cached_gen, cached = state["ln_overlay_cache"]
    if cached_gen != gen or cached is None:
        cached = lg.render_contour_png(
            state["ln_features"], _ln_thumb_shape(), slide.dimensions,
            color_rgb=state["ln_color"], thickness=LN_OVERLAY_THICKNESS,
        )
        state["ln_overlay_cache"] = (gen, cached)
    return Response(cached, media_type="image/png", headers=NO_CACHE)


@app.get("/mask/gc_current.png")
def get_current_gc_mask():
    """Serves the GC mask PNG for whichever slide is currently loaded in the viewer,
    recolored on the fly from the raw class-label PNG using the current
    user-chosen colors (state["gc_colors"]) if that raw file exists. Falls back
    to the statically-saved colorized PNG for older results generated before
    the raw label file was saved. 404 if no mask exists for the current slide yet."""
    stem = Path(state["slide_path"]).stem if state["slide_path"] else None
    labels_path = _gc_labels_path_for(stem) if stem else None
    if labels_path is not None:
        labels = cv2.imread(str(labels_path), cv2.IMREAD_GRAYSCALE)
        if labels is not None:
            colored = gc.colorize_canvas(labels, state["gc_colors"])
            ok, buf = cv2.imencode(".png", cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))
            if ok:
                return Response(buf.tobytes(), media_type="image/png", headers=NO_CACHE)

    mask_path = state["gc_mask_path"]
    if not mask_path or not os.path.isfile(mask_path):
        return Response(status_code=404, headers=NO_CACHE)
    with open(mask_path, "rb") as f:
        data = f.read()
    return Response(data, media_type="image/png", headers=NO_CACHE)


@app.get("/mask/hv_current.png")
def get_current_hv_mask():
    """Serves the histio-vessel mask PNG for whichever slide is currently loaded in
    the viewer, recolored on the fly from the raw class-label PNG using the
    current user-chosen colors (state["hv_colors"]) if that raw file exists.
    Falls back to the statically-saved colorized PNG for older results generated
    before the raw label file was saved. 404 if no mask exists for the current
    slide yet."""
    stem = Path(state["slide_path"]).stem if state["slide_path"] else None
    labels_path = _hv_labels_path_for(stem) if stem else None
    if labels_path is not None:
        labels = cv2.imread(str(labels_path), cv2.IMREAD_GRAYSCALE)
        if labels is not None:
            colored = hv.colorize_canvas(labels, state["hv_colors"])
            ok, buf = cv2.imencode(".png", cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))
            if ok:
                return Response(buf.tobytes(), media_type="image/png", headers=NO_CACHE)

    mask_path = state["hv_mask_path"]
    if not mask_path or not os.path.isfile(mask_path):
        return Response(status_code=404, headers=NO_CACHE)
    with open(mask_path, "rb") as f:
        data = f.read()
    return Response(data, media_type="image/png", headers=NO_CACHE)


@app.get("/mask/ln_highlight.png")
def get_ln_highlight():
    """Serves the currently selected lymph node's highlight overlay (a transparent
    RGBA PNG, generated in-memory by select_ln — never written to disk). 404 if no
    lymph node is currently selected."""
    data = state["ln_highlight_bytes"]
    if not data:
        return Response(status_code=404, headers=NO_CACHE)
    return Response(data, media_type="image/png", headers=NO_CACHE)


def build_viewer_html(
    has_slide: bool = False,
    has_ln_mask: bool = False, ln_opacity: float = 0.5,
    has_gc_mask: bool = False, gc_opacity: float = 0.5,
    has_hv_mask: bool = False, hv_opacity: float = 0.5,
    has_highlight: bool = False,
) -> str:
    """
    Builds the viewer as an <iframe srcdoc="...">. This matters: when Gradio updates
    an HTML component, it sets innerHTML on the existing div, and browsers do NOT
    execute <script> tags inserted that way. An iframe does a real (internal) navigation
    whenever its srcdoc changes, so the script inside genuinely re-runs each time we
    load a new slide. Without this, the viewer would stay stuck on whatever it first
    attempted (usually a black screen, since no slide is loaded on initial page render).

    has_ln_mask / has_gc_mask / has_hv_mask each add their overlay as its own image
    layer on top of the base slide via OpenSeadragon's addSimpleImage, positioned at
    the same (x=0, y=0, width=1) normalized bounds OSD gives the base image — this
    only lines up correctly because all three overlays share the full slide's aspect
    ratio (the LN contour overlay is rendered on the fly from the LN GeoJSON at LN
    thumbnail size; the GC / HV PNGs come from tile-based canvases that never crop).
    All three layers can be shown at once, independently toggled and opacity-controlled.

    has_highlight adds a 4th, always-on-top layer: a transparent PNG (see
    ln_analytics.make_highlight_png_bytes) that's opaque only over the currently
    selected lymph node's pixels, so it reads as a highlight rather than obscuring
    the slide or the other overlays underneath it.
    """
    if not has_slide:
        inner = """
        <body style="margin:0;background:#000;color:#888;
                      display:flex;align-items:center;justify-content:center;
                      height:100vh;font-family:sans-serif;">
          Click 'Browse files' on the left to pick a slide.
        </body>
        """
    else:
        # cache-bust each mask URL so the iframe doesn't serve a stale image if a
        # mask was regenerated for the same slide (browsers aggressively cache PNGs).
        # Layer order matters: OpenSeadragon stacks items in the order they're added
        # to the world, with later additions drawn on top — so this order (LN, then
        # HV, then GC, then the highlight last) puts the GC mask above HV above LN,
        # with the lymph-node highlight always on top of all three.
        #
        # Each addSimpleImage call gets success/error callbacks that call
        # osdMaybeHideLoading(), alongside the base slide's own 'open'/'open-failed'
        # handlers, so the spinner disappears only once everything currently being
        # shown (base tiles + every active overlay) has actually finished loading —
        # not just once Gradio's own server round-trip completes, which is what
        # made switching slides or toggling overlays feel laggy/frozen before.
        overlay_layers_js = ""
        num_layers = 0
        if has_ln_mask:
            num_layers += 1
            ln_mask_url = f"/mask/ln_contour.png?g={state['ln_mask_generation']}"
            overlay_layers_js += f"""
                viewer.addSimpleImage({{
                  url: "{ln_mask_url}",
                  x: 0, y: 0, width: 1,
                  opacity: {ln_opacity},
                  success: osdMaybeHideLoading, error: osdMaybeHideLoading
                }});
            """
        if has_hv_mask:
            num_layers += 1
            hv_mask_url = f"/mask/hv_current.png?g={state['hv_mask_generation']}"
            overlay_layers_js += f"""
                viewer.addSimpleImage({{
                  url: "{hv_mask_url}",
                  x: 0, y: 0, width: 1,
                  opacity: {hv_opacity},
                  success: osdMaybeHideLoading, error: osdMaybeHideLoading
                }});
            """
        if has_gc_mask:
            num_layers += 1
            gc_mask_url = f"/mask/gc_current.png?g={state['gc_mask_generation']}"
            overlay_layers_js += f"""
                viewer.addSimpleImage({{
                  url: "{gc_mask_url}",
                  x: 0, y: 0, width: 1,
                  opacity: {gc_opacity},
                  success: osdMaybeHideLoading, error: osdMaybeHideLoading
                }});
            """
        if has_highlight:
            num_layers += 1
            highlight_url = f"/mask/ln_highlight.png?g={state['ln_highlight_generation']}"
            overlay_layers_js += f"""
                viewer.addSimpleImage({{
                  url: "{highlight_url}",
                  x: 0, y: 0, width: 1,
                  opacity: 1,
                  success: osdMaybeHideLoading, error: osdMaybeHideLoading
                }});
            """
        overlay_js = f"""
              viewer.addOnceHandler('open', function() {{
                {overlay_layers_js}
              }});
        """ if overlay_layers_js else ""

        inner = f"""
        <html>
        <head>
          <!-- slide_generation={state['generation']}: purely to make this markup change on
               every load, even when no masks are present and the DZI URL below is
               identical across slides. Without this, Gradio sees an unchanged HTML
               string and never re-renders the iframe, leaving the old slide's tiles
               on screen even after loading a different one (the actual slide swap
               happens server-side via state["dz"], which this markup can't reflect
               on its own since tileSources is a fixed, slide-agnostic endpoint). -->
          <script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.0/openseadragon.min.js"></script>
          <style>
            html,body,#osd-viewer {{ margin:0; padding:0; width:100%; height:100%; background:#000; }}
            #osd-loading {{
              position:absolute; inset:0; z-index:9999;
              display:flex; flex-direction:column; align-items:center; justify-content:center; gap:10px;
              background:rgba(0,0,0,0.55); color:#fff; font-family:sans-serif; font-size:14px;
            }}
            #osd-loading .spinner {{
              width:36px; height:36px; border:4px solid rgba(255,255,255,0.25);
              border-top-color:#fff; border-radius:50%; animation:osd-spin 0.8s linear infinite;
            }}
            @keyframes osd-spin {{ to {{ transform:rotate(360deg); }} }}
          </style>
        </head>
        <body>
          <div id="osd-viewer"></div>
          <div id="osd-loading"><div class="spinner"></div><div>Loading…</div></div>
          <script>
            // 1 for the base slide's own open/open-failed event, plus 1 per overlay
            // layer being added (each counted via its success/error callback above).
            var osdPending = {1 + num_layers};
            function osdMaybeHideLoading() {{
              osdPending -= 1;
              if (osdPending <= 0) {{
                var el = document.getElementById('osd-loading');
                if (el) el.style.display = 'none';
              }}
            }}
            var viewer = OpenSeadragon({{
              id: "osd-viewer",
              prefixUrl: "https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.0/images/",
              tileSources: "http://127.0.0.1:7860/dzi/slide.dzi",
              showNavigator: true
              // maxZoomPixelRatio deliberately left at its default (~1.1).
              // Setting it higher lets you zoom in past the slide's native
              // resolution, which just upsamples/blurs — there's no more
              // real pixel data to show beyond the deepest tile level.
            }});
            viewer.addHandler('open', osdMaybeHideLoading);
            viewer.addHandler('open-failed', osdMaybeHideLoading);
            {overlay_js}
          </script>
        </body>
        </html>
        """
    escaped = html.escape(inner, quote=True)
    return f'<iframe srcdoc="{escaped}" style="width:100%;height:650px;border:none;background:#000;"></iframe>'


def _refresh_viewer_html() -> str:
    """Rebuilds the viewer iframe HTML from current server-side state (slide loaded?,
    which overlays are toggled on?, their current opacities?, is a lymph node
    currently highlighted?). Called after any state change that should be reflected
    in the viewer without requiring a full slide reload."""
    has_slide = state["slide"] is not None
    has_ln_mask = has_slide and state["show_ln_overlay"] and state["ln_geojson_path"] is not None
    has_gc_mask = has_slide and state["show_gc_overlay"] and state["gc_mask_path"] is not None
    has_hv_mask = has_slide and state["show_hv_overlay"] and state["hv_mask_path"] is not None
    has_highlight = has_slide and state["ln_highlight_bytes"] is not None
    return build_viewer_html(
        has_slide=has_slide,
        has_ln_mask=has_ln_mask, ln_opacity=state["ln_overlay_opacity"],
        has_gc_mask=has_gc_mask, gc_opacity=state["gc_overlay_opacity"],
        has_hv_mask=has_hv_mask, hv_opacity=state["hv_overlay_opacity"],
        has_highlight=has_highlight,
    )


def load_slide_into_viewer(file_path: str):
    if not file_path:
        ln_radio_update, ln_section_visible, ln_metrics_text = _refresh_ln_analytics()
        return (_log("Viewer", "No file selected."), build_viewer_html(has_slide=False),
                gr.Checkbox(value=False, interactive=False), gr.Checkbox(value=False, interactive=False),
                gr.Checkbox(value=False, interactive=False), ln_radio_update, ln_section_visible, ln_metrics_text)
    try:
        with swap_lock:
            if state["slide"] is not None:
                state["slide"].close()
            state["slide"] = openslide.OpenSlide(file_path)
            # tile_size 510 (+2 overlap = 512 px on the wire) roughly quarters the
            # number of tile requests needed to fill a viewport vs. the earlier 254,
            # which cuts a lot of the per-request overhead that made panning sluggish.
            state["dz"] = DeepZoomGenerator(
                state["slide"], tile_size=510, overlap=1, limit_bounds=True
            )
            state["generation"] += 1
            _read_tile_bytes.cache_clear()

            state["slide_path"] = file_path

            existing_ln_mask = _ln_geojson_path_for(file_path)
            state["ln_geojson_path"] = str(existing_ln_mask) if existing_ln_mask else None
            state["ln_features"] = _load_ln_features(existing_ln_mask) if existing_ln_mask else []
            state["show_ln_overlay"] = existing_ln_mask is not None  # auto-show if one's already on disk
            state["ln_mask_generation"] += 1  # cache-bust in case a stale mask URL was cached by the iframe

            existing_gc_mask = _gc_mask_path_for(file_path)
            state["gc_mask_path"] = str(existing_gc_mask) if existing_gc_mask else None
            state["show_gc_overlay"] = existing_gc_mask is not None
            state["gc_mask_generation"] += 1

            existing_hv_mask = _hv_mask_path_for(file_path)
            state["hv_mask_path"] = str(existing_hv_mask) if existing_hv_mask else None
            state["show_hv_overlay"] = existing_hv_mask is not None
            state["hv_mask_generation"] += 1

        found_notes = []
        if existing_ln_mask:
            found_notes.append("LN")
        if existing_gc_mask:
            found_notes.append("GC")
        if existing_hv_mask:
            found_notes.append("HV")
        mask_note = f" ({', '.join(found_notes)} mask found — overlay on)" if found_notes else ""

        ln_checkbox_update = gr.Checkbox(value=state["show_ln_overlay"], interactive=existing_ln_mask is not None)
        gc_checkbox_update = gr.Checkbox(value=state["show_gc_overlay"], interactive=existing_gc_mask is not None)
        hv_checkbox_update = gr.Checkbox(value=state["show_hv_overlay"], interactive=existing_hv_mask is not None)
        log_text = _log("Viewer", f"Loaded {Path(file_path).name}{mask_note}")
        ln_radio_update, ln_section_visible, ln_metrics_text = _refresh_ln_analytics()
        return (log_text, _refresh_viewer_html(),
                ln_checkbox_update, gc_checkbox_update, hv_checkbox_update,
                ln_radio_update, ln_section_visible, ln_metrics_text)
    except Exception as e:
        ln_radio_update, ln_section_visible, ln_metrics_text = _refresh_ln_analytics()
        return (_log("Viewer", f"Error loading slide: {e}"), build_viewer_html(has_slide=False),
                gr.Checkbox(value=False, interactive=False), gr.Checkbox(value=False, interactive=False),
                gr.Checkbox(value=False, interactive=False), ln_radio_update, ln_section_visible, ln_metrics_text)


# ---------------- native "Browse files" dialog ----------------

_dialog_lock = threading.Lock()   # one OS file dialog at a time


def _ask_slide_paths(initial_dir=None) -> list:
    """
    Opens the OS-native multi-file picker (via tkinter) on the machine running this
    app and returns the chosen absolute paths ([] if cancelled). A native dialog is
    used instead of a browser upload because slides are opened by path with
    OpenSlide: uploading would copy multi-GB files and lose the original location.
    This works because the app is served locally (127.0.0.1).
    """
    import tkinter as tk
    from tkinter import filedialog

    with _dialog_lock:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)   # otherwise the dialog can open behind the browser
        root.update()
        try:
            chosen = filedialog.askopenfilenames(
                parent=root,
                title="Select WSIs for analysis",
                initialdir=initial_dir or os.path.expanduser("~"),
                filetypes=[("Whole-slide images", "*.svs *.tif *.tiff"), ("All files", "*.*")],
            )
        finally:
            root.destroy()
    # tk returns forward slashes on Windows; normpath gives native separators
    return [os.path.normpath(p) for p in (chosen or ())]


def _selected_files_html(paths) -> str:
    """Selected-slides list: bold file name, full path underneath in a smaller font."""
    style = """
    <style>
        .wsi-list {
            max-height: 260px;
            overflow-y: auto;
            border: 1px solid var(--border-color-primary, #444);
            border-radius: var(--radius-sm, 4px);
        }
        .wsi-item {
            padding: 6px 10px;
            border-bottom: 1px solid var(--border-color-primary, #444);
        }
        .wsi-item:last-child { border-bottom: none; }
        .wsi-name {
            font-weight: 700;
            font-size: 1.2rem;
            word-break: break-all;
            color: #888;
        }
        .wsi-path {
            font-size: 0.75rem;
            color: var(--body-text-color-subdued, #888);
            word-break: break-all;
            margin-top: 2px;
        }
        .wsi-empty {
            font-size: 0.85rem;
            color: var(--body-text-color-subdued, #888);
            font-style: italic;
        }
    </style>
    """

    if not paths:
        return style + '<div class="wsi-empty">No slides selected yet.</div>'

    items = "".join(
        f'<div class="wsi-item">'
        f'<div class="wsi-name">{html.escape(Path(p).name)}</div>'
        f'<div class="wsi-path">{html.escape(p)}</div>'
        f'</div>'
        for p in paths
    )

    return style + f'<div class="wsi-list">{items}</div>'


# ---------------- slide selection + project folders ----------------

def make_project_folders(file_path: str) -> Path:
    """
    Create (if missing) OUTPUT_ROOT/<slide_stem>/{germc,histovessel,lymphnode}/
    for a single slide file, and record the slide's absolute path in
    fullpath.txt at the project root (read back by open_analyzed_slide so the
    "Analyzed slides" panel can reopen a slide without re-browsing for it).
    Returns the project directory path. Idempotent: safe to call repeatedly.
    """
    stem = Path(file_path).stem
    project_dir = OUTPUT_ROOT / stem
    for module in MODULES:
        (project_dir / module).mkdir(parents=True, exist_ok=True)
    try:
        # os.path.abspath, not Path.resolve(): resolve() makes real OS/filesystem
        # calls to canonicalize the path (following junctions, symlinks, substituted
        # drives, cloud-sync placeholders, etc. via Windows APIs) — on some drive
        # setups that can silently rewrite the path into something unexpected.
        # abspath() is purely lexical (just normalizes "." / ".." / separators and
        # prefixes the cwd if relative) and never touches the filesystem, so it
        # can't be surprised by anything the drive is doing underneath it.
        (project_dir / "fullpath.txt").write_text(os.path.abspath(file_path), encoding="utf-8")
    except Exception:
        pass  # best-effort; losing this only disables the "open from Analyzed slides" convenience
    return project_dir


def list_analyzed_slides() -> list:
    """Lists slide stems with a project folder under OUTPUT_ROOT, most recently
    modified first, for the 'Analyzed slides' navigation panel."""
    if not OUTPUT_ROOT.exists():
        return []
    dirs = [d for d in OUTPUT_ROOT.iterdir() if d.is_dir()]
    dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    return [d.name for d in dirs]


def read_fullpath(stem: str):
    """
    Reads the original slide's absolute path from its project folder's
    fullpath.txt. Returns None if the file is missing, empty, or the path it
    records no longer exists on disk (e.g. the slide was moved) — logging the
    exact reason each time via _log("Analyzed", ...) so a failure here is
    diagnosable from the Activity log alone, without needing filesystem access.

    Reads with utf-8-sig rather than plain utf-8: if fullpath.txt was ever
    saved by an editor that writes a UTF-8 byte-order mark (common on Windows —
    e.g. Notepad does this), a plain utf-8 read leaves a stray leading \\ufeff
    character in the string. That's invisible when the file is inspected
    visually and isn't whitespace, so .strip() doesn't remove it either — the
    path then looks correct but silently fails os.path.isfile(). utf-8-sig
    strips a BOM if present and is identical to plain utf-8 if there isn't one,
    so this is safe either way.
    """
    fp = OUTPUT_ROOT / stem / "fullpath.txt"
    if not fp.is_file():
        _log("Analyzed", f"fullpath.txt not found at {fp.resolve()}")
        return None

    try:
        text = fp.read_text(encoding="utf-8-sig").strip()
    except Exception as e:
        _log("Analyzed", f"Could not read {fp}: {e}")
        return None

    if not text:
        _log("Analyzed", f"{fp} is empty.")
        return None

    if not os.path.isfile(text):
        _log("Analyzed", f"fullpath.txt for '{stem}' contains {text!r}, "
                          f"but that path doesn't currently exist (or isn't a file).")
        return None

    return text


def browse_files(current_paths):
    """
    'Browse files' button handler: opens the native file picker, replaces the current
    selection with the chosen slides (cancelling keeps the existing selection), and
    creates project folders for each valid slide. Non-slide files are skipped.
    The first selected slide is loaded straight into the viewer (same as
    load_slide_into_viewer); on cancel / no valid slides the viewer is left as-is.
    Returns (selected_paths state, list HTML, analyzed-slides radio,
    *load_slide_into_viewer outputs).
    """
    _unchanged_viewer = (gr.update(),) * 7   # viewer, 3 overlay checkboxes, ln_radio, ln section, ln metrics
    current_paths = list(current_paths or [])
    initial_dir = os.path.dirname(current_paths[0]) if current_paths else state["last_browse_dir"]
    try:
        chosen = _ask_slide_paths(initial_dir)
    except Exception as e:
        gr.Warning(f"Could not open the file dialog: {e}")
        return (current_paths, _selected_files_html(current_paths), gr.Radio(choices=list_analyzed_slides()),
                _log("Select", f"✗ File dialog failed: {e}"), *_unchanged_viewer)

    if not chosen:  # cancelled
        return (current_paths, _selected_files_html(current_paths), gr.Radio(choices=list_analyzed_slides()),
                _activity_log_text(), *_unchanged_viewer)

    state["last_browse_dir"] = os.path.dirname(chosen[0])
    selected = []
    for p in chosen:
        path_obj = Path(p)
        if not path_obj.is_file() or path_obj.suffix.lower() not in VALID_EXTS:
            _log("Select", f"⚠ Skipped (not .svs/.tif/.tiff): {path_obj.name}")
            continue
        if p not in selected:
            selected.append(p)
        if p not in state["tracked"]:
            project_dir = make_project_folders(p)
            state["tracked"][p] = str(project_dir)
            _log("Select", f"✓ {path_obj.name} → {project_dir}")

    if not selected:
        _log("Select", "No valid slides in that selection; keeping the previous one.")
        return (current_paths, _selected_files_html(current_paths), gr.Radio(choices=list_analyzed_slides()),
                _activity_log_text(), *_unchanged_viewer)
    return (selected, _selected_files_html(selected), gr.Radio(choices=list_analyzed_slides()),
            *load_slide_into_viewer(selected[0]))


def open_analyzed_slide(selected_stem):
    """
    Handler for the 'Analyzed slides' panel: reads that slide's original path from
    its project folder's fullpath.txt (written by make_project_folders) and loads
    it into the viewer exactly as if it had just been picked with 'Browse files' — including auto-detecting and auto-showing any existing LN/GC/HV masks.
    """
    _noop_checkboxes = (
        gr.Checkbox(value=state["show_ln_overlay"], interactive=state["ln_geojson_path"] is not None),
        gr.Checkbox(value=state["show_gc_overlay"], interactive=state["gc_mask_path"] is not None),
        gr.Checkbox(value=state["show_hv_overlay"], interactive=state["hv_mask_path"] is not None),
    )

    if not selected_stem:
        ln_radio_update, ln_section_visible, ln_metrics_text = _refresh_ln_analytics()
        return (_activity_log_text(), _refresh_viewer_html(), *_noop_checkboxes,
                ln_radio_update, ln_section_visible, ln_metrics_text)

    path = read_fullpath(selected_stem)
    if path is None:
        log_text = _log("Analyzed", f"✗ No usable fullpath.txt for '{selected_stem}' "
                                     f"(missing, or the original file no longer exists at the recorded path).")
        ln_radio_update, ln_section_visible, ln_metrics_text = _refresh_ln_analytics()
        return (log_text, _refresh_viewer_html(), *_noop_checkboxes,
                ln_radio_update, ln_section_visible, ln_metrics_text)

    return load_slide_into_viewer(path)


def toggle_ln_overlay(show: bool):
    """Checkbox handler: turns the LN mask overlay on/off for the currently loaded slide."""
    state["show_ln_overlay"] = bool(show)
    return _refresh_viewer_html()


def change_ln_overlay_opacity(opacity: float):
    """Slider handler: updates LN overlay transparency without needing to reload the slide."""
    state["ln_overlay_opacity"] = float(opacity)
    return _refresh_viewer_html()


def toggle_gc_overlay(show: bool):
    """Checkbox handler: turns the GC mask overlay on/off for the currently loaded slide."""
    state["show_gc_overlay"] = bool(show)
    return _refresh_viewer_html()


def change_gc_overlay_opacity(opacity: float):
    """Slider handler: updates GC overlay transparency without needing to reload the slide."""
    state["gc_overlay_opacity"] = float(opacity)
    return _refresh_viewer_html()


def toggle_hv_overlay(show: bool):
    """Checkbox handler: turns the histio-vessel mask overlay on/off for the currently loaded slide."""
    state["show_hv_overlay"] = bool(show)
    return _refresh_viewer_html()


def change_hv_overlay_opacity(opacity: float):
    """Slider handler: updates HV overlay transparency without needing to reload the slide."""
    state["hv_overlay_opacity"] = float(opacity)
    return _refresh_viewer_html()


def set_gc_color(hex_color: str, cls: int):
    """ColorPicker handler: recolors one GC class for display. Purely cosmetic —
    doesn't touch the underlying labels, so analytics (which key off class index,
    not color) are unaffected. Applies immediately via the mask route's on-the-fly
    recoloring; bumping the generation just cache-busts the image URL."""
    state["gc_colors"][cls] = _hex_to_rgb(hex_color)
    state["gc_mask_generation"] += 1
    return _refresh_viewer_html()


def set_ln_color(hex_color: str):
    """ColorPicker handler: recolors the LN contour overlay. Purely cosmetic - the GeoJSON and
    the analytics are untouched. The overlay is rendered on the fly, so bumping the generation
    both invalidates the memoized PNG and cache-busts the image URL."""
    state["ln_color"] = _hex_to_rgb(hex_color)
    state["ln_mask_generation"] += 1
    return _refresh_viewer_html()


def set_hv_color(hex_color: str, cls: int):
    """ColorPicker handler: recolors one HistioVessel class for display. Same
    cosmetic-only behavior as set_gc_color."""
    state["hv_colors"][cls] = _hex_to_rgb(hex_color)
    state["hv_mask_generation"] += 1
    return _refresh_viewer_html()


# ---------------- per-lymph-node analytics ----------------

LN_METRICS_PLACEHOLDER_NO_MASK = "Run LN segmentation to see lymph-node analytics."
LN_METRICS_PLACEHOLDER_SELECT = "Select a lymph node above to see its metrics."


def _with_slide_name(text: str) -> str:
    """Prefixes whatever's currently loaded slide's name onto metrics/placeholder
    text, so it's clear at a glance which slide the Lymph Node Analytics panel
    is showing — useful since it can be reached either by ticking a slide or by
    clicking one in the Analyzed slides panel."""
    if state["slide_path"] is None:
        return text
    stem = Path(state["slide_path"]).stem
    return f"**Slide:** {stem}\n\n{text}"


def _refresh_ln_analytics():
    """
    Recomputes per-LN metrics for whichever slide is currently loaded in the viewer: one
    component per feature of its LN GeoJSON, plus whatever GC/HV label masks currently
    exist on disk for it. Safe to call unconditionally (e.g. after any segmentation run
    finishes, even for a slide that isn't the one currently open) — it only ever
    reflects the currently-loaded slide's own state.

    Clears any active lymph-node highlight, since the set of components may have
    changed. Returns (ln_radio_update, ln_section_visible_update, metrics_text).
    """
    state["ln_components"] = []
    state["ln_highlight_bytes"] = None
    state["ln_highlight_generation"] += 1

    if state["slide_path"] is None or state["slide"] is None or state["ln_geojson_path"] is None:
        return gr.Radio(choices=[], value=None), gr.Column(visible=False), _with_slide_name(LN_METRICS_PLACEHOLDER_NO_MASK)

    thumb_shape = _ln_thumb_shape()
    level0_size = state["slide"].dimensions
    components = lna.components_from_features(state["ln_features"], thumb_shape, level0_size)
    if not components:
        return gr.Radio(choices=[], value=None), gr.Column(visible=False), _with_slide_name(LN_METRICS_PLACEHOLDER_NO_MASK)

    stem = Path(state["slide_path"]).stem

    ln_mpp = None
    level0_mpp = lna.get_level0_mpp(state["slide"])
    if level0_mpp is not None:
        ln_mpp = lna.mask_mpp(level0_mpp, level0_size, thumb_shape)

    gc_labels = None
    gc_labels_path = _gc_labels_path_for(stem)
    if gc_labels_path is not None:
        gc_labels = cv2.imread(str(gc_labels_path), cv2.IMREAD_GRAYSCALE)

    hv_labels = None
    hv_labels_path = _hv_labels_path_for(stem)
    if hv_labels_path is not None:
        hv_labels = cv2.imread(str(hv_labels_path), cv2.IMREAD_GRAYSCALE)

    records = []
    for comp in components:
        metrics = lna.compute_ln_metrics(
            comp, ln_mpp,
            gc_labels=gc_labels, gc_foreground_class=GC_FOREGROUND_CLASS,
            hv_labels=hv_labels, hv_histiocyte_class=HV_HISTIOCYTE_CLASS, hv_vessel_class=HV_VESSEL_CLASS,
        )
        records.append({**comp, **metrics})

    state["ln_components"] = records
    choices = [r["label"] for r in records]
    return gr.Radio(choices=choices, value=None), gr.Column(visible=True), _with_slide_name(LN_METRICS_PLACEHOLDER_SELECT)


def _format_ln_metrics(record: dict) -> str:
    def fmt(v, suffix=""):
        return "N/A" if v is None else f"{v:.2f}{suffix}"

    gc_count_text = "N/A" if record["gc_count"] is None else str(record["gc_count"])
    return (
        f"**{record['label']}**\n\n"
        f"- Major axis: {fmt(record['major_axis_mm'], ' mm')}\n"
        f"- Lymph node area: {fmt(record['ln_area_mm2'], ' mm²')}\n"
        f"- GC count: {gc_count_text}\n"
        f"- GC-covered lymph node area: {fmt(record['gc_area_mm2'], ' mm²')}\n"
        f"- GC area fraction: {fmt(record['gc_area_pct'], ' %')}\n"
        f"- Histiocyte-covered lymph node area: {fmt(record['histiocyte_area_mm2'], ' mm²')}\n"
        f"- Histiocyte area fraction: {fmt(record['histiocyte_pct'], ' %')}\n"
        f"- Vessel-covered lymph node area: {fmt(record['vessel_area_mm2'], ' mm²')}\n"
        f"- Vessel area fraction: {fmt(record['vessel_pct'], ' %')}\n"
    )


def select_ln(selected_label):
    """
    Radio handler for the lymph-node selector: builds a highlight overlay for the
    chosen LN (an always-on-top, mostly-transparent PNG — see
    ln_analytics.make_highlight_png_bytes) and returns its formatted metrics.
    """
    if not selected_label:
        state["ln_highlight_bytes"] = None
        state["ln_highlight_generation"] += 1
        return _refresh_viewer_html(), _with_slide_name(LN_METRICS_PLACEHOLDER_SELECT)

    record = next((r for r in state["ln_components"] if r["label"] == selected_label), None)
    if record is None:
        return _refresh_viewer_html(), _with_slide_name("Could not find that lymph node — try refreshing by reselecting the slide.")

    state["ln_highlight_bytes"] = lna.make_highlight_png_bytes(record["mask"])
    state["ln_highlight_generation"] += 1

    return _refresh_viewer_html(), _with_slide_name(_format_ln_metrics(record))


def export_ln_csv():
    """
    Writes all currently-detected LN components' metrics (regardless of which one,
    if any, is currently selected/highlighted) to a CSV in the slide's lymphnode/
    project folder, and returns its path so the gr.File output renders a download.
    """
    if state["slide_path"] is None or not state["ln_components"]:
        gr.Warning("No lymph-node metrics to export yet — run LN segmentation first.")
        return None

    stem = Path(state["slide_path"]).stem
    out_dir = OUTPUT_ROOT / stem / "lymphnode"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}_LN_metrics.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["lymph_node", "major_axis_mm", "gc_count", "gc_area_pct", "histiocyte_pct", "vessel_pct"])
        for r in state["ln_components"]:
            writer.writerow([
                r["label"],
                "" if r["major_axis_mm"] is None else round(r["major_axis_mm"], 3),
                "" if r["gc_count"] is None else r["gc_count"],
                "" if r["gc_area_pct"] is None else round(r["gc_area_pct"], 2),
                "" if r["histiocyte_pct"] is None else round(r["histiocyte_pct"], 2),
                "" if r["vessel_pct"] is None else round(r["vessel_pct"], 2),
            ])

    _log("Analytics", f"Exported LN metrics for {stem} → {csv_path.name}")
    return str(csv_path)


# ---------------- LN GeoJSON export / import ----------------

def export_ln_geojson():
    """Returns the current slide's LN GeoJSON file so the gr.File output renders a download."""
    path = state["ln_geojson_path"]
    if state["slide_path"] is None or path is None or not os.path.isfile(path):
        gr.Warning("No LN GeoJSON to export yet — run LN segmentation or import one first.")
        return None
    _log("LN", f"Exported {Path(path).name}")
    return path


def import_ln_geojson(uploaded):
    """
    UploadButton handler: replaces the loaded slide's LN GeoJSON with an uploaded one
    (typically edited in QuPath and exported as GeoJSON - a plain list of features or a
    FeatureCollection both work; only Polygon / MultiPolygon features are kept, missing ids
    are generated). The previous file is kept once as <stem>_LN.model_output.geojson, then
    the overlay is redrawn and the per-LN analytics are recomputed from the new polygons.
    """
    def _noop(msg):
        return (_log("LN", msg), _refresh_viewer_html(),
                gr.Checkbox(value=state["show_ln_overlay"], interactive=state["ln_geojson_path"] is not None),
                gr.Radio(), gr.Column(), gr.Markdown())

    if state["slide"] is None or state["slide_path"] is None:
        gr.Warning("Load a slide into the viewer before importing LN annotations.")
        return _noop("Import skipped: no slide loaded.")
    if uploaded is None:
        return _noop("Import skipped: no file received.")

    src = getattr(uploaded, "name", uploaded)
    try:
        features = lg.normalize_features(lg.load_geojson(src))
    except Exception as e:
        gr.Warning(f"Could not read that GeoJSON: {e}")
        return _noop(f"✗ Import failed ({Path(str(src)).name}): {e}")
    if not features:
        gr.Warning("That file contains no polygon features.")
        return _noop(f"✗ Import failed ({Path(str(src)).name}): no Polygon/MultiPolygon features found.")

    w0, h0 = state["slide"].dimensions
    extent = lg.features_extent(features)
    if extent is not None and (extent[0] > w0 * 1.05 or extent[1] > h0 * 1.05):
        gr.Warning(f"Imported coordinates reach ({extent[0]:.0f}, {extent[1]:.0f}) but this slide is "
                   f"{w0} x {h0} px at level 0 — the file may be from a different slide or scale.")
        _log("LN", f"⚠ imported polygons extend beyond the slide ({extent[0]:.0f}, {extent[1]:.0f}) vs {w0} x {h0}")

    stem = Path(state["slide_path"]).stem
    ln_dir = OUTPUT_ROOT / stem / "lymphnode"
    ln_dir.mkdir(parents=True, exist_ok=True)
    dest = ln_dir / f"{stem}_LN.geojson"
    backup = ln_dir / f"{stem}_LN.model_output.geojson"
    if dest.is_file() and not backup.exists():
        shutil.copy2(dest, backup)   # keep the model's own output the first time it's replaced
    lg.save_geojson(features, str(dest))

    state["ln_geojson_path"] = str(dest)
    state["ln_features"] = features
    state["ln_mask_generation"] += 1
    state["show_ln_overlay"] = True

    ln_radio_update, ln_section_visible, ln_metrics_text = _refresh_ln_analytics()
    log_text = _log("LN", f"✓ Imported {len(features)} lymph node(s) from {Path(str(src)).name}; analytics recomputed.")
    return (log_text, _refresh_viewer_html(),
            gr.Checkbox(value=True, interactive=True),
            ln_radio_update, ln_section_visible, ln_metrics_text)


# ---------------- HV-vs-GC disambiguation ----------------

def _disambiguate_hv_vs_gc(stem: str) -> bool:
    """
    If both a GC and an HV raw-label mask exist for this slide, removes any
    histiocyte/vessel calls that overlap GC-positive tissue (see
    inferHistioVess.disambiguate_vs_gc) and rewrites both the raw label file and
    the statically-saved colorized HV mask. Idempotent — safe to call whenever
    either mask changes, regardless of which one arrived first.

    Returns True if disambiguation ran (whether or not it changed any pixels),
    False if one of the two required masks doesn't exist yet.
    """
    gc_labels_path = _gc_labels_path_for(stem)
    hv_labels_path = _hv_labels_path_for(stem)
    if gc_labels_path is None or hv_labels_path is None:
        return False

    gc_labels = cv2.imread(str(gc_labels_path), cv2.IMREAD_GRAYSCALE)
    hv_labels = cv2.imread(str(hv_labels_path), cv2.IMREAD_GRAYSCALE)
    if gc_labels is None or hv_labels is None:
        _log("Disambiguate", f"✗ {stem}: could not read one of the label masks.")
        return False

    new_labels, changed = hv.disambiguate_vs_gc(
        hv_labels, gc_labels,
        gc_foreground_class=GC_FOREGROUND_CLASS,
        hv_target_classes=(HV_HISTIOCYTE_CLASS, HV_VESSEL_CLASS),
        replace_with=HV_OTHER_CLASS,
    )

    if changed == 0:
        _log("Disambiguate", f"{stem}: no histiocyte/vessel–GC overlap found, nothing changed.")
        return True

    cv2.imwrite(str(hv_labels_path), new_labels)
    colored = hv.colorize_canvas(new_labels, hv.DEFAULT_CHANCOLORS)
    hv_mask_path = OUTPUT_ROOT / stem / "histovessel" / f"{stem}_HistioVess_mask.png"
    cv2.imwrite(str(hv_mask_path), cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))

    _log("Disambiguate", f"✓ {stem}: reclassified {changed} histiocyte/vessel px overlapping GC → other tissue.")

    # if this is the slide currently open in the viewer, cache-bust its overlay
    # so the change is visible immediately
    if state["slide_path"] is not None and Path(state["slide_path"]).stem == stem:
        state["hv_mask_generation"] += 1

    return True


def disambiguate_current_slide():
    """
    Manual 'Disambiguate' button handler: runs _disambiguate_hv_vs_gc for
    whichever slide is currently loaded in the viewer, then refreshes the
    viewer (in case the overlay changed) and lymph-node analytics (histiocyte/
    vessel % may shift as a result).
    """
    if state["slide_path"] is None:
        _log("Disambiguate", "No slide loaded.")
        return _refresh_viewer_html(), gr.Radio(), gr.Column(), gr.Markdown()

    stem = Path(state["slide_path"]).stem
    ran = _disambiguate_hv_vs_gc(stem)
    if not ran:
        _log("Disambiguate", f"{stem}: need both a GC and an HV mask before this can run.")
        return _refresh_viewer_html(), gr.Radio(), gr.Column(), gr.Markdown()

    ln_radio_update, ln_section_visible, ln_metrics_text = _refresh_ln_analytics()
    return _refresh_viewer_html(), ln_radio_update, ln_section_visible, ln_metrics_text


# ---------------- LN (lymph node) segmentation ----------------

def _ensure_ln_models_loaded():
    """Loads the nnU-Net fold ensemble once, lazily, and caches it in `state`.
    Model load is slow (disk + GPU/CPU transfer) — do it once per app run, not per slide."""
    if state["ln_models"] is not None:
        return
    with open(ln.PLANS_PATH if hasattr(ln, "PLANS_PATH") else LN_PLANS_PATH) as f:
        plans = json.load(f)
    state["ln_patch_size"] = tuple(plans["configurations"]["2d"]["patch_size"])
    state["ln_models"] = ln.load_fold_ensemble(
        LN_MODEL_DIR, LN_FOLDS, LN_CHECKPOINT_NAME, plans, LN_NUM_CLASSES, ln.DEVICE
    )
    state["_ln_plans"] = plans


def run_ln_segmentation(selected_paths, progress=gr.Progress()):
    """
    Runs LN segmentation on every selected, valid slide file and writes the result as a
    QuPath-style GeoJSON (level-0 coordinates, one uniquely-id'd feature per lymph node)
    into that slide's project_dir/lymphnode/ folder. Creates the project
    folder first if it doesn't exist yet (so this works even if the user runs LN
    inference before/without the checkbox-driven folder creation firing separately).

    If one of the processed slides is the one currently loaded in the viewer, the
    mask/overlay state is updated and the overlay is auto-enabled so the result is
    visible immediately without an extra click.

    `progress` is a Gradio Progress object (auto-injected — do not pass it via
    `inputs=`); each slide gets its own timer so the ETA reflects that slide's
    own tile count and speed, not a running average across slides.
    """
    if not selected_paths:
        return (_log("LN", "No slides selected. Use 'Browse files' first."), _refresh_viewer_html(),
                gr.Checkbox(value=state["show_ln_overlay"], interactive=state["ln_geojson_path"] is not None),
                gr.Radio(), gr.Radio(), gr.Column(), gr.Markdown())

    valid_paths = [p for p in selected_paths if Path(p).is_file() and Path(p).suffix.lower() in VALID_EXTS]
    if not valid_paths:
        return (_log("LN", "Selection has no valid .svs/.tif/.tiff file."), _refresh_viewer_html(),
                gr.Checkbox(value=state["show_ln_overlay"], interactive=state["ln_geojson_path"] is not None),
                gr.Radio(), gr.Radio(), gr.Column(), gr.Markdown())

    try:
        progress(0, desc="Loading LN model…")
        _ensure_ln_models_loaded()
    except Exception as e:
        return (_log("LN", f"Failed to load LN model: {e}"), _refresh_viewer_html(),
                gr.Checkbox(value=state["show_ln_overlay"], interactive=state["ln_geojson_path"] is not None),
                gr.Radio(), gr.Radio(), gr.Column(), gr.Markdown())

    ln_radio_update, ln_section_visible, ln_metrics_text = gr.Radio(), gr.Column(), gr.Markdown()
    for p in valid_paths:
        stem = Path(p).stem
        try:
            project_dir = make_project_folders(p)   # idempotent; also registers in state["tracked"]
            state["tracked"][p] = str(project_dir)
            ln_dir = project_dir / "lymphnode"

            svs = openslide.open_slide(p)
            thumb = ln.extract_thumbnail(svs, LN_TARGET_POWER)              # (H, W, 3) uint8
            img_chw = ln.zscore_normalize(thumb.transpose(2, 0, 1))         # (3, H, W) float32

            progress_cb = _progress_reporter(progress, f"LN — {stem}")
            seg = ln.sliding_window_ensemble_predict(
                img_chw, state["ln_models"], state["ln_patch_size"], LN_NUM_CLASSES,
                tile_step_size=LN_TILE_STEP_SIZE, use_mirroring=LN_USE_MIRRORING, device=ln.DEVICE,
                progress_cb=progress_cb,
            )

            mask = (seg == LN_TISSUE_LABEL).astype(np.uint8)
            out_path = ln_dir / f"{stem}_LN.geojson"
            features = ln.save_ln_geojson(mask, svs, str(out_path))   # thumbnail-scale mask -> level-0 polygons
            # a fresh model run supersedes any backup of the previous model output
            (ln_dir / f"{stem}_LN.model_output.geojson").unlink(missing_ok=True)

            _log("LN", f"✓ {stem} → {out_path.name} ({len(features)} lymph node(s))")

            # if this is the slide currently open in the viewer, wire the new mask
            # straight into the overlay so it shows up without another click, and
            # recompute lymph-node analytics now that a fresh LN mask exists
            if state["slide_path"] is not None and os.path.abspath(p) == os.path.abspath(state["slide_path"]):
                state["ln_geojson_path"] = str(out_path)
                state["ln_features"] = features
                state["ln_mask_generation"] += 1
                state["show_ln_overlay"] = True
                ln_radio_update, ln_section_visible, ln_metrics_text = _refresh_ln_analytics()
        except Exception as e:
            _log("LN", f"✗ {stem} failed: {e}")

    checkbox_update = gr.Checkbox(value=state["show_ln_overlay"], interactive=state["ln_geojson_path"] is not None)
    return (_activity_log_text(), _refresh_viewer_html(), checkbox_update, gr.Radio(choices=list_analyzed_slides()),
            ln_radio_update, ln_section_visible, ln_metrics_text)


# ---------------- GC (germinal centre / histio tissue-type) segmentation ----------------

def _ensure_gc_model_loaded():
    """Loads the GC/histio Keras model once, lazily, and caches it in `state`."""
    if state["gc_model"] is not None:
        return
    state["gc_model"] = gc.load_gc_model(GC_MODEL_PATH)


def run_gc_segmentation(selected_paths, progress=gr.Progress()):
    """
    Runs GC/histio tissue-type segmentation on every selected, valid slide file and
    writes the resulting mask PNG into that slide's project_dir/germc/ folder.

    If one of the processed slides is the one currently loaded in the viewer, the
    mask/overlay state is updated and the overlay is auto-enabled so the result is
    visible immediately without an extra click.

    `progress` is a Gradio Progress object (auto-injected — do not pass it via
    `inputs=`); each slide gets its own timer so the ETA reflects that slide's
    own tile count and speed, not a running average across slides.
    """
    if not selected_paths:
        return (_log("GC", "No slides selected. Use 'Browse files' first."), _refresh_viewer_html(),
                gr.Checkbox(value=state["show_gc_overlay"], interactive=state["gc_mask_path"] is not None),
                gr.Radio(), gr.Radio(), gr.Column(), gr.Markdown())

    valid_paths = [p for p in selected_paths if Path(p).is_file() and Path(p).suffix.lower() in VALID_EXTS]
    if not valid_paths:
        return (_log("GC", "Selection has no valid .svs/.tif/.tiff file."), _refresh_viewer_html(),
                gr.Checkbox(value=state["show_gc_overlay"], interactive=state["gc_mask_path"] is not None),
                gr.Radio(), gr.Radio(), gr.Column(), gr.Markdown())

    try:
        progress(0, desc="Loading GC model…")
        _ensure_gc_model_loaded()
    except Exception as e:
        return (_log("GC", f"Failed to load GC model: {e}"), _refresh_viewer_html(),
                gr.Checkbox(value=state["show_gc_overlay"], interactive=state["gc_mask_path"] is not None),
                gr.Radio(), gr.Radio(), gr.Column(), gr.Markdown())

    ln_radio_update, ln_section_visible, ln_metrics_text = gr.Radio(), gr.Column(), gr.Markdown()
    for p in valid_paths:
        stem = Path(p).stem
        try:
            project_dir = make_project_folders(p)   # idempotent; also registers in state["tracked"]
            state["tracked"][p] = str(project_dir)
            gc_dir = project_dir / "germc"

            progress_cb = _progress_reporter(progress, f"GC — {stem}")
            out_path = gc.run_gc_segmentation(
                p, state["gc_model"], str(gc_dir),
                output_stem=stem,
                tiledims=GC_TILEDIMS,
                stride_overlap_px=GC_STRIDE_OVERLAP_PX,
                batch_size=GC_BATCH_SIZE,
                use_multi_gpu=GC_USE_MULTI_GPU,
                gc_target_mpp=GC_TARGET_MPP,
                background_class=GC_BACKGROUND_CLASS,
                gc_foreground_class=GC_FOREGROUND_CLASS,
                progress_cb=progress_cb,
                log_cb=lambda msg, s=stem: _log("GC", f"{s}: {msg}"),
            )

            _log("GC", f"✓ {stem} → {out_path.name}")

            # if an HV mask already exists for this slide, reclassify any
            # histiocyte/vessel calls that overlap the germinal centres just found
            if _hv_labels_path_for(stem) is not None:
                _disambiguate_hv_vs_gc(stem)

            # if this is the slide currently open in the viewer, wire the new mask
            # straight into the overlay so it shows up without another click, and
            # recompute lymph-node analytics so GC count/area % reflect the new mask
            if state["slide_path"] is not None and os.path.abspath(p) == os.path.abspath(state["slide_path"]):
                state["gc_mask_path"] = str(out_path)
                state["gc_mask_generation"] += 1
                state["show_gc_overlay"] = True
                ln_radio_update, ln_section_visible, ln_metrics_text = _refresh_ln_analytics()
        except Exception as e:
            _log("GC", f"✗ {stem} failed: {e}")

    checkbox_update = gr.Checkbox(value=state["show_gc_overlay"], interactive=state["gc_mask_path"] is not None)
    return (_activity_log_text(), _refresh_viewer_html(), checkbox_update, gr.Radio(choices=list_analyzed_slides()),
            ln_radio_update, ln_section_visible, ln_metrics_text)


# ---------------- HV (histio-vessel tissue-type) segmentation ----------------

def _ensure_hv_model_loaded():
    """Loads the histio-vessel Keras model once, lazily, and caches it in `state`."""
    if state["hv_model"] is not None:
        return
    state["hv_model"] = hv.load_histiovess_model(HV_MODEL_PATH)


def run_hv_segmentation(selected_paths, progress=gr.Progress()):
    """
    Runs histio-vessel tissue-type segmentation on every selected, valid slide file and
    writes the resulting mask PNG into that slide's project_dir/histovessel/ folder.

    If one of the processed slides is the one currently loaded in the viewer, the
    mask/overlay state is updated and the overlay is auto-enabled so the result is
    visible immediately without an extra click.

    `progress` is a Gradio Progress object (auto-injected — do not pass it via
    `inputs=`); each slide gets its own timer so the ETA reflects that slide's
    own tile count and speed, not a running average across slides.
    """
    if not selected_paths:
        return (_log("HV", "No slides selected. Use 'Browse files' first."), _refresh_viewer_html(),
                gr.Checkbox(value=state["show_hv_overlay"], interactive=state["hv_mask_path"] is not None),
                gr.Radio(), gr.Radio(), gr.Column(), gr.Markdown())

    valid_paths = [p for p in selected_paths if Path(p).is_file() and Path(p).suffix.lower() in VALID_EXTS]
    if not valid_paths:
        return (_log("HV", "Selection has no valid .svs/.tif/.tiff file."), _refresh_viewer_html(),
                gr.Checkbox(value=state["show_hv_overlay"], interactive=state["hv_mask_path"] is not None),
                gr.Radio(), gr.Radio(), gr.Column(), gr.Markdown())

    try:
        progress(0, desc="Loading HV model…")
        _ensure_hv_model_loaded()
    except Exception as e:
        return (_log("HV", f"Failed to load HV model: {e}"), _refresh_viewer_html(),
                gr.Checkbox(value=state["show_hv_overlay"], interactive=state["hv_mask_path"] is not None),
                gr.Radio(), gr.Radio(), gr.Column(), gr.Markdown())

    ln_radio_update, ln_section_visible, ln_metrics_text = gr.Radio(), gr.Column(), gr.Markdown()
    for p in valid_paths:
        stem = Path(p).stem
        try:
            project_dir = make_project_folders(p)   # idempotent; also registers in state["tracked"]
            state["tracked"][p] = str(project_dir)
            hv_dir = project_dir / "histovessel"

            progress_cb = _progress_reporter(progress, f"HV — {stem}")
            out_path = hv.run_histiovess_segmentation(
                p, state["hv_model"], str(hv_dir),
                output_stem=stem,
                tiledims=HV_TILEDIMS,
                stride_overlap_px=HV_STRIDE_OVERLAP_PX,
                batch_size=HV_BATCH_SIZE,
                use_multi_gpu=HV_USE_MULTI_GPU,
                unprocessed_class=HV_UNPROCESSED_CLASS,
                progress_cb=progress_cb,
                log_cb=lambda msg, s=stem: _log("HV", f"{s}: {msg}"),
            )

            _log("HV", f"✓ {stem} → {out_path.name}")

            # if a GC mask already exists for this slide, reclassify any
            # histiocyte/vessel calls that overlap its germinal centres
            if _gc_labels_path_for(stem) is not None:
                _disambiguate_hv_vs_gc(stem)

            # if this is the slide currently open in the viewer, wire the new mask
            # straight into the overlay so it shows up without another click, and
            # recompute lymph-node analytics so histiocyte/vessel % reflect the new mask
            if state["slide_path"] is not None and os.path.abspath(p) == os.path.abspath(state["slide_path"]):
                state["hv_mask_path"] = str(out_path)
                state["hv_mask_generation"] += 1
                state["show_hv_overlay"] = True
                ln_radio_update, ln_section_visible, ln_metrics_text = _refresh_ln_analytics()
        except Exception as e:
            _log("HV", f"✗ {stem} failed: {e}")

    checkbox_update = gr.Checkbox(value=state["show_hv_overlay"], interactive=state["hv_mask_path"] is not None)
    return (_activity_log_text(), _refresh_viewer_html(), checkbox_update, gr.Radio(choices=list_analyzed_slides()),
            ln_radio_update, ln_section_visible, ln_metrics_text)



with gr.Blocks(title="WSI Lymph Node Analysis") as demo:
    gr.Markdown(
        "## Deep Learning-based Lymph Node Analysis Tool\n\n"
        "Developed for metastasis-free H&E-stained lymph node WSIs\n"
        "Click 'Browse files' on the left to pick slides; a project folder is created for each."
    )
    with gr.Row():
        with gr.Column(scale=1):
            # --- slide selection: minimal list + native file picker ---
            selected_files = gr.State([])   # absolute paths of the currently selected slides
            with gr.Column(elem_id="wsi_select_box"):
                gr.Markdown("### Select WSIs for analysis")
                selected_files_html = gr.HTML(_selected_files_html([]))
                browse_btn = gr.Button("Browse files")

            # --- action buttons ---
            run_ln_btn = gr.Button("Run LN segmentation", variant="primary")
            run_gc_btn = gr.Button("Run GermC segmentation", variant="primary")
            run_hv_btn = gr.Button("Run Histiocyte/Vessel segmentation", variant="primary")

            # --- analyzed-slides navigation: click a slide to reopen it via its
            # project folder's fullpath.txt, without re-browsing the filesystem.
            # Fixed height + scroll (see the elem_id="analyzed_radio_box" CSS rule
            # on gr.Blocks below) so a long list doesn't push everything else down,
            # matching the file browser's own fixed-height scrolling above.
            with gr.Accordion("Analyzed slides", open=False):
            # gr.Markdown("### Analyzed slides")
                analyzed_radio = gr.Radio(
                    choices=list_analyzed_slides(),
                    show_label=False,
                    elem_id="analyzed_radio_box",
                )

            # --- per-lymph-node analytics: appears once the currently loaded
            # slide has an LN mask; ticking a lymph node highlights it in the
            # viewer and shows its metrics below ---
            with gr.Column(visible=False) as ln_analytics_section:
                gr.Markdown("### Lymph Node Analytics")
                ln_radio = gr.Radio(choices=[], show_label=False)
                ln_metrics_display = gr.Markdown(value=LN_METRICS_PLACEHOLDER_SELECT)
                export_ln_btn = gr.Button("Export CSV", size="sm")
                ln_csv_file = gr.File(label="Download", visible=True)

        with gr.Column(scale=2):
            # --- slide viewer, front and center ---
            viewer = gr.HTML(build_viewer_html(has_slide=False))

            # --- compact overlay controls ---
            with gr.Row():
                overlay_checkbox = gr.Checkbox(label="LN overlay", value=False, interactive=False, scale=1)
                overlay_opacity_slider = gr.Slider(label="LN opacity", minimum=0.0, maximum=1.0, value=1.0, step=0.05, scale=2)
            with gr.Row():
                gc_overlay_checkbox = gr.Checkbox(label="Germinal Centre (GermC) overlay", value=False, interactive=False, scale=1)
                gc_overlay_opacity_slider = gr.Slider(label="GermC opacity", minimum=0.0, maximum=1.0, value=0.15, step=0.05, scale=2)
            with gr.Row():
                hv_overlay_checkbox = gr.Checkbox(label="Histiocytes/Vessels overlay", value=False, interactive=False, scale=1)
                hv_overlay_opacity_slider = gr.Slider(label="Histiocytes/Vessels opacity", minimum=0.0, maximum=1.0, value=0.15, step=0.05, scale=2)

            # --- LN annotations as GeoJSON: download the current file, or upload a
            # replacement (e.g. edited in QuPath) - overlay + LN analytics are recomputed ---
            with gr.Accordion("LN annotations (GeoJSON)", open=False):
                with gr.Row():
                    export_ln_geojson_btn = gr.Button("Export LN GeoJSON", size="sm")
                    import_ln_geojson_btn = gr.UploadButton(
                        "Import LN GeoJSON…", file_types=[".geojson", ".json"], size="sm",
                    )
                ln_geojson_file = gr.File(label="Download", visible=True)

            # runs automatically after GC or HV segmentation completes if the
            # other mask already exists; this button re-runs it on demand (e.g.
            # for masks generated outside the app, or to force a refresh)
            disambiguate_btn = gr.Button("Disambiguate HistioVessel vs GermC", size="sm")

            # --- mask colors: purely cosmetic recoloring of the LN contour and the GC/HV overlays,
            # applied on the fly (LN from its GeoJSON, GC/HV from the raw class-label PNGs) — doesn't touch
            # analytics, which key off class index rather than color ---
            with gr.Accordion("Mask colors", open=False):
                with gr.Row():
                    ln_contour_color = gr.ColorPicker(label="LN contour", value=_rgb_to_hex(LN_OVERLAY_COLOR_RGB))
                with gr.Row():
                    gc_fg_color = gr.ColorPicker(label="GermC positive", value=_rgb_to_hex(gc.DEFAULT_CHANCOLORS[GC_FOREGROUND_CLASS]))
                    gc_bg_color = gr.ColorPicker(label="Background", value=_rgb_to_hex(gc.DEFAULT_CHANCOLORS[GC_BACKGROUND_CLASS]))
                with gr.Row():
                    hv_histio_color = gr.ColorPicker(label="Histiocyte", value=_rgb_to_hex(hv.DEFAULT_CHANCOLORS[HV_HISTIOCYTE_CLASS]))
                    hv_vessel_color = gr.ColorPicker(label="Vessel", value=_rgb_to_hex(hv.DEFAULT_CHANCOLORS[HV_VESSEL_CLASS]))
                    hv_other_color = gr.ColorPicker(label="Other tissue", value=_rgb_to_hex(hv.DEFAULT_CHANCOLORS[HV_OTHER_CLASS]))

            # --- single compact activity log, shared by selection + all three models ---
            activity_log = gr.Textbox(
                label="Activity log", value=_activity_log_text(),
                lines=6, max_lines=10, interactive=False,
            )

    # 'Browse files' opens the native picker; the chosen slides replace the current
    # selection, get project folders, show up in the "Analyzed slides" panel, and
    # the first one is loaded straight into the viewer
    browse_btn.click(
        fn=browse_files, inputs=selected_files,
        outputs=[selected_files, selected_files_html, analyzed_radio,
                 activity_log, viewer, overlay_checkbox, gc_overlay_checkbox, hv_overlay_checkbox,
                 ln_radio, ln_analytics_section, ln_metrics_display],
    )

    # runs LN (lymph node) nnU-Net ensemble segmentation on every ticked valid slide,
    # writing each result into that slide's project_dir/lymphnode/ folder; also
    # refreshes the viewer/overlay if the processed slide is the one currently open,
    # refreshes the "Analyzed slides" panel, and (re)computes lymph-node analytics
    run_ln_btn.click(
        fn=run_ln_segmentation, inputs=selected_files,
        outputs=[activity_log, viewer, overlay_checkbox, analyzed_radio,
                 ln_radio, ln_analytics_section, ln_metrics_display],
    )

    # runs GC/histio tissue-type segmentation on every ticked valid slide, writing
    # each result into that slide's project_dir/germc/ folder; same auto-refresh
    # behavior, plus refreshing lymph-node analytics (GC count / area % per LN)
    run_gc_btn.click(
        fn=run_gc_segmentation, inputs=selected_files,
        outputs=[activity_log, viewer, gc_overlay_checkbox, analyzed_radio,
                 ln_radio, ln_analytics_section, ln_metrics_display],
    )

    # runs histio-vessel tissue-type segmentation on every ticked valid slide, writing
    # each result into that slide's project_dir/histovessel/ folder; same auto-refresh
    # behavior, plus refreshing lymph-node analytics (histiocyte/vessel % per LN)
    run_hv_btn.click(
        fn=run_hv_segmentation, inputs=selected_files,
        outputs=[activity_log, viewer, hv_overlay_checkbox, analyzed_radio,
                 ln_radio, ln_analytics_section, ln_metrics_display],
    )

    # toggling any overlay checkbox or dragging any opacity slider just rebuilds the
    # viewer iframe from current state — no slide reload needed; all three overlays
    # are fully independent of each other
    overlay_checkbox.change(fn=toggle_ln_overlay, inputs=overlay_checkbox, outputs=viewer)
    overlay_opacity_slider.change(fn=change_ln_overlay_opacity, inputs=overlay_opacity_slider, outputs=viewer)
    gc_overlay_checkbox.change(fn=toggle_gc_overlay, inputs=gc_overlay_checkbox, outputs=viewer)
    gc_overlay_opacity_slider.change(fn=change_gc_overlay_opacity, inputs=gc_overlay_opacity_slider, outputs=viewer)
    hv_overlay_checkbox.change(fn=toggle_hv_overlay, inputs=hv_overlay_checkbox, outputs=viewer)
    hv_overlay_opacity_slider.change(fn=change_hv_overlay_opacity, inputs=hv_overlay_opacity_slider, outputs=viewer)

    # mask color pickers: each just recolors its one class and refreshes the
    # viewer (the mask route does the actual on-the-fly recoloring from the raw
    # label PNG) — purely cosmetic, analytics are keyed off class index, not color
    gc_fg_color.change(fn=lambda v: set_gc_color(v, GC_FOREGROUND_CLASS), inputs=gc_fg_color, outputs=viewer)
    gc_bg_color.change(fn=lambda v: set_gc_color(v, GC_BACKGROUND_CLASS), inputs=gc_bg_color, outputs=viewer)
    hv_histio_color.change(fn=lambda v: set_hv_color(v, HV_HISTIOCYTE_CLASS), inputs=hv_histio_color, outputs=viewer)
    hv_vessel_color.change(fn=lambda v: set_hv_color(v, HV_VESSEL_CLASS), inputs=hv_vessel_color, outputs=viewer)
    hv_other_color.change(fn=lambda v: set_hv_color(v, HV_OTHER_CLASS), inputs=hv_other_color, outputs=viewer)
    ln_contour_color.change(fn=set_ln_color, inputs=ln_contour_color, outputs=viewer)

    # manual re-run of HV-vs-GC disambiguation for whichever slide is currently open
    disambiguate_btn.click(
        fn=disambiguate_current_slide,
        outputs=[viewer, ln_radio, ln_analytics_section, ln_metrics_display],
    )

    # "Analyzed slides" panel: the list is already refreshed automatically after
    # browsing for slides (browse_files) and after any segmentation run finishes,
    # so no manual refresh control is needed. Clicking a slide reopens it via its
    # project folder's fullpath.txt, with masks auto-detected/auto-shown exactly
    # as if it had just been picked with 'Browse files'.
    analyzed_radio.change(
        fn=open_analyzed_slide, inputs=analyzed_radio,
        outputs=[activity_log, viewer, overlay_checkbox, gc_overlay_checkbox, hv_overlay_checkbox,
                 ln_radio, ln_analytics_section, ln_metrics_display],
    )

    # LN GeoJSON: export hands back the current file; import swaps it in, redraws the
    # contour overlay, and recomputes lymph-node analytics from the new polygons
    export_ln_geojson_btn.click(fn=export_ln_geojson, outputs=ln_geojson_file)
    import_ln_geojson_btn.upload(
        fn=import_ln_geojson, inputs=import_ln_geojson_btn,
        outputs=[activity_log, viewer, overlay_checkbox, ln_radio, ln_analytics_section, ln_metrics_display],
    )

    # ticking a lymph node highlights it (a transparent overlay layer, always on
    # top) and shows its metrics; exporting writes a CSV of every detected LN's
    # metrics for the currently loaded slide, regardless of which one is selected
    ln_radio.change(fn=select_ln, inputs=ln_radio, outputs=[viewer, ln_metrics_display])
    export_ln_btn.click(fn=export_ln_csv, outputs=ln_csv_file)

demo_app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    uvicorn.run(demo_app, host="127.0.0.1", port=7860)