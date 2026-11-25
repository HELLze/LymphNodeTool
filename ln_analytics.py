"""
Per-lymph-node analytics: builds individual lymph node components from the LN GeoJSON
(one component per feature) or from a raw LN mask,
and computes physical/derived metrics for each one (major axis in mm, GC count,
GC area %, histiocyte %, vessel %) using whatever GC/HistioVessel raw-label masks
are available for the same slide.

This module is deliberately independent of app.py's Gradio wiring — it only knows
about numpy arrays and plain dicts, so it's easy to test or reuse elsewhere.
"""

import numpy as np
import cv2
from skimage import measure

import ln_geojson as lg

MIN_LN_AREA_PX = 30  # ignore tiny noise blobs when detecting lymph nodes


def get_level0_mpp(svs):
    """
    Returns the slide's microns-per-pixel at level 0, averaged over x/y, or None
    if it can't be determined at all.

    Prefers the slide's own calibrated MPP properties. Falls back to a rough
    rule-of-thumb from the objective power (mpp ≈ 10 / magnification) only if
    the slide has no calibrated MPP — this fallback is a common approximation,
    not a substitute for real calibration, so treat resulting mm figures as
    approximate whenever it's used.
    """
    try:
        import openslide
        mpp_x = float(svs.properties.get(openslide.PROPERTY_NAME_MPP_X))
        mpp_y = float(svs.properties.get(openslide.PROPERTY_NAME_MPP_Y))
        return (mpp_x + mpp_y) / 2
    except (TypeError, ValueError, KeyError):
        pass

    try:
        import openslide
        magnification = float(svs.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER))
        return 10.0 / magnification if magnification else None
    except (TypeError, ValueError, KeyError):
        return None


def mask_mpp(level0_mpp, level0_size, mask_shape):
    """
    Converts a level-0 microns-per-pixel value into the equivalent for a mask
    that covers the same physical extent at a different (coarser) resolution.

    level0_size: (width, height) at level 0, e.g. svs.dimensions
    mask_shape: (height, width) of the mask array (numpy convention)
    Returns None if level0_mpp is None.
    """
    if level0_mpp is None:
        return None
    level0_w, level0_h = level0_size
    mask_h, mask_w = mask_shape[:2]
    scale = ((level0_w / mask_w) + (level0_h / mask_h)) / 2
    return level0_mpp * scale


def find_ln_components(ln_mask: np.ndarray, min_area_px: int = MIN_LN_AREA_PX) -> list:
    """
    Finds individual lymph-node components in a binary/label LN mask (any nonzero
    pixel counts as lymph-node tissue). Components are numbered in reading order
    (top-to-bottom, then left-to-right) so "LN1", "LN2", ... stays stable and
    intuitive across re-runs, as long as the underlying mask doesn't change shape.

    Returns a list of dicts, each with:
      id            1-based index matching the reading-order numbering
      label         "LN{id}"
      mask          boolean array, same shape as ln_mask, True over this LN's pixels
      area_px       pixel count of this component
      bbox          (min_row, min_col, max_row, max_col)
      major_axis_length_px   from skimage's ellipse-fit region property
      centroid      (row, col)
    """
    binary = (ln_mask > 0).astype(np.uint8)
    labeled = measure.label(binary)
    props = [p for p in measure.regionprops(labeled) if p.area >= min_area_px]
    props.sort(key=lambda p: (p.centroid[0], p.centroid[1]))  # reading order

    components = []
    for i, p in enumerate(props, start=1):
        # skimage renamed major_axis_length -> axis_major_length around 0.26;
        # support both so this doesn't break depending on the installed version.
        major_axis_length_px = getattr(p, "axis_major_length", None)
        if major_axis_length_px is None:
            major_axis_length_px = p.major_axis_length

        components.append({
            "id": i,
            "label": f"LN{i}",
            "mask": (labeled == p.label),
            "area_px": int(p.area),
            "bbox": p.bbox,
            "major_axis_length_px": major_axis_length_px,
            "centroid": p.centroid,
        })
    return components


def components_from_features(features: list, mask_shape, level0_size, min_area_px: int = MIN_LN_AREA_PX) -> list:
    """
    Builds one component per GeoJSON feature (each feature IS one lymph node, so touching
    nodes stay separate and imported/edited polygons are honoured as-is). Each polygon is
    rasterized at `mask_shape` (H, W) - the resolution the metrics are computed at, normally
    the LN thumbnail size - given that the features' coordinates are level-0 pixels of a
    slide of `level0_size` (W, H).

    Same output as find_ln_components (reading-order numbering, "LN{id}" labels), plus
      feature_id   the GeoJSON feature's own unique id, so results can be tied back to the file.
    Features that rasterize to fewer than min_area_px pixels are skipped.
    """
    found = []
    for feat in features:
        region = lg.rasterize_feature(feat, mask_shape, level0_size)
        if int(region.sum()) < min_area_px:
            continue
        props = measure.regionprops(region.astype(np.uint8))
        if not props:
            continue
        p = props[0]
        major_axis_length_px = getattr(p, "axis_major_length", None)
        if major_axis_length_px is None:
            major_axis_length_px = p.major_axis_length
        found.append((p, region, major_axis_length_px, feat.get("id")))

    found.sort(key=lambda t: (t[0].centroid[0], t[0].centroid[1]))  # reading order

    components = []
    for i, (p, region, major_axis_length_px, feature_id) in enumerate(found, start=1):
        components.append({
            "id": i,
            "label": f"LN{i}",
            "feature_id": feature_id,
            "mask": region,
            "area_px": int(p.area),
            "bbox": p.bbox,
            "major_axis_length_px": major_axis_length_px,
            "centroid": p.centroid,
        })
    return components


def compute_ln_metrics(
    component: dict,
    ln_mpp,
    gc_labels: np.ndarray = None,
    gc_foreground_class: int = 0,
    hv_labels: np.ndarray = None,
    hv_histiocyte_class: int = 0,
    hv_vessel_class: int = 1,
) -> dict:
    """
    Computes metrics for one LN component (as returned by find_ln_components).

    gc_labels / hv_labels: raw class-label arrays at their own native resolution
    (any size) — resized internally to the LN mask's resolution via nearest-
    neighbor before comparing, since GC/HV masks are generated at different
    downsample factors than the LN mask. Pass None for whichever hasn't been
    run yet for this slide; those metrics come back as None rather than 0, so
    the UI can distinguish "not yet computed" from "genuinely zero".

    Returns a dict: label, major_axis_mm, ln_area_mm2, gc_count, gc_area_pct,
    gc_area_mm2, histiocyte_pct, histiocyte_area_mm2, vessel_pct, vessel_area_mm2.

    The *_mm2 values need ln_mpp (microns per pixel of the LN mask); when it's
    None they come back as None, like major_axis_mm. Each LN-mask pixel covers
    (ln_mpp / 1000)^2 mm^2.
    """
    region_mask = component["mask"]
    area_px = int(region_mask.sum())

    major_axis_mm = None
    px_area_mm2 = None  # physical area of one LN-mask pixel, in mm^2
    if ln_mpp is not None:
        major_axis_mm = component["major_axis_length_px"] * ln_mpp / 1000.0
        px_area_mm2 = (ln_mpp / 1000.0) ** 2

    def to_mm2(pixel_count):
        return None if px_area_mm2 is None else float(pixel_count) * px_area_mm2

    metrics = {
        "label": component["label"],
        "major_axis_mm": major_axis_mm,
        "ln_area_mm2": to_mm2(area_px),
        "gc_count": None,
        "gc_area_pct": None,
        "gc_area_mm2": None,
        "histiocyte_pct": None,
        "histiocyte_area_mm2": None,
        "vessel_pct": None,
        "vessel_area_mm2": None,
    }

    if area_px == 0:
        return metrics

    if gc_labels is not None:
        gc_resized = cv2.resize(
            gc_labels, (region_mask.shape[1], region_mask.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        gc_binary = (gc_resized == gc_foreground_class) & region_mask
        gc_px = int(gc_binary.sum())
        metrics["gc_area_pct"] = 100.0 * gc_px / area_px
        metrics["gc_area_mm2"] = to_mm2(gc_px)
        metrics["gc_count"] = int(measure.label(gc_binary).max())

    if hv_labels is not None:
        hv_resized = cv2.resize(
            hv_labels, (region_mask.shape[1], region_mask.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        histio_px = int(((hv_resized == hv_histiocyte_class) & region_mask).sum())
        vessel_px = int(((hv_resized == hv_vessel_class) & region_mask).sum())
        metrics["histiocyte_pct"] = 100.0 * histio_px / area_px
        metrics["histiocyte_area_mm2"] = to_mm2(histio_px)
        metrics["vessel_pct"] = 100.0 * vessel_px / area_px
        metrics["vessel_area_mm2"] = to_mm2(vessel_px)

    return metrics


def make_highlight_png_bytes(mask: np.ndarray, color_bgr=(0, 0, 255), thickness: int = None, alpha: int = 255):
    """
    Builds a transparent RGBA PNG (encoded, in-memory) containing only a thick
    outline traced around `mask`'s outer boundary — the interior stays fully
    transparent, so the slide and any other overlays (GC/HV masks, etc.)
    underneath remain completely visible and unobscured. Used to highlight a
    single selected lymph node without covering it.

    thickness: outline thickness in pixels. Defaults to a size that scales with
    the mask's own resolution (min(h, w) // 150, floor 3px) so it stays clearly
    visible without being disproportionately thick on very small masks.
    Returns the encoded PNG bytes, or None if no boundary could be traced
    (e.g. an empty mask) or encoding failed.
    """
    h, w = mask.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    if thickness is None:
        thickness = max(3, min(h, w) // 150)

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    b, g, r = color_bgr
    cv2.drawContours(rgba, contours, -1, (int(b), int(g), int(r), int(alpha)), thickness=thickness)

    ok, buf = cv2.imencode(".png", rgba)
    return buf.tobytes() if ok else None