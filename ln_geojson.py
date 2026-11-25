"""
LN GeoJSON helpers: the lymph-node segmentation is stored as a QuPath-friendly GeoJSON
file (a plain list of Feature dicts, no FeatureCollection wrapper), in LEVEL-0 pixel
coordinates. Everything the app needs from it is derived on the fly:

  mask_to_geojson / save_geojson   small-scale prediction mask  -> level-0 GeoJSON
  load_geojson / normalize_features  tolerant reader (also accepts QuPath's FeatureCollection export)
  rasterize_feature(s)             GeoJSON -> mask at any resolution (analytics, tile gating)
  render_contour_png               GeoJSON -> transparent, contour-only RGBA PNG (viewer overlay)

Conventions (QuPath):
  - coordinates are [x, y] = [column, row], origin top-left, y pointing down
  - GeoJSON polygon = list of rings; first ring = outer boundary, further rings = holes
  - rings are closed (first point repeated at the end)

Pixel-centre convention: a mask pixel (col, row) covers [col, col+1) x [row, row+1) in
continuous coordinates, so its centre sits at (col + 0.5, row + 0.5). Contours are traced
through pixel centres, hence the +0.5 when going mask -> level 0 and the -0.5 on the way back.
Without it every object would be shifted half a mask pixel up-left (tens of level-0 pixels
when the mask is a heavily downsampled thumbnail).
"""

import json
import uuid

import cv2
import numpy as np


def _as_scale(downsample):
    """float -> (s, s); (sx, sy) -> (sx, sy). Level-0 pixels per mask pixel."""
    if isinstance(downsample, (tuple, list, np.ndarray)):
        return float(downsample[0]), float(downsample[1])
    return float(downsample), float(downsample)


# =================================================================================
# mask -> GeoJSON
# =================================================================================
def mask_to_geojson(
    mask: np.ndarray,
    downsample=1.0,
    offset_xy: tuple = (0, 0),
    min_area_px: float = 0.0,
    simplify_eps: float = 0.0,
) -> list:
    """
    mask         : 2D array (H, W). Binary (0 / >0) -> one object per connected component.
                   Integer label image with several labels -> one object per label (instances stay separate).
    downsample   : level-0 pixels per mask pixel. A float, or (sx, sy) when x and y differ slightly
                   (e.g. (svs.dimensions[0] / mask_w, svs.dimensions[1] / mask_h)).
    offset_xy    : (x, y) of the mask's top-left corner in level-0 pixels (for ROI masks).
    min_area_px  : drop objects smaller than this area, measured in mask pixels.
    simplify_eps : Douglas-Peucker tolerance in mask pixels (0 = off).
    Returns a list of GeoJSON Feature dicts, each with a unique uuid4 "id".
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {mask.shape}")

    labels = np.unique(mask)
    labels = labels[labels != 0]
    if len(labels) > 1:
        parts = [(mask == l).astype(np.uint8) for l in labels]
    else:
        parts = [(mask > 0).astype(np.uint8)]

    sx, sy = _as_scale(downsample)
    ox, oy = offset_xy
    features = []

    for part in parts:
        # RETR_CCOMP -> two-level hierarchy: outer contours + their holes
        contours, hierarchy = cv2.findContours(part, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None:
            continue
        hierarchy = hierarchy[0]  # rows: [next, prev, first_child, parent]

        for i, cnt in enumerate(contours):
            if hierarchy[i][3] != -1:  # a hole; handled via its parent
                continue
            if cv2.contourArea(cnt) < min_area_px:
                continue

            rings = [cnt]
            child = hierarchy[i][2]
            while child != -1:
                rings.append(contours[child])
                child = hierarchy[child][0]

            coords = []
            for k, ring in enumerate(rings):
                if simplify_eps > 0:
                    ring = cv2.approxPolyDP(ring, simplify_eps, True)
                pts = ring.reshape(-1, 2).astype(np.float64)  # cv2 already gives (x, y)
                if len(pts) < 3:
                    if k == 0:
                        coords = []
                        break
                    continue  # degenerate hole
                pts = (pts + 0.5) * np.array([sx, sy]) + np.array([ox, oy], dtype=np.float64)
                pts = np.round(pts, 1)
                coords.append(np.vstack([pts, pts[:1]]).tolist())  # closed ring

            if not coords:
                continue

            features.append({
                "type": "Feature",
                "id": str(uuid.uuid4()),
                "geometry": {"type": "Polygon", "coordinates": coords},
                "properties": {"objectType": "annotation"},
            })

    return features


def save_geojson(features: list, out_path: str) -> str:
    with open(out_path, "w") as f:
        json.dump(features, f)
    return out_path


# =================================================================================
# reading / normalizing (tolerant: our own list format, QuPath FeatureCollection, single Feature)
# =================================================================================
def load_geojson(path: str) -> list:
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if data.get("type") == "FeatureCollection":
            return list(data.get("features", []))
        if data.get("type") == "Feature":
            return [data]
    raise ValueError("Not a GeoJSON list of features, FeatureCollection, or Feature.")


def _polygons_of(feature: dict):
    """Yields each polygon of a Polygon / MultiPolygon feature as a list of rings, each ring an (N, 2) float array."""
    geom = (feature or {}).get("geometry") or {}
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if gtype == "Polygon":
        polys = [coords]
    elif gtype == "MultiPolygon":
        polys = coords
    else:
        return
    for poly in polys or []:
        rings = []
        for ring in poly or []:
            arr = np.asarray(ring, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] >= 2:
                rings.append(arr[:, :2])
        if rings:
            yield rings


def normalize_features(features: list) -> list:
    """
    Keeps only usable Polygon / MultiPolygon features and guarantees each has the keys QuPath
    needs: type=Feature, a unique string id (generated if missing/duplicated), and
    properties.objectType (default "annotation"). Other properties (names, classifications,
    measurements...) are preserved untouched.
    """
    out, seen = [], set()
    for feat in features:
        if not isinstance(feat, dict) or not any(True for _ in _polygons_of(feat)):
            continue
        fid = feat.get("id")
        fid = str(fid) if fid not in (None, "") else str(uuid.uuid4())
        if fid in seen:
            fid = str(uuid.uuid4())
        seen.add(fid)
        props = dict(feat.get("properties") or {})
        props.setdefault("objectType", "annotation")
        out.append({"type": "Feature", "id": fid, "geometry": feat["geometry"], "properties": props})
    return out


def features_extent(features: list):
    """(max_x, max_y) over every vertex, or None if there are none. Used to sanity-check scale on import."""
    mx = my = None
    for feat in features:
        for rings in _polygons_of(feat):
            for ring in rings:
                fx, fy = float(ring[:, 0].max()), float(ring[:, 1].max())
                mx = fx if mx is None else max(mx, fx)
                my = fy if my is None else max(my, fy)
    return None if mx is None else (mx, my)


# =================================================================================
# GeoJSON -> raster
# =================================================================================
def _to_pixel(ring: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """level-0 (x, y) -> integer mask-pixel coordinates (inverse of the +0.5 centre convention)."""
    return np.round(ring * np.array([sx, sy]) - 0.5).astype(np.int32)


def _fill_polygon_into(target: np.ndarray, rings, sx: float, sy: float):
    """Fills one polygon (outer ring, then holes carved back out) into `target` (bool, H x W) via OR."""
    h, w = target.shape
    pix = [_to_pixel(r, sx, sy) for r in rings]
    outer = pix[0]
    x0, y0 = outer.min(axis=0)
    x1, y1 = outer.max(axis=0)
    x0, y0 = max(int(x0), 0), max(int(y0), 0)
    x1, y1 = min(int(x1), w - 1), min(int(y1), h - 1)
    if x1 < x0 or y1 < y0:
        return
    local = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    shift = np.array([x0, y0], dtype=np.int32)
    cv2.fillPoly(local, [outer - shift], 1)
    for hole in pix[1:]:
        cv2.fillPoly(local, [hole - shift], 0)
    target[y0:y1 + 1, x0:x1 + 1] |= local.astype(bool)


def rasterize_feature(feature: dict, shape_hw, level0_size) -> np.ndarray:
    """Boolean mask (shape_hw) of one feature, at whatever resolution shape_hw implies for a slide of level0_size (W, H)."""
    h, w = shape_hw
    sx, sy = w / level0_size[0], h / level0_size[1]
    out = np.zeros((h, w), dtype=bool)
    for rings in _polygons_of(feature):
        _fill_polygon_into(out, rings, sx, sy)
    return out


def rasterize_features(features: list, shape_hw, level0_size) -> np.ndarray:
    """Union of all features as a uint8 0/1 mask."""
    h, w = shape_hw
    sx, sy = w / level0_size[0], h / level0_size[1]
    out = np.zeros((h, w), dtype=bool)
    for feat in features:
        for rings in _polygons_of(feat):
            _fill_polygon_into(out, rings, sx, sy)
    return out.astype(np.uint8)


def gating_mask(features: list, level0_size, max_side: int = 4096) -> np.ndarray:
    """
    Binary mask used by the GC / HistioVessel pipelines to skip tiles that don't touch any
    lymph node. Resolution is chosen so the long side is `max_side` px (never upscaled past
    level 0) - plenty for deciding whether a multi-thousand-pixel tile footprint overlaps an LN.
    """
    w0, h0 = level0_size
    scale = min(1.0, max_side / max(w0, h0))
    shape = (max(1, int(round(h0 * scale))), max(1, int(round(w0 * scale))))
    return rasterize_features(features, shape, level0_size)


def render_contour_png(features: list, shape_hw, level0_size, color_rgb=(128, 128, 128), thickness: int = 2) -> bytes:
    """
    Transparent RGBA PNG (encoded, in memory) containing only the outlines of every feature
    (outer rings and holes) - interiors stay fully transparent so the slide shows through.
    shape_hw is the overlay's pixel size; it must share the slide's aspect ratio because the
    viewer stretches it over the whole slide.
    """
    h, w = shape_hw
    sx, sy = w / level0_size[0], h / level0_size[1]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    r, g, b = (int(c) for c in color_rgb)
    for feat in features:
        for rings in _polygons_of(feat):
            polys = [_to_pixel(ring, sx, sy).reshape(-1, 1, 2) for ring in rings]
            cv2.polylines(rgba, polys, True, (b, g, r, 255), thickness=thickness)  # imencode expects BGRA
    ok, buf = cv2.imencode(".png", rgba)
    if not ok:
        raise RuntimeError("PNG encoding of LN contour overlay failed")
    return buf.tobytes()