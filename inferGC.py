import os
os.environ.setdefault("KERAS_BACKEND", "torch")
import math
import torch
import keras

from itertools import product
from pathlib import Path

import cv2
import numpy as np
import h5py

import ln_geojson as lg  # LN GeoJSON (level-0 coords) -> coarse mask for tile gating

from pathlib import Path 
openslide_path = Path(__file__).resolve().parent / "openslide-win64-20221217" / "bin"

if hasattr(os, "add_dll_directory"):
    with os.add_dll_directory(str(openslide_path)):
        import openslide
else:
    import openslide

from skimage import color, morphology, img_as_float, measure
from skimage.morphology import disk


# =================================================================================
# 1. Custom Keras layers required to load the .keras checkpoint
# =================================================================================
class Linear(keras.layers.Layer):
    def __init__(self, units=32, input_shape=None, name=None, **kwargs):
        super(Linear, self).__init__(trainable=True, name=name)
        self.op_shape = input_shape
        self.units = units

    def build(self, input_shape):
        self.b = self.add_weight(
            name="b",
            shape=(self.units,),
            initializer=keras.initializers.RandomNormal(mean=0.0, stddev=0.01),
            trainable=True
        )
        super(Linear, self).build(input_shape)

    def get_config(self):
        config = super(Linear, self).get_config()
        config['units'] = self.units
        config['input_shape'] = self.op_shape
        return dict(list(config.items()))

    def call(self, inputs):
        return keras.layers.LeakyReLU(alpha=0.01)(
            inputs + keras.ops.broadcast_to(self.b, [self.op_shape[0], self.op_shape[1], self.units])
        )


class Conv2DMP(keras.layers.Layer):
    def __init__(self, nofmaps, kernel_size, activation, name=None, **kwargs):
        name = name.replace("_wrapper", "")  # On load we get _wrapper twice => remove
        super(Conv2DMP, self).__init__(trainable=True, name=name + "_wrapper")

        self.nofmaps = nofmaps
        self.activation = activation
        self.kernel_size = kernel_size
        self.conv = keras.layers.Conv2D(nofmaps, kernel_size=(5, 5), activation=activation,
                                         kernel_initializer='he_normal', padding='valid', name=name)

    def build(self, input_shape):
        super(Conv2DMP, self).build(input_shape)

    def get_config(self):
        config = super(Conv2DMP, self).get_config()
        config['nofmaps'] = self.nofmaps
        config['activation'] = self.activation
        config['kernel_size'] = self.kernel_size
        return dict(list(config.items()))

    def call(self, inputs):
        return self.conv(keras.ops.pad(inputs, pad_width=((0, 0), (2, 2), (2, 2), (0, 0)), mode="reflect"))


# =================================================================================
# 2. Model loading — deferred, never runs at import time
# =================================================================================
DEFAULT_MODEL_PATH = "DL_models/GC_UNET_ND.keras"


def load_gc_model(model_path: str = DEFAULT_MODEL_PATH):
    """Loads the GC/histio tissue-type U-Net. Call once and reuse — loading is slow."""
    return keras.models.load_model(
        model_path, compile=False,
        custom_objects={'Linear': Linear, 'Conv2DMP': Conv2DMP}
    )


# =================================================================================
# 2b. GPU detection, multi-GPU wrapping, and batch-size autotuning
# =================================================================================
def detect_gpus() -> list:
    """Returns a list of dicts (one per visible CUDA GPU): {index, name, total_memory_gb}.
    Empty list if CUDA isn't available."""
    if not torch.cuda.is_available():
        return []
    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gpus.append({
            "index": i,
            "name": props.name,
            "total_memory_gb": round(props.total_memory / (1024 ** 3), 1),
        })
    return gpus


def prepare_inference_model(model, use_multi_gpu: bool = True, log_cb=None):
    """
    Picks a device (CUDA if available, else CPU), moves the model onto it, and — if
    more than one GPU is visible and use_multi_gpu is True — wraps it in
    torch.nn.DataParallel so tile batches get split across all visible GPUs.

    Returns (device, predict_fn) where predict_fn(np_batch) -> np.ndarray runs a
    forward pass and returns the result as a numpy array, hiding the single-GPU vs
    multi-GPU vs CPU distinction from the caller.

    Caveat: this relies on Keras's torch backend making `model` a genuine
    torch.nn.Module (true as of Keras 3 with KERAS_BACKEND=torch), so DataParallel
    can wrap it directly. This works cleanly for a plain feed-forward U-Net with no
    batch-dependent layers (e.g. no BatchNorm — this model's custom layers normalize
    per-sample, so splitting the batch across GPUs is safe). If wrapping ever fails
    for a future model architecture, this falls back to a single device automatically
    rather than raising.
    """
    def _log(msg):
        if log_cb is not None:
            log_cb(msg)

    gpus = detect_gpus()

    if not gpus:
        _log("No CUDA GPU detected — running on CPU.")
        device = torch.device("cpu")

        def predict_fn(np_batch):
            return model.predict(np_batch, verbose=0)

        return device, predict_fn

    device = torch.device("cuda:0")
    model.to(device)

    if use_multi_gpu and len(gpus) > 1:
        try:
            wrapped = torch.nn.DataParallel(model, device_ids=[g["index"] for g in gpus])
            wrapped.to(device)
            names = ", ".join(f"{g['name']} ({g['total_memory_gb']} GB)" for g in gpus)
            _log(f"Using {len(gpus)} GPUs in parallel: {names}")

            def predict_fn(np_batch):
                tensor = torch.from_numpy(np_batch).to(device=device, dtype=torch.float32)
                with torch.no_grad():
                    out = wrapped(tensor)
                return out.detach().cpu().numpy()

            return device, predict_fn
        except Exception as e:
            _log(f"Multi-GPU wrapping failed ({e}); falling back to single GPU {gpus[0]['name']}.")

    _log(f"Using 1 GPU: {gpus[0]['name']} ({gpus[0]['total_memory_gb']} GB)")

    def predict_fn(np_batch):
        return model.predict(np_batch, verbose=0)

    return device, predict_fn


def autotune_batch_size(predict_fn, tile_shape, device, start_batch: int = 4, max_batch: int = 128, log_cb=None) -> int:
    """
    Probes how large a batch the current device(s) can handle by doubling the batch
    size with dummy input until a forward pass fails (out-of-memory) or max_batch is
    reached, then backs off by 25% for headroom (other tensors — the h5 canvas
    buffers, etc. — are alive at the same time and need their own memory).

    On CPU there's no meaningful memory ceiling to probe this way, so this just
    returns start_batch unchanged.
    """
    def _log(msg):
        if log_cb is not None:
            log_cb(msg)

    if device.type != "cuda":
        return start_batch

    batch = start_batch
    best = 1
    while batch <= max_batch:
        dummy = None
        try:
            dummy = np.zeros((batch, *tile_shape), dtype=np.float32)
            _ = predict_fn(dummy)
            best = batch
            batch *= 2
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                break
            raise
        finally:
            del dummy
            for i in range(torch.cuda.device_count()):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()

    safe = max(1, int(best * 0.75))
    _log(f"Auto-tuned batch size: {safe} (probed up to {best} before backing off for headroom)")
    return safe


# =================================================================================
# 3. Preprocessing / colorization helpers
# =================================================================================
def imgnorm(img: np.ndarray) -> np.ndarray:
    """Convert an RGB image from [0, 255] to [-1, 1]."""
    return (img.astype(np.float32) / 127.5) - 1.0


DEFAULT_CHANCOLORS = {
    0: [0, 0, 255],   # class 0 -> blue
    1: [0, 0, 0],     # class 1 -> black
}


def colorize_canvas(canvas: np.ndarray, chancolors: dict = DEFAULT_CHANCOLORS) -> np.ndarray:
    """
    Map a 2D array of class indices to a 3-channel RGB image.
    canvas: (H, W) array of integer class labels
    chancolors: dict {class_index: [R, G, B]}
    """
    canvas_3d = np.zeros((canvas.shape[0], canvas.shape[1], 3), dtype=np.uint8)
    for cls, rgb in chancolors.items():
        canvas_3d[canvas == cls] = rgb
    return canvas_3d


def make_tissue_from_wsi(thumb, percentage=75, shift=1):
    """Texture-based tissue/background mask from a thumbnail. Not used in the main
    pipeline below, kept as a standalone utility in case it's wired in later."""
    rgb = img_as_float(thumb)
    gray = color.rgb2gray(rgb)

    shifts = [
        gray[:, shift:] - gray[:, :-shift],
        gray[shift:, :] - gray[:-shift, :],
        gray[shift:, shift:] - gray[:-shift, :-shift],
        gray[:-shift, shift:] - gray[shift:, :-shift],
    ]

    texture = np.zeros_like(gray, dtype=np.float32)
    texture_channeled = np.zeros((*gray.shape, len(shifts)), dtype=np.float32)

    for idx, s in enumerate(shifts):
        padded = np.pad(np.abs(s), pad_width=shift, mode='edge')[:gray.shape[0], :gray.shape[1]]
        texture_channeled[:, :, idx] = padded
        texture += padded

    texture /= len(shifts)
    nonzero_shift_pixels = np.amin(texture_channeled, axis=-1) > 0
    tex_vals = texture[texture > 0]

    if tex_vals.size == 0:
        return np.zeros_like(texture, dtype=np.uint8)

    tG = np.percentile(tex_vals, percentage)
    mask = (texture > tG).astype(np.uint8)
    mask = mask & nonzero_shift_pixels

    mask = morphology.closing(mask, disk(5))
    mask = morphology.remove_small_holes(mask > 0, area_threshold=3000).astype(np.uint8)
    mask = morphology.closing(mask, disk(5))
    mask = morphology.remove_small_holes(mask > 0, area_threshold=3000).astype(np.uint8)
    mask = morphology.opening(mask, disk(3))
    mask = morphology.closing(mask, disk(5))
    return mask


def get_area(x, mpp=8):
    """Converts a pixel count `x` (at resolution `mpp` microns/pixel) to mm^2."""
    try:
        res_ = round(math.sqrt(x) * mpp, 2)
        res = res_ ** 2
        return res / 1_000_000
    except Exception:
        return np.nan


def postproc_gcmask(gcmask: np.ndarray, gc_target_mpp: float = 8,
                     foreground_class: int = 0, background_class: int = 1) -> np.ndarray:
    """
    Removes small/noisy connected components of the GC class from a GC class-label
    mask (call this on the raw label array, before colorize_canvas). A connected
    region of `foreground_class` pixels is relabeled to `background_class` if its
    real-world area — estimated two ways, from the component's contour and from
    its raw pixel count, at `gc_target_mpp` microns/pixel — comes out under
    0.005 mm^2 by either estimate.

    Note: skimage.measure.label treats any nonzero value as foreground and 0 as
    background by default — it does NOT know which of your class values means
    "GC". Labeling gccanvas directly (instead of `gccanvas == foreground_class`)
    would silently label connected regions of whichever class happens to be
    nonzero, which is wrong whenever the GC class isn't 1. This function labels
    the foreground_class explicitly so it works regardless of which integer value
    that class happens to be.
    """
    gccanvas = gcmask.copy()  # ndarrays don't have .deepcopy(); .copy() is the equivalent
    gc_labeled = measure.label(gccanvas == foreground_class)

    for xx in range(1, gc_labeled.max() + 1):
        component_mask = ((gc_labeled == xx) * 1).astype(np.uint8)
        contours, _ = cv2.findContours(component_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue  # shouldn't happen for a non-empty labeled component, but stay defensive
        cnt = max(contours, key=cv2.contourArea)  # in case a component yields multiple contours
        gcarea = cv2.contourArea(cnt)
        gcarea2 = component_mask.sum()

        if get_area(gcarea, mpp=gc_target_mpp) < 0.005 or get_area(gcarea2, mpp=gc_target_mpp) < 0.005:
            gccanvas[gc_labeled == xx] = background_class

    return gccanvas


# =================================================================================
# 3b. Optional LN-mask-based tile gating
# =================================================================================
def find_ln_geojson_path(target_dir: str, stem: str):
    """
    Best-effort guess at the LN GeoJSON for this slide, assuming the app.py project
    folder convention: target_dir is <project_dir>/germc, so the LN GeoJSON lives in
    the sibling <project_dir>/lymphnode/<stem>_LN.geojson. Returns None if nothing
    is found there — this is only a convenience default; callers can always pass
    ln_geojson_path explicitly to run_gc_segmentation to override it.
    """
    candidate = Path(target_dir).parent / "lymphnode" / f"{stem}_LN.geojson"
    return candidate if candidate.is_file() else None


# =================================================================================
# 4. Main GC/histio sliding-window inference over a single WSI
# =================================================================================
def run_gc_segmentation(
    slide_path: str,
    model,
    target_dir: str,
    output_stem: str = None,
    tiledims=(1024, 512),
    stride_overlap_px: int = 64,
    batch_size=None,
    use_multi_gpu: bool = True,
    buffer_h_px: int = 0,
    buffer_w_px: int = 0,
    mpp1: float = 2,
    power1: float = 5,
    chancolors: dict = None,
    gc_target_mpp: float = 8,
    ln_geojson_path: str = None,
    auto_detect_ln_mask: bool = True,
    background_class: int = 1,
    gc_foreground_class: int = 0,
    progress_cb=None,
    log_cb=None,
) -> Path:
    """
    Runs the tile-based GC/histio U-Net over a whole-slide image and writes a
    colorized, 4x-downsampled PNG mask into `target_dir`, with small/noisy
    connected components removed via postproc_gcmask before colorizing.

    slide_path: path to the .svs/.tif/.tiff file
    model: a loaded Keras model (see load_gc_model)
    target_dir: output directory for the mask PNG (created if missing)
    output_stem: filename stem for the output PNG (defaults to the slide's own stem)
    batch_size: fixed batch size, or None (default) to auto-detect the largest safe
                batch size for the available GPU(s) via a quick memory probe
    use_multi_gpu: if multiple CUDA GPUs are visible, split each batch across all of
                   them via torch.nn.DataParallel (ignored on CPU or with 1 GPU)
    gc_target_mpp: microns/pixel used by postproc_gcmask's real-world area estimate
                   when deciding which connected components count as too small to
                   keep (currently a fixed 0.005 mm^2 threshold inside that function)
    ln_geojson_path: path to an existing LN GeoJSON for this slide (as written by
                  inferLN.py, level-0 pixel coordinates). If given (or auto-detected —
                  see auto_detect_ln_mask), tiles whose footprint falls entirely
                  outside every lymph-node polygon are skipped before
                  inference, since GC/germinal-centre calling only matters inside
                  lymph node tissue. Skipped tiles never reach the model and never
                  count toward progress_cb's total.
    auto_detect_ln_mask: if ln_geojson_path isn't given, look for one at the
                  conventional path used by app.py's project folders (see
                  find_ln_geojson_path); set False to disable this lookup entirely.
    background_class: the class index assigned to any pixel that was never
                  written to during inference (the +1024 padding fringe always,
                  plus everything outside the LN mask when tile gating is active).
                  Without this override, argmax on an untouched all-zero pixel
                  silently returns 0 — indistinguishable from a real class-0
                  prediction. Defaults to 1, matching DEFAULT_CHANCOLORS' "not GC"
                  (black) class; change this if your chancolors/class convention differs.
    gc_foreground_class: which class index postproc_gcmask treats as "GC" when
                  finding small connected components to remove. Defaults to 0,
                  matching DEFAULT_CHANCOLORS' "GC" (blue) class; must match
                  background_class's counterpart if your class convention differs
                  (they should never be equal).
    progress_cb: optional callable(done, total) invoked once per processed tile,
                 so a caller (e.g. a GUI) can render a progress bar / ETA
    log_cb: optional callable(str) invoked with one-off informational messages
            (which device(s) were selected, the auto-tuned batch size, LN-mask
            tile-filtering stats)
    Returns the path to the written PNG.
    """
    os.makedirs(target_dir, exist_ok=True)
    stem = output_stem or Path(slide_path).stem
    output_name = os.path.join(target_dir, stem + "_GC_mask.png")
    output_h5name = os.path.join(target_dir, stem + "_GC_scratch.h5")

    if ln_geojson_path is None and auto_detect_ln_mask:
        auto_path = find_ln_geojson_path(target_dir, stem)
        if auto_path is not None:
            ln_geojson_path = str(auto_path)

    stridex = tiledims[0] - stride_overlap_px
    stridey = tiledims[1] - stride_overlap_px

    buf_h = buffer_h_px // 8
    buf_w = buffer_w_px // 8

    chancolors = chancolors or DEFAULT_CHANCOLORS

    device, predict_fn = prepare_inference_model(model, use_multi_gpu=use_multi_gpu, log_cb=log_cb)
    if batch_size is None:
        tile_shape = (tiledims[0], tiledims[1], 3)  # matches the imgnorm'd tile fed to predict_fn
        batch_size = autotune_batch_size(predict_fn, tile_shape, device, log_cb=log_cb)

    svs = openslide.open_slide(slide_path)
    magnification = int(svs.properties[openslide.PROPERTY_NAME_OBJECTIVE_POWER])
    downscale_rate1 = int(magnification // power1)
    downscales = [(l, d) for l, d in enumerate(svs.level_downsamples)]
    lvl1, downscale1 = [i for i in downscales if int(i[1]) <= downscale_rate1][-1]

    magn_rate1 = int(int(downscale_rate1) / int(downscale1))
    level_size1 = [int(i * magn_rate1) for i in tiledims]
    x, y = [int(i) for i in svs.dimensions]
    canv1 = y // downscale_rate1
    canv2 = x // downscale_rate1

    h5f = h5py.File(output_h5name, "w")
    try:
        canvas = h5f.create_dataset(
            "canvas",
            shape=(canv1 + 1024, canv2 + 1024, 2),
            dtype=np.float16,
            chunks=(1024, 512, 2),
        )
        # Tracks which pixels actually received a prediction. Without this, argmax
        # on an untouched (still-all-zero) pixel silently returns class index 0 —
        # indistinguishable from a real class-0 prediction. That's always been a
        # latent issue for the +1024 padding fringe at the slide edges, but with
        # LN-mask tile gating now skipping large swaths of the canvas, it would
        # otherwise paint the entire skipped area as false GC-positive.
        pixeltracker = h5f.create_dataset(
            "pixeltracker",
            shape=(canv1 + 1024, canv2 + 1024),
            dtype=np.uint8,
            chunks=(1024, 512),
        )

        xmin, ymin, xmax, ymax = 0, 0, y, x
        xmin = int(xmin / downscale_rate1)
        ymin = int(ymin / downscale_rate1)
        xmax = int(xmax / downscale_rate1)
        ymax = int(ymax / downscale_rate1)
        coords = list(product(
            range(max(0, xmin - 100), min(xmax + 100, canv1), stridex),
            range(max(ymin - 100, 0), min(ymax + 100, canv2), stridey)
        ))

        width, height = [float(i) for i in svs.dimensions]  # (W, H) at level-0
        tile_h0 = tiledims[0] * downscale_rate1
        tile_w0 = tiledims[1] * downscale_rate1

        # Optional LN gating: rasterize the LN GeoJSON (level-0 coordinates) once into a
        # coarse binary mask and derive its scale relative to full-resolution (level-0)
        # coordinates from the mask's own pixel dimensions.
        #
        # The mask is static across all candidate tiles, so rather than asking
        # np.any() to rescan a (potentially large) mask rectangle per tile, we
        # precompute a summed-area table (integral image) once: a rectangle's
        # nonzero-pixel count then comes from 4 array lookups + arithmetic,
        # independent of the rectangle's size.
        ln_mask = None
        ln_integral = None
        ln_scale_x = ln_scale_y = None
        if ln_geojson_path is not None and os.path.isfile(ln_geojson_path):
            try:
                ln_features = lg.load_geojson(str(ln_geojson_path))
                ln_mask = lg.gating_mask(ln_features, (width, height))
            except Exception as e:
                ln_mask = None
                if log_cb is not None:
                    log_cb(f"Warning: could not read LN GeoJSON at {ln_geojson_path} ({e}); proceeding without LN-based tile filtering.")
            if ln_mask is not None:
                mask_h, mask_w = ln_mask.shape[:2]
                ln_scale_x = mask_w / width
                ln_scale_y = mask_h / height
                ln_binary = (ln_mask > 0).astype(np.uint8)
                ln_integral = cv2.integral(ln_binary, sdepth=cv2.CV_32S)  # shape (mask_h+1, mask_w+1)
                if log_cb is not None:
                    log_cb(f"Found LN GeoJSON ({len(ln_features)} objects) — restricting GC tiles to lymph-node regions.")

        tile_coords = []
        for (xx, yy) in coords:
            x0 = int(yy * downscale_rate1)
            y0 = int(xx * downscale_rate1)
            x1 = min(width, x0 + tile_w0)
            y1 = min(height, y0 + tile_h0)
            if x1 <= x0 or y1 <= y0:
                continue
            my0 = max(0, min(int(y0), height))
            my1 = max(0, min(int(y1), height))
            mx0 = max(0, min(int(x0), width))
            mx1 = max(0, min(int(x1), width))
            if my1 <= my0 or mx1 <= mx0:
                continue

            if ln_integral is not None:
                lnx0 = max(0, min(int(mx0 * ln_scale_x), ln_mask.shape[1]))
                lnx1 = max(lnx0 + 1, min(int(math.ceil(mx1 * ln_scale_x)), ln_mask.shape[1]))
                lny0 = max(0, min(int(my0 * ln_scale_y), ln_mask.shape[0]))
                lny1 = max(lny0 + 1, min(int(math.ceil(my1 * ln_scale_y)), ln_mask.shape[0]))

                # O(1) rectangle sum via the integral image, instead of np.any()
                # rescanning the (lny0:lny1, lnx0:lnx1) slice on every tile.
                overlap = (
                    ln_integral[lny1, lnx1]
                    - ln_integral[lny0, lnx1]
                    - ln_integral[lny1, lnx0]
                    + ln_integral[lny0, lnx0]
                )
                if overlap == 0:
                    continue  # tile footprint doesn't overlap any lymph-node region

            tile_coords.append((xx, yy))

        if ln_mask is not None and log_cb is not None:
            log_cb(f"LN-filtered tiles: kept {len(tile_coords)} of {len(coords)} candidate tiles.")

        total_tiles = len(tile_coords)
        done_tiles = 0

        def _process_batch(tilebatch, coordbatch):
            preds = predict_fn(np.array(tilebatch, dtype=np.float32))
            for idx in range(len(tilebatch)):
                histio_pred = preds[idx]
                ph, pw = histio_pred.shape[:2]
                histio_center = histio_pred[buf_h:ph - buf_h, buf_w:pw - buf_w] if (buf_h or buf_w) else histio_pred

                x1, y1 = coordbatch[idx]
                xs = x1 + buf_h
                ys = y1 + buf_w

                ch, cw = histio_center.shape[:2]
                xe = min(xs + ch, canvas.shape[0])
                ye = min(ys + cw, canvas.shape[1])

                ch2 = xe - xs
                cw2 = ye - ys
                if ch2 > 0 and cw2 > 0:
                    canvas[xs:xe, ys:ye] = canvas[xs:xe, ys:ye] + histio_center[:ch2, :cw2]
                    pixeltracker[xs:xe, ys:ye] = pixeltracker[xs:xe, ys:ye] + 1

        tilebatch, coordbatch = [], []
        for (xx, yy) in tile_coords:
            tile = imgnorm(np.array(svs.read_region(
                (int(yy * downscale_rate1), int(xx * downscale_rate1)),
                size=(level_size1[1], level_size1[0]),
                level=lvl1
            ))[:, :, :3])

            if magn_rate1 > 1:
                tile = cv2.resize(tile, (tile.shape[1] // magn_rate1, tile.shape[0] // magn_rate1))

            if (tile.shape[0] == tiledims[0]) and (tile.shape[1] == tiledims[1]):
                tilebatch.append(tile)
                coordbatch.append((xx, yy))

            done_tiles += 1
            if progress_cb is not None:
                progress_cb(done_tiles, total_tiles)

            if len(tilebatch) >= batch_size:
                _process_batch(tilebatch, coordbatch)
                tilebatch, coordbatch = [], []

        if len(tilebatch) > 0:
            _process_batch(tilebatch, coordbatch)
            tilebatch, coordbatch = [], []

        total_h = canvas.shape[0] - 1024
        total_w = canvas.shape[1] - 1024
        out_h = total_h // 4
        out_w = total_w // 4

        # At 4x downsampling the final label array is small — on the order of low
        # tens of MB even for a large slide — so there's no need for a disk-backed
        # memmap here; it's safe to hold the whole thing in RAM. We still read the
        # (potentially much larger) intermediate float16 canvas out of h5 in blocks,
        # to keep peak memory bounded during the argmax+downsize step, but write
        # each block straight into a normal in-memory array instead of a memmap.
        labels_small = np.zeros((out_h, out_w), dtype=np.uint8)
        touched_small = np.zeros((out_h, out_w), dtype=np.uint8)

        block_h = 4096
        assert block_h % 4 == 0  # must divide evenly by the downsample factor below

        for r0 in range(0, total_h, block_h):
            r1 = min(r0 + block_h, total_h)
            block = canvas[r0:r1, :total_w]
            argmaxed = np.argmax(block, axis=-1).astype(np.uint8)

            tracked_block = pixeltracker[r0:r1, :total_w]
            touched_block = (tracked_block > 0).astype(np.uint8) * 255  # 0/255 so INTER_NEAREST stays exact

            block_out_h = (r1 - r0) // 4
            if block_out_h == 0:
                continue  # remaining rows smaller than the downsample factor; nothing to place
            resized = cv2.resize(argmaxed, (out_w, block_out_h), interpolation=cv2.INTER_NEAREST)
            resized_touched = cv2.resize(touched_block, (out_w, block_out_h), interpolation=cv2.INTER_NEAREST)

            out_r0 = r0 // 4
            labels_small[out_r0:out_r0 + block_out_h] = resized
            touched_small[out_r0:out_r0 + block_out_h] = resized_touched

        # A pixel that was never written to (canvas stayed all-zero there) makes
        # argmax silently return class index 0 — indistinguishable from a genuine
        # class-0 (GC-positive) prediction. Force every untouched pixel to the
        # background class instead of trusting that default. This matters everywhere
        # tiles were skipped: the +1024 padding fringe always, and now also the
        # (typically much larger) area outside the LN mask when tile gating is active.
        labels_small[touched_small == 0] = background_class

        # Drop small/noisy connected components before colorizing — operates on the
        # raw class-label array, not the colorized RGB image.
        labels_small = postproc_gcmask(
            labels_small, gc_target_mpp=gc_target_mpp,
            foreground_class=gc_foreground_class, background_class=background_class,
        )

        colored = colorize_canvas(labels_small, chancolors)
        cv2.imwrite(output_name, cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))

        # Raw class-label PNG (single channel, pixel value = class index), saved
        # alongside the colorized visualization. Downstream analytics (e.g. per
        # lymph-node GC area/count) need actual class labels, not RGB pixels that
        # would have to be reverse-mapped through chancolors.
        labels_out_name = os.path.join(target_dir, stem + "_GC_labels.png")
        cv2.imwrite(labels_out_name, labels_small)
    finally:
        h5f.close()
        if os.path.exists(output_h5name):
            os.remove(output_h5name)

    return Path(output_name)


# =================================================================================
# 5. CLI
# =================================================================================
if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="Run GC/histio tissue-type segmentation on a single WSI.")
    parser.add_argument("slide_path", help="Full path to the .svs/.tif/.tiff file to segment")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Path to the .keras model checkpoint")
    parser.add_argument("--target-dir", default="2026SEPTTHistio", help="Output directory for the mask PNG")
    parser.add_argument("--batch-size", type=int, default=None,
                         help="Fixed batch size. Omit to auto-detect the largest safe batch size for the available GPU(s).")
    parser.add_argument("--no-multi-gpu", action="store_true",
                         help="Disable splitting batches across multiple GPUs even if more than one is visible.")
    parser.add_argument("--gc-target-mpp", type=float, default=8,
                         help="Microns/pixel used by postproc_gcmask's small-object area threshold.")
    parser.add_argument("--ln-geojson-path", default=None,
                         help="Path to an existing LN GeoJSON to restrict GC tiling to lymph-node regions. "
                              "Omit to auto-detect via the app.py project-folder convention (see find_ln_geojson_path).")
    parser.add_argument("--no-ln-filter", action="store_true",
                         help="Disable LN-mask-based tile filtering entirely, even if a mask would be auto-detected.")
    parser.add_argument("--background-class", type=int, default=1,
                         help="Class index assigned to pixels never written to during inference "
                              "(padding fringe, and everything outside the LN mask when gating is active).")
    parser.add_argument("--gc-foreground-class", type=int, default=0,
                         help="Class index postproc_gcmask treats as 'GC' when removing small connected components.")
    args = parser.parse_args()

    if not os.path.isfile(args.slide_path):
        sys.exit(f"Slide not found: {args.slide_path}")

    print(f"Loading model: {args.model_path}")
    model = load_gc_model(args.model_path)

    print(f"Slide {os.path.basename(args.slide_path)}")
    out_path = run_gc_segmentation(
        args.slide_path, model, args.target_dir,
        batch_size=args.batch_size,
        use_multi_gpu=not args.no_multi_gpu,
        gc_target_mpp=args.gc_target_mpp,
        ln_geojson_path=args.ln_geojson_path,
        auto_detect_ln_mask=not args.no_ln_filter,
        background_class=args.background_class,
        gc_foreground_class=args.gc_foreground_class,
        progress_cb=lambda done, total: print(f"\r{done}/{total} tiles", end="", flush=True),
        log_cb=print,
    )
    print(f"\nWrote {out_path}")