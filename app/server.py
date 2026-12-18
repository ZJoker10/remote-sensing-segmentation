"""Local upload-and-segment web app (standard library only, no extra deps).

Run:
    venv\\Scripts\\python.exe app\\server.py --port 7860
or double-click start_app.bat.

Design notes:
  * Uploads arrive as base64 JSON, so no multipart parser and no `cgi` module
    (removed in Python 3.13).
  * One model instance is cached and a lock serialises inference, which keeps
    VRAM use predictable on a laptop GPU.
  * Every run writes to outputs/<timestamp>/ so results survive a refresh and
    can be zipped and handed in.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rs_core.inference import CLASS_ORDER, predict_probs    # noqa: E402
from rs_core.model import (                                # noqa: E402
    CLASSES,
    HEIGHT_AVAILABLE,
    HEIGHT_METHOD,
    HEIGHT_NOTE,
    available_phases,
    checkpoint_diagnostics,
    class_status,
    load_config,
    load_model,
)
from rs_core.postprocess import analyse              # noqa: E402
from rs_core.visualize import mask_png, overlay, prob_png  # noqa: E402

MAX_BODY_BYTES = 160 * 1024 * 1024
APP_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs"

# Clearly-labelled no-checkpoint demo mode. It never loads a model and never
# consumes user uploads: both the scene and the ``probability`` maps are
# generated from scratch for UI/demo verification only.
PREVIEW_MODE = "synthetic_preview_not_inference"
PREVIEW_SIZE = 512
PREVIEW_HEADER_PX = 26
PREVIEW_NOTICE = ("SYNTHETIC DEMO ONLY: generated shapes, no checkpoint "
                  "loaded, not model inference and not a segmentation score.")
PREVIEW_STEM = "synthetic-demo_scene"

CONFIG = load_config()
MODEL_LOCK = threading.Lock()
MODEL_CACHE: dict[int, torch.nn.Module] = {}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model(phase: int) -> torch.nn.Module:
    model = MODEL_CACHE.get(phase)
    if model is None:
        print(f"[app] loading phase {phase} model on {DEVICE} ...")
        t0 = time.time()
        model = load_model(phase, CONFIG, DEVICE)
        model.eval()
        MODEL_CACHE[phase] = model
        print(f"[app] phase {phase} ready in {time.time() - t0:.1f}s")
    return model


def decode_upload(data_url: str) -> np.ndarray:
    if "," in data_url and data_url.startswith("data:"):
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    img = Image.open(io.BytesIO(raw))
    return np.array(img.convert("RGB"), dtype=np.uint8)


def _synthetic_preview_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a deterministic synthetic scene and matching shape maps.

    This is not a model prediction: the RGB canvas, building rectangles and
    water region are all drawn programmatically so the preview path has no
    dataset, checkpoint, or user-image dependency.
    """
    size = PREVIEW_SIZE
    yy, xx = np.mgrid[0:size, 0:size]
    base = 52 + ((xx // 32 + yy // 32) % 2) * 6
    rgb = np.empty((size, size, 3), dtype=np.uint8)
    rgb[..., 0] = base
    rgb[..., 1] = base + 22
    rgb[..., 2] = base - 8

    road = ((xx >= 150) & (xx < 174)) | ((yy >= 210) & (yy < 234))
    rgb[road] = (116, 116, 112)

    buildings = [
        (52, 58, 142, 132, (188, 178, 164)),
        (188, 52, 276, 126, (170, 166, 158)),
        (318, 72, 410, 160, (205, 198, 184)),
        (58, 282, 150, 366, (182, 174, 160)),
        (206, 298, 312, 380, (194, 187, 174)),
    ]
    building_mask = np.zeros((size, size), dtype=bool)
    for x0, y0, x1, y1, color in buildings:
        # soft shadow strip for a plausible synthetic aerial look
        rgb[y0 + 6:y1 + 6, x0 + 8:x1 + 8] = np.maximum(
            rgb[y0 + 6:y1 + 6, x0 + 8:x1 + 8].astype(np.int16) - 28, 0
        ).astype(np.uint8)
        building_mask[y0:y1, x0:x1] = True
        rgb[y0:y1, x0:x1] = color
        rgb[y0:y0 + 4, x0:x1] = (128, 122, 112)

    water_mask = ((xx > 372) & (yy > 250)) | ((yy > 420) & (xx > 250))
    rgb[water_mask] = (34, 92, 142)
    stripe = water_mask & (((xx + yy) // 14) % 2 == 0)
    rgb[stripe] = (42, 108, 162)
    building_mask &= ~water_mask

    building_prob = np.where(building_mask, 0.93, 0.02).astype(np.float32)
    water_prob = np.where(water_mask, 0.89, 0.02).astype(np.float32)
    return rgb, building_prob, water_prob


def _label_preview_image(img: Image.Image, detail: str) -> Image.Image:
    """Prepend a visible SYNTHETIC DEMO header without touching image pixels.

    Extending the canvas keeps the original generated mask/probability values
    byte-for-byte intact in the lower region for standalone preview exports.
    """
    label = f"SYNTHETIC DEMO - {detail}"
    base = img
    if base.mode not in ("L", "RGB"):
        base = base.convert("RGB")
    if base.mode == "L":
        fill, text_fill = 0, 255
    else:
        fill, text_fill = (25, 16, 4), (255, 207, 138)
    out = Image.new(base.mode, (base.width, base.height + PREVIEW_HEADER_PX),
                    fill)
    out.paste(base, (0, PREVIEW_HEADER_PX))
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, base.width, PREVIEW_HEADER_PX - 1], fill=fill)
    draw.text((8, 7), label, fill=text_fill)
    return out


def run_preview(payload: dict) -> dict:
    """Run the generated-shapes preview through the existing analysis/UI code.

    This deliberately reuses ``analyse``, ``overlay``/``mask_png``/``prob_png``
    so the upload UI can be demonstrated without a checkpoint. Every artefact
    is named/header-labeled synthetic-demo, and the preview CSV uses a
    per-row SYNTHETIC DEMO marker and generated_score instead of confidence.
    """
    threshold = float(payload.get("threshold", 0.5))
    min_area = float(payload.get("min_area_m2", 20.0))
    gsd = payload.get("gsd_m")
    gsd = float(gsd) if gsd not in (None, "", 0, "0") else None

    base_name = time.strftime("%Y%m%d-%H%M%S") + "-synthetic-demo"
    run_name = base_name
    counter = 1
    while (OUTPUT_ROOT / run_name).exists():
        counter += 1
        run_name = f"{base_name}-{counter}"
    run_dir = OUTPUT_ROOT / run_name
    for sub in ("masks", "overlays", "prob", "inputs"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rgb, building_prob, water_prob = _synthetic_preview_scene()
    probs = np.stack([building_prob, water_prob], axis=0)
    h, w = rgb.shape[:2]

    analysed = {
        "building": analyse(probs[0], threshold=threshold,
                            gsd_m=gsd, min_area_m2=min_area),
        "water": analyse(probs[1], threshold=threshold,
                         gsd_m=gsd, min_area_m2=min_area),
    }
    masks = {cls: res["mask"] for cls, res in analysed.items()}
    stats = dict(analysed["building"]["stats"])
    water_stats = analysed["water"]["stats"]
    stem = PREVIEW_STEM

    Image.fromarray(rgb).save(run_dir / "inputs" / f"{stem}_input.png")
    _label_preview_image(
        Image.fromarray(rgb), "GENERATED INPUT, NOT MODEL INFERENCE"
    ).save(run_dir / "inputs" / f"{stem}_input_labeled.png")
    _label_preview_image(
        Image.fromarray(overlay(rgb, masks, CLASSES)),
        "GENERATED OVERLAY, NOT MODEL INFERENCE",
    ).save(run_dir / "overlays" / f"{stem}_overlay.png")
    for cls, res in analysed.items():
        _label_preview_image(
            mask_png(res["mask"]), "GENERATED MASK, NOT INFERENCE"
        ).save(run_dir / "masks" / f"{stem}_{cls}_mask.png")
        _label_preview_image(
            prob_png(probs[CLASS_ORDER.index(cls)]),
            "GENERATED SCORE MAP, NOT INFERENCE",
        ).save(run_dir / "prob" / f"{stem}_{cls}_prob.png")

    stats["width"] = w
    stats["height_px"] = h
    stats["seconds"] = round(time.time() - t0, 2)
    stats["classes"] = {
        "building": {
            "coverage_pct": stats["coverage_pct"],
            "instances": stats["instances"],
            "area_m2": stats["total_area_m2"],
            "available": True,
        },
        "water": {
            "coverage_pct": water_stats["coverage_pct"],
            "instances": water_stats["instances"],
            "area_m2": water_stats["total_area_m2"],
            "available": True,
        },
    }
    stats["height"] = {"usable": False,
                       "reason": "synthetic demo does not estimate height"}
    stats["height_available"] = False
    stats["synthetic"] = True
    stats["mode"] = PREVIEW_MODE

    result = {
        "name": f"{stem}.png",
        "stats": stats,
        "instance_list": analysed["building"]["instances"][:500],
        "water_instance_list": analysed["water"]["instances"][:200],
        "input": f"/outputs/{run_name}/inputs/{stem}_input_labeled.png",
        "overlay": f"/outputs/{run_name}/overlays/{stem}_overlay.png",
        "masks": {cls: f"/outputs/{run_name}/masks/{stem}_{cls}_mask.png"
                  for cls in analysed},
        "probs": {cls: f"/outputs/{run_name}/prob/{stem}_{cls}_prob.png"
                  for cls in analysed},
        "synthetic": True,
        "mode": PREVIEW_MODE,
    }

    summary_name = "synthetic-demo_summary.csv"
    summary_path = f"/outputs/{run_name}/{summary_name}"
    with open(run_dir / summary_name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "synthetic_demo", "width", "height",
                         "building_instances", "building_coverage_pct",
                         "building_area_m2", "water_coverage_pct",
                         "water_area_m2", "mean_height_m", "max_height_m",
                         "volume_m3", "generated_score", "seconds"])
        writer.writerow([
            result["name"], "SYNTHETIC DEMO", stats["width"], stats["height_px"],
            stats["instances"], stats["coverage_pct"], stats["total_area_m2"],
            water_stats["coverage_pct"], water_stats["total_area_m2"],
            "", "", "", stats["mean_confidence"], stats["seconds"],
        ])
    metadata = {
        "mode": PREVIEW_MODE,
        "synthetic": True,
        "synthetic_demo": True,
        "checkpoint_used": False,
        "model_inference": False,
        "notice": PREVIEW_NOTICE,
        "input_size_px": [w, h],
        "threshold": threshold,
        "min_area_m2": min_area,
        "gsd_m": gsd,
    }
    metadata_name = "synthetic-demo_preview.json"
    metadata_path = f"/outputs/{run_name}/{metadata_name}"
    with open(run_dir / metadata_name, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[app] synthetic demo {w}x{h} -> "
          f"{stats['instances']} generated buildings, "
          f"{water_stats['instances']} generated water region(s) "
          f"({stats['seconds']}s, no checkpoint)")
    return {
        "run": run_name,
        "results": [result],
        "device": "none (synthetic demo, no model)",
        "phase": None,
        "mode": PREVIEW_MODE,
        "synthetic": True,
        "synthetic_demo": True,
        "checkpoint_used": False,
        "model_inference": False,
        "notice": PREVIEW_NOTICE,
        "summary": summary_path,
        "metadata": metadata_path,
    }


def _resolve_sun(payload: dict) -> tuple[float, float, str] | None:
    """Sun elevation/azimuth for shadow height, from manual values or a timestamp."""
    sun = payload.get("sun") or {}
    if not sun.get("enabled"):
        return None

    if sun.get("mode", "manual") == "computed":
        from datetime import datetime

        from rs_core.height import solar_position

        try:
            when = datetime.fromisoformat(str(sun["when_utc"]).replace("Z", "+00:00"))
            lat = float(sun["lat"])
            lon = float(sun["lon"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"invalid sun position inputs: {exc}") from exc

        pos = solar_position(lat, lon, when)
        if not pos.usable:
            raise ValueError(
                f"sun elevation is {pos.elevation_deg:.1f} deg at that time and place; "
                "shadows are not measurable"
            )
        return pos.elevation_deg, pos.azimuth_deg, "computed"

    try:
        return (float(sun["elevation_deg"]), float(sun["azimuth_deg"]), "manual")
    except (KeyError, ValueError) as exc:
        raise ValueError(f"invalid sun elevation/azimuth: {exc}") from exc


def run_batch(payload: dict) -> dict:
    phase = int(payload.get("phase", 1))
    threshold = float(payload.get("threshold", 0.5))
    min_area = float(payload.get("min_area_m2", 20.0))
    gsd = payload.get("gsd_m")
    gsd = float(gsd) if gsd not in (None, "", 0, "0") else None
    images = payload.get("images") or []
    if not images:
        raise ValueError("no images in request")

    sun = _resolve_sun(payload)

    run_dir = OUTPUT_ROOT / time.strftime("%Y%m%d-%H%M%S")
    (run_dir / "masks").mkdir(parents=True, exist_ok=True)
    (run_dir / "overlays").mkdir(parents=True, exist_ok=True)
    (run_dir / "prob").mkdir(parents=True, exist_ok=True)

    results = []
    with MODEL_LOCK:
        model = get_model(phase)
        for item in images:
            name = Path(item.get("name", "image.png")).name
            t0 = time.time()
            rgb = decode_upload(item["data"])
            h, w = rgb.shape[:2]
            probs = predict_probs(model, rgb, DEVICE)
            n_classes = probs.shape[0]

            # Channel order is fixed by rs_core.inference.CLASS_ORDER.
            analysed = {"building": analyse(probs[0], threshold=threshold,
                                            gsd_m=gsd, min_area_m2=min_area)}
            water_stats = None
            if n_classes > 1:
                analysed["water"] = analyse(probs[1], threshold=threshold,
                                            gsd_m=gsd, min_area_m2=min_area)
                water_stats = analysed["water"]["stats"]

            masks = {cls: res["mask"] for cls, res in analysed.items()}
            stats = dict(analysed["building"]["stats"])

            stem = Path(name).stem
            Image.fromarray(overlay(rgb, masks, CLASSES)).save(
                run_dir / "overlays" / f"{stem}_overlay.png")
            for cls, res in analysed.items():
                mask_png(res["mask"]).save(run_dir / "masks" / f"{stem}_{cls}_mask.png")
                prob_png(probs[CLASS_ORDER.index(cls)]
                         if cls in CLASS_ORDER and CLASS_ORDER.index(cls) < n_classes
                         else probs[0]).save(run_dir / "prob" / f"{stem}_{cls}_prob.png")

            # ── height (shadow geometry, estimate only) ──────────────────────
            height = None
            if sun is not None:
                from rs_core.height import estimate_heights

                elev, azim, source = sun
                try:
                    height = estimate_heights(rgb, analysed["building"]["mask"],
                                              gsd_m=gsd, sun_elevation_deg=elev,
                                              sun_azimuth_deg=azim)
                    height["sun_source"] = source
                except Exception as exc:  # noqa: BLE001 - never fail a whole batch
                    height = {"usable": False, "reason": f"{type(exc).__name__}: {exc}"}
                if height.get("usable"):
                    by_id = {i["id"]: i["height_m"] for i in height["instances"]}
                    for inst in analysed["building"]["instances"]:
                        inst["height_m"] = by_id.get(inst["id"])
            elif gsd is None:
                height = {"usable": False,
                          "reason": "height needs a ground sample distance"}

            stats["width"] = w
            stats["height_px"] = h
            stats["seconds"] = round(time.time() - t0, 2)
            stats["classes"] = {
                "building": {
                    "coverage_pct": stats["coverage_pct"],
                    "instances": stats["instances"],
                    "area_m2": stats["total_area_m2"],
                    "available": True,
                },
                "water": ({
                    "coverage_pct": water_stats["coverage_pct"],
                    "instances": water_stats["instances"],
                    "area_m2": water_stats["total_area_m2"],
                    "available": True,
                } if water_stats else {"available": False,
                                       "reason": "this checkpoint has no water head"}),
            }
            stats["height"] = height if height is not None else {
                "usable": False, "reason": "height not requested"}
            stats["height_available"] = bool(height and height.get("usable"))

            results.append({
                "name": name,
                "stats": stats,
                "instance_list": analysed["building"]["instances"][:500],
                "water_instance_list": (analysed["water"]["instances"][:200]
                                        if water_stats else []),
                "overlay": f"/outputs/{run_dir.name}/overlays/{stem}_overlay.png",
                "masks": {cls: f"/outputs/{run_dir.name}/masks/{stem}_{cls}_mask.png"
                          for cls in analysed},
                "probs": {cls: f"/outputs/{run_dir.name}/prob/{stem}_{cls}_prob.png"
                          for cls in analysed},
            })
            water_txt = (f", water {water_stats['coverage_pct']}%"
                         if water_stats else "")
            height_txt = (f", mean height {height['mean_height_m']} m"
                          if height and height.get("usable") else "")
            print(f"[app] {name} {w}x{h} -> {stats['instances']} buildings, "
                  f"{stats['coverage_pct']}%{water_txt}{height_txt} "
                  f"({stats['seconds']}s)")

    with open(run_dir / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "width", "height", "building_instances",
                         "building_coverage_pct", "building_area_m2",
                         "water_coverage_pct", "water_area_m2",
                         "mean_height_m", "max_height_m", "volume_m3",
                         "mean_confidence", "seconds"])
        for r in results:
            s = r["stats"]
            water = s["classes"]["water"]
            hgt = s["height"] if s.get("height", {}).get("usable") else {}
            writer.writerow([
                r["name"], s["width"], s["height_px"], s["instances"],
                s["coverage_pct"], s["total_area_m2"],
                water.get("coverage_pct"), water.get("area_m2"),
                hgt.get("mean_height_m"), hgt.get("max_height_m"),
                hgt.get("volume_m3"), s["mean_confidence"], s["seconds"],
            ])

    return {"run": run_dir.name, "results": results,
            "device": str(DEVICE), "phase": phase}


class Handler(BaseHTTPRequestHandler):
    server_version = "RemoteSensingApp/1.0"

    def log_message(self, fmt, *args):  # quieter console
        if "/api/segment" not in self.path:
            return
        super().log_message(fmt, *args)

    # ── helpers ──────────────────────────────────────────────────────────────
    def _send(self, status: int, body: bytes, ctype: str):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj: dict):
        self._send(status, json.dumps(obj).encode("utf-8"), "application/json")

    def _serve_file(self, path: Path, ctype: str | None = None):
        if not path.is_file():
            self._json(404, {"error": "not found"})
            return
        ctype = ctype or {
            ".html": "text/html; charset=utf-8",
            ".png": "image/png",
            ".csv": "text/csv",
            ".js": "application/javascript",
            ".css": "text/css",
        }.get(path.suffix.lower(), "application/octet-stream")
        self._send(200, path.read_bytes(), ctype)

    # ── routes ───────────────────────────────────────────────────────────────
    def do_GET(self):
        route = self.path.split("?")[0]
        if route in ("/", "/index.html"):
            self._serve_file(APP_DIR / "index.html")
        elif route == "/health":
            phases = available_phases(CONFIG)
            self._json(200, {
                "device": str(DEVICE),
                "phases": phases,
                "diagnostics": {str(p): checkpoint_diagnostics(p, CONFIG) for p in phases},
                "classes": class_status(CONFIG),
                "height_available": HEIGHT_AVAILABLE,
                "height_method": HEIGHT_METHOD,
                "height_note": HEIGHT_NOTE,
                "gsd_m": CONFIG.get("data", {}).get("gsd_m"),
                "preview": {
                    "available": True,
                    "mode": PREVIEW_MODE,
                    "synthetic_demo": True,
                    "notice": PREVIEW_NOTICE,
                    "checkpoint_required": False,
                    "model_inference": False,
                },
            })
        elif route.startswith("/outputs/"):
            target = (ROOT / route.lstrip("/")).resolve()
            if not str(target).startswith(str(OUTPUT_ROOT.resolve())):
                self._json(403, {"error": "forbidden"})
                return
            self._serve_file(target)
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        route = self.path.split("?")[0]
        if route not in ("/api/segment", "/api/preview"):
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_BODY_BYTES:
                self._json(413, {"error": f"bad payload size: {length}"})
                return
            payload = json.loads(self.rfile.read(length))
            if route == "/api/preview":
                self._json(200, run_preview(payload))
            else:
                self._json(200, run_batch(payload))
        except Exception as exc:  # noqa: BLE001 - surface the error in the UI
            traceback.print_exc()
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})


def main():
    ap = argparse.ArgumentParser(description="Local segmentation web app")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--warm", action="store_true",
                    help="Load the default model before serving")
    ap.add_argument("--no-browser", action="store_true",
                    help="Do not open the browser (used by tests and servers)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="auto = CUDA when available. cpu frees the GPU for training.")
    args = ap.parse_args()

    global DEVICE
    if args.device == "cpu":
        DEVICE = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is unavailable")
        DEVICE = torch.device("cuda")

    print(f"[app] device={DEVICE} | checkpoint dir={ROOT / 'checkpoints'}")
    print(f"[app] phases available: {sorted(available_phases(CONFIG))}")
    if args.warm:
        try:
            get_model(1)
        except Exception as exc:  # noqa: BLE001
            print(f"[app] warm-up skipped: {exc}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"[app] serving {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(1.0), webbrowser.open(url)),
                         daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[app] stopped")


if __name__ == "__main__":
    main()
