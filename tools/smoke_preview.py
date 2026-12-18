"""CPU smoke test for the clearly-labelled synthetic no-checkpoint preview.

This does NOT test model inference and does NOT require checkpoints, datasets,
or user images. It starts app/server.py on CPU, checks that ``/health``
advertises the synthetic preview as non-inference, posts to ``/api/preview``,
and verifies that every generated artefact is named/labeled as synthetic demo.

Usage:
    /usr/bin/python3.12 tools/smoke_preview.py
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("SMOKE_PORT", "7872"))
BASE = f"http://127.0.0.1:{PORT}"
OUT = Path(os.environ.get("SMOKE_TMP", "/tmp/opencode"))
OUT.mkdir(parents=True, exist_ok=True)

HEADER_PX = 26
PREVIEW_SIZE = 512
failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        failures.append(msg)


def http(path: str, method: str = "GET", body: bytes | None = None,
         ctype: str = "application/json"):
    req = urllib.request.Request(BASE + path, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", ctype)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, r.read(), r.headers.get("Content-Type", "")


def dump_log(path: Path, tail: int = 60) -> None:
    if not path.is_file():
        return
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"\n[preview-smoke] --- server output (last {tail} lines) ---")
    for line in lines[-tail:]:
        print("  " + line)
    print("[preview-smoke] --- end server output ---\n")


def _check_labeled_png(label: str, raw: bytes, kind: str) -> None:
    img = Image.open(io.BytesIO(raw))
    check(img.size == (PREVIEW_SIZE, PREVIEW_SIZE + HEADER_PX),
          f"{label} PNG is {PREVIEW_SIZE}x{PREVIEW_SIZE + HEADER_PX} "
          f"(label header added above raw {PREVIEW_SIZE}x{PREVIEW_SIZE})")
    expected_mode = "RGB" if kind == "rgb" else "L"
    check(img.mode == expected_mode,
          f"{label} PNG mode is {img.mode} (expected {expected_mode})")
    header = img.crop((0, 0, img.width, HEADER_PX))
    check(len(header.getcolors(maxcolors=100000) or []) > 1,
          f"{label} PNG has visible burned-in SYNTHETIC DEMO header")
    content = img.crop((0, HEADER_PX, img.width, img.height))
    if kind == "mask":
        values = set(content.getdata())
        check(values <= {0, 255} and len(values) == 2,
              f"{label} raw mask values below header are unchanged binary "
              f"(0/255): {sorted(values)}")
        return values
    if kind == "prob":
        values = set(content.getdata())
        check(len(values) > 1,
              f"{label} raw probability values below header are unchanged "
              f"(non-constant): {sorted(values)}")
        return values
    colors = content.getcolors(maxcolors=1000000) or []
    check(len(colors) > 1, f"{label} raw image content below header is non-constant")
    return None


def main() -> int:
    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    log_path = OUT / "rs_preview_smoke_server.log"
    log_file = open(log_path, "w", encoding="utf-8")
    print(f"[preview-smoke] starting server on port {PORT} (CPU, no checkpoint)")
    proc = subprocess.Popen(
        [sys.executable, "app/server.py", "--port", str(PORT),
         "--no-browser", "--device", "cpu"],
        cwd=str(ROOT), env=env,
        stdout=log_file, stderr=subprocess.STDOUT, text=True,
    )
    run_dir = None
    try:
        health = None
        deadline = time.time() + 90
        while time.time() < deadline:
            if proc.poll() is not None:
                dump_log(log_path)
                raise SystemExit("server exited before becoming ready")
            try:
                _, body, _ = http("/health")
                health = json.loads(body)
                break
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(0.5)
        if health is None:
            raise SystemExit("server did not become ready in 90 s")

        preview = health.get("preview", {})
        print(f"[preview-smoke] /health -> device={health['device']} "
              f"phases={sorted(health.get('phases', {}))} preview={preview.get('mode')}")
        check(health.get("device") == "cpu", "server runs on CPU")
        check(health.get("phases") == {}, "no checkpoint is discovered or required")
        check(preview.get("available") is True, "preview advertised in /health")
        check(preview.get("mode") == "synthetic_preview_not_inference",
              "health labels preview as synthetic_preview_not_inference")
        check(preview.get("checkpoint_required") is False,
              "health states no checkpoint is required")
        check(preview.get("model_inference") is False,
              "health states preview is not model inference")
        check(preview.get("synthetic_demo") is True,
              "health marks preview synthetic_demo")
        check("SYNTHETIC DEMO ONLY" in str(preview.get("notice", "")),
              "health notice clearly says SYNTHETIC DEMO ONLY")

        status, body, ctype = http("/")
        check(status == 200 and b"No-checkpoint preview" in body,
              "GET / serves UI with no-checkpoint preview section")
        check(b"SYNTHETIC DEMO" in body, "UI labels preview as SYNTHETIC DEMO")
        check(b"not model inference" in body, "UI labels preview as not model inference")

        # No image is uploaded or consumed: only analysis parameters are sent.
        payload = {"threshold": 0.5, "gsd_m": 0.30, "min_area_m2": 20}
        print("[preview-smoke] POST /api/preview (generated shapes, no checkpoint)")
        t0 = time.time()
        status, body, _ = http("/api/preview", "POST",
                               json.dumps(payload).encode(), "application/json")
        elapsed = time.time() - t0
        data = json.loads(body)
        check(status == 200, f"/api/preview returned 200 ({elapsed:.2f}s)")
        check(data.get("mode") == "synthetic_preview_not_inference",
              "response mode is synthetic_preview_not_inference")
        check(data.get("synthetic") is True, "response marked synthetic=true")
        check(data.get("synthetic_demo") is True, "response marked synthetic_demo=true")
        check(data.get("checkpoint_used") is False, "response checkpoint_used=false")
        check(data.get("model_inference") is False, "response model_inference=false")
        check("SYNTHETIC DEMO ONLY" in str(data.get("notice", "")),
              "response carries synthetic demo notice")
        check(data.get("phase") is None, "response reports no model phase")
        check("-synthetic-demo" in data.get("run", ""),
              "run directory name contains -synthetic-demo")

        results = data.get("results", [])
        check(len(results) == 1, "one synthetic preview result returned")
        if results:
            r = results[0]
            s = r["stats"]
            print(f"[preview-smoke] stats: {s['instances']} generated buildings, "
                  f"{s['coverage_pct']}% coverage, {s['seconds']}s")
            check(r.get("synthetic") is True, "result marked synthetic")
            check(r.get("mode") == "synthetic_preview_not_inference",
                  "result carries preview mode")
            check(s.get("synthetic") is True and s.get("mode") == data["mode"],
                  "stats marked synthetic with preview mode")
            check(s.get("instances", 0) > 0, "generated buildings present")
            check(s.get("width") == PREVIEW_SIZE and s.get("height_px") == PREVIEW_SIZE,
                  "synthetic preview source is 512x512")
            check(s.get("height_available") is False,
                  "height explicitly unavailable for synthetic preview")

            image_checks = [
                ("input", r["input"]),
                ("overlay", r["overlay"]),
            ]
            for cls in ("building", "water"):
                image_checks.append((f"{cls} mask", r["masks"][cls]))
                image_checks.append((f"{cls} probability", r["probs"][cls]))
            for label, url in image_checks:
                basename = Path(url).name
                check("synthetic-demo" in basename,
                      f"{label} filename is synthetic-demo: {basename}")
                st, raw, ct = http(url)
                check(st == 200 and raw.startswith(b"\x89PNG") and "png" in ct,
                      f"{label} PNG downloads ({len(raw) // 1024} KiB)")
                if st == 200 and raw.startswith(b"\x89PNG"):
                    if label in ("input", "overlay"):
                        kind = "rgb"
                    elif label.endswith(" mask"):
                        kind = "mask"
                    else:
                        kind = "prob"
                    _check_labeled_png(label, raw, kind)

        summary_url = data.get("summary", "")
        check(Path(summary_url).name == "synthetic-demo_summary.csv",
              f"response summary URL is synthetic-demo_summary.csv: {summary_url}")
        st, body, _ = http(summary_url)
        check(st == 200, "synthetic summary CSV downloads")
        rows = list(csv.DictReader(io.StringIO(body.decode("utf-8"))))
        check(bool(rows) and len(rows) == 1, "summary CSV has one result row")
        if rows:
            fieldnames = list(rows[0].keys())
            check("synthetic_demo" in fieldnames,
                  "summary CSV has per-row synthetic_demo marker column")
            check("generated_score" in fieldnames,
                  "summary CSV has generated_score column")
            check("mean_confidence" not in fieldnames,
                  "summary CSV does not label preview score as mean_confidence")
            check(rows[0].get("synthetic_demo") == "SYNTHETIC DEMO",
                  "summary CSV row is marked SYNTHETIC DEMO")
            check(rows[0].get("generated_score", "") != "",
                  "summary CSV generated_score is populated")

        meta_url = data.get("metadata", "")
        check(Path(meta_url).name == "synthetic-demo_preview.json",
              f"response metadata URL is synthetic-demo_preview.json: {meta_url}")
        st, body, _ = http(meta_url)
        meta = json.loads(body)
        check(meta.get("mode") == "synthetic_preview_not_inference" and
              meta.get("checkpoint_used") is False and
              meta.get("model_inference") is False and
              meta.get("synthetic") is True and
              meta.get("synthetic_demo") is True,
              "synthetic-demo metadata marks no checkpoint / not inference")

        # Every exported file under the preview run directory must carry the
        # synthetic-demo marker in its filename.
        run_dir = ROOT / "outputs" / data["run"]
        all_files = sorted(p for p in run_dir.rglob("*") if p.is_file())
        check(bool(all_files), "preview run produces files on disk")
        bad_names = [str(p.relative_to(run_dir)) for p in all_files
                     if "synthetic-demo" not in p.name]
        check(not bad_names, f"all preview export filenames contain synthetic-demo: {bad_names}")
    except BaseException:
        dump_log(log_path)
        raise
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()
        if run_dir is not None and run_dir.is_dir():
            shutil.rmtree(run_dir, ignore_errors=True)

    print()
    if failures:
        print(f"PREVIEW SMOKE FAILED ({len(failures)}):")
        for item in failures:
            print("  - " + item)
        return 1
    print("PREVIEW SMOKE PASSED (synthetic demo only; real inference not tested)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
