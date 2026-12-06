#!/usr/bin/env python3
"""Lightweight CPU Photo Indexer -> <target_dir>/_meta/tags.json (v5.2, incremental).

- Indexes every processable image, plus RAW files that have no JPG/HEIC sibling (RAW-only shots,
  analysed via their embedded preview). RAW siblings and sidecars (.xmp/.aae) of an indexed photo
  are listed in its "companions" field so they can be exported together.
- Extracts rich objective metadata: EXIF (camera, focal length, f-number, ISO, GPS city) and
  zero-dependency CV cues (sky_ratio, green_ratio, warm_ratio, skin_ratio, optional face_count,
  auto_hints).
- Supports --apply-tags <patch.json> so the multimodal Agent can batch-write semantic ai_tags
  (美食/人物/景色/天空/建筑/宠物...) & ai_note atomically into _meta/tags.json.
- Photo IDs are STABLE: an existing rel_path keeps its ID across re-indexing; new photos get new IDs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import reverse_geocoder as rg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ANALYSIS_SIZE, INDEX_SCHEMA, RAW_EXTS, build_groups, grid_top_sharpness, iter_files, load_image,
    parse_exif, parse_filename_time,
)

_FACE_CASCADE: cv2.CascadeClassifier | None = None
_FACE_CASCADE_CHECKED = False


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    """Load OpenCV Haar frontal face cascade if present on disk; gracefully return None otherwise."""
    global _FACE_CASCADE, _FACE_CASCADE_CHECKED
    if _FACE_CASCADE_CHECKED:
        return _FACE_CASCADE
    _FACE_CASCADE_CHECKED = True
    candidates = [
        Path(getattr(getattr(cv2, "data", None), "haarcascades", "")) / "haarcascade_frontalface_default.xml",
        Path(__file__).resolve().parent / "haarcascade_frontalface_default.xml",
    ]
    for p in candidates:
        if p.is_file():
            clf = cv2.CascadeClassifier(str(p))
            if not clf.empty():
                _FACE_CASCADE = clf
                break
    return _FACE_CASCADE


def time_of_day(ts_iso: str | None) -> str:
    try:
        h = datetime.fromisoformat(ts_iso).hour if ts_iso else None
    except ValueError:
        h = None
    if h is None:
        return "未知"
    if 5 <= h < 8:
        return "清晨"
    if 8 <= h < 12:
        return "上午"
    if 12 <= h < 16:
        return "午后"
    if 16 <= h < 19:
        return "黄昏日落"
    return "夜晚"


def classify_tone_hsv(hsv: np.ndarray) -> tuple[str, float]:
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mean_v = float(v.mean())
    if mean_v < 65:
        return "暗调夜景", round(mean_v, 1)
    sat_mask = s > 50
    if sat_mask.mean() < 0.15:
        return "中性柔和", round(mean_v, 1)
    hs = h[sat_mask]
    warm = float(((hs <= 26) | (hs >= 165)).mean())
    green = float(((hs >= 35) & (hs <= 85)).mean())
    cool = float(((hs >= 90) & (hs <= 135)).mean())
    if warm >= 0.45:
        return "暖色调", round(mean_v, 1)
    if cool >= 0.42:
        return "冷色调", round(mean_v, 1)
    if green >= 0.42:
        return "绿色自然", round(mean_v, 1)
    return "中性柔和", round(mean_v, 1)


def extract_visual_features(rgb: np.ndarray, hsv: np.ndarray, gray: np.ndarray) -> dict[str, Any]:
    """Zero-dependency CPU visual cues for objective pre-filtering."""
    H, W = rgb.shape[:2]
    top_h = max(1, int(H * 0.45))
    h_top, s_top, v_top = hsv[:top_h, :, 0], hsv[:top_h, :, 1], hsv[:top_h, :, 2]
    blue_sky = (h_top >= 92) & (h_top <= 132) & (s_top >= 30) & (v_top >= 100)
    pale_sky = (h_top >= 88) & (h_top <= 135) & (s_top <= 45) & (v_top >= 205)
    sky_ratio = round(float((blue_sky | pale_sky).mean()), 3)

    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green_ratio = round(float(((h >= 35) & (h <= 85) & (s >= 40) & (v >= 40)).mean()), 3)
    warm_ratio = round(float((((h <= 26) | (h >= 165)) & (s >= 70) & (v >= 60)).mean()), 3)

    # YCrCb skin-tone ratio in central/upper-central portrait zone
    r0, r1 = int(H * 0.10), max(int(H * 0.80), 1)
    c0, c1 = int(W * 0.15), max(int(W * 0.85), 1)
    crop = rgb[r0:r1, c0:c1]
    if crop.size > 0:
        ycrcb = cv2.cvtColor(crop, cv2.COLOR_RGB2YCrCb)
        y_c, cr_c, cb_c = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        skin_mask = (y_c > 60) & (cr_c >= 133) & (cr_c <= 173) & (cb_c >= 77) & (cb_c <= 127)
        skin_ratio = round(float(skin_mask.mean()), 3)
    else:
        skin_ratio = 0.0

    face_count: int | None = None
    clf = _get_face_cascade()
    if clf is not None:
        faces = clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28))
        face_count = int(len(faces))

    return {
        "sky_ratio": sky_ratio,
        "green_ratio": green_ratio,
        "warm_ratio": warm_ratio,
        "skin_ratio": skin_ratio,
        "face_count": face_count,
    }


def derive_auto_hints(rec: dict[str, Any]) -> list[str]:
    """Derive objective Chinese hints from EXIF + CV cues (kept separate from AI-authored ai_tags)."""
    hints: list[str] = []
    feat = rec.get("features") or {}
    sky = feat.get("sky_ratio", 0.0)
    green = feat.get("green_ratio", 0.0)
    warm = feat.get("warm_ratio", 0.0)
    skin = feat.get("skin_ratio", 0.0)
    faces = feat.get("face_count")
    f_num = rec.get("f_number")
    f35 = rec.get("focal_length_35mm")
    iso = rec.get("iso")
    tone = rec.get("color_tone") or ""

    if sky >= 0.20:
        hints.append("蓝天")
    if green >= 0.25:
        hints.append("绿植")
    if faces is not None and faces > 0:
        hints.append("人物")
    elif skin >= 0.14 and sky < 0.25:
        hints.append("疑似人像")
    if warm >= 0.30 and (tone == "暖色调" or (f_num is not None and f_num <= 2.4)):
        hints.append("暖调特写")
    if f35 is not None and f35 <= 24 and (sky >= 0.12 or green >= 0.18):
        hints.append("广角风景")
    if f35 is not None and f35 >= 85:
        hints.append("长焦")
    if f_num is not None and f_num <= 2.2:
        hints.append("大光圈")
    if tone == "暗调夜景" or (iso is not None and iso >= 1600):
        hints.append("暗光夜景")
    return hints


def _format_camera(make: str | None, model: str | None) -> str | None:
    mk, md = (make or "").strip(), (model or "").strip()
    if mk and md:
        return md if md.lower().startswith(mk.lower()) else f"{mk} {md}"
    return md or mk or None


def analyze_image(rec: dict[str, Any]) -> dict[str, Any]:
    path = Path(rec["path"])
    exif = parse_exif(path, want_thumbnail=(rec["kind"] == "raw"))
    if exif["exif_dt"]:
        rec["timestamp"], rec["time_source"] = exif["exif_dt"], "exif"
    else:
        fn_dt, fn_src = parse_filename_time(path.name)
        if fn_dt:
            rec["timestamp"], rec["time_source"] = fn_dt, fn_src
        else:  # low-confidence: mtime changes when files are copied
            rec["timestamp"], rec["time_source"] = datetime.fromtimestamp(path.stat().st_mtime).isoformat(), "mtime"
    rec["time_of_day"] = time_of_day(rec["timestamp"])
    rec["camera"] = _format_camera(exif["make"], exif["model"])
    rec["focal_length"] = exif["focal_length"]
    rec["focal_length_35mm"] = exif["focal_length_35mm"]
    rec["f_number"] = exif["f_number"]
    rec["iso"] = exif["iso"]
    rec["lat"], rec["lon"] = exif["lat"], exif["lon"]
    rec.pop("error", None)
    try:
        im, orig, preview_only = load_image(path, ANALYSIS_SIZE, exif)
        w, h = im.size  # already orientation-corrected
        rec["width"], rec["height"] = orig if orig else (None, None)
        rec["orientation"] = "横图" if w > h * 1.08 else ("竖图" if h > w * 1.08 else "方图")
        rgb = np.asarray(im, dtype=np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        # Sharpness from a tiny RAW preview is meaningless -> None (excluded by --min-sharpness).
        rec["sharpness"] = None if preview_only else round(grid_top_sharpness(gray), 1)
        rec["preview_only"] = preview_only
        rec["color_tone"], rec["brightness"] = classify_tone_hsv(hsv)
        rec["features"] = extract_visual_features(rgb, hsv, gray)
        rec["auto_hints"] = derive_auto_hints(rec)
    except Exception as e:
        rec["error"] = str(e)
    return rec


def build_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "total_images": len(items),
        "raw_only": sum(1 for r in items if r["kind"] == "raw"),
        "with_raw_companion": sum(1 for r in items if any(Path(c).suffix.lower() in RAW_EXTS for c in r["companions"])),
        "errors": sum(1 for r in items if r.get("error")),
        "folders": dict(Counter(r["folder"] for r in items)),
        "orientation": dict(Counter(r.get("orientation", "未知") for r in items)),
        "color_tone": dict(Counter(r.get("color_tone", "未知") for r in items)),
        "time_of_day": dict(Counter(r.get("time_of_day", "未知") for r in items)),
        "cities": dict(Counter(r["city"] for r in items if r.get("city")).most_common(15)),
        "cameras": dict(Counter(r["camera"] for r in items if r.get("camera")).most_common(10)),
        "auto_hints": dict(Counter(h for r in items for h in r.get("auto_hints", [])).most_common(15)),
        "ai_tags": dict(Counter(t for r in items for t in r.get("ai_tags", [])).most_common(30)),
    }


def save_index_atomic(out_path: Path, payload: dict[str, Any]) -> None:
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)  # atomic: never leaves a half-written index (would lose ai_tags/IDs)


def apply_ai_tags(out_path: Path, patch_path: Path, tag_mode: str) -> None:
    if not out_path.exists():
        raise SystemExit(f"Index not found: {out_path} (run index_photos.py --target-dir first)")
    data = json.loads(out_path.read_text(encoding="utf-8"))
    patch = json.loads(patch_path.read_text(encoding="utf-8"))
    if isinstance(patch, dict) and "items" in patch and isinstance(patch["items"], dict):
        patch = patch["items"]
    if not isinstance(patch, dict):
        raise SystemExit("Patch JSON must be an object mapping photo_id -> ['tag', ...] or {'ai_tags': [...], 'ai_note': '...'}")

    by_id = {it["id"]: it for it in data.get("items", []) if it.get("id")}
    updated, unknown = 0, []
    for pid, val in patch.items():
        it = by_id.get(pid)
        if not it:
            unknown.append(pid)
            continue
        if isinstance(val, list):
            new_tags, new_note = [str(t).strip() for t in val if str(t).strip()], None
        elif isinstance(val, dict):
            raw_tags = val.get("ai_tags")
            new_tags = [str(t).strip() for t in raw_tags if str(t).strip()] if isinstance(raw_tags, list) else None
            new_note = str(val["ai_note"]).strip() if "ai_note" in val and val["ai_note"] is not None else None
        else:
            continue

        if new_tags is not None:
            if tag_mode == "replace":
                it["ai_tags"] = list(dict.fromkeys(new_tags))
            else:
                it["ai_tags"] = list(dict.fromkeys([*it.get("ai_tags", []), *new_tags]))
        if new_note is not None:
            it["ai_note"] = new_note
        updated += 1

    data["summary"] = build_summary(data.get("items", []))
    save_index_atomic(out_path, data)
    print(f"Applied AI tags ({tag_mode}) to {updated} photo(s) in {out_path}.")
    if unknown:
        print(f"WARNING: {len(unknown)} unknown photo ID(s) ignored: {unknown[:20]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight CPU photo indexer -> _meta/tags.json (v5.2)")
    parser.add_argument("--target-dir", required=True, help="Organized photo directory to index")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="Recompute all entries ignoring cache (IDs/ai_tags still kept)")
    parser.add_argument("--apply-tags", help="Path to JSON patch mapping photo ID -> ai_tags/ai_note (updates tags.json atomically)")
    parser.add_argument("--tag-mode", choices=["merge", "replace"], default="merge", help="How --apply-tags updates existing ai_tags")
    args = parser.parse_args()

    target_root = Path(args.target_dir).resolve()
    out_path = target_root / "_meta" / "tags.json"

    if args.apply_tags:
        apply_ai_tags(out_path, Path(args.apply_tags).resolve(), args.tag_mode)
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)

    cached: dict[str, dict[str, Any]] = {}
    old_schema = None
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            old_schema = old.get("schema_version")
            cached = {it["rel_path"]: it for it in old.get("items", []) if it.get("rel_path")}
        except Exception as e:
            print(f"WARNING: could not read existing index ({e}); rebuilding.")
    recompute_all = args.force or old_schema != INDEX_SCHEMA

    used_ids = {it["id"] for it in cached.values() if it.get("id")}
    next_id = max((int(i[1:]) for i in used_ids if i[1:].isdigit()), default=0) + 1

    items: list[dict[str, Any]] = []
    to_analyze: list[dict[str, Any]] = []
    reused = 0
    for g in build_groups(list(iter_files(target_root))):
        if g["kind"] not in ("image", "raw"):
            continue
        p: Path = g["path"]
        rel = p.relative_to(target_root)
        rel_str = rel.as_posix()
        st = p.stat()
        prev = cached.get(rel_str)
        rec = {
            **(prev or {}),
            "path": str(p.resolve()),
            "rel_path": rel_str,
            "filename": p.name,
            "kind": g["kind"],
            "event": rel.parts[0] if len(rel.parts) >= 2 else target_root.name,
            "folder": rel.parent.name if rel.parent != Path(".") else target_root.name,
            "companions": [c.relative_to(target_root).as_posix() for c, _ in g["companions"]],
            "ai_tags": (prev or {}).get("ai_tags", []),
            "ai_note": (prev or {}).get("ai_note", ""),
        }
        if prev and prev.get("id"):
            rec["id"] = prev["id"]
        else:
            rec["id"] = f"P{next_id:04d}"
            next_id += 1
        unchanged = prev and prev.get("size_bytes") == st.st_size and prev.get("mtime_ns") == st.st_mtime_ns
        rec["size_bytes"], rec["mtime_ns"] = st.st_size, st.st_mtime_ns
        if unchanged and not recompute_all and prev.get("color_tone") and "features" in prev:
            reused += 1
        else:
            to_analyze.append(rec)
        items.append(rec)

    if to_analyze:
        print(f"Indexing {len(to_analyze)} photo(s) (reused {reused}) ...")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(analyze_image, to_analyze))
        gps_recs = [r for r in to_analyze if r.get("lat") is not None and r.get("lon") is not None]
        if gps_recs:
            geos = rg.search([(r["lat"], r["lon"]) for r in gps_recs], mode=1)
            for r, g in zip(gps_recs, geos):
                r["geo"] = {"name": g.get("name", ""), "admin1": g.get("admin1", ""), "cc": g.get("cc", "")}
                r["city"] = f"{g.get('admin1', '')} {g.get('name', '')}".strip()
        for r in to_analyze:
            r.setdefault("geo", None)
            r.setdefault("city", None)
    else:
        print(f"All {reused} photos up-to-date in cache.")

    items.sort(key=lambda r: (r.get("timestamp") or "", r["rel_path"]))
    summary = build_summary(items)
    payload = {"schema_version": INDEX_SCHEMA, "root": str(target_root), "summary": summary, "items": items}
    save_index_atomic(out_path, payload)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved lightweight index: {out_path}")


if __name__ == "__main__":
    main()
