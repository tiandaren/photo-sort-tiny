#!/usr/bin/env python3
"""Lightweight CPU-only photo/video organizer (v5.2):
  organize.py scan   <source_dir> --work-dir <work_dir>
  organize.py plan   --work-dir <work_dir> --output-dir <output_dir>
  organize.py apply  --work-dir <work_dir> --mode move|copy
  organize.py rename <target_dir> [--pattern ...] [--apply]
  organize.py undo   <output_dir>/_meta/undo_<ts>.jsonl

RAW files and sidecars (.xmp/.aae/.srt) sharing a base name with a primary file travel with it
and keep a consistent (possibly suffixed) base name. Nothing is ever overwritten.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import reverse_geocoder as rg
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ANALYSIS_SIZE, BUCKET_BAD, BUCKET_CACHE, BUCKET_JUNK, BUCKET_NO_TIME, BUCKET_ORPHAN,
    BUCKET_UNREADABLE, IGNORE_NAMES, UndoLog, base_stem, build_groups, cleanup_empty_dirs, get_font,
    grid_top_sharpness, haversine_km, is_within, iter_files, load_image, media_kind, parse_exif,
    parse_filename_time, parse_video_metadata, read_undo_ops, safe_transfer, sanitize_name, sync_tags_paths,
)

SCREENSHOT_RE = re.compile(r"(screenshot|screen_shot|截屏|截图|snipaste|wechat_image|wx_image|mmexport)", re.IGNORECASE)
EXISTING_DT_PREFIX_RE = re.compile(r"^\d{8}_\d{6}_")
STILL_KINDS = ("image", "raw")
EVENT_ACCENT_COLORS = [
    (70, 130, 210), (75, 165, 120), (205, 140, 60), (165, 95, 190),
    (60, 165, 175), (200, 95, 110), (140, 155, 70), (110, 115, 200),
]


def _rel(p: Path, root: Path) -> str:
    return p.relative_to(root).as_posix()


def inspect_group(group: dict[str, Any], source_root: Path, blur_threshold: float) -> dict[str, Any]:
    path: Path = group["path"]
    kind: str = group["kind"]
    rec: dict[str, Any] = {
        "id": None, "path": str(path.resolve()), "rel_path": _rel(path, source_root), "filename": path.name,
        "kind": kind, "size_bytes": None, "timestamp": None, "time_source": "missing",
        "lat": None, "lon": None, "geo": None, "width": None, "height": None, "sharpness": None,
        "status": "kept", "reason": None,
        "companions": [{"path": str(p.resolve()), "rel_path": _rel(p, source_root), "filename": p.name, "kind": k}
                       for p, k in group["companions"]],
    }
    if kind == "camera_cache":
        rec["status"], rec["reason"] = "camera_cache", "camera_proxy_cache"
    elif kind == "orphan_sidecar":
        rec["status"], rec["reason"] = "orphan_sidecar", "sidecar_without_primary"
    try:
        rec["size_bytes"] = path.stat().st_size
    except OSError as e:
        rec["status"], rec["reason"] = "unreadable", f"stat_failed:{e}"
        return rec
    if rec["status"] != "kept":
        return rec

    if kind in STILL_KINDS:
        exif = parse_exif(path)
        rec["lat"], rec["lon"] = exif["lat"], exif["lon"]
        if exif["exif_dt"]:
            rec["timestamp"], rec["time_source"] = exif["exif_dt"], "exif"
        if kind == "image":
            # RAW files are never auto-culled (their embedded preview is too small to judge).
            has_camera = bool(exif["make"] or exif["model"])
            try:
                im, orig, _ = load_image(path, ANALYSIS_SIZE)
                rec["width"], rec["height"] = orig
                gray = cv2.cvtColor(np.asarray(im, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
                sharp = round(grid_top_sharpness(gray), 2)
                std_dev = float(gray.std())
                dark_r, bright_r = float((gray < 15).mean()), float((gray > 245).mean())
                rec["sharpness"] = sharp
                if SCREENSHOT_RE.search(path.name) and not has_camera:
                    rec["status"], rec["reason"] = "junk", "screenshot_or_chat_filename"
                elif path.suffix.lower() == ".png" and not has_camera:
                    # iPhone screenshots carry EXIF DateTimeOriginal but no camera Make/Model.
                    rec["status"], rec["reason"] = "junk", "png_without_camera_exif"
                elif not has_camera and max(orig) < 480:
                    rec["status"], rec["reason"] = "junk", "low_res_non_camera"
                elif std_dev < 8.0:
                    rec["status"], rec["reason"] = "blurry_or_blank", f"solid_or_blank(std={std_dev:.1f})"
                elif dark_r > 0.92 or bright_r > 0.92:
                    rec["status"], rec["reason"] = "exposure_bad", "extreme_exposure"
                elif sharp < blur_threshold:
                    rec["status"], rec["reason"] = "blurry_or_blank", f"blurry(sharp={sharp}<{blur_threshold})"
            except Exception as e:
                rec["status"], rec["reason"] = "unreadable", f"decode_failed:{e}"
    elif kind == "video":
        vmeta = parse_video_metadata(path)
        rec["lat"], rec["lon"] = vmeta["lat"], vmeta["lon"]
        if vmeta["video_dt"]:
            rec["timestamp"], rec["time_source"] = vmeta["video_dt"], "video_meta"

    if not rec["timestamp"]:
        fn_dt, fn_src = parse_filename_time(path.name)
        if fn_dt:
            rec["timestamp"], rec["time_source"] = fn_dt, fn_src
    return rec


def render_contact_sheet(header: str, image_items: list[dict[str, Any]], out_path: Path, cols: int = 3, rows: int = 3) -> bool:
    if not image_items:
        return False
    max_tiles = cols * rows
    sampled = image_items if len(image_items) <= max_tiles else [image_items[i] for i in np.linspace(0, len(image_items) - 1, max_tiles, dtype=int)]
    actual_rows = math.ceil(len(sampled) / cols)
    tw, th, pad, hdr = 340, 240, 8, 42
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, hdr + actual_rows * th + (actual_rows + 1) * pad), (22, 24, 30))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas.width, hdr], fill=(36, 40, 50))
    draw.text((12, 10), header, fill=(240, 244, 250), font=get_font(17))
    f_cap = get_font(12)
    for i, rec in enumerate(sampled):
        r, c = divmod(i, cols)
        x0, y0 = pad + c * (tw + pad), hdr + pad + r * (th + pad)
        try:
            im, _, _ = load_image(Path(rec["path"]), max(tw, th))
            im.thumbnail((tw, th - 22), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0 + (tw - im.width) // 2, y0 + (th - 22 - im.height) // 2))
        except Exception:
            draw.text((x0 + 10, y0 + 10), "无法预览", fill=(200, 90, 90), font=f_cap)
        ts_short = (rec.get("timestamp") or "")[5:16].replace("T", " ")
        tag = " +RAW" if any(c["kind"] == "raw" for c in rec.get("companions", [])) else (" RAW" if rec["kind"] == "raw" else "")
        draw.rectangle([x0, y0 + th - 22, x0 + tw, y0 + th], fill=(14, 16, 22))
        draw.text((x0 + 6, y0 + th - 19), f"{ts_short} | {rec['filename'][-20:]}{tag}", fill=(200, 208, 220), font=f_cap)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "JPEG", quality=85)
    return True


def render_overview_sheets(
    tiles: list[dict[str, Any]], sheets_dir: Path, cols: int = 4, rows: int = 4,
) -> list[str]:
    """Pack multiple events/scenes into dense overview Contact Sheets to save AI vision tokens."""
    if not tiles:
        return []
    per_sheet = max(1, cols * rows)
    total_sheets = math.ceil(len(tiles) / per_sheet)
    tw, th, pad, hdr = 340, 256, 8, 42
    top_bar, bot_bar = 22, 20
    img_h = th - top_bar - bot_bar
    f_hdr = get_font(17)
    f_top = get_font(12)
    f_bot = get_font(11)
    sheets_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    for s_idx in range(total_sheets):
        chunk = tiles[s_idx * per_sheet: (s_idx + 1) * per_sheet]
        actual_rows = math.ceil(len(chunk) / cols)
        actual_cols = min(cols, len(chunk))
        canvas = Image.new(
            "RGB",
            (actual_cols * tw + (actual_cols + 1) * pad, hdr + actual_rows * th + (actual_rows + 1) * pad),
            (20, 22, 28),
        )
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas.width, hdr], fill=(34, 38, 48))
        ev_range = sorted({t["event_id"] for t in chunk})
        ev_label = ev_range[0] if len(ev_range) == 1 else f"{ev_range[0]}..{ev_range[-1]}"
        title = f"事件总览拼版 {s_idx + 1}/{total_sheets} | {ev_label} | 共 {len(chunk)} 格"
        draw.text((12, 10), title, fill=(242, 246, 252), font=f_hdr)

        sheet_path = sheets_dir / f"overview_{s_idx + 1:02d}.jpg"
        for i, tile in enumerate(chunk):
            r, c = divmod(i, actual_cols)
            x0, y0 = pad + c * (tw + pad), hdr + pad + r * (th + pad)
            accent = EVENT_ACCENT_COLORS[tile["event_idx"] % len(EVENT_ACCENT_COLORS)]
            draw.rectangle([x0, y0, x0 + tw, y0 + top_bar], fill=accent)
            cnt_txt = f"{tile['sc_img_count']}图"
            if tile["sc_vid_count"]:
                cnt_txt += f" {tile['sc_vid_count']}视"
            if tile["sc_raw_count"]:
                cnt_txt += f" {tile['sc_raw_count']}R"
            slot = f" [{tile['tile_idx']}/{tile['tile_total']}]" if tile["tile_total"] > 1 else ""
            top_txt = f"{tile['scene_id']} ({cnt_txt}){slot}"
            draw.text((x0 + 6, y0 + 3), top_txt, fill=(250, 252, 255), font=f_top)

            rec = tile["rec"]
            try:
                im, _, _ = load_image(Path(rec["path"]), max(tw, img_h))
                im.thumbnail((tw, img_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0 + (tw - im.width) // 2, y0 + top_bar + (img_h - im.height) // 2))
            except Exception:
                draw.text((x0 + 10, y0 + top_bar + 10), "无法预览", fill=(210, 90, 90), font=f_top)

            ts_short = (rec.get("timestamp") or "")[5:16].replace("T", " ")
            geo_short = tile["sc_geo"].split("/")[0].strip()[:14]
            draw.rectangle([x0, y0 + th - bot_bar, x0 + tw, y0 + th], fill=(12, 14, 20))
            draw.text((x0 + 6, y0 + th - bot_bar + 3), f"{ts_short} | {geo_short} | {rec['filename'][-16:]}", fill=(198, 208, 222), font=f_bot)
            tile["scene_meta"]["overview_sheet"] = sheet_path.name

        canvas.save(sheet_path, "JPEG", quality=85)
        saved.append(str(sheet_path))
    return saved


def summarize_geo(items: list[dict[str, Any]]) -> str:
    geos = [r["geo"] for r in items if r.get("geo")]
    if not geos:
        return "无GPS"
    labels = Counter(f"{g.get('admin1', '')} {g.get('name', '')}".strip() for g in geos)
    return " / ".join(k for k, _ in labels.most_common(2))


def _median_gps(items: list[dict[str, Any]]) -> tuple[float, float] | None:
    pts = [(r["lat"], r["lon"]) for r in items if r.get("lat") is not None and r.get("lon") is not None]
    if not pts:
        return None
    lats = sorted(p[0] for p in pts)
    lons = sorted(p[1] for p in pts)
    return lats[len(lats) // 2], lons[len(lons) // 2]


def infer_home_location(
    items: list[dict[str, Any]], home_city_hint: str | None = None,
) -> tuple[tuple[float, float] | None, str | None]:
    """Infer user's home city GPS to distinguish multi-day trips from daily home shooting."""
    gps_items = [r for r in items if r.get("lat") is not None and r.get("lon") is not None and r.get("geo")]
    if not gps_items:
        return None, None
    if home_city_hint:
        hint = home_city_hint.strip().lower()
        matched = [
            r for r in gps_items
            if hint in f"{r['geo'].get('admin1', '')} {r['geo'].get('name', '')}".lower()
        ]
        if matched:
            return _median_gps(matched), summarize_geo(matched).split("/")[0].strip()
        return None, None

    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in gps_items:
        if r.get("timestamp"):
            by_day[r["timestamp"][:10]].append(r)
    if len(by_day) < 3:
        return None, None

    day_city: Counter[str] = Counter()
    city_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for day_recs in by_day.values():
        labels = Counter(f"{r['geo'].get('admin1', '')} {r['geo'].get('name', '')}".strip() for r in day_recs)
        top_label = labels.most_common(1)[0][0]
        day_city[top_label] += 1
        city_items[top_label].extend(day_recs)

    top_city, top_days = day_city.most_common(1)[0]
    if top_days >= 2 and top_days / len(by_day) >= 0.35:
        return _median_gps(city_items[top_city]), top_city
    return None, None


def cluster_events(
    kept_timed: list[dict[str, Any]],
    event_gap_hours: float,
    cross_city_km: float,
    travel_min_daily: int,
    home_gps: tuple[float, float] | None,
) -> list[tuple[list[dict[str, Any]], bool]]:
    """3-stage event clustering:
    1) Split on time gap > event_gap_hours OR (cross-day AND GPS jump > cross_city_km).
    2) Aggregate consecutive travel days (away from home or consecutive high-density trip days)
       so multi-city road trips stay in one travel event (with per-day/city sub-scenes).
    Returns list of (items, is_travel_detected).
    """
    if not kept_timed:
        return []

    # Stage 1: Time + cross-city split
    raw_events: list[list[dict[str, Any]]] = []
    cur_ev: list[dict[str, Any]] = []
    last_gps: tuple[float, float] | None = None
    for rec in kept_timed:
        rec_gps = (rec["lat"], rec["lon"]) if rec.get("lat") is not None and rec.get("lon") is not None else None
        if cur_ev:
            t_prev = datetime.fromisoformat(cur_ev[-1]["timestamp"])
            t_cur = datetime.fromisoformat(rec["timestamp"])
            gap_h = (t_cur - t_prev).total_seconds() / 3600.0
            cross_day_jump = (
                t_cur.date() != t_prev.date()
                and last_gps is not None
                and rec_gps is not None
                and haversine_km(last_gps[0], last_gps[1], rec_gps[0], rec_gps[1]) > cross_city_km
            )
            if gap_h > event_gap_hours or cross_day_jump:
                raw_events.append(cur_ev)
                cur_ev = []
                last_gps = None
        cur_ev.append(rec)
        if rec_gps is not None:
            last_gps = rec_gps
    if cur_ev:
        raw_events.append(cur_ev)

    # Stage 2: Multi-day travel discovery & aggregation
    def _is_away(ev: list[dict[str, Any]]) -> bool:
        if home_gps is None:
            return False
        mg = _median_gps(ev)
        return mg is not None and haversine_km(home_gps[0], home_gps[1], mg[0], mg[1]) > cross_city_km

    def _is_high_density(ev: list[dict[str, Any]]) -> bool:
        day_counts = Counter(r["timestamp"][:10] for r in ev)
        return max(day_counts.values(), default=0) >= travel_min_daily

    merged_events: list[tuple[list[dict[str, Any]], bool]] = []
    for ev in raw_events:
        if not merged_events:
            merged_events.append((ev, _is_away(ev) and _is_high_density(ev)))
            continue
        prev_ev, prev_travel = merged_events[-1]
        t_prev = datetime.fromisoformat(prev_ev[-1]["timestamp"])
        t_cur = datetime.fromisoformat(ev[0]["timestamp"])
        day_diff = (t_cur.date() - t_prev.date()).days
        gap_h = (t_cur - t_prev).total_seconds() / 3600.0

        away_prev, away_cur = _is_away(prev_ev), _is_away(ev)
        hd_prev, hd_cur = _is_high_density(prev_ev), _is_high_density(ev)
        # Merge consecutive days of a multi-day trip (either both away from home, or both high-density
        # when away from home / no home city could be inferred).
        should_merge = (
            day_diff <= 1
            and gap_h <= 36.0
            and (
                (away_prev and away_cur)
                or (hd_prev and hd_cur and (away_prev or away_cur or home_gps is None))
            )
        )
        if should_merge:
            combined = prev_ev + ev
            merged_events[-1] = (combined, True)
        else:
            is_trip = (away_cur and hd_cur) or (len({r["timestamp"][:10] for r in ev}) > 1 and hd_cur)
            merged_events.append((ev, is_trip))
    return merged_events


def cmd_scan(args: argparse.Namespace) -> None:
    source_root = Path(args.source_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    if not source_root.is_dir():
        raise SystemExit(f"Source directory not found: {source_root}")
    if is_within(work_dir, source_root):
        raise SystemExit(f"--work-dir must be OUTSIDE the source directory (got {work_dir}); "
                         "otherwise contact sheets would be scanned as photos.")
    work_dir.mkdir(parents=True, exist_ok=True)

    all_paths = list(iter_files(source_root))
    skipped_exts = Counter(
        (p.suffix.lower() or "<no_ext>")
        for p in all_paths
        if p.name.lower() not in IGNORE_NAMES and media_kind(p) is None
    )
    groups = build_groups(all_paths)
    print(f"Scanning {len(all_paths)} files ({len(groups)} primary/standalone entries) in {source_root} ...")
    if skipped_exts:
        print(f"WARNING: Skipped {sum(skipped_exts.values())} unsupported file(s): {dict(skipped_exts)}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda g: inspect_group(g, source_root, args.blur_threshold), groups))

    records.sort(key=lambda r: (r["timestamp"] or "9999", -len(r["companions"]), r["rel_path"]))
    for idx, rec in enumerate(records, start=1):
        rec["id"] = f"M{idx:05d}"

    gps_idx = [i for i, r in enumerate(records) if r["lat"] is not None and r["lon"] is not None]
    if gps_idx:
        res = rg.search([(records[i]["lat"], records[i]["lon"]) for i in gps_idx], mode=1)
        for i, geo in zip(gps_idx, res):
            records[i]["geo"] = {"name": geo.get("name", ""), "admin1": geo.get("admin1", ""), "cc": geo.get("cc", "")}

    # Cluster kept timed items into events (with travel discovery & monthly small-event merge)
    kept_timed = [r for r in records if r["status"] == "kept" and r.get("timestamp")]
    home_gps, home_city = infer_home_location(kept_timed, args.home_city)
    clustered = cluster_events(
        kept_timed,
        event_gap_hours=args.event_gap_hours,
        cross_city_km=args.cross_city_km,
        travel_min_daily=args.travel_min_daily,
        home_gps=home_gps,
    )

    regular_events: list[tuple[list[dict[str, Any]], bool]] = []
    monthly_misc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev_items, is_trip in clustered:
        start_d, end_d = ev_items[0]["timestamp"][:10], ev_items[-1]["timestamp"][:10]
        if not args.no_merge_small and start_d == end_d and len(ev_items) <= args.small_event_max:
            monthly_misc[start_d[:7]].extend(ev_items)
        else:
            regular_events.append((ev_items, is_trip))

    sheets_dir = work_dir / "sheets"
    events_summary: list[dict[str, Any]] = []
    overview_tiles: list[dict[str, Any]] = []

    for e_idx, (ev_items, is_trip) in enumerate(regular_events, start=1):
        eid = f"E{e_idx:02d}"
        scenes: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = []
        anchor: tuple[float, float] | None = None
        for rec in ev_items:
            if not cur:
                cur = [rec]
                anchor = (rec["lat"], rec["lon"]) if rec.get("lat") is not None else None
                continue
            t_cur, t_prev = datetime.fromisoformat(rec["timestamp"]), datetime.fromisoformat(cur[-1]["timestamp"])
            gap_m = (t_cur - t_prev).total_seconds() / 60.0
            jumped = anchor is not None and rec.get("lat") is not None and haversine_km(anchor[0], anchor[1], rec["lat"], rec["lon"]) > args.spot_radius_km * 1.5
            if t_cur.date() != t_prev.date() or gap_m > args.scene_gap_mins or jumped:
                scenes.append(cur)
                cur = [rec]
                anchor = (rec["lat"], rec["lon"]) if rec.get("lat") is not None else None
            else:
                cur.append(rec)
                if anchor is None and rec.get("lat") is not None:
                    anchor = (rec["lat"], rec["lon"])
        if cur:
            scenes.append(cur)

        merged: list[list[dict[str, Any]]] = []
        for sc in scenes:
            if merged and len(sc) <= 2:
                t1, t2 = datetime.fromisoformat(merged[-1][-1]["timestamp"]), datetime.fromisoformat(sc[0]["timestamp"])
                if t1.date() == t2.date() and (t2 - t1).total_seconds() / 60.0 <= args.scene_gap_mins * 1.5:
                    merged[-1].extend(sc)
                    continue
            merged.append(sc)

        scenes_meta = []
        for s_idx, sc_items in enumerate(merged, start=1):
            sid = f"{eid}_S{s_idx:02d}"
            for r in sc_items:
                r["event_id"], r["scene_id"] = eid, sid
            sc_imgs = [r for r in sc_items if r["kind"] in STILL_KINDS]
            sc_vids = [r for r in sc_items if r["kind"] == "video"]
            sc_raw = sum(1 for r in sc_items for c in r["companions"] if c["kind"] == "raw") + sum(1 for r in sc_imgs if r["kind"] == "raw")
            sc_geo = summarize_geo(sc_items)
            sheet_p = sheets_dir / f"{sid}.jpg"
            has_scene_sheet = False
            if args.per_scene_sheets:
                hdr = f"{sid} | {sc_items[0]['timestamp'][5:16].replace('T', ' ')}~{sc_items[-1]['timestamp'][11:16]} | {sc_geo} | {len(sc_imgs)}图 {len(sc_vids)}视 {sc_raw}RAW"
                has_scene_sheet = render_contact_sheet(hdr, sc_imgs, sheet_p)
            sc_meta: dict[str, Any] = {
                "scene_id": sid, "start": sc_items[0]["timestamp"], "end": sc_items[-1]["timestamp"],
                "image_count": len(sc_imgs), "video_count": len(sc_vids), "raw_count": sc_raw,
                "geo": sc_geo,
                "overview_sheet": None,
                "contact_sheet": str(sheet_p) if has_scene_sheet else None,
            }
            scenes_meta.append(sc_meta)

            if sc_imgs:
                n_tiles = 1 if len(sc_imgs) <= 5 else (2 if len(sc_imgs) <= 20 else (3 if len(sc_imgs) <= 50 else 4))
                idxs = np.linspace(0, len(sc_imgs) - 1, min(n_tiles, len(sc_imgs)), dtype=int)
                for ti, idx in enumerate(idxs, start=1):
                    overview_tiles.append({
                        "event_idx": e_idx - 1, "event_id": eid, "scene_id": sid,
                        "rec": sc_imgs[int(idx)], "sc_img_count": len(sc_imgs),
                        "sc_vid_count": len(sc_vids), "sc_raw_count": sc_raw,
                        "sc_geo": sc_geo, "tile_idx": ti, "tile_total": len(idxs),
                        "scene_meta": sc_meta,
                    })

        events_summary.append({
            "event_id": eid, "start_date": ev_items[0]["timestamp"][:10], "end_date": ev_items[-1]["timestamp"][:10],
            "geo": summarize_geo(ev_items), "item_count": len(ev_items),
            "is_travel_detected": is_trip, "is_monthly_misc": False,
            "scene_count": len(scenes_meta), "scenes": scenes_meta,
        })

    # Append monthly merged small-event buckets (skip contact sheets to save tokens)
    for month in sorted(monthly_misc):
        m_items = sorted(monthly_misc[month], key=lambda r: (r["timestamp"], r["rel_path"]))
        mid = f"M{month.replace('-', '_')}"
        for r in m_items:
            r["event_id"], r["scene_id"] = mid, f"{mid}_S01"
        m_imgs = [r for r in m_items if r["kind"] in STILL_KINDS]
        m_vids = [r for r in m_items if r["kind"] == "video"]
        m_raw = sum(1 for r in m_items for c in r["companions"] if c["kind"] == "raw") + sum(1 for r in m_imgs if r["kind"] == "raw")
        days_cnt = len({r["timestamp"][:10] for r in m_items})
        events_summary.append({
            "event_id": mid, "month": month,
            "start_date": m_items[0]["timestamp"][:10], "end_date": m_items[-1]["timestamp"][:10],
            "geo": summarize_geo(m_items), "item_count": len(m_items), "days_count": days_cnt,
            "image_count": len(m_imgs), "video_count": len(m_vids), "raw_count": m_raw,
            "is_travel_detected": False, "is_monthly_misc": True,
            "default_folder": f"{month}_日常碎片",
            "scene_count": 1, "scenes": [],
        })

    overview_sheets = render_overview_sheets(
        overview_tiles, sheets_dir, cols=args.overview_cols, rows=args.overview_rows,
    )

    stats = Counter(r["status"] for r in records)
    n_comp = Counter(c["kind"] for r in records for c in r["companions"])
    (work_dir / "manifest.json").write_text(
        json.dumps({"source_dir": str(source_root), "stats": dict(stats), "companions": dict(n_comp), "items": records},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (work_dir / "events_summary.json").write_text(
        json.dumps({
            "home_city": home_city,
            "overview_sheets": overview_sheets,
            "events": events_summary,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Scan & cluster done. Stats: {dict(stats)} | companions: {dict(n_comp)}")
    if home_city:
        print(f"Inferred home city: {home_city}")
    print(f"Overview contact sheets: {len(overview_sheets)} sheet(s) in {sheets_dir}")
    for ev in events_summary:
        if ev.get("is_monthly_misc"):
            print(f"  {ev['event_id']} -> {ev['default_folder']} (合并 {ev['days_count']} 天零星照片: {ev['image_count']}图 {ev['video_count']}视 {ev['raw_count']}RAW)")
        else:
            trip_tag = " [旅游聚合]" if ev.get("is_travel_detected") else ""
            print(f"  {ev['event_id']} ({ev['start_date']}~{ev['end_date']}, {ev['geo']}, {ev['item_count']}项){trip_tag}: {ev['scene_count']} scene(s)")
            for sc in ev["scenes"]:
                ov = f" [{sc['overview_sheet']}]" if sc.get("overview_sheet") else ""
                print(f"    - {sc['scene_id']}: {sc['start'][5:16]}~{sc['end'][11:16]} | {sc['image_count']}图 {sc['video_count']}视 {sc['raw_count']}RAW | {sc['geo']}{ov}")


def cmd_plan(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if is_within(work_dir, output_dir) or is_within(output_dir, work_dir):
        raise SystemExit("--work-dir and --output-dir must not contain each other.")
    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    events = {e["event_id"]: e for e in json.loads((work_dir / "events_summary.json").read_text(encoding="utf-8"))["events"]}
    naming_p = work_dir / "naming.json"
    ev_names = json.loads(naming_p.read_text(encoding="utf-8")).get("events", {}) if naming_p.exists() else {}
    for k in ev_names:
        if k not in events:
            print(f"WARNING: naming.json references unknown event id {k!r} (ignored)")

    used: set[str] = set()
    ops: list[dict[str, Any]] = []
    dir_counts: dict[str, Counter[str]] = defaultdict(Counter)

    def free(cand: Path, src: Path) -> bool:
        if str(cand).lower() in used:
            return False
        return not cand.exists() or cand.resolve() == src.resolve()

    def place_group(folder: Path, members: list[tuple[Path, str]]) -> list[Path]:
        """Pick one base name (orig or orig_N) such that every member's target is free."""
        primary_name = members[0][0].name
        base = base_stem(primary_name)
        tails = [m[0].name[len(base_stem(m[0].name)):] for m in members]
        i = 0
        while True:
            new_base = base if i == 0 else f"{base}_{i}"
            cands = [folder / f"{new_base}{t}" for t in tails]
            if len({str(c).lower() for c in cands}) == len(cands) and all(free(c, m[0]) for c, m in zip(cands, members)):
                used.update(str(c).lower() for c in cands)
                return cands
            i += 1

    bucket_for = {"camera_cache": BUCKET_CACHE, "junk": BUCKET_JUNK, "blurry_or_blank": BUCKET_BAD, "exposure_bad": BUCKET_BAD,
                  "unreadable": BUCKET_UNREADABLE, "orphan_sidecar": BUCKET_ORPHAN}
    for gid, rec in enumerate(manifest["items"]):
        st = rec["status"]
        if st in bucket_for:
            folder = output_dir / bucket_for[st]
        elif not rec.get("event_id"):
            folder = output_dir / BUCKET_NO_TIME
        else:
            em = events[rec["event_id"]]
            en = ev_names.get(rec["event_id"], {})
            if em.get("is_monthly_misc"):
                if en.get("folder_name"):
                    folder = output_dir / sanitize_name(en["folder_name"])
                elif en.get("event_name"):
                    folder = output_dir / f"{em['month']}_{sanitize_name(en['event_name'])}"
                else:
                    folder = output_dir / em.get("default_folder", f"{em['month']}_日常碎片")
            else:
                ev_folder = sanitize_name(en["folder_name"]) if en.get("folder_name") else f"{em['start_date']}_{sanitize_name(en.get('event_name') or em['geo'].split('/')[0])}"
                if en.get("flatten_scenes") and rec.get("scene_id"):
                    sid = rec["scene_id"]
                    sc_label = sanitize_name(en.get("scenes", {}).get(sid) or sid)
                    sc_meta = next((s for s in em.get("scenes", []) if s["scene_id"] == sid), None)
                    sc_date = (sc_meta["start"][:10] if sc_meta and sc_meta.get("start") else em["start_date"])
                    folder = output_dir / (sc_label if re.match(r"^\d{4}-\d{2}-\d{2}_", sc_label) else f"{sc_date}_{sc_label}")
                else:
                    is_multi = en.get("is_travel", em["scene_count"] > 1)
                    if is_multi and rec.get("scene_id"):
                        folder = output_dir / ev_folder / sanitize_name(en.get("scenes", {}).get(rec["scene_id"]) or rec["scene_id"])
                    else:
                        folder = output_dir / ev_folder

        members = [(Path(rec["path"]), rec["kind"])] + [(Path(c["path"]), c["kind"]) for c in rec.get("companions", [])]
        targets = place_group(folder, members)
        rel_dir = targets[0].parent.relative_to(output_dir).as_posix()
        for (src, kind), dst in zip(members, targets):
            dir_counts[rel_dir][kind] += 1
            ops.append({"src": str(src), "dst": str(dst), "status": st, "reason": rec.get("reason"), "group": gid,
                        "role": "primary" if src == members[0][0] else "companion"})

    (work_dir / "plan.json").write_text(
        json.dumps({"source_dir": manifest.get("source_dir"), "output_dir": str(output_dir), "operations": ops},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Plan ready ({len(ops)} file ops) -> {output_dir}:")
    for d in sorted(dir_counts):
        c = dir_counts[d]
        print(f"  {d:<45} | {c['image']}图 {c['raw']}RAW {c['video']}视 {c['sidecar']}附属 {c['camera_cache']}缓存 {c['orphan_sidecar']}孤立")


def cmd_apply(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir).resolve()
    plan = json.loads((work_dir / "plan.json").read_text(encoding="utf-8"))
    output_dir = Path(plan["output_dir"]).resolve()
    source_dir = Path(plan["source_dir"]).resolve() if plan.get("source_dir") else None
    undo_path = output_dir / "_meta" / f"undo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    log = UndoLog(undo_path, {"mode": args.mode, "work_dir": str(work_dir), "output_dir": str(output_dir)})

    ok, skipped, errors = 0, 0, []
    touched: set[Path] = set()
    rel_map: dict[str, str] = {}
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for i, op in enumerate(plan["operations"]):
        groups[op.get("group", f"op{i}")].append(op)

    def fail(op: dict[str, Any], msg: str) -> None:
        errors.append({"src": op["src"], "dst": op["dst"], "error": msg})
        log.write({"type": "error", "src": op["src"], "dst": op["dst"], "error": msg})

    try:
        for g_ops in groups.values():
            pending = []
            for op in g_ops:
                src, dst = Path(op["src"]), Path(op["dst"])
                if not src.exists() or (dst.exists() and src.resolve() == dst.resolve()):
                    skipped += 1
                else:
                    pending.append((op, src, dst))
            # A RAW/sidecar group moves all-or-nothing: if any target is occupied, keep the group together in place.
            blocked = [op for op, _, dst in pending if dst.exists()]
            if blocked:
                for op, _, _ in pending:
                    fail(op, "destination exists" if op in blocked else "skipped: another file of its RAW/sidecar group is blocked")
                continue
            for n, (op, src, dst) in enumerate(pending):
                try:
                    safe_transfer(src, dst, args.mode)
                    st = dst.stat()
                    log.write({"type": "op", "src": str(src), "dst": str(dst), "mode": args.mode,
                               "size": st.st_size, "mtime_ns": st.st_mtime_ns})
                    if args.mode == "move":
                        touched.add(src.parent)
                        if is_within(src, output_dir) and is_within(dst, output_dir):
                            rel_map[_rel(src, output_dir)] = _rel(dst, output_dir)
                    ok += 1
                except Exception as e:
                    fail(op, str(e))
                    if op.get("role") == "primary":
                        for rest, _, _ in pending[n + 1:]:
                            fail(rest, "skipped: primary file of its group failed")
                        break
    finally:
        log.close()

    cleaned = 0
    synced = 0
    if args.mode == "move":
        if touched:
            stop_roots = [p for p in (output_dir, source_dir) if p is not None]
            cleaned = cleanup_empty_dirs(touched, stop_roots=stop_roots, skip_underscore=True)
        if rel_map:
            synced = sync_tags_paths(output_dir, rel_map)

    print(f"Applied ({args.mode}): {ok} ok, {skipped} skipped (missing/already in place), {len(errors)} errors.")
    if cleaned:
        print(f"Cleaned up {cleaned} empty source director(y/ies).")
    if synced:
        print(f"Updated {synced} entry/entries in _meta/tags.json (IDs & ai_tags preserved).")
    for e in errors[:20]:
        print(f"  ERROR {e['src']} -> {e['dst']}: {e['error']}")
    print(f"Undo log: {undo_path}")


def _inspect_for_rename(group: dict[str, Any], use_mtime: bool) -> dict[str, Any]:
    path: Path = group["path"]
    kind: str = group["kind"]
    ts, ts_src = None, "missing"
    lat, lon = None, None
    if kind in STILL_KINDS:
        exif = parse_exif(path)
        lat, lon = exif["lat"], exif["lon"]
        if exif["exif_dt"]:
            ts, ts_src = exif["exif_dt"], "exif"
    elif kind == "video":
        vmeta = parse_video_metadata(path)
        lat, lon = vmeta["lat"], vmeta["lon"]
        if vmeta["video_dt"]:
            ts, ts_src = vmeta["video_dt"], "video_meta"
    if not ts:
        fn_dt, fn_src = parse_filename_time(path.name)
        if fn_dt:
            ts, ts_src = fn_dt, fn_src
    if not ts and use_mtime:
        try:
            ts, ts_src = datetime.fromtimestamp(path.stat().st_mtime).isoformat(), "mtime"
        except OSError:
            pass
    return {"group": group, "timestamp": ts, "time_source": ts_src, "lat": lat, "lon": lon, "geo": ""}


def _format_rename_stem(pattern: str, dt: datetime, geo: str, folder: str, orig: str, seq: int) -> str:
    clean_orig = EXISTING_DT_PREFIX_RE.sub("", orig) or orig
    vals = {
        "date": dt.strftime("%Y%m%d"),
        "time": dt.strftime("%H%M%S"),
        "dt": dt.strftime("%Y%m%d_%H%M%S"),
        "geo": sanitize_name(geo) if geo else "",
        "folder": sanitize_name(folder),
        "orig": sanitize_name(clean_orig),
        "seq": f"{seq:03d}",
    }
    raw = pattern.format(**vals)
    # Collapse repeated separators left by empty placeholders (e.g. missing {geo})
    collapsed = re.sub(r"_{2,}", "_", raw).strip("_-. ")
    return sanitize_name(collapsed)


def cmd_rename(args: argparse.Namespace) -> None:
    target_root = Path(args.target_dir).resolve()
    if not target_root.is_dir():
        raise SystemExit(f"Target directory not found: {target_root}")

    all_paths = list(iter_files(target_root))
    groups = [g for g in build_groups(all_paths) if g["kind"] in ("image", "raw", "video")]
    if not groups:
        print("No media files found to rename.")
        return

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        infos = list(pool.map(lambda g: _inspect_for_rename(g, args.use_mtime), groups))

    if "{geo}" in args.pattern:
        gps_idx = [i for i, info in enumerate(infos) if info["lat"] is not None and info["lon"] is not None]
        if gps_idx:
            res = rg.search([(infos[i]["lat"], infos[i]["lon"]) for i in gps_idx], mode=1)
            for i, geo in zip(gps_idx, res):
                infos[i]["geo"] = (geo.get("name") or geo.get("admin1") or "").strip()

    infos.sort(key=lambda x: (str(x["group"]["path"].parent), x["timestamp"] or "9999", x["group"]["path"].name))

    used: set[str] = set()
    seq_by_dir: Counter[Path] = Counter()
    planned: list[tuple[list[tuple[Path, Path]], int]] = []
    skipped_no_time, already_ok = 0, 0

    def _free(cand: Path, group_srcs: set[Path]) -> bool:
        if str(cand).lower() in used:
            return False
        return not cand.exists() or cand.resolve() in group_srcs

    for gid, info in enumerate(infos):
        grp = info["group"]
        members = [(grp["path"], grp["kind"])] + list(grp["companions"])
        folder = grp["path"].parent
        if not info["timestamp"]:
            skipped_no_time += 1
            for m_path, _ in members:
                used.add(str(m_path.resolve()).lower())
            continue

        seq_by_dir[folder] += 1
        dt = datetime.fromisoformat(info["timestamp"])
        orig_stem = base_stem(grp["path"].name)
        tails = [m[0].name[len(base_stem(m[0].name)):] for m in members]
        desired_base = _format_rename_stem(args.pattern, dt, info["geo"], folder.name, orig_stem, seq_by_dir[folder])
        group_srcs = {m[0].resolve() for m in members}

        i = 0
        while True:
            cand_base = desired_base if i == 0 else f"{desired_base}_{i}"
            cands = [folder / f"{cand_base}{t}" for t in tails]
            if len({str(c).lower() for c in cands}) == len(cands) and all(_free(c, group_srcs) for c in cands):
                used.update(str(c).lower() for c in cands)
                break
            i += 1

        pairs = [(m[0], c) for m, c in zip(members, cands)]
        if all(src.name == dst.name for src, dst in pairs):
            already_ok += 1
            continue
        planned.append((pairs, gid))

    total_files = sum(len(pairs) for pairs, _ in planned)
    print(f"Rename plan ({'APPLY' if args.apply else 'DRY-RUN'}): {len(planned)} group(s) / {total_files} file(s) "
          f"(already matching: {already_ok}, skipped no-timestamp: {skipped_no_time})")
    for pairs, _ in planned[:30]:
        src0, dst0 = pairs[0]
        extra = f" (+{len(pairs) - 1} companion)" if len(pairs) > 1 else ""
        print(f"  {src0.parent.relative_to(target_root).as_posix()}: {src0.name} -> {dst0.name}{extra}")
    if len(planned) > 30:
        print(f"  ... and {len(planned) - 30} more group(s).")

    if not args.apply:
        print("Dry-run only. Re-run with --apply to execute rename (with undo log).")
        return
    if not planned:
        return

    undo_path = target_root / "_meta" / f"undo_rename_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    log = UndoLog(undo_path, {"mode": "move", "op": "rename", "target_dir": str(target_root), "pattern": args.pattern})
    ok, errors = 0, []
    rel_map: dict[str, str] = {}
    try:
        for pairs, _ in planned:
            # All-or-nothing per group
            blocked = [dst for src, dst in pairs if dst.exists() and dst.resolve() != src.resolve()]
            if blocked:
                for src, dst in pairs:
                    errors.append(f"blocked (exists): {src.name} -> {dst.name}")
                continue
            for src, dst in pairs:
                try:
                    safe_transfer(src, dst, "move")
                    st = dst.stat()
                    log.write({"type": "op", "src": str(src), "dst": str(dst), "mode": "move",
                               "size": st.st_size, "mtime_ns": st.st_mtime_ns})
                    rel_map[_rel(src, target_root)] = _rel(dst, target_root)
                    ok += 1
                except Exception as e:
                    errors.append(f"{src.name} -> {dst.name}: {e}")
                    break
    finally:
        log.close()

    synced = sync_tags_paths(target_root, rel_map)
    print(f"Renamed {ok}/{total_files} file(s), {len(errors)} error(s).")
    if synced:
        print(f"Updated {synced} entry/entries in _meta/tags.json (IDs & ai_tags preserved).")
    for err in errors[:20]:
        print(f"  ERROR {err}")
    print(f"Undo log: {undo_path}")


def cmd_undo(args: argparse.Namespace) -> None:
    ops = read_undo_ops(Path(args.undo_log))
    restored, problems, touched = 0, [], set()
    for it in reversed(ops):
        src, dst = Path(it["src"]), Path(it["dst"])
        try:
            if not dst.exists():
                problems.append(f"missing (already moved/removed?): {dst}")
                continue
            if it.get("mode", "move") == "move":
                if src.exists():
                    problems.append(f"conflict, original path occupied, left in place: {dst}")
                    continue
                safe_transfer(dst, src, "move")
            else:
                st = dst.stat()
                if "size" in it and (st.st_size != it["size"] or st.st_mtime_ns != it.get("mtime_ns", st.st_mtime_ns)):
                    problems.append(f"copy modified since apply, kept: {dst}")
                    continue
                dst.unlink()  # only removes the tool's own unmodified copy; the original is untouched
            touched.add(dst.parent)
            restored += 1
        except Exception as e:
            problems.append(f"error on {dst}: {e}")
    stop_at = Path(args.undo_log).resolve().parent.parent  # <output_dir>; never prune at/above it
    cleanup_empty_dirs(touched, stop_roots=[stop_at], skip_underscore=False)
    print(f"Rolled back {restored}/{len(ops)} files. {len(problems)} problem(s).")
    for p in problems[:30]:
        print(f"  {p}")


def main() -> None:
    p = argparse.ArgumentParser(description="Lightweight CPU photo/video organizer (v5.2)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("scan")
    s1.add_argument("source_dir")
    s1.add_argument("--work-dir", required=True, help="Scratch dir OUTSIDE source/output")
    s1.add_argument("--blur-threshold", type=float, default=18.0)
    s1.add_argument("--event-gap-hours", type=float, default=24.0, help="Split event after this hour gap (default: 24)")
    s1.add_argument("--cross-city-km", type=float, default=50.0, help="Cross-day GPS jump km that splits events (default: 50)")
    s1.add_argument("--travel-min-daily", type=int, default=15, help="Daily photo count threshold for travel detection (default: 15)")
    s1.add_argument("--home-city", default=None, help="Optional home city name (e.g. Hangzhou) for travel detection")
    s1.add_argument("--small-event-max", type=int, default=5, help="Single-day events with <= N items merge into monthly folder (default: 5)")
    s1.add_argument("--no-merge-small", action="store_true", help="Disable monthly merging of small events")
    s1.add_argument("--spot-radius-km", type=float, default=2.0)
    s1.add_argument("--scene-gap-mins", type=float, default=50.0)
    s1.add_argument("--overview-cols", type=int, default=4, help="Columns per packed overview sheet (default: 4)")
    s1.add_argument("--overview-rows", type=int, default=4, help="Rows per packed overview sheet (default: 4)")
    s1.add_argument("--per-scene-sheets", action="store_true", help="Also generate legacy per-scene contact sheets")
    s1.add_argument("--workers", type=int, default=8)

    s2 = sub.add_parser("plan")
    s2.add_argument("--work-dir", required=True)
    s2.add_argument("--output-dir", required=True)

    s3 = sub.add_parser("apply")
    s3.add_argument("--work-dir", required=True)
    s3.add_argument("--mode", choices=["move", "copy"], default="move")

    s4 = sub.add_parser("rename")
    s4.add_argument("target_dir", help="Library or folder to rename media files in")
    s4.add_argument("--pattern", default="{date}_{time}_{geo}_{orig}", help="Filename stem pattern")
    s4.add_argument("--use-mtime", action="store_true", help="Fallback to file mtime if EXIF/filename time is missing")
    s4.add_argument("--apply", action="store_true", help="Execute rename (default is dry-run preview)")
    s4.add_argument("--workers", type=int, default=8)

    s5 = sub.add_parser("undo")
    s5.add_argument("undo_log", help="_meta/undo_<ts>.jsonl (or legacy .json)")

    args = p.parse_args()
    {"scan": cmd_scan, "plan": cmd_plan, "apply": cmd_apply, "rename": cmd_rename, "undo": cmd_undo}[args.cmd](args)


if __name__ == "__main__":
    main()
