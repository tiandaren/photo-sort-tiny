#!/usr/bin/env python3
"""Lightweight Photo Picker, Contact-Sheet Renderer & Exporter (v5.2):
1. Query _meta/tags.json by folder, orientation, color_tone, time_of_day, sharpness,
   city/geo, camera, focal length, auto_hints (sky/green/portrait...), or ai_tags.
2. Render numbered Contact Sheets (--sheet / --sheets-dir) so the multimodal Agent can inspect photos directly.
3. Export Agent-chosen picks (--ids / --files, in the given order) as copies, hard links, or reversible moves,
   optionally together with their RAW / sidecar companions (--with-companions).

Never deletes anything: --overwrite renames an existing export folder to <name>_旧_<timestamp>.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    UndoLog, cleanup_empty_dirs, get_font, is_within, load_image, safe_transfer, sync_tags_paths,
)


def ts_sec(it: dict[str, Any]) -> float | None:
    if it.get("timestamp"):
        try:
            return datetime.fromisoformat(it["timestamp"]).timestamp()
        except ValueError:
            pass
    return None


def fmt_sharp(it: dict[str, Any]) -> str:
    s = it.get("sharpness")
    return "RAW预览" if s is None and it.get("preview_only") else (f"{s:.0f}" if s is not None else "?")


def render_sheet(items: list[dict[str, Any]], title: str, out_path: Path, cols: int = 4) -> None:
    if not items:
        return
    cols = min(cols, len(items))
    rows = math.ceil(len(items) / cols)
    tw, th, pad, hdr = 320, 244, 8, 42
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, hdr + rows * th + (rows + 1) * pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas.width, hdr], fill=(32, 37, 48))
    draw.text((12, 10), title, fill=(242, 246, 252), font=get_font(17))
    f_cap = get_font(12)

    for i, it in enumerate(items):
        r, c = divmod(i, cols)
        x0, y0 = pad + c * (tw + pad), hdr + pad + r * (th + pad)
        try:
            im, _, _ = load_image(Path(it["path"]), tw)
            im.thumbnail((tw, th - 36), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0 + (tw - im.width) // 2, y0 + (th - 36 - im.height) // 2))
        except Exception:
            draw.text((x0 + 10, y0 + 10), "无法预览", fill=(200, 90, 90), font=f_cap)
        draw.rectangle([x0, y0 + th - 36, x0 + tw, y0 + th], fill=(12, 14, 18))
        raw_tag = "+RAW" if it.get("companions") and any(not c.lower().endswith((".xmp", ".aae", ".srt")) for c in it["companions"]) else ""
        tags_preview = ",".join(it.get("ai_tags") or it.get("auto_hints") or [])[:18]
        tag_str = f" [{tags_preview}]" if tags_preview else ""
        line1 = f"{it['id']} | {it.get('orientation', '')}·{it.get('color_tone', '')}·清晰{fmt_sharp(it)} {raw_tag}"
        line2 = f"{it.get('folder', '')[:16]} | {it['filename'][-16:]}{tag_str}"
        draw.text((x0 + 6, y0 + th - 34), line1, fill=(255, 215, 105), font=f_cap)
        draw.text((x0 + 6, y0 + th - 17), line2, fill=(185, 195, 212), font=f_cap)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "JPEG", quality=86)


def select_explicit(items: list[dict[str, Any]], ids: str | None, files: str | None) -> list[dict[str, Any]]:
    """Return picks in exactly the order given. Unknown/ambiguous references abort."""
    by_id = {it["id"]: it for it in items}
    picks, problems = [], []
    for ref in [x.strip() for x in (ids or "").split(",") if x.strip()]:
        if ref in by_id:
            picks.append(by_id[ref])
        else:
            problems.append(f"unknown id {ref}")
    for ref in [x.strip().replace("\\", "/") for x in (files or "").split(",") if x.strip()]:
        hits = [it for it in items if it["rel_path"] == ref] or [it for it in items if it["filename"] == ref]
        if len(hits) == 1:
            picks.append(hits[0])
        elif not hits:
            problems.append(f"no photo matches {ref!r}")
        else:
            problems.append(f"{ref!r} is ambiguous ({len(hits)} matches) - use rel_path or --ids")
    if problems:
        raise SystemExit("Selection error (nothing exported):\n  " + "\n  ".join(problems))
    seen, ordered = set(), []
    for it in picks:
        if it["id"] not in seen:
            seen.add(it["id"])
            ordered.append(it)
    return ordered


def prepare_export_dir(dir_str: str, root: Path, overwrite: bool, allow_library_subdir: bool = False) -> Path:
    out_dir = Path(dir_str).resolve()
    if is_within(root, out_dir):
        raise SystemExit(f"Refusing: export dir {out_dir} is the photo library or one of its parents.")
    if is_within(out_dir, root):
        top = out_dir.relative_to(root).parts[0]
        if top == "_meta":
            raise SystemExit(f"Refusing: export dir must not be under _meta/ (got {out_dir}).")
        if not allow_library_subdir and top != "_选片集":
            raise SystemExit(f"Refusing: copy/link export dir inside the library must be under _选片集/ (got {out_dir}).")
    if out_dir.exists() and overwrite and any(out_dir.iterdir()):
        aside = out_dir.with_name(f"{out_dir.name}_旧_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        out_dir.rename(aside)
        print(f"Previous export moved aside (not deleted): {aside}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def move_picks(picks: list[dict[str, Any]], out_dir: Path, root: Path) -> None:
    """Move selected originals (always together with their RAW/sidecar companions) with an undo log."""
    undo_path = root / "_meta" / f"undo_move_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    log = UndoLog(undo_path, {"mode": "move", "output_dir": str(out_dir)})
    n, failed, touched, rel_map = 0, [], set(), {}
    try:
        for it in picks:
            srcs = [Path(it["path"])] + [root / c for c in it.get("companions", [])]
            pending = []
            for src in srcs:
                dst = out_dir / src.name
                if not src.exists():
                    failed.append(f"missing source {src}")
                    continue
                if dst.exists() and src.resolve() == dst.resolve():
                    continue
                if dst.exists():
                    failed.append(f"exists, skipped {dst.name}")
                    continue
                pending.append((src, dst))
            for src, dst in pending:
                try:
                    safe_transfer(src, dst, "move")
                    st = dst.stat()
                    log.write({"type": "op", "src": str(src), "dst": str(dst), "mode": "move",
                               "size": st.st_size, "mtime_ns": st.st_mtime_ns})
                    touched.add(src.parent)
                    if is_within(src, root) and is_within(dst, root):
                        rel_map[src.relative_to(root).as_posix()] = dst.relative_to(root).as_posix()
                    n += 1
                except OSError as e:
                    failed.append(f"{src.name}: {e}")
    finally:
        log.close()

    cleanup_empty_dirs(touched, stop_roots=[root], skip_underscore=True)
    synced = sync_tags_paths(root, rel_map)
    print(f"Moved {n} file(s) to: {out_dir}")
    if synced:
        print(f"Updated {synced} entry/entries in _meta/tags.json (IDs & ai_tags preserved).")
    print(f"Undo log: {undo_path}")
    for f in failed:
        print(f"  WARN {f}")


def export(picks: list[dict[str, Any]], out_dir: Path, root: Path, with_companions: bool, link: bool) -> None:
    n, failed = 0, []
    for i, it in enumerate(picks, start=1):
        srcs = [Path(it["path"])]
        if with_companions:
            srcs += [root / c for c in it.get("companions", [])]
        for src in srcs:
            dst = out_dir / f"{i:02d}_{src.name}"
            if not src.exists():
                failed.append(f"missing source {src}")
                continue
            if dst.exists():
                failed.append(f"exists, skipped {dst.name}")
                continue
            try:
                os.link(src, dst) if link else shutil.copy2(src, dst)
                n += 1
            except OSError as e:
                failed.append(f"{src.name}: {e}")
    print(f"{'Hard-linked' if link else 'Copied'} {n} file(s) to: {out_dir}")
    for f in failed:
        print(f"  WARN {f}")


def _csv_tokens(val: str | None) -> list[str]:
    return [x.strip() for x in (val or "").split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight photo filter, contact-sheet renderer & exporter (v5.2)")
    parser.add_argument("--tags-file", required=True, help="Path to <library>/_meta/tags.json")
    parser.add_argument("--stats", action="store_true", help="Print folder & attribute summary and exit")
    parser.add_argument("--folder", help="Substring filter on folder/rel_path")
    parser.add_argument("--city", "--geo", dest="city", help="Substring filter on GPS city/admin1")
    parser.add_argument("--camera", help="Substring filter on camera make/model")
    parser.add_argument("--orientation", help="横图 / 竖图 / 方图")
    parser.add_argument("--tone", help="暖色调 / 冷色调 / 绿色自然 / 暗调夜景 / 中性柔和")
    parser.add_argument("--time-of-day", help="清晨 / 上午 / 午后 / 黄昏日落 / 夜晚")
    parser.add_argument("--tag", help="Comma-separated substring filter on ai_tags (OR match)")
    parser.add_argument("--hint", help="Comma-separated substring filter on auto_hints (e.g. 蓝天,绿植,疑似人像)")
    parser.add_argument("--min-sky", type=float, default=0.0, help="Min features.sky_ratio (0.0~1.0)")
    parser.add_argument("--min-green", type=float, default=0.0, help="Min features.green_ratio (0.0~1.0)")
    parser.add_argument("--focal-min", type=float, default=0.0, help="Min 35mm-equiv (or physical) focal length")
    parser.add_argument("--focal-max", type=float, default=0.0, help="Max 35mm-equiv (or physical) focal length")
    parser.add_argument("--min-sharpness", type=float, default=0.0, help="RAW-only photos have no sharpness and are excluded when >0")
    parser.add_argument("--ids", help="Comma-separated photo IDs, exported in this exact order (e.g. P0012,P0045)")
    parser.add_argument("--files", help="Comma-separated rel_paths (or unique filenames), in order")
    parser.add_argument("--sort", choices=["time", "sharpness"], default="time")
    parser.add_argument("--diverse-sec", type=float, default=0.0, help="Min seconds between picks")
    parser.add_argument("--offset", type=int, default=0, help="Skip first N matches (for paging contact sheets)")
    parser.add_argument("--limit", type=int, default=16, help="Max results to return")
    parser.add_argument("--sheet", help="Output path for single Contact Sheet JPEG")
    parser.add_argument("--sheets-dir", help="Batch-render ALL matched photos into sheet_01.jpg..sheet_NN.jpg (--limit tiles each)")
    parser.add_argument("--export-copy", help="Export picks as independent copies")
    parser.add_argument("--export-links", help="Export picks as zero-space hard links (same filesystem/volume only)")
    parser.add_argument("--export-move", help="Move picks (originals + companions) to a standalone directory with undo log")
    parser.add_argument("--with-companions", action="store_true", help="Also export each pick's RAW / .xmp / .aae files")
    parser.add_argument("--overwrite", action="store_true", help="Move an existing non-empty export dir aside first")
    args = parser.parse_args()

    tags_path = Path(args.tags_file).resolve()
    data = json.loads(tags_path.read_text(encoding="utf-8"))
    root = Path(data.get("root") or tags_path.parent.parent)
    items: list[dict[str, Any]] = data.get("items", [])

    if args.stats:
        print(f"Total indexed photos: {len(items)} (RAW-only: {sum(1 for it in items if it.get('kind') == 'raw')})")
        cities = Counter(it.get("city") for it in items if it.get("city"))
        cameras = Counter(it.get("camera") for it in items if it.get("camera"))
        hints = Counter(h for it in items for h in it.get("auto_hints", []))
        ai_tags = Counter(t for it in items for t in it.get("ai_tags", []))
        if cities:
            print(f"  Cities:     {dict(cities.most_common(10))}")
        if cameras:
            print(f"  Cameras:    {dict(cameras.most_common(8))}")
        if hints:
            print(f"  Auto-hints: {dict(hints.most_common(12))}")
        if ai_tags:
            print(f"  AI tags:    {dict(ai_tags.most_common(20))}")
        folders = Counter(it.get("folder", "未分类") for it in items)
        for f, cnt in sorted(folders.items()):
            f_items = [it for it in items if it.get("folder") == f]
            tones = dict(Counter(it.get("color_tone", "") for it in f_items).most_common(2))
            tods = dict(Counter(it.get("time_of_day", "") for it in f_items).most_common(2))
            print(f"  {f} ({cnt}张) | 色调:{tones} | 时段:{tods}")
        return

    tag_tokens = _csv_tokens(args.tag)
    hint_tokens = _csv_tokens(args.hint)

    if args.ids or args.files:
        matched = select_explicit(items, args.ids, args.files)
        picks = matched
        total_matched = len(picks)
        offset = 0
    else:
        matched = []
        for it in items:
            if args.folder and args.folder not in (it.get("folder") or "") and args.folder not in (it.get("rel_path") or ""):
                continue
            if args.city and args.city.lower() not in (it.get("city") or "").lower():
                continue
            if args.camera and args.camera.lower() not in (it.get("camera") or "").lower():
                continue
            if args.orientation and args.orientation != it.get("orientation"):
                continue
            if args.tone and args.tone not in (it.get("color_tone") or ""):
                continue
            if args.time_of_day and args.time_of_day not in (it.get("time_of_day") or ""):
                continue
            if tag_tokens and not any(tok in t for tok in tag_tokens for t in it.get("ai_tags", [])):
                continue
            if hint_tokens and not any(tok in h for tok in hint_tokens for h in it.get("auto_hints", [])):
                continue
            feat = it.get("features") or {}
            if args.min_sky > 0 and (feat.get("sky_ratio") or 0.0) < args.min_sky:
                continue
            if args.min_green > 0 and (feat.get("green_ratio") or 0.0) < args.min_green:
                continue
            focal = it.get("focal_length_35mm") or it.get("focal_length")
            if args.focal_min > 0 and (focal is None or focal < args.focal_min):
                continue
            if args.focal_max > 0 and (focal is None or focal > args.focal_max):
                continue
            if args.min_sharpness > 0 and (it.get("sharpness") or 0.0) < args.min_sharpness:
                continue
            matched.append(it)

        if args.sort == "sharpness":
            matched.sort(key=lambda x: x.get("sharpness") or 0.0, reverse=True)
        else:
            matched.sort(key=lambda x: (ts_sec(x) or 0.0, x.get("filename") or ""))

        if args.diverse_sec > 0:
            deduped, seen_ts = [], []
            for it in matched:
                t = ts_sec(it)
                if t is not None and any(abs(t - pt) < args.diverse_sec for pt in seen_ts):
                    continue
                deduped.append(it)
                if t is not None:
                    seen_ts.append(t)
            matched = deduped

        total_matched = len(matched)
        offset = args.offset
        picks = matched[offset: offset + args.limit]

    print(f"Matched {total_matched} photos (showing {len(picks)} from offset {offset}):")
    for it in picks:
        comp = f" | +{len(it.get('companions', []))} companion(s)" if it.get("companions") else ""
        tags_s = f" | tags={it['ai_tags']}" if it.get("ai_tags") else ""
        hints_s = f" | hints={it['auto_hints']}" if it.get("auto_hints") else ""
        print(f"  {it['id']} | {it.get('folder', '')} | {it.get('orientation', '')}/{it.get('color_tone', '')}/{it.get('time_of_day', '')} "
              f"| sharp={fmt_sharp(it)} | {it['filename']}{comp}{tags_s}{hints_s}")

    if args.sheet and picks:
        title = f"候选预览 ({args.folder or args.tag or args.hint or '全部'}) — 命中 {total_matched} 张，当前 {offset + 1}~{offset + len(picks)}"
        render_sheet(picks, title, Path(args.sheet))
        print(f"Contact sheet saved to: {args.sheet}")

    if args.sheets_dir and matched:
        sdir = Path(args.sheets_dir).resolve()
        sdir.mkdir(parents=True, exist_ok=True)
        step = max(1, args.limit)
        n_sheets = 0
        for idx, start in enumerate(range(0, len(matched), step), start=1):
            chunk = matched[start: start + step]
            sp = sdir / f"sheet_{idx:02d}.jpg"
            title = f"候选预览 ({args.folder or args.tag or args.hint or '全部'}) — 第 {idx} 批 ({start + 1}~{start + len(chunk)} / {len(matched)})"
            render_sheet(chunk, title, sp)
            n_sheets += 1
        print(f"Rendered {n_sheets} contact sheet(s) in: {sdir}")

    if args.export_copy and picks:
        export(picks, prepare_export_dir(args.export_copy, root, args.overwrite), root, args.with_companions, link=False)
    if args.export_links and picks:
        export(picks, prepare_export_dir(args.export_links, root, args.overwrite), root, args.with_companions, link=True)
    if args.export_move and picks:
        move_picks(picks, prepare_export_dir(args.export_move, root, args.overwrite, allow_library_subdir=True), root)


if __name__ == "__main__":
    main()
