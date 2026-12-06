"""Shared helpers for photo-organizer scripts.

Single source of truth for: file-type classification, RAW/sidecar grouping, EXIF & filename
timestamps, image loading (incl. RAW embedded previews), sharpness metric, fonts, and
no-overwrite file operations with an incremental (crash-safe) undo log.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import shutil
import struct
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import cv2
import exifread
import numpy as np
import pillow_heif
from PIL import Image, ImageFont, ImageOps

pillow_heif.register_heif_opener()

# ---------------------------------------------------------------------------
# File types
# ---------------------------------------------------------------------------
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp", ".tif", ".tiff", ".livp"}
_LIVP_INNER_IMG_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".webp"}
RAW_EXTS = {
    ".dng", ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf", ".orf",
    ".rw2", ".rwl", ".pef", ".srw", ".x3f", ".3fr", ".iiq", ".erf", ".mos", ".kdc", ".dcr", ".mrw",
}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts", ".3gp"}
# Sidecars carry edits / telemetry and must travel with their primary file.
SIDECAR_EXTS = {".xmp", ".aae", ".srt"}
# Pure camera proxy / thumbnail caches (safe to bucket separately).
CACHE_EXTS = {".lrf", ".thm"}
IGNORE_NAMES = {"thumbs.db", ".ds_store", "desktop.ini"}
MEDIA_EXTS = IMAGE_EXTS | RAW_EXTS | VIDEO_EXTS

# Special output buckets. Every script skips these when walking a tree.
BUCKET_CACHE = "_相机缓存_LRF"
BUCKET_JUNK = "_杂图与截图"
BUCKET_BAD = "_隔离区_废片"
BUCKET_UNREADABLE = "_无法读取"
BUCKET_ORPHAN = "_孤立附属文件"
BUCKET_NO_TIME = "_待确认时间"
SKIP_DIRS = {
    "_meta", "_选片集", "_精选推荐", "_人物视图", "_隔离区_连拍与重复", "_隔离区_重复",
    BUCKET_CACHE, BUCKET_JUNK, BUCKET_BAD, BUCKET_UNREADABLE, BUCKET_ORPHAN, BUCKET_NO_TIME,
}

# All sharpness numbers (scan blur threshold, index, --min-sharpness) use this analysis size.
ANALYSIS_SIZE = 800
INDEX_SCHEMA = "5.2"
SAFE_NAME_RE = re.compile(r'[\\/:*?"<>|]+')


def sanitize_name(name: str) -> str:
    return SAFE_NAME_RE.sub("_", name.strip()).strip(". ") or "未命名"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))


def media_kind(path: Path) -> str | None:
    if path.name.lower() in IGNORE_NAMES:
        return None
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in RAW_EXTS:
        return "raw"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in SIDECAR_EXTS:
        return "sidecar"
    if ext in CACHE_EXTS:
        return "camera_cache"
    return None


def base_stem(name: str) -> str:
    """Original-case base used to pair files: IMG_1.JPG / IMG_1.CR2 / IMG_1.xmp / IMG_1.CR2.xmp -> IMG_1."""
    stem, ext = os.path.splitext(name)
    if ext.lower() in SIDECAR_EXTS:
        inner, inner_ext = os.path.splitext(stem)
        if inner_ext.lower() in MEDIA_EXTS:
            return inner
    return stem


def iter_files(root: Path, extra_skip: set[Path] | None = None) -> Iterator[Path]:
    """Walk root, pruning special bucket dirs and any extra absolute dirs (e.g. work_dir)."""
    skip_abs = {p.resolve() for p in (extra_skip or set())}
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        dirnames[:] = sorted(n for n in dirnames if n not in SKIP_DIRS and (d / n).resolve() not in skip_abs)
        for fn in sorted(filenames):
            yield d / fn


def build_groups(paths: list[Path]) -> list[dict[str, Any]]:
    """Pair files sharing (folder, base stem) into primary + companions.

    Rules: each processable image is a primary; RAW is a companion of the first image in its group,
    or a primary itself if the group has no processable image (RAW-only). Videos are always
    independent primaries. Sidecars (.xmp/.aae) attach to the image/RAW primary (else a video);
    .srt attaches to a video first. Sidecars with no primary become orphans.
    Returns a list of {"path", "kind", "companions": [(path, kind)]} plus orphan/cache entries.
    """
    buckets: dict[tuple[str, str], list[tuple[Path, str]]] = {}
    out: list[dict[str, Any]] = []
    for p in paths:
        kind = media_kind(p)
        if kind is None:
            continue
        if kind == "camera_cache":
            out.append({"path": p, "kind": kind, "companions": []})
            continue
        key = (str(p.parent).lower(), base_stem(p.name).lower())
        buckets.setdefault(key, []).append((p, kind))

    img_rank = {".jpg": 0, ".jpeg": 0, ".heic": 1, ".heif": 1}
    for members in buckets.values():
        images = sorted((m for m in members if m[1] == "image"), key=lambda m: (img_rank.get(m[0].suffix.lower(), 2), m[0].name))
        raws = sorted((m for m in members if m[1] == "raw"), key=lambda m: m[0].name)
        videos = sorted((m for m in members if m[1] == "video"), key=lambda m: m[0].name)
        sidecars = [m for m in members if m[1] == "sidecar"]

        groups = [{"path": p, "kind": k, "companions": []} for p, k in images]
        if groups:
            groups[0]["companions"].extend(raws)
        elif raws:
            groups.append({"path": raws[0][0], "kind": "raw", "companions": list(raws[1:])})
        still_main = groups[0] if groups else None
        vid_groups = [{"path": p, "kind": k, "companions": []} for p, k in videos]

        for sc in sidecars:
            target = None
            if sc[0].suffix.lower() == ".srt":
                target = vid_groups[0] if vid_groups else still_main
            else:
                target = still_main or (vid_groups[0] if vid_groups else None)
            if target is None:
                out.append({"path": sc[0], "kind": "orphan_sidecar", "companions": []})
            else:
                target["companions"].append(sc)
        out.extend(groups)
        out.extend(vid_groups)
    return out


# ---------------------------------------------------------------------------
# Timestamps
# ---------------------------------------------------------------------------
FILENAME_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("filename_compact_dt", re.compile(r"(?<!\d)(20\d{2}|199\d)(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])([01]\d|2[0-3])([0-5]\d)([0-5]\d)(?!\d)"), "ymdhms"),
    ("filename_sep_dt", re.compile(r"(?<!\d)(20\d{2}|199\d)[-_\.]?(0[1-9]|1[0-2])[-_\.]?(0[1-9]|[12]\d|3[01])[-_ T\.]([01]\d|2[0-3])[-_\.]?([0-5]\d)[-_\.]?([0-5]\d)(?!\d)"), "ymdhms"),
    ("filename_epoch_ms", re.compile(r"(?:mmexport|wx_camera_|microMsg\.|retouch_)?(?<!\d)(1[5-8]\d{11})(?!\d)", re.IGNORECASE), "epoch_ms"),
    ("filename_date", re.compile(r"(?<!\d)(20\d{2}|199\d)[-_\.]?(0[1-9]|1[0-2])[-_\.]?(0[1-9]|[12]\d|3[01])(?!\d)"), "ymd"),
]


def _ratio_to_float(val: Any) -> float:
    return float(val.num) / float(val.den) if val.den else 0.0


def _dms_to_deg(dms_tag: Any, ref_tag: Any, limit: float) -> float | None:
    try:
        vals = dms_tag.values
        deg = _ratio_to_float(vals[0]) + _ratio_to_float(vals[1]) / 60.0 + _ratio_to_float(vals[2]) / 3600.0
        if str(ref_tag).strip().upper() in ("S", "W"):
            deg = -deg
        if -limit <= deg <= limit:
            return round(deg, 6)
    except Exception:
        pass
    return None


def _extract_livp_image_bytes(path: Path) -> bytes | None:
    """Extract the embedded still image (.heic/.jpg) from an Apple/cloud .livp Live Photo zip."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for name in zf.namelist():
                if Path(name).suffix.lower() in _LIVP_INNER_IMG_EXTS:
                    return zf.read(name)
    except Exception:
        pass
    return None


def parse_exif(path: Path, want_thumbnail: bool = False) -> dict[str, Any]:
    info: dict[str, Any] = {
        "exif_dt": None, "lat": None, "lon": None, "make": None, "model": None,
        "focal_length": None, "focal_length_35mm": None, "f_number": None, "iso": None,
        "orientation": None, "thumbnail": None,
    }
    try:
        if path.suffix.lower() == ".livp":
            raw = _extract_livp_image_bytes(path)
            if not raw:
                return info
            tags = exifread.process_file(io.BytesIO(raw), details=False, extract_thumbnail=want_thumbnail)
        else:
            with open(path, "rb") as f:
                tags = exifread.process_file(f, details=False, extract_thumbnail=want_thumbnail)
        for key in ("EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime"):
            if key in tags:
                try:
                    dt = datetime.strptime(str(tags[key]).strip()[:19], "%Y:%m:%d %H:%M:%S")
                    if 1990 <= dt.year <= 2035:
                        info["exif_dt"] = dt.isoformat()
                        break
                except ValueError:
                    pass
        if all(k in tags for k in ("GPS GPSLatitude", "GPS GPSLatitudeRef", "GPS GPSLongitude", "GPS GPSLongitudeRef")):
            lat = _dms_to_deg(tags["GPS GPSLatitude"], tags["GPS GPSLatitudeRef"], 90.0)
            lon = _dms_to_deg(tags["GPS GPSLongitude"], tags["GPS GPSLongitudeRef"], 180.0)
            if lat is not None and lon is not None and not (abs(lat) < 1e-5 and abs(lon) < 1e-5):
                info["lat"], info["lon"] = lat, lon
        if "Image Make" in tags:
            info["make"] = str(tags["Image Make"]).strip()
        if "Image Model" in tags:
            info["model"] = str(tags["Image Model"]).strip()
        if "EXIF FocalLength" in tags:
            try:
                val = _ratio_to_float(tags["EXIF FocalLength"].values[0])
                if val > 0:
                    info["focal_length"] = round(val, 1)
            except Exception:
                pass
        if "EXIF FocalLengthIn35mmFilm" in tags:
            try:
                val = int(tags["EXIF FocalLengthIn35mmFilm"].values[0])
                if val > 0:
                    info["focal_length_35mm"] = val
            except Exception:
                pass
        if "EXIF FNumber" in tags:
            try:
                val = _ratio_to_float(tags["EXIF FNumber"].values[0])
                if val > 0:
                    info["f_number"] = round(val, 1)
            except Exception:
                pass
        if "EXIF ISOSpeedRatings" in tags:
            try:
                vals = tags["EXIF ISOSpeedRatings"].values
                val = int(vals[0]) if isinstance(vals, (list, tuple)) else int(vals)
                if val > 0:
                    info["iso"] = val
            except Exception:
                pass
        if "Image Orientation" in tags:
            try:
                info["orientation"] = int(tags["Image Orientation"].values[0])
            except Exception:
                pass
        if want_thumbnail and "JPEGThumbnail" in tags:
            info["thumbnail"] = tags["JPEGThumbnail"]
    except Exception:
        pass
    return info


_MP4_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".3gp"}
_MAC_EPOCH_OFFSET = 2082844800  # seconds between 1904-01-01 and 1970-01-01
_ISO6709_RE = re.compile(rb"([+-]\d{2}\.\d{2,})([+-]\d{3}\.\d{2,})")
_ISO_DT_RE = re.compile(rb"(20\d{2}|199\d)-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])[T ]([01]\d|2[0-3]):([0-5]\d):([0-5]\d)")


def _iter_mp4_boxes(f: io.BufferedReader, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """Yield (box_type, payload_start, box_end) for ISO BMFF / QuickTime boxes without reading payloads."""
    pos = start
    steps = 0
    while pos + 8 <= end and steps < 512:
        steps += 1
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            break
        size, btype = struct.unpack(">I4s", hdr)
        payload = pos + 8
        if size == 1:
            ext = f.read(8)
            if len(ext) < 8:
                break
            size = struct.unpack(">Q", ext)[0]
            payload = pos + 16
        elif size == 0:
            size = end - pos
        if size < (payload - pos) or pos + size > end:
            break
        yield btype, payload, pos + size
        pos += size


def parse_video_metadata(path: Path) -> dict[str, Any]:
    """Zero-dependency MP4/MOV container parser for creation time (mvhd / QuickTime ©day) & ISO 6709 GPS."""
    info: dict[str, Any] = {"video_dt": None, "lat": None, "lon": None}
    if path.suffix.lower() not in _MP4_VIDEO_EXTS:
        return info
    try:
        file_size = path.stat().st_size
        mvhd_dt: str | None = None
        tag_dt: str | None = None
        with open(path, "rb") as f:
            for btype, p_start, b_end in _iter_mp4_boxes(f, 0, file_size):
                if btype != b"moov":
                    continue
                for sub_type, s_start, s_end in _iter_mp4_boxes(f, p_start, b_end):
                    if sub_type == b"mvhd" and mvhd_dt is None:
                        f.seek(s_start)
                        head = f.read(20)
                        if len(head) >= 8:
                            ver = head[0]
                            c_time = struct.unpack(">Q", head[4:12])[0] if ver == 1 and len(head) >= 12 else struct.unpack(">I", head[4:8])[0]
                            unix_ts = c_time - _MAC_EPOCH_OFFSET
                            if unix_ts > 631152000:  # >= 1990-01-01
                                try:
                                    dt = datetime.fromtimestamp(unix_ts)
                                    if 1990 <= dt.year <= 2035:
                                        mvhd_dt = dt.isoformat()
                                except (OSError, OverflowError, ValueError):
                                    pass
                    elif sub_type in (b"udta", b"meta"):
                        read_len = min(s_end - s_start, 4 * 1024 * 1024)
                        f.seek(s_start)
                        blob = f.read(read_len)
                        if info["lat"] is None:
                            m_gps = _ISO6709_RE.search(blob)
                            if m_gps:
                                try:
                                    lat = round(float(m_gps.group(1)), 6)
                                    lon = round(float(m_gps.group(2)), 6)
                                    if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 and not (abs(lat) < 1e-5 and abs(lon) < 1e-5):
                                        info["lat"], info["lon"] = lat, lon
                                except ValueError:
                                    pass
                        if tag_dt is None:
                            m_dt = _ISO_DT_RE.search(blob)
                            if m_dt:
                                try:
                                    dt = datetime(*(int(g) for g in m_dt.groups()))
                                    if 1990 <= dt.year <= 2035:
                                        tag_dt = dt.isoformat()
                                except ValueError:
                                    pass
                break
        # Prefer QuickTime/udta local creationdate over UTC mvhd when both exist
        info["video_dt"] = tag_dt or mvhd_dt
    except Exception:
        pass
    return info


def parse_filename_time(filename: str) -> tuple[str | None, str | None]:
    for source, pattern, mode in FILENAME_PATTERNS:
        m = pattern.search(filename)
        if not m:
            continue
        try:
            if mode == "ymdhms":
                dt = datetime(*(int(g) for g in m.groups()))
            elif mode == "epoch_ms":
                dt = datetime.fromtimestamp(int(m.group(1)) / 1000.0)
            else:
                y, mo, d = (int(g) for g in m.groups())
                dt = datetime(y, mo, d, 12, 0, 0)
            if 1990 <= dt.year <= 2035:
                return dt.isoformat(), source
        except ValueError:
            continue
    return None, None


# ---------------------------------------------------------------------------
# Image loading / metrics
# ---------------------------------------------------------------------------
_ORIENT_OPS = {2: [Image.Transpose.FLIP_LEFT_RIGHT], 3: [Image.Transpose.ROTATE_180], 4: [Image.Transpose.FLIP_TOP_BOTTOM],
               5: [Image.Transpose.TRANSPOSE], 6: [Image.Transpose.ROTATE_270], 7: [Image.Transpose.TRANSVERSE],
               8: [Image.Transpose.ROTATE_90]}


def load_image(path: Path, max_side: int, exif: dict[str, Any] | None = None) -> tuple[Image.Image, tuple[int, int] | None, bool]:
    """Return (RGB image fitted into max_side, original (w, h) or None, preview_only).

    Regular images are decoded with JPEG draft mode for speed. RAW files use the embedded EXIF
    JPEG thumbnail (preview_only=True: fine for contact sheets / tone, NOT for sharpness).
    Raises on failure.
    """
    if path.suffix.lower() in RAW_EXTS:
        info = exif if exif and exif.get("thumbnail") else parse_exif(path, want_thumbnail=True)
        if not info.get("thumbnail"):
            raise ValueError("RAW has no embedded JPEG preview")
        im = Image.open(io.BytesIO(info["thumbnail"]))
        im = im.convert("RGB")
        for op in _ORIENT_OPS.get(info.get("orientation") or 1, []):
            im = im.transpose(op)
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im, None, True
    if path.suffix.lower() == ".livp":
        raw = _extract_livp_image_bytes(path)
        if not raw:
            raise ValueError("LIVP contains no embedded still image")
        with Image.open(io.BytesIO(raw)) as im:
            orig = im.size
            out = ImageOps.exif_transpose(im).convert("RGB")
        out.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        return out, orig, False
    with Image.open(path) as im:
        orig = im.size
        if im.format == "JPEG":
            im.draft("RGB", (max_side, max_side))
        out = ImageOps.exif_transpose(im).convert("RGB")
    out.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    return out, orig, False


def grid_top_sharpness(gray: np.ndarray, grid: int = 4) -> float:
    h, w = gray.shape
    if h < grid * 16 or w < grid * 16:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    th, tw = h // grid, w // grid
    vals = sorted(
        (float(cv2.Laplacian(gray[r * th:(r + 1) * th, c * tw:(c + 1) * tw], cv2.CV_64F).var()) for r in range(grid) for c in range(grid)),
        reverse=True,
    )
    return float(np.mean(vals[: max(1, len(vals) // 4)]))


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        # Windows
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
        # macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        # Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Path safety & no-overwrite file ops
# ---------------------------------------------------------------------------
def is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def cleanup_empty_dirs(touched: set[Path], stop_roots: list[Path], skip_underscore: bool = True) -> int:
    """Remove genuinely empty directories bottom-up inside any stop_root.

    Never removes any stop_root itself, never deletes non-empty dirs, and optionally skips
    special underscore-prefixed dirs (_meta, _选片集, etc.).
    """
    roots = [r.resolve() for r in stop_roots if r is not None]
    removed = 0
    for d in sorted(touched, key=lambda p: len(p.parts), reverse=True):
        for p in [d, *d.parents]:
            rp = p.resolve()
            if any(rp == r for r in roots):
                break
            if not any(is_within(rp, r) for r in roots):
                break
            if skip_underscore and p.name.startswith("_"):
                break
            try:
                if p.exists() and p.is_dir() and not any(p.iterdir()):
                    p.rmdir()
                    removed += 1
                else:
                    break
            except OSError:
                break
    return removed


def sync_tags_paths(library_root: Path, rel_map: dict[str, str]) -> int:
    """Update _meta/tags.json paths/folders in-place after move or rename so IDs & ai_tags are preserved."""
    tags_path = library_root / "_meta" / "tags.json"
    if not tags_path.exists() or not rel_map:
        return 0
    try:
        data = json.loads(tags_path.read_text(encoding="utf-8"))
    except Exception:
        return 0
    updated = 0
    items = data.get("items", [])
    for it in items:
        old_rel = it.get("rel_path")
        if old_rel in rel_map:
            new_rel = rel_map[old_rel]
            rel_p = Path(new_rel)
            new_path = library_root / rel_p
            it["rel_path"] = new_rel
            it["path"] = str(new_path.resolve())
            it["filename"] = new_path.name
            it["event"] = rel_p.parts[0] if len(rel_p.parts) >= 2 else library_root.name
            it["folder"] = rel_p.parent.name if rel_p.parent != Path(".") else library_root.name
            updated += 1
        if it.get("companions"):
            it["companions"] = [rel_map.get(c, c) for c in it["companions"]]
    if updated:
        if isinstance(data.get("summary"), dict):
            data["summary"]["folders"] = dict(Counter(it.get("folder", library_root.name) for it in items))
        tmp = tags_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(tags_path)
    return updated


def safe_transfer(src: Path, dst: Path, mode: str) -> None:
    """Move or copy src -> dst. Never overwrites: raises FileExistsError if dst exists."""
    if dst.exists():
        raise FileExistsError(f"destination exists: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "move":
        try:
            os.rename(src, dst)  # same volume; on Windows also refuses to overwrite
        except OSError:
            if dst.exists():
                raise
            shutil.copy2(src, dst)  # cross-volume: copy, verify, then remove source
            if dst.stat().st_size != src.stat().st_size:
                dst.unlink()
                raise OSError(f"size mismatch after cross-volume copy: {src}")
            os.unlink(src)
    else:
        shutil.copy2(src, dst)


class UndoLog:
    """Append-only JSONL undo log. Each completed op is flushed immediately, so a crash or
    Ctrl-C mid-apply still leaves a usable log of everything that actually happened."""

    def __init__(self, path: Path, header: dict[str, Any]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._f = open(path, "a", encoding="utf-8")
        self.write({"type": "header", "created": datetime.now().isoformat(timespec="seconds"), **header})

    def write(self, rec: dict[str, Any]) -> None:
        self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()


def read_undo_ops(path: Path) -> list[dict[str, Any]]:
    """Completed ops from a .jsonl log (v5.1) or a legacy .json log (v5.0)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return list(json.loads(text).get("completed", []))
    ops = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # tolerate a torn last line after a hard crash
        if rec.get("type") == "op":
            ops.append(rec)
    return ops
