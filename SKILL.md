---
name: photo-organizer
description: Lightweight CPU-only photo/video organizer and AI-guided curation skill (整理照片、相册分类、按事件/景点归档、选片、挑照片、九宫格、壁纸). Organizes media (incl. RAW + .xmp/.aae sidecars) into 2-level event/scene folders with crash-safe undo logs, builds a rich metadata/feature index (_meta/tags.json), and guides the multimodal AI to inspect packed Overview Contact Sheets, tag semantics, rename safely, and pick/export the best photos. Use when the user asks to organize, sort, index, tag, rename, cull, or pick photos in any directory.
---

# Photo Organizer Skill (v5.2)

Zero ML models, zero GPU. **You (the multimodal Agent) are the aesthetic & semantic brain**; the scripts only do CPU batch I/O, spatiotemporal EXIF/GPS clustering, objective cues, packed Overview Contact Sheets, and no-overwrite file moves/renames.

## Safety Redlines (NEVER Violate)

1. **Never delete user files.** Junk/blurry/unreadable files are only *moved* into buckets. The only removals the scripts ever perform are of their own artifacts: `undo` of a `--mode copy` apply removes the unmodified copies it created (originals untouched), and `apply --mode move` / `export_picks --export-move` / `undo` remove genuinely *empty* leftover folders (never roots or `_` buckets). `export_picks --overwrite` *renames* the old export folder, it never deletes.
2. **Never overwrite.** Every move/copy/rename refuses if the destination exists (reported as an error, file left in place).
3. **Never apply or rename without approval.** Show the `plan` / `rename` dry-run output (folder tree + counts) and wait for an explicit "yes". Mention how many files go to each `_隔离区_*` / `_杂图与截图` / `_无法读取` bucket so the user can veto aggressive culls.
4. **Never force-quarantine bursts or duplicates.** Near-identical shots and copies stay in their event/scene folders untouched.
5. Don't run shell commands that delete or rename inside the photo library yourself — use the scripts.

## Directory Conventions

| Path | Meaning |
|---|---|
| `<source_dir>` | Raw input folder (may equal `<output_dir>` for in-place organizing) |
| `<output_dir>` | Organized library root |
| `<work_dir>` | Scratch dir for manifest/sheets/naming/plan. **Must be outside both source and output** (scripts refuse otherwise). E.g. `<artifact_dir>/scratch/po_<YYYYMMDD_HHMM>` or a temp folder like `/tmp/po_<YYYYMMDD_HHMM>` |

Output layout:

- Multi-scene event: `YYYY-MM-DD_事件名/景点或阶段/` · Single-scene event: `YYYY-MM-DD_事件名/`
- Small single-day events (default `<= 5` items): merged into `YYYY-MM_日常碎片/` (flat, no tiny fragmented folders)
- Picks (non-destructive): `_选片集/<选片主题>/`
- Buckets: `_隔离区_废片/` (blurry/blank/extreme exposure), `_杂图与截图/` (screenshots incl. iPhone `.png` without camera Make/Model, chat images, non-camera PNG), `_无法读取/` (decode failures — tell the user), `_相机缓存_LRF/` (`.lrf/.thm`), `_孤立附属文件/` (sidecars with no matching photo), `_待确认时间/` (no timestamp), `_meta/` (undo logs, `tags.json`)

All scripts skip these special folders when walking a tree, so re-running on an organized library is safe.

### RAW & sidecar handling

Files in the same folder sharing a base name form one group, e.g. `DSC_0012.JPG` + `DSC_0012.NEF` + `DSC_0012.xmp` (or `DSC_0012.NEF.xmp`), or iPhone `IMG_0042.HEIC` + `IMG_0042.AAE`.

- JPG/HEIC is the **primary**; RAW and `.xmp/.aae` are **companions** that always move/rename to the same folder and keep a matching base name (on a name clash the whole group becomes `DSC_0012_1.*`).
- **RAW-only** shots (no JPG) are primaries themselves: time/GPS from EXIF, contact-sheet preview from the embedded JPEG thumbnail. They are **never auto-culled** as blurry, and have `sharpness: null` in the index.
- `.srt` (DJI telemetry) follows the same-name video. Videos are always independent files.

All commands run from this skill's directory (the folder containing `SKILL.md` and `pyproject.toml`):

```bash
cd <skill_dir>
```

---

## Workflow A: Organize a Raw Photo/Video Folder

### 1. Scan & Spatiotemporal Cluster

```bash
uv run python scripts/organize.py scan "<source_dir>" --work-dir "<work_dir>"
```

How v5.2 clusters events:
- **Day + Space split**: splits events on time gap `> 24h` (`--event-gap-hours 24`) OR cross-day GPS jump `> 50 km` (`--cross-city-km 50`).
- **Multi-day travel aggregation**: infers home city automatically (or pass `--home-city "Hangzhou"`) and merges consecutive away-from-home / high-density trip days (`--travel-min-daily 15`) into one multi-day travel event (e.g. a multi-city road trip), keeping per-day/city sub-scenes inside.
- **Monthly small-event merge**: single-day events with `<= 5` items (`--small-event-max 5`, disable with `--no-merge-small`) automatically merge into `YYYY-MM_日常碎片/` and skip contact sheet generation to save tokens.
- **Packed Overview Contact Sheets**: instead of hundreds of tiny per-scene JPGs, `scan` renders dense 4×4 `sheets/overview_01.jpg`, `overview_02.jpg`... (1~4 tiles per scene scaled by photo count, color-coded by event). Pass `--per-scene-sheets` only if you need legacy individual scene sheets.
- **iPhone PNG screenshots**: any `.png` with empty camera `Make`/`Model` goes straight to `_杂图与截图/` even if it has `EXIF DateTimeOriginal`.

Next:
- Read `<work_dir>/events_summary.json` and view `<work_dir>/sheets/overview_*.jpg` with your image-viewing / file-reading tool (e.g. `read_file` / `Read`).
- Write `<work_dir>/naming.json` (all keys optional; unspecified events fall back to `<start_date>_<GPS地名>`, monthly buckets fall back to `YYYY-MM_日常碎片`):

```json
{
  "events": {
    "E01": {
      "event_name": "杭州西湖周末",
      "is_travel": true,
      "scenes": { "E01_S01": "断桥白堤", "E01_S02": "灵隐寺", "E01_S03": "河坊街夜景" }
    },
    "E02": { "event_name": "小区散步", "is_travel": false },
    "E03": { "folder_name": "2024-05-01_五一聚会" },
    "M2024_05": { "folder_name": "2024-05_日常碎片" }
  }
}
```

| Key | Effect |
|---|---|
| `event_name` | Folder becomes `<start_date>_<event_name>` |
| `folder_name` | Exact folder name (overrides `event_name`); use it to merge into an **existing** event folder |
| `is_travel` | `true` → 2-level (scene subfolders); `false` → everything flat in the event folder. Default: 2-level iff the event has >1 scene |
| `flatten_scenes` | `true` → promote each scene in `scenes` directly to a top-level `<scene_date>_<scene_name>` folder |
| `scenes` | `scene_id → subfolder name`; unnamed scenes use their `scene_id` |

Illegal path characters are replaced with `_` automatically.

### 2. Dry-run Plan → Approve → Apply (→ Undo)

```bash
uv run python scripts/organize.py plan --work-dir "<work_dir>" --output-dir "<output_dir>"
```

Show the printed tree (per folder: 图 / RAW / 视 / 附属 / 缓存 / 孤立 counts) to the user. After explicit approval:

```bash
uv run python scripts/organize.py apply --work-dir "<work_dir>" --mode move   # or --mode copy
uv run python scripts/index_photos.py --target-dir "<output_dir>"
```

- `apply --mode move` automatically cleans up genuinely empty leftover source folders (never deletes root dirs or `_` buckets) and syncs `_meta/tags.json` paths when reorganizing an already-indexed library (preserving photo IDs & `ai_tags`).
- MP4/MOV videos (e.g. iPhone `IMG_xxxx.MOV`, camera `.MP4`) automatically extract creation time & GPS from container metadata (`mvhd` / QuickTime `©day` / `©xyz`) without needing `ffmpeg`, so videos join the right event and rename cleanly.
- `apply` writes `<output_dir>/_meta/undo_<timestamp>.jsonl` **incrementally**. Report any `ERROR` lines to the user.
- Rollback (works for `apply`, `rename`, `export-move`, and legacy `.json` logs):

```bash
uv run python scripts/organize.py undo "<output_dir>/_meta/undo_<timestamp>.jsonl"
```

### 3. Safe Batch Rename (Optional)

Rename media files (together with their RAW/sidecar companions) by timestamp/location, with dry-run preview, crash-safe undo log, and automatic `_meta/tags.json` sync (preserving photo IDs & `ai_tags`):

```bash
# 1. Dry-run preview first (required before --apply):
uv run python scripts/organize.py rename "<output_dir>" --pattern "{date}_{time}_{geo}_{orig}"

# 2. Execute after user approval:
uv run python scripts/organize.py rename "<output_dir>" --pattern "{date}_{time}_{geo}_{orig}" --apply
```

Supported placeholders: `{date}` (`YYYYMMDD`), `{time}` (`HHMMSS`), `{dt}`, `{geo}` (auto-omitted cleanly if no GPS), `{folder}`, `{orig}` (deduplicates existing `YYYYMMDD_HHMMSS_` prefix), `{seq}` (`001`..). Pass `--use-mtime` to include files without EXIF/filename timestamps.

---

## Workflow B: Indexing, Semantic Tagging & AI-Guided Photo Picking

`index_photos.py` incrementally writes `<target_dir>/_meta/tags.json` with:
- **EXIF & GPS**: `timestamp` (+`time_source`), `time_of_day`, `camera`, `focal_length`, `focal_length_35mm`, `f_number`, `iso`, `city`/`geo`.
- **Visual features (zero ML models)**: `orientation`, `color_tone`, `brightness`, `sharpness`, `features` (`sky_ratio`, `green_ratio`, `warm_ratio`, `skin_ratio`, optional `face_count`), and `auto_hints` (e.g. `蓝天`, `绿植`, `疑似人像`, `广角风景`, `长焦`, `大光圈`, `暗光夜景`).
- **AI semantic tags**: `ai_tags` & `ai_note` (preserved across re-indexing and `organize.py rename`).

**Photo IDs (`P0001`…) are stable** across re-indexing as long as `rel_path` doesn't change.

```bash
uv run python scripts/index_photos.py --target-dir "<library>"
uv run python scripts/export_picks.py --tags-file "<library>/_meta/tags.json" --stats
```

### Batch-writing AI Semantic Tags (`美食`/`人物`/`景色`/`天空`...)

After inspecting Contact Sheets, write a JSON patch (e.g. `<work_dir>/tags_patch.json`):

```json
{
  "P0012": {"ai_tags": ["美食", "室内"], "ai_note": "火锅特写"},
  "P0034": ["人物", "日落", "海边"]
}
```

Apply atomically (`--tag-mode merge` by default, or `replace`):

```bash
uv run python scripts/index_photos.py --target-dir "<library>" --apply-tags "<work_dir>/tags_patch.json"
```

### How you (the AI) should pick photos

For requests like *"挑 9 张适合发朋友圈的九宫格"*、*"找几张氛围感好的日落合照"*、*"选 6 张竖图做壁纸"*、*"把所有美食照筛出来"*:

1. **Narrow with objective filters** (`--folder`, `--city`, `--camera`, `--orientation`, `--tone`, `--time-of-day`, `--hint`, `--tag`, `--min-sky`, `--min-green`, `--focal-min`, `--focal-max`, `--min-sharpness`, `--diverse-sec 60`) and render numbered Contact Sheets (`--limit 16 --sheet "<work_dir>/cand_1.jpg"`, or `--sheets-dir "<work_dir>/sheets"`). Note `--min-sharpness > 0` excludes RAW-only photos; always trust your own eyes on the Contact Sheets.
2. **Inspect sheets with your image-viewing tool (e.g. `read_file` / `Read`)** and judge composition, light/mood, expression, and variety. If fine detail matters, re-render finalists (`--ids A,B,C,D --sheet ...`, 4 tiles = larger).
3. **Export by ID in the intended order** — `--ids` order becomes the `01_`, `02_`… filename prefix. Unknown IDs abort the export. Explain briefly why each shot was chosen.

```bash
# Candidate sheet using rich objective filters:
uv run python scripts/export_picks.py --tags-file "<library>/_meta/tags.json" \
  --hint "蓝天,广角风景" --orientation 竖图 --diverse-sec 60 --limit 16 --sheet "<work_dir>/cand_1.jpg"

# Export picks (in order) as copies; add --with-companions to include RAW/.xmp/.aae:
uv run python scripts/export_picks.py --tags-file "<library>/_meta/tags.json" \
  --ids "P0012,P0034,P0058,P0102" --sheet "<work_dir>/final_picks.jpg" \
  --export-copy "<library>/_选片集/<选片主题>"

# Or move picks directly into a standalone folder (always moves RAW/sidecars too + writes undo_move_*.jsonl):
uv run python scripts/export_picks.py --tags-file "<library>/_meta/tags.json" \
  --ids "P0012,P0034" --export-move "<library>/<独立目录名>"
# Re-run index_photos.py afterwards to refresh tags.json.
```

Export rules: copy/link targets inside the library must be under `_选片集/`; `--export-move` may target any standalone folder outside `_meta/` (writes a reversible `undo_move_<ts>.jsonl` and cleans up emptied source folders); existing files are skipped, never overwritten; `--overwrite` moves a previous non-empty export folder to `<name>_旧_<timestamp>`; `--export-links` (hard links) works only on the same filesystem/volume; `--files` takes rel_paths (bare filenames only if unique). Supports `.livp` Live Photos natively.

---

Maintainers: shared logic lives in `scripts/common.py`.
