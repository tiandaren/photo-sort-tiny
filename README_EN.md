# photo-sort-tiny

[![LINUX DO](https://img.shields.io/badge/LINUX%20DO-Community-FEB005?style=flat-square&logo=linux&logoColor=white&labelColor=1c1c1c)](https://linux.do/)

[简体中文](README.md) | [English](README_EN.md)

A lightweight, CPU-only photo/video organization and curation skill for multimodal agents (Antigravity, Claude Code, Cursor, Codex, etc.). Built for cleaning up messy phone, camera, and cloud photo dumps without touching heavy local ML models or risking original files.

---

## Design Rationale

When trying to automate photo library cleanup, most approaches fall into one of three traps:

1. **Rule-based scripts only**: Fast and predictable, but they can only bucket files by year/month. They cannot tell whether a batch of photos is Weekend in Hangzhou or Walk around the block, let alone pick nine good shots for sharing.
2. **Local vision models**: Setting up CLIP, face recognition, or aesthetic scoring models locally brings heavy dependencies and GPU requirements, while often generalizing poorly on real-world personal photos.
3. **Sending every photo to a VLM**: Passing thousands of full-resolution images to a multimodal model is slow and burns tokens unnecessarily.

This skill takes a different split — treating deterministic Python scripts as the **harness**, and delegating only semantic and aesthetic judgment to the multimodal LLM:

- **Deterministic CPU scripts handle the heavy lifting**: EXIF/video-container timestamp and offline GPS clustering (multi-day travel aggregation, events → scenes, monthly small-event merging), objective visual cues (sharpness, color tone, orientation, sky/green/warm ratios), packed 4×4 Overview Contact Sheets to minimize tokens, safe batch renaming, and crash-safe file I/O with rollback logs.
- **The multimodal agent acts as the semantic & aesthetic brain**: Instead of inspecting thousands of raw files, the agent glances at a few dense Overview Contact Sheets to name events/scenes naturally, batch-writes AI semantic tags (`--apply-tags`), or filters by objective cues and visually picks the best shots (e.g. a 9-grid set or vertical wallpapers) with explanations.

A nice side effect of this separation is that it stays **AI-native**: there are no frozen local ML models baked into the pipeline. As underlying multimodal models improve in vision and aesthetics, the output quality improves automatically without rewriting the scripts.

---

## Safety Guarantees

Relying solely on prompts asking an agent not to delete photos is not good enough when touching a real photo library. The core guardrails are enforced in code:

- **Never deletes user files**: Blurry/blank shots and screenshots are only moved into quarantine folders (`_隔离区_废片`, `_杂图与截图`, `_无法读取`). Bursts and duplicates stay untouched in their event folders.
- **Never overwrites**: Every move, copy, or rename refuses if the destination path already exists.
- **Dry-run before apply**: Both `plan` and `rename` print the full target tree and counts first; changes only execute after explicit user approval.
- **Crash-safe incremental undo**: Every file operation is flushed and fsync-ed to `_meta/undo_<timestamp>.jsonl` as it completes. Even if interrupted mid-run, `undo` rolls back what actually happened.
- **Real-world media edge cases**: Keeps `JPG/HEIC + RAW (.NEF/.CR3/.ARW/.DNG) + .xmp/.aae` sidecars grouped together, reads MP4/MOV creation time & GPS without `ffmpeg`, handles `.livp` Live Photos and DJI `.srt` telemetry, catches iPhone PNG screenshots, and never auto-culls RAW-only files.

---

## Output Layout

Organizes a flat dump of files into 2-level event/scene folders (single-scene events stay 1-level, and small single-day events merge into monthly folders):

```text
PhotoLibrary/
├── 2025-05-01_杭州西湖周末/
│   ├── 断桥白堤/
│   ├── 灵隐寺/
│   └── 河坊街夜景/
├── 2025-05-10_小区散步/
├── 2025-05_日常碎片/           # Small single-day events (<= 5 items) merged by month
├── _选片集/
│   └── 西湖九宫格/             # Ordered picks: 01_xxx.jpg .. 09_xxx.jpg
├── _杂图与截图/                # Screenshots (incl. iPhone PNGs) & non-camera images
├── _隔离区_废片/               # Blurry / blank / extreme exposure
├── _无法读取/                  # Corrupted or unreadable files
└── _meta/
    ├── tags.json               # Incremental metadata, visual features & AI tags
    └── undo_20250512.jsonl     # Incremental rollback log
```

---

## Quick Start

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/) (recommended).

### 1. Install the skill

**Option A: One-command install via [skills.sh](https://skills.sh/) (recommended)**

```bash
npx skills add tiandaren/photo-sort-tiny
```

**Option B: Manual install into your agent skills directory**

```bash
git clone https://github.com/tiandaren/photo-sort-tiny.git ~/.agents/skills/photo-sort-tiny
cd ~/.agents/skills/photo-sort-tiny
uv sync
```

### 2. Use via natural language

Once installed, just ask your agent:

- *Organize the photos in `D:/Photos/Raw` into `D:/Photos/Library`.*
- *Batch-rename my organized library by date, time, and location (show dry-run first).*
- *Index my organized library and pick 9 photos for a social media grid, exported in reading order.*
- *Find 6 vertical sunset shots with good mood for phone wallpapers.*
- *Roll back the last organization run.*

---

## Repository Structure

```text
photo-sort-tiny/
├── SKILL.md                  # Agent instructions, safety redlines & workflows
├── pyproject.toml            # Pure-CPU dependencies (Pillow, pillow-heif, opencv, exifread, reverse-geocoder)
└── scripts/
    ├── common.py             # EXIF/GPS/video metadata, RAW/sidecar grouping, Contact Sheets, UndoLog
    ├── organize.py           # scan / plan / apply / rename / undo CLI
    ├── index_photos.py       # Incremental metadata, visual feature & AI tag indexer (_meta/tags.json)
    └── export_picks.py       # Objective filtering, candidate sheets & ordered export
```

## Community

Shared with the [LINUX DO](https://linux.do/) community. Feedback and contributions are welcome.

## License

[MIT](LICENSE)
