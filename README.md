# photo-organizer

[English](README.md) | [简体中文](README_CN.md)

A lightweight, CPU-only photo/video organization and curation skill for multimodal agents (Antigravity, Claude Code, Cursor, etc.). Built for cleaning up messy phone, camera, and cloud photo dumps without touching heavy local ML models or risking original files.

---

## Design Rationale

When trying to automate photo library cleanup, most approaches fall into one of three traps:

1. **Rule-based scripts only**: Fast and predictable, but they can only bucket files by year/month. They cannot tell whether a batch of photos is "Weekend in Hangzhou" or "Walk around the block", let alone pick nine good shots for sharing.
2. **Local vision models**: Setting up CLIP, face recognition, or aesthetic scoring models locally brings heavy dependencies and GPU requirements, while often generalizing poorly on real-world personal photos.
3. **Sending every photo to a VLM**: Passing thousands of full-resolution images to a multimodal model is slow and burns tokens unnecessarily.

This skill takes a different split — treating deterministic Python scripts as the **harness**, and delegating only semantic and aesthetic judgment to the multimodal LLM:

- **Deterministic CPU scripts handle the heavy lifting**: EXIF timestamp and offline GPS clustering (events → scenes), objective cues (sharpness, color tone, orientation, exact byte dedup), rendering lightweight numbered Contact Sheets, and safe file I/O with rollback logs.
- **The multimodal agent acts as the semantic & aesthetic brain**: Instead of inspecting thousands of raw files, the agent glances at a few Contact Sheets to name events/scenes naturally, or filters by objective cues and visually picks the best shots (e.g. a 9-grid set or vertical wallpapers) with explanations.

A nice side effect of this separation is that it stays **AI-native**: there are no frozen local ML models baked into the pipeline. As underlying multimodal models improve in vision and aesthetics, the output quality improves automatically without rewriting the scripts.

---

## Safety Guarantees

Relying solely on prompts like "please don't delete my photos" is not good enough when an agent touches a real photo library. The core guardrails are enforced in code:

- **Never deletes user files**: Blurry shots, exact duplicates, and screenshots are only moved into quarantine folders (`_隔离区_废片`, `_隔离区_重复`, `_杂图与截图`).
- **Never overwrites**: Every move or copy refuses if the destination path already exists.
- **Dry-run before apply**: `plan` prints the full target folder tree and counts; `apply` only runs after explicit user approval.
- **Crash-safe incremental undo**: Every file operation is flushed and `fsync`'d to `_meta/undo_<timestamp>.jsonl` as it completes. Even if interrupted mid-run, `undo` rolls back what actually happened.
- **Real-world media edge cases**: Keeps `JPG/HEIC + RAW (.NEF/.CR3/.ARW/.DNG) + .xmp/.aae` sidecars grouped together, handles `.livp` Live Photos and DJI `.srt` telemetry, protects burst shots from forced quarantine, and never auto-culls RAW-only files.

---

## Output Layout

Organizes a flat dump of files into 2-level event/scene folders (single-scene events stay 1-level):

```text
PhotoLibrary/
├── 2025-05-01_杭州西湖周末/
│   ├── 断桥白堤/
│   ├── 灵隐寺/
│   └── 河坊街夜景/
├── 2025-05-10_小区散步/
├── _选片集/
│   └── 西湖九宫格/           # Ordered picks: 01_xxx.jpg .. 09_xxx.jpg
├── _杂图与截图/              # Screenshots & non-camera images
├── _隔离区_废片/             # Blurry / blank / extreme exposure
├── _隔离区_重复/             # Exact byte duplicates
└── _meta/
    ├── tags.json             # Incremental metadata & feature index
    └── undo_20250512.jsonl   # Incremental rollback log
```

---

## Quick Start

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/) (recommended).

### 1. Install into your agent's skills directory

```bash
git clone https://github.com/<YOUR_USERNAME>/photo-organizer.git ~/.agents/skills/photo-organizer
cd ~/.agents/skills/photo-organizer
uv sync
```

### 2. Use via natural language

Once installed, just ask your agent:

- *"Organize the photos in `D:/Photos/Raw` into `D:/Photos/Library`."*
- *"Index my organized library and pick 9 photos for a social media grid, exported in reading order."*
- *"Find 6 vertical sunset shots with good mood for phone wallpapers."*
- *"Roll back the last organization run."*

---

## Repository Structure

```text
photo-organizer/
├── SKILL.md                  # Agent instructions, safety redlines & workflows
├── pyproject.toml            # Pure-CPU dependencies (Pillow, pillow-heif, opencv, exifread, reverse-geocoder)
└── scripts/
    ├── common.py             # EXIF/GPS, RAW/sidecar grouping, Contact Sheets, UndoLog
    ├── organize.py           # scan / plan / apply / undo CLI
    ├── index_photos.py       # Incremental metadata & feature indexer (_meta/tags.json)
    └── export_picks.py       # Objective filtering, candidate sheets & ordered export
```

## License

[MIT](LICENSE)
