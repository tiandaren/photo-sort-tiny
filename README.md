# photo-sort-tiny

[![LINUX DO](https://img.shields.io/badge/LINUX%20DO-社区认可-FEB005?style=flat-square&logo=linux&logoColor=white&labelColor=1c1c1c)](https://linux.do/)

[简体中文](README.md) | [English](README_EN.md)

一个给多模态 Agent 用的本地照片/视频整理与选片 Skill。纯 CPU 运行，不依赖本地视觉模型或显卡，适合用来收拾手机、相机、网盘里堆了很久的杂乱相册。

支持 Antigravity、Claude Code、Cursor、Codex 等具备识图能力和本地命令执行能力的 Agent。

---

## 为什么做成这样

手机和相机的照片攒久了基本都会变成一团乱麻。以前想自动化整理，常见做法大概有三种：

1. **纯规则脚本**：按年月建文件夹，安全且快，但它不知道这一堆照片是杭州周末游还是小区散步，更没法帮你挑出好看的发朋友圈。
2. **本地小模型方案**：在本地搭 CLIP、人脸或美学评分模型，环境重、吃显卡，而且小模型的泛化能力在真实生活场景里往往一般。
3. **全量丢给多模态大模型**：把几千张原图直接塞给模型看，太慢，Token 消耗也完全划不来。

写这个 Skill 的核心想法是做**职责切分**——把代码当作给大模型配的 harness（马鞍），让确定性的逻辑和模型能力各干各的事：

- **脚本只做确定性的批处理**：读 EXIF / MP4・MOV 视频容器时间和离线 GPS 做时空聚类（支持多日旅行自动聚合与零散日常按月合并）、算清晰度和色调等客观指标、把多个场景紧凑拼成 4×4 Overview Contact Sheet（大幅省 Token），以及负责安全批量重命名、落盘和回滚。
- **多模态大模型只做语义和审美判断**：模型不需要一张张看原图，扫一眼紧凑的 Overview Contact Sheet 就能理解场景、给事件和景点起自然的目录名、批量写入 AI 语义标签（`--apply-tags`）；建完索引后，也能结合客观条件初筛 + 看拼图，帮你挑出朋友圈九宫格或壁纸，并说明选片理由。

这样做有一个很明显的优势，就是它足够 **AI native**：整个项目里没有任何硬编码的本地 ML 模型，以后底层多模态模型的识图和审美能力继续升级，这个工具的效果会自然跟着变好，不需要重写业务代码。

---

## 安全约束

让 Agent 直接操作自己存了好几年的相册，光靠提示词嘱咐千万别删文件是不靠谱的。所以几个核心约束都直接写死在了脚本层：

- **不删原文件**：模糊片、纯黑/过曝废片、截图和聊天图不会被删除，只会移到对应的隔离目录（`_隔离区_废片`、`_杂图与截图`、`_无法读取`），留给人自己决定；连拍和重复图保留在原事件目录中不强制隔离。
- **不覆盖已有文件**：移动、复制或重命名前都会检查目标路径，只要冲突就报错跳过。
- **先看方案再执行**：`plan` 和 `rename` 都会先做 dry-run 打印完整的目标目录树和各分类数量，必须等人明确确认后才会执行。
- **可中断回滚（Undo）**：每移动或重命名一个文件，都会立刻 `flush + fsync` 写入 `_meta/undo_<timestamp>.jsonl`。哪怕中途 Ctrl-C 或异常退出，也能通过 `undo` 命令按实际已执行的记录回滚。
- **处理真实拍摄的边界情况**：`JPG/HEIC + RAW (.NEF/.CR3/.ARW/.DNG) + .xmp/.aae` 会按同名绑定成一组一起移动和重命名；免 `ffmpeg` 提取 MP4/MOV 视频时间和 GPS；兼容 `.livp` 实况图和大疆 `.srt` 字幕；自动识别 iPhone PNG 截图；纯 RAW 文件不会自动判废。

---

## 整理后的目录结构

整理前通常是一堆混在一起的 `IMG_xxxx`、截图和废片；整理后会按事件 / 景点组织成两级目录（单场景事件自动扁平为一级，单日零散照片自动按月合并）：

```text
PhotoLibrary/
├── 2025-05-01_杭州西湖周末/
│   ├── 断桥白堤/
│   ├── 灵隐寺/
│   └── 河坊街夜景/
├── 2025-05-10_小区散步/
├── 2025-05_日常碎片/           # 单日零散事件（默认 <= 5 张）按月自动合并
├── _选片集/
│   └── 西湖九宫格/             # 按展示顺序编号导出：01_xxx.jpg .. 09_xxx.jpg
├── _杂图与截图/                # 手机截图（含 iPhone PNG）、聊天转发图等非相机图片
├── _隔离区_废片/               # 严重模糊、纯黑或严重过曝
├── _无法读取/                  # 解码失败或损坏的文件
└── _meta/
    ├── tags.json               # 增量元数据、客观特征与 AI 语义标签索引
    └── undo_20250512.jsonl     # 增量回滚日志
```

---

## 怎么用

环境要求：Python `>= 3.11`，推荐用 [`uv`](https://docs.astral.sh/uv/) 管理依赖。

### 1. 安装 Skill

**方式一：通过 [skills.sh](https://skills.sh/) 一键安装（推荐）**

```bash
npx skills add tiandaren/photo-sort-tiny
```

**方式二：手动克隆到 Agent 的 skills 目录**

```bash
git clone https://github.com/tiandaren/photo-sort-tiny.git ~/.agents/skills/photo-sort-tiny
cd ~/.agents/skills/photo-sort-tiny
uv sync
```

### 2. 直接用自然语言让 Agent 调用

配置好之后，直接对 Agent 提需求就行，例如：

- 帮我把 `D:/Photos/待整理` 里的照片整理到 `D:/Photos/相册库`。
- 把整理好的相册按日期、时间和地点安全批量重命名（先预览方案）。
- 给整理好的相册建个索引，挑 9 张适合发朋友圈的九宫格，按排版顺序导出来。
- 找 6 张氛围感好一点的竖图日落做壁纸。
- 把刚才那次整理全部回滚。

---

## 仓库结构

```text
photo-sort-tiny/
├── SKILL.md                  # Agent 行为规范、安全红线与工作流说明
├── pyproject.toml            # 纯 CPU 依赖（Pillow / pillow-heif / opencv / exifread / reverse-geocoder）
└── scripts/
    ├── common.py             # EXIF/GPS/视频元数据解析、RAW/伴生文件分组、Contact Sheet 渲染、UndoLog
    ├── organize.py           # scan / plan / apply / rename / undo 入口
    ├── index_photos.py       # 增量特征与 AI 语义标签索引（生成 _meta/tags.json）
    └── export_picks.py       # 客观条件初筛、候选拼图生成与按序导出
```

## 社区

本项目发布于 [LINUX DO](https://linux.do/) 社区，欢迎交流反馈。

## License

[MIT](LICENSE)
