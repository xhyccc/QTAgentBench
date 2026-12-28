# 独立人工裁决工作台 / Independent Human Adjudication Kit (`human_verdict/`)

离线、严格双盲、全程中英文对照同时显示的人工裁决工作台 / Offline, strictly blinded, simultaneous Chinese–English bilingual human-adjudication workstation for:

> **When the Market Answers Back: What Can a Trading-Agent Benchmark Identify?**

## 使用流程 / Workflow

1. **直接用浏览器打开 `index.html` / Open `index.html` directly in any browser**
   - 无需联网、无需本地服务器（支持 `file://` 直接打开），全部界面、编码准则、14 项论文裁决字段与全部 20 项指标复算任务均**中英文同时对照显示**（无需切换）。
   - Works completely offline via `file://` with zero server setup; all labels, rubrics, 14 paper-coding fields, and all 20 metric-recomputation tasks are displayed **simultaneously in Chinese and English** (no toggling).
2. **双盲独立评审 / Independent Double-Blind Rating**
   - 两位独立人类研究者分别在右上角填写不同代号（如 `H1`、`H2`）及日期，**不要提前查看论文表格或 AI 编码文件**。
   - Two independent human researchers enter distinct **Reviewer Codes** (e.g., `H1`, `H2`) and date without consulting manuscript tables or prior AI audit files.
   - **标签页 1 — 顶会论文裁决（50 篇） / Tab 1 — Conference Papers (50)**：覆盖全部 16 篇 6 顶会 LLM 智能体论文、全部非离线评估论文（X/I/L/A）、Wave-2 边界复核论文及分层抽样样本，提供直达全文 PDF 与出版商链接。
   - **标签页 2 — 计算指标复算（20 项） / Tab 2 — Metric Checks (20)**：基于 `../qtagentbench/results/` 原始数据独立复算 20 项核心指标。
3. **导出标准 CSV / Export Canonical CSVs**
   - 点击顶部 **导出论文 CSV / Export Papers**（生成 `conference_priority_<代号>.csv`）与 **导出指标 CSV / Export Metrics**（生成 `metrics_<代号>.csv`），导出值严格保持 `adjudication_irr.py` 规范字段。
   - Click **Export Papers** and **Export Metrics** to save RFC-4180 CSVs matching the canonical `adjudication_irr.py` schema.
4. **计算双人一致性（κ / α）并更新论文 Table 3 / Compute Dual-Rater IRR & Update Table 3**
   - 在 **标签页 3 / Tab 3** 同时上传两位评审员的 `conference_priority_*.csv`，即时计算精确名义 Cohen's κ、Krippendorff's α 并逐项核对分歧；随后运行下方离线命令回写 `generated/study1_audit_protocol.tex`：

```bash
python3 -B scripts/adjudication_irr.py   --rater-a human_verdict/conference_priority_H1.csv   --rater-b human_verdict/conference_priority_H2.csv   --write-tex
```

## 目录文件说明 / Files in This Folder

| 文件 / File | 说明 / Description |
| --- | --- |
| `index.html` | 单文件离线双盲人工裁决工作台（全程中英文同时对照、本地自动保存、CSV 导入导出、实时 κ/α 计算） / Self-contained offline double-blind workstation (simultaneous ZH+EN display, localStorage autosave, CSV import/export, live κ/α calculator) |
| `conference_priority.csv` | 空白 50 篇 6 顶会优先论文模板（`adjudication_irr.py` 标准格式） / Blank 50-row 6-conference priority template |
| `metrics.csv` | 空白 20 项计算指标复算模板 / Blank 20-row computational recomputation template |
| `README.md` | 本双语说明文档 / This bilingual guide |
