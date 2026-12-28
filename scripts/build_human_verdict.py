"""Build the standalone, strictly blinded offline HTML human-adjudication workstation.

Outputs inside submission_package/human_verdict/:
- index.html               Self-contained offline HTML workstation (file:// safe)
- conference_priority.csv  Blank 50-row 6-conference priority template
- metrics.csv              Blank 20-row computational recomputation template
- README.md                Bilingual (EN/ZH) double-blind adjudication guide

STRICT BLINDING INVARIANT:
This script NEVER reads any AI-coded outputs (evidence.csv, feedback_audit.psv,
overlap_audit.psv, agent_crosscode.psv, operations_audit.psv, agent_evidence.csv).
It reads ONLY public bibliographic metadata (screening.csv, hits.csv, retrieval.csv,
recovered.csv, recovered_v3.psv URLs only) and the blank adjudication templates.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ADJ = DATA / "adjudication"
OUT_DIR = ROOT / "human_verdict"


def read_csv_rows(path: Path, delimiter: str = ",") -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f, delimiter=delimiter)
        assert r.fieldnames is not None
        return list(r.fieldnames), list(r)


METRICS_ZH: dict[str, tuple[str, str]] = {
    "Paired window construction": (
        "配对历史窗口构建",
        "在不查看模型输出的前提下，独立重构全部候选历史窗口、可行路由方案、快捷策略失败情况以及基线对手方成交差异。",
    ),
    "Market calibration": (
        "市场状态与基线校准",
        "独立复算仅在开发集（2003–2008）上的 Desk 参考控制器通过率，并核验筛选区间与敏感性区间均未触及 0% 或 100% 天花板/地板。",
    ),
    "Limit book": (
        "限价订单簿 FIFO 撮合",
        "独立执行先入先出（FIFO）订单簿撮合与残余仓位重估，并在完整配对自然年层面做重抽样统计。",
    ),
    "Scenario handoff": (
        "场景指令交接与成交核算",
        "直接从原始 JSONL 日志推导有效指令通知、下单手数、多场所拆分、冲击后成交量、补救成本及对手方损失。",
    ),
    "Paired scenario reliability": (
        "配对场景可靠性分解",
        "核对两种流向配置以及嵌套的 Plan / Private / Full 三级通过率，分别区分风控门控拒单与未观察到的消息。",
    ),
    "Hidden market variation": (
        "隐藏市场状态变异枚举",
        "固定参考下单方案，分别变动行情延迟与流向状态，枚举每个历史窗口的不同五元组报告数与盲猜覆盖率上限。",
    ),
    "Long matched repeats": (
        "长程配对重复抽样（k=128）",
        "核验各实验键、输入、推理档位与抽样次数互不重叠；重构各起点子集、尾部分位数、缺失上下界、整窗配对差及按启动时序的重叠区间。",
    ),
    "Event-time tape": (
        "事件时间盘口回放",
        "回放延迟成交回执与共享公共流动性；比较首次拒单时刻、零拒单生存曲线、按时成交占比以及剔除己方切片后对手方成交结果。",
    ),
    "Controller compilation": (
        "控制器程序编译与解码",
        "独立解码模型输出的 15 字段控制器程序，分离语法无效与超时未知回复并核验子集尾部；将主路径 0–15、敏感性路径 16–1023 与边界探针严格区分。",
    ),
    "Matched order windows and abstention": (
        "配对跨窗口覆盖与弃权检验",
        "核验互补历史窗口、单窗单一流向、单标量变动以及弃权配对双承诺；重构全部六项对比及自然年聚类/缺失界敏感性。",
    ),
    "Receipt identifiability": (
        "成交回执部分识别枚举",
        "枚举产生完全相同私有回执的所有潜在供给状态并计算全部对手方损失；对比仅披露 A、仅披露 B、合并与分场所回执，并区分实测记录与全网格。",
    ),
    "Evidence and effort": (
        "披露视角与推理档位对照（含 900s 复查）",
        "重建配对样本，对比披露视角与推理档位并界定超时未返回区间；分别报告唯一性识别、精确边界与返回率，将 900s 复查单独核查而不得替换原 120s 超时。",
    ),
    "Controller support and aggregation": (
        "控制器边界支撑集与聚合敏感性",
        "遍历紧急手数与价格上限组合，推导支撑集并测试极小探针；在新测试流上核验到期最差母单成交及紧急报量变化引起的首次分歧与通过率损失。",
    ),
    "Ledger factorial": (
        "台账安全机制 2×2×2 析因实验",
        "在测试流 5120–6143 上独立开关回执去重、在途预留与公共深度扣减；将私有预览与不活跃交易者对照，核验全部四种市场制度下的按时成交与增益变化。",
    ),
    "Provider supply and residual marking": (
        "流动性供给偏移与残余持仓估值",
        "复现配对挂单深度偏移（k∈{-1,0,+1,+6}）与深池对照；区分损失成交量、改善成交量与纯价格变化，对比两种残余持仓盯市口径并按完整自然年重抽样。",
    ),
    "Observed quote forecasts": (
        "NASDAQ 公开盘口事后深度预测",
        "重构全部公开样本，核验方向、行对齐、剔除小时块后的补集、固定时钟截断、更新步数、平局处理、互不重叠子集、等权/事件加权与留一股票稳健性。",
    ),
    "Event attribution": (
        "因果事件归因与混合区间审计",
        "仅依据原始提示词核对两类事件流并计算条件上下界；分别复算最优查询率、配对得分、缺失界、自然年重抽样以及所选查询的理论价值（混合 LLM+计算器）。",
    ),
    "Minimum controller test": (
        "极小控制器识别证书（11 项检验）",
        "枚举全部单字段与双字段合法改动，验证两两不相交见证集、所选 11 项记录的覆盖完备性以及支撑集外探针的增量辨识力，并将决策一致性与服务通过率分开报告。",
    ),
    "Paired service decisions": (
        "配对私有预览与共享执行决策对比",
        "在互不重叠的新随机流上重放原始模型提案；将私有预览与不活跃对照比较，并在 80%/90%/95% 三个阈值下双向统计通过翻转率，同时保留提案重数与 1 例缺失提案。",
    ),
    "Cross-resolution capacity": (
        "NASDAQ L1/L10 跨分辨率流动性容量识别",
        "按严格事件与事前最优报价一致条件关联 L1 与 L10 盘口；在指定基点容忍度下通过两次扫盘重构机械容量损失并对同最优报价分组，注意区分机械损失与实盘响应。",
    ),
}


def collect_blinded_payload() -> dict[str, object]:
    _, scr_rows = read_csv_rows(DATA / "screening.csv")
    scr = {r["id"]: r for r in scr_rows}

    _, hits_rows = read_csv_rows(DATA / "hits.csv")
    hits_by_key = {
        (r["venue"].strip(), r["year"].strip(), r["title"].strip().lower()): r
        for r in hits_rows
    }

    # Public PDF links & authors only (no coding fields read)
    pdf_by_id: dict[str, str] = {}
    authors_by_id: dict[str, str] = {}
    pages_by_id: dict[str, str] = {}

    _, ret_rows = read_csv_rows(DATA / "retrieval.csv")
    for r in ret_rows:
        if r["status"] == "200" and r["attempt"].startswith("http"):
            pdf_by_id[r["id"]] = r["attempt"].strip()
            if r.get("authors", "").strip():
                authors_by_id[r["id"]] = r["authors"].strip()
            if r.get("pages", "").strip():
                pages_by_id[r["id"]] = r["pages"].strip()

    _, rec1_rows = read_csv_rows(DATA / "recovered.csv")
    for r in rec1_rows:
        if r["url"].startswith("http"):
            pdf_by_id[r["id"]] = r["url"].strip()
            if r.get("pages", "").strip():
                pages_by_id[r["id"]] = r["pages"].strip()

    _, rec3_rows = read_csv_rows(DATA / "recovered_v3.psv", delimiter="|")
    for r in rec3_rows:
        if r["url"].startswith("http"):
            pdf_by_id[r["id"]] = r["url"].strip()
            if r.get("pages", "").strip():
                pages_by_id[r["id"]] = r["pages"].strip()

    pri_cols, pri_rows = read_csv_rows(ADJ / "conference_priority.csv")
    papers = []
    for row in pri_rows:
        rid = str(int(row["record"][1:]))
        s = scr[rid]
        h = hits_by_key.get((s["venue"].strip(), s["year"].strip(), s["title"].strip().lower()), {})
        pub_url = row["publication"].strip() or s["url"].strip()
        pdf_url = pdf_by_id.get(rid) or h.get("pdf", "").strip() or pub_url
        authors = authors_by_id.get(rid) or h.get("authors", "").strip()
        doi = h.get("doi", "").strip()
        abstract = h.get("abstract", "").strip()
        # Keep stratum ONLY as opaque export metadata; never display in blinded UI.
        papers.append(
            {
                "record": row["record"],
                "stratum": row["stratum"],
                "title": row["title"],
                "year": row["year"],
                "venue": row["venue"],
                "publication": pub_url,
                "pdf_url": pdf_url,
                "authors": authors,
                "doi": doi,
                "pages": pages_by_id.get(rid, ""),
                "abstract": abstract,
            }
        )

    met_cols, met_rows = read_csv_rows(ADJ / "metrics.csv")
    metrics = []
    for r in met_rows:
        chk = r["check"]
        assert chk in METRICS_ZH, f"Missing Chinese translation for metric check: {chk}"
        zh_title, zh_task = METRICS_ZH[chk]
        metrics.append(
            {
                "check": chk,
                "check_zh": zh_title,
                "inputs": r["inputs"],
                "task": r["task"],
                "task_zh": zh_task,
            }
        )

    return {
        "schema_version": "qtagentbench-human-verdict-v1",
        "priority_columns": pri_cols,
        "metrics_columns": met_cols,
        "papers": papers,
        "metrics": metrics,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>独立人工裁决工作台 / Independent Human Adjudication Workstation — QTAgentBench</title>
<style>
:root {
  --bg: #f6f8fa;
  --surface: #ffffff;
  --surface-alt: #f0f3f7;
  --ink: #1f2328;
  --muted: #59636e;
  --border: #d0d7de;
  --accent: #0969da;
  --accent-soft: #ddf4ff;
  --ok: #1a7f37;
  --ok-soft: #dafbe1;
  --warn: #9a6700;
  --warn-soft: #fff8c5;
  --bad: #cf222e;
  --bad-soft: #ffebe9;
  --purple: #6639ba;
  --purple-soft: #fbefff;
  --radius: 10px;
  --shadow: 0 1px 3px rgba(31,35,40,.08);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--ink);
  line-height: 1.5;
  font-size: 14px;
}
header {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  z-index: 20;
  padding: 12px 20px;
}
.head-top {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
  justify-content: space-between;
}
.brand h1 {
  margin: 0;
  font-size: 17px;
  font-weight: 700;
  display: flex;
  align-items: center;
  gap: 8px;
}
.badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  background: var(--purple-soft);
  color: var(--purple);
  border: 1px solid rgba(102,57,186,.2);
}
.brand p {
  margin: 2px 0 0;
  font-size: 12px;
  color: var(--muted);
}
.reviewer-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.reviewer-bar label {
  font-size: 12px;
  color: var(--muted);
  display: flex;
  align-items: center;
  gap: 5px;
}
.reviewer-bar input {
  padding: 5px 8px;
  border: 1px solid var(--border);
  border-radius: 6px;
  font-size: 13px;
  background: var(--surface);
}
.reviewer-bar input.req-empty {
  border-color: var(--bad);
  background: var(--bad-soft);
}
.tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 10px;
  border-top: 1px solid var(--surface-alt);
  padding-top: 10px;
  align-items: center;
  justify-content: space-between;
}
.tab-group { display: flex; flex-wrap: wrap; gap: 6px; }
.tab-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  padding: 6px 12px;
  border-radius: 7px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}
.tab-btn.active {
  background: var(--accent);
  color: #fff;
  border-color: var(--accent);
}
.actions { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
button, .file-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  padding: 6px 11px;
  border-radius: 6px;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
button:hover, .file-btn:hover { background: var(--surface-alt); }
button.primary { background: var(--ok); color: #fff; border-color: var(--ok); }
button.primary:hover { filter: brightness(0.95); }
button.blue { background: var(--accent); color: #fff; border-color: var(--accent); }
button.blue:hover { filter: brightness(0.95); }
button.danger { color: var(--bad); border-color: rgba(207,34,46,.35); }
.file-btn input[type="file"] { display: none; }

.blind-banner {
  background: var(--warn-soft);
  border-bottom: 1px solid #e6d18a;
  color: #5c3d00;
  padding: 7px 20px;
  font-size: 12.5px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
}

main { max-width: 1440px; margin: 0 auto; padding: 16px 20px 40px; }
.hidden { display: none !important; }

/* Tab 1 layout */
.split {
  display: grid;
  grid-template-columns: 376px 1fr;
  gap: 16px;
  align-items: start;
}
@media (max-width: 980px) {
  .split { grid-template-columns: 1fr; }
}
.sidebar {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  overflow: hidden;
}
.side-controls {
  padding: 12px;
  border-bottom: 1px solid var(--border);
  background: var(--surface-alt);
  display: grid;
  gap: 8px;
}
.side-controls input, .side-controls select {
  width: 100%;
  padding: 6px 8px;
  border: 1px solid var(--border);
  border-radius: 6px;
  font-size: 12.2px;
  background: var(--surface);
}
.filter-row { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.progress-wrap { font-size: 12px; color: var(--muted); }
.progress-bar {
  height: 7px;
  border-radius: 999px;
  background: #dde3ea;
  overflow: hidden;
  margin-top: 4px;
}
.progress-fill { height: 100%; background: var(--ok); transition: width .2s; }
.paper-list {
  max-height: calc(100vh - 280px);
  min-height: 360px;
  overflow-y: auto;
}
.paper-item {
  padding: 10px 12px;
  border-bottom: 1px solid var(--surface-alt);
  cursor: pointer;
  display: grid;
  gap: 3px;
}
.paper-item:hover { background: #f8fafc; }
.paper-item.selected {
  background: var(--accent-soft);
  border-left: 3px solid var(--accent);
  padding-left: 9px;
}
.paper-item-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  font-size: 12px;
}
.rec-id { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 700; color: var(--accent); }
.pill {
  padding: 1px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
}
.pill-todo { background: var(--surface-alt); color: var(--muted); }
.pill-part { background: var(--warn-soft); color: var(--warn); }
.pill-done { background: var(--ok-soft); color: var(--ok); }
.paper-item-title {
  font-size: 12.8px;
  font-weight: 500;
  color: var(--ink);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.detail {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 18px 20px;
}
.paper-header {
  border-bottom: 1px solid var(--border);
  padding-bottom: 12px;
  margin-bottom: 14px;
}
.paper-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin-bottom: 6px;
}
.meta-chip {
  font-size: 12px;
  padding: 2px 8px;
  border-radius: 6px;
  background: var(--surface-alt);
  color: var(--ink);
  font-weight: 600;
}
.paper-header h2 { margin: 4px 0 6px; font-size: 17px; line-height: 1.35; }
.authors { font-size: 12.5px; color: var(--muted); margin-bottom: 8px; }
.link-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.link-btn {
  text-decoration: none;
  padding: 5px 10px;
  border-radius: 6px;
  font-size: 12.5px;
  font-weight: 600;
  border: 1px solid var(--accent);
  color: var(--accent);
  background: var(--accent-soft);
}
.link-btn.pdf { background: var(--accent); color: #fff; }
details.abstract-box, details.rubric-box {
  margin-top: 10px;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 12px;
  background: #fbfcfd;
  font-size: 12.8px;
}
details summary { cursor: pointer; font-weight: 600; color: var(--ink); }

.section-card {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
  margin-bottom: 12px;
  background: #fcfdff;
}
.section-card h3 {
  margin: 0 0 8px;
  font-size: 13.5px;
  color: var(--ink);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 6px;
}
.section-hint { font-size: 11.8px; color: var(--muted); font-weight: 400; line-height: 1.4; }
.field-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 12px;
}
@media (max-width: 720px) {
  .field-grid { grid-template-columns: 1fr; }
}
.field {
  display: grid;
  gap: 5px;
  align-content: start;
}
.field label {
  font-size: 12.2px;
  font-weight: 700;
  color: var(--ink);
  line-height: 1.35;
}
.field .en-title {
  display: block;
  font-size: 11.5px;
  font-weight: 600;
  color: var(--accent);
}
.field .sub {
  display: block;
  font-size: 11.2px;
  color: var(--muted);
  font-weight: 400;
  line-height: 1.35;
  margin-top: 2px;
}
.field .sub-en {
  display: block;
  font-size: 11px;
  color: #6e7781;
  font-weight: 400;
  line-height: 1.35;
}
.en-line {
  display: block;
  color: var(--muted);
  font-size: 12px;
  font-weight: 400;
}
.bi-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.rubric-box ul { margin: 8px 0 2px; padding-left: 18px; }
.rubric-box li { margin-bottom: 8px; }
.rubric-en { display: block; color: var(--muted); font-size: 12px; margin-top: 2px; }
.opt-group {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.opt-btn {
  padding: 4px 8px;
  font-size: 12px;
  border-radius: 5px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  cursor: pointer;
  font-weight: 500;
}
.opt-btn:hover { border-color: var(--accent); }
.opt-btn.active {
  background: var(--accent);
  color: #fff;
  border-color: var(--accent);
  font-weight: 700;
}
.opt-btn.active[data-val="positive"],
.opt-btn.active[data-val="yes"],
.opt-btn.active[data-val="included"] { background: var(--ok); border-color: var(--ok); }
.opt-btn.active[data-val="unclear"] { background: var(--warn); border-color: var(--warn); }
.opt-btn.active[data-val="text_excluded"] { background: var(--bad); border-color: var(--bad); }

.text-input, textarea {
  width: 100%;
  padding: 7px 9px;
  border: 1px solid var(--border);
  border-radius: 6px;
  font-size: 13px;
  font-family: inherit;
}
.nav-footer {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
}

/* Tab 2 metrics table */
.metrics-wrap {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 16px;
}
.metric-card {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
  margin-bottom: 10px;
  background: #fcfdff;
}
.metric-card-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 6px;
}
.metric-card h4 { margin: 0; font-size: 14px; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--purple); }
.metric-inputs {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 8px;
  margin-top: 8px;
}

/* Tab 3 IRR & consensus */
.irr-wrap {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 18px 20px;
}
.upload-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 12px;
  margin: 12px 0 16px;
}
.drop-box {
  border: 2px dashed var(--border);
  border-radius: 8px;
  padding: 14px;
  text-align: center;
  background: var(--bg);
}
.stat-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 10px;
  margin: 14px 0;
}
.stat-card {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
  background: var(--bg);
}
.stat-card .k { font-size: 12px; color: var(--muted); }
.stat-card .v { font-size: 20px; font-weight: 700; margin-top: 2px; }
table.data-tbl {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.8px;
  margin-top: 10px;
}
table.data-tbl th, table.data-tbl td {
  border: 1px solid var(--border);
  padding: 6px 8px;
  text-align: left;
  vertical-align: top;
}
table.data-tbl th { background: var(--surface-alt); font-weight: 700; }
.code-box {
  background: #1f2328;
  color: #e6edf3;
  padding: 10px 12px;
  border-radius: 7px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  overflow-x: auto;
  margin-top: 10px;
}
.toast {
  position: fixed;
  right: 18px;
  bottom: 18px;
  background: #1f2328;
  color: #fff;
  padding: 9px 14px;
  border-radius: 8px;
  font-size: 13px;
  box-shadow: 0 6px 20px rgba(0,0,0,.22);
  opacity: 0;
  pointer-events: none;
  transition: opacity .2s;
  z-index: 99;
}
.toast.show { opacity: 1; }
</style>
</head>
<body>
<header>
  <div class="head-top">
    <div class="brand">
      <h1>
        <span>独立人工裁决工作台 / Independent Human Adjudication Workstation</span>
        <span class="badge">双盲 · 完全离线 / DOUBLE-BLIND · OFFLINE</span>
      </h1>
      <p>《When the Market Answers Back》Study 1 人工独立复核（50 篇顶会论文 + 20 项指标复算） · Study 1 Human Verification (50 Flagship Conference Reports + 20 Computational Checks)</p>
    </div>
    <div class="reviewer-bar">
      <label>评审员代号 / Reviewer Code:
        <input id="reviewerCode" type="text" placeholder="H1 / RaterA" style="width:128px" />
      </label>
      <label>日期 / Date:
        <input id="reviewDate" type="date" style="width:138px" />
      </label>
    </div>
  </div>
  <div class="tabs">
    <div class="tab-group">
      <button class="tab-btn active" data-tab="papers" type="button">
        1. 顶会论文裁决 / Papers (50) <span id="tabPapersCount"></span>
      </button>
      <button class="tab-btn" data-tab="metrics" type="button">
        2. 指标复算 / Metric Checks (20) <span id="tabMetricsCount"></span>
      </button>
      <button class="tab-btn" data-tab="irr" type="button">
        3. 双人一致性 / Dual-Rater IRR (κ / α)
      </button>
    </div>
    <div class="actions">
      <label class="file-btn">
        <span>导入 CSV / Import CSV</span>
        <input id="importCsvInput" type="file" accept=".csv" />
      </label>
      <button id="exportPapersBtn" class="primary" type="button">导出论文 CSV / Export Papers</button>
      <button id="exportMetricsBtn" class="blue" type="button">导出指标 CSV / Export Metrics</button>
      <button id="clearStorageBtn" class="danger" type="button">清空草稿 / Reset Draft</button>
    </div>
  </div>
</header>

<div class="blind-banner">
  <div>
    <strong>双盲隔离声明：</strong>本界面不含任何 AI 预填标签、论文统计结果或抽样分层标签。两位人类研究者请使用不同代号独立完成裁决，再于标签页 3 比对。<br />
    <strong>Blinding Protocol:</strong> Zero prior AI labels, paper tables, or strata are shown. Two independent human raters should work under separate reviewer codes before comparing CSVs in Tab 3.
  </div>
  <span id="saveStatus" style="font-weight:600;align-self:center"></span>
</div>

<main>
  <!-- TAB 1: 50 PRIORITY CONFERENCE PAPERS -->
  <section id="panel-papers">
    <div class="split">
      <aside class="sidebar">
        <div class="side-controls">
          <input id="searchInput" type="search" placeholder="搜索编号、标题、会议、作者 / Search ID, title, venue, author..." />
          <div class="filter-row">
            <select id="statusFilter">
              <option value="all">全部状态 / All Status</option>
              <option value="todo">未开始 / Uncoded</option>
              <option value="partial">进行中 / In Progress</option>
              <option value="done">已完成 / Done (14/14)</option>
            </select>
            <select id="venueFilter">
              <option value="all">全部会议 / All Venues</option>
              <option value="AAAI">AAAI</option>
              <option value="ICLR">ICLR</option>
              <option value="ICML">ICML</option>
              <option value="IJCAI">IJCAI</option>
              <option value="KDD">KDD</option>
              <option value="NeurIPS">NeurIPS</option>
            </select>
          </div>
          <div class="progress-wrap">
            <div style="display:flex;justify-content:space-between">
              <span id="papersProgressText">已完成 0 / 50 · 0 / 50 done</span>
              <span id="papersPctText">0%</span>
            </div>
            <div class="progress-bar"><div id="papersProgressFill" class="progress-fill" style="width:0%"></div></div>
          </div>
        </div>
        <div id="paperList" class="paper-list"></div>
      </aside>

      <div class="detail" id="paperDetail"></div>
    </div>
  </section>

  <!-- TAB 2: 20 METRIC RECOMPUTATION CHECKS -->
  <section id="panel-metrics" class="hidden">
    <div class="metrics-wrap">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;">
        <div>
          <h2 style="margin:0;font-size:17px">独立计算指标复算核查（20 项） / Computational Recomputation Audit (20 Independent Checks)</h2>
          <p style="margin:4px 0 0;color:var(--muted);font-size:12.6px">
            请在不查阅论文结果表的前提下，直接基于 <code>qtagentbench/results/</code> 原始数据独立复算以下 20 项指标并填写结果、单位、分母、脚本与差异。<br />
            Recompute each check independently from raw inputs under <code>qtagentbench/results/</code> without consulting paper tables. Record result, unit, denominator, script, and any discrepancy.
          </p>
        </div>
        <div style="min-width:220px">
          <div class="progress-wrap">
            <div style="display:flex;justify-content:space-between">
              <span id="metricsProgressText">已完成 0 / 20 · 0 / 20 done</span>
              <span id="metricsPctText">0%</span>
            </div>
            <div class="progress-bar"><div id="metricsProgressFill" class="progress-fill" style="width:0%"></div></div>
          </div>
        </div>
      </div>
      <div id="metricsList"></div>
    </div>
  </section>

  <!-- TAB 3: DUAL-RATER IRR & CONSENSUS -->
  <section id="panel-irr" class="hidden">
    <div class="irr-wrap">
      <h2 style="margin:0 0 6px;font-size:17px">双人标注一致性计算与分歧仲裁 / Dual-Rater Inter-Rater Reliability (Cohen's κ &amp; Krippendorff's α)</h2>
      <p style="margin:0;color:var(--muted);font-size:12.8px">
        上传两位独立评审员导出的 <code>conference_priority_*.csv</code>，本地即时计算精确名义 Cohen's κ 与 Krippendorff's α（与 <code>adjudication_irr.py</code> 数学完全一致），逐项核对分歧并生成回写论文 Table 3 的离线命令。<br />
        Upload two independently exported <code>conference_priority_*.csv</code> files from Rater A and Rater B to compute exact unweighted nominal Cohen's κ and Krippendorff's α locally, inspect disagreements side by side, and copy the CLI command to regenerate Table 3.
      </p>
      <div class="upload-grid">
        <div class="drop-box">
          <strong>评审员 A CSV / Rater A CSV</strong>
          <div id="raterAStatus" style="font-size:12px;color:var(--muted);margin:6px 0">未加载文件 / No file loaded</div>
          <label class="file-btn"><span>选择 CSV / Choose CSV...</span><input id="raterAFile" type="file" accept=".csv" /></label>
        </div>
        <div class="drop-box">
          <strong>评审员 B CSV / Rater B CSV</strong>
          <div id="raterBStatus" style="font-size:12px;color:var(--muted);margin:6px 0">未加载文件 / No file loaded</div>
          <label class="file-btn"><span>选择 CSV / Choose CSV...</span><input id="raterBFile" type="file" accept=".csv" /></label>
        </div>
      </div>
      <div id="irrOutput"></div>
    </div>
  </section>
</main>

<div id="toast" class="toast"></div>

<script id="blinded-payload" type="application/json">__PAYLOAD_JSON__</script>
<script>
(() => {
  "use strict";

  const PAYLOAD = JSON.parse(document.getElementById("blinded-payload").textContent);
  const PAPERS = PAYLOAD.papers;
  const METRICS = PAYLOAD.metrics;
  const PRI_COLS = PAYLOAD.priority_columns;
  const MET_COLS = PAYLOAD.metrics_columns;

  const NOMINAL_FIELDS = [
    "eligibility",
    "step",
    "form",
    "endpoint",
    "quantity_changes_unit_cost_or_fill",
    "later_market_state",
    "matched_other_execution",
    "llm_control",
    "shared_matching",
    "economic_return",
    "matched_other_fill",
    "capital_verified",
    "net_cash_pnl_verified",
  ];
  const REQUIRED_PAPER_FIELDS = [...NOMINAL_FIELDS, "page_locators"];

  const FIELD_DEFS = {
    eligibility: {
      zh: "纳入资格 (eligibility)",
      en: "Eligibility",
      sub_zh: "是否针对可交易标的、交易决策、执行或交易市场环境",
      sub_en: "Targets tradable instruments, trading decisions, execution, or market environments",
      opts: [
        ["included", "included · 纳入"],
        ["text_excluded", "text_excluded · 全文排除"],
        ["unclear", "unclear · 边界待议"],
      ],
    },
    step: {
      zh: "主交易职能阶段 (step)",
      en: "Primary Trading Function",
      sub_zh: "D数据/仿真 · S信号 · P组合 · R风控 · E执行 · V验证 · O运维",
      sub_en: "D Data/Sim · S Signal · P Portfolio · R Risk · E Execution · V Validation · O Operations",
      opts: [
        ["D", "D Data · 数据/仿真"],
        ["S", "S Signal · 信号"],
        ["P", "P Portfolio · 组合"],
        ["R", "R Risk · 风控"],
        ["E", "E Execution · 执行"],
        ["V", "V Validation · 验证"],
        ["O", "O Ops · 运维"],
        ["na", "na · 不适用"],
      ],
    },
    form: {
      zh: "主要贡献形式 (form)",
      en: "Primary Contribution Form",
      sub_zh: "M新方法 · R基准/数据集/仿真器 · T理论 · H机理洞察 · G新指标 · P立场 · S综述",
      sub_en: "M Method · R Resource · T Theory · H Insight · G Metric · P Position · S Review",
      opts: [
        ["M", "M Method · 方法"],
        ["R", "R Resource · 资源"],
        ["T", "T Theory · 理论"],
        ["H", "H Insight · 机理"],
        ["G", "G Metric · 指标"],
        ["P", "P Position · 立场"],
        ["S", "S Review · 综述"],
        ["na", "na · 不适用"],
      ],
    },
    endpoint: {
      zh: "最高评估终点 (endpoint)",
      en: "Primary Evaluation Endpoint",
      sub_zh: "N纯理论 · F纯预测 · O拟合/演示 · B静态回测 · X盘口吃单 · I共享撮合 · L模拟盘 · A实盘账户",
      sub_en: "N None · F Forecast · O Fit · B Offline replay · X Mechanical fill · I Shared book · L Online/Paper · A Account",
      opts: [
        ["N", "N None · 无实证"],
        ["F", "F Forecast · 纯预测"],
        ["O", "O Fit · 拟合/演示"],
        ["B", "B Replay · 静态回测"],
        ["X", "X MechFill · 盘口吃单"],
        ["I", "I SharedBook · 共享撮合"],
        ["L", "L Online/Paper · 模拟盘"],
        ["A", "A Account · 实盘账户"],
        ["na", "na · 不适用"],
      ],
    },
    quantity_changes_unit_cost_or_fill: {
      zh: "下单量改变单位成本或成交率 (quantity_changes_unit_cost_or_fill)",
      en: "Quantity Changes Unit Cost or Fill Fraction",
      sub_zh: "不含固定比例佣金；需明确规模越大冲击/滑点或未成交率越高",
      sub_en: "Beyond flat percentage fees; size-dependent unit cost, LOB walk, or fill rate",
      opts: [
        ["positive", "positive · 明确存在"],
        ["unclear", "unclear · 边界不明"],
        ["not_located", "not_located · 未见披露"],
        ["na", "na · 不适用"],
      ],
    },
    later_market_state: {
      zh: "己方动作改变后续市场状态 (later_market_state)",
      en: "Focal Action Alters Subsequent Market State",
      sub_zh: "己方订单消耗深度或改变后续参与者看到的价格/盘口",
      sub_en: "Order depletes liquidity or alters prices/book observed by subsequent orders",
      opts: [
        ["positive", "positive · 明确存在"],
        ["unclear", "unclear · 边界不明"],
        ["not_located", "not_located · 未见披露"],
        ["na", "na · 不适用"],
      ],
    },
    matched_other_execution: {
      zh: "配对反事实检验对手方成交 (matched_other_execution)",
      en: "Matched With/Without-Order Counterparty Test",
      sub_zh: "同一市场起点下比较“有/无己方订单”对另一交易者成交的影响",
      sub_en: "Compares another participant's fill with vs. without focal order from a matched state",
      opts: [
        ["positive", "positive · 明确存在"],
        ["unclear", "unclear · 边界不明"],
        ["not_located", "not_located · 未见披露"],
        ["na", "na · 不适用"],
      ],
    },
    llm_control: {
      zh: "LLM 直接/代理控制下单或规则 (llm_control)",
      en: "LLM Controls Orders, Allocation, or Standing Rules",
      sub_zh: "含直接交易动作、规则生成或迭代反馈优化；不含一次性特征提取",
      sub_en: "Direct action, delegated agent, or iteratively refined rule (excludes static features)",
      opts: [
        ["yes", "yes · 是"],
        ["unclear", "unclear · 边界不明"],
        ["not_located", "not_located · 未见披露"],
        ["na", "na · 不适用"],
      ],
    },
    shared_matching: {
      zh: "评估运行中存在共享订单撮合 (shared_matching)",
      en: "Shared Matching Engine in Evaluated Agent Run",
      sub_zh: "多参与者共享订单簿撮合并互相影响成交机会",
      sub_en: "Competing participants clear against a shared order book in the evaluated run",
      opts: [
        ["yes", "yes · 是"],
        ["unclear", "unclear · 边界不明"],
        ["not_located", "not_located · 未见披露"],
        ["na", "na · 不适用"],
      ],
    },
    economic_return: {
      zh: "评估了经济收益/组合回报 (economic_return)",
      en: "Economic Return / Portfolio PnL Evaluated",
      sub_zh: "含因子组合、多空收益、夏普或模拟账户盈亏",
      sub_en: "Includes factor portfolios, backtest PnL, Sharpe ratio, or simulated account returns",
      opts: [
        ["yes", "yes · 是"],
        ["unclear", "unclear · 边界不明"],
        ["not_located", "not_located · 未见披露"],
        ["na", "na · 不适用"],
      ],
    },
    matched_other_fill: {
      zh: "智能体测试含配对对手方成交对比 (matched_other_fill)",
      en: "Agent Run Includes Paired Counterparty Fill Check",
      sub_zh: "须有实际评估对比，非仅软件功能描述",
      sub_en: "Evaluated with/without focal agent intervention on rival fills (not merely a software feature claim)",
      opts: [
        ["yes", "yes · 是"],
        ["unclear", "unclear · 边界不明"],
        ["not_located", "not_located · 未见披露"],
        ["na", "na · 不适用"],
      ],
    },
    capital_verified: {
      zh: "可核验真实实盘资金规模与出入金 (capital_verified)",
      en: "Verifiable Funded Capital & Cash Flows",
      sub_zh: "披露真实券商期初/期末余额与出入金流（仅声称数额无台账选 not_located 或 unclear）",
      sub_en: "Discloses real brokerage opening/closing balances and external cash flows",
      opts: [
        ["yes", "yes · 是"],
        ["unclear", "unclear · 边界不明"],
        ["not_located", "not_located · 未见披露"],
        ["na", "na · 不适用"],
      ],
    },
    net_cash_pnl_verified: {
      zh: "可核验净现金收益与逐笔成交台账 (net_cash_pnl_verified)",
      en: "Verifiable Net Cash PnL & Dated Fill Ledger",
      sub_zh: "含逐笔日期成交、费用与净现金对账（仅给相对指数百分比选 not_located）",
      sub_en: "Dated brokerage fills, fees, and reconciled net cash PnL (not index-relative % alone)",
      opts: [
        ["yes", "yes · 是"],
        ["unclear", "unclear · 边界不明"],
        ["not_located", "not_located · 未见披露"],
        ["na", "na · 不适用"],
      ],
    },
  };

  let activeTab = "papers";
  let selectedIdx = 0;
  let paperState = {};   // record -> { field: val }
  let metricState = {};  // check -> { field: val }
  let irrFiles = { a: null, b: null };

  const STORAGE_PREFIX = "qtagentbench_human_verdict_v1::";
  const todayISO = () => new Date().toISOString().slice(0, 10);

  function showToast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove("show"), 2800);
  }

  function storageKey() {
    const code = (document.getElementById("reviewerCode").value || "DEFAULT").trim() || "DEFAULT";
    return STORAGE_PREFIX + code;
  }

  function saveDraft() {
    try {
      const payload = {
        reviewer_code: document.getElementById("reviewerCode").value.trim(),
        review_date: document.getElementById("reviewDate").value.trim(),
        paperState,
        metricState,
        savedAt: new Date().toISOString(),
      };
      localStorage.setItem(storageKey(), JSON.stringify(payload));
      localStorage.setItem(STORAGE_PREFIX + "__LAST_REVIEWER__", payload.reviewer_code);
      const t = new Date().toTimeString().slice(0, 8);
      document.getElementById("saveStatus").textContent = `本地已自动保存 / Autosaved ${t}`;
    } catch (e) {
      document.getElementById("saveStatus").textContent = "本地存储不可用 / LocalStorage unavailable";
    }
  }

  function loadDraftForReviewer(code) {
    paperState = {};
    metricState = {};
    try {
      const raw = localStorage.getItem(STORAGE_PREFIX + (code || "DEFAULT"));
      if (raw) {
        const d = JSON.parse(raw);
        if (d.paperState) paperState = d.paperState;
        if (d.metricState) metricState = d.metricState;
        if (d.review_date) document.getElementById("reviewDate").value = d.review_date;
      }
    } catch (e) {}
  }

  function paperStatus(rec) {
    const st = paperState[rec] || {};
    const filled = REQUIRED_PAPER_FIELDS.filter((f) => (st[f] || "").trim() !== "").length;
    if (filled === 0) return { code: "todo", filled };
    if (filled === REQUIRED_PAPER_FIELDS.length) return { code: "done", filled };
    return { code: "partial", filled };
  }

  function metricDone(chk) {
    const st = metricState[chk] || {};
    return Boolean((st.independent_result || "").trim() && (st.method_or_script || "").trim());
  }

  function escHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function updateProgress() {
    let pDone = 0;
    PAPERS.forEach((p) => { if (paperStatus(p.record).code === "done") pDone++; });
    const pPct = Math.round((100 * pDone) / PAPERS.length);
    document.getElementById("papersProgressText").textContent =
      `已完成 ${pDone} / ${PAPERS.length} 篇 · ${pDone} / ${PAPERS.length} done`;
    document.getElementById("papersPctText").textContent = `${pPct}%`;
    document.getElementById("papersProgressFill").style.width = `${pPct}%`;
    document.getElementById("tabPapersCount").textContent = `(${pDone}/${PAPERS.length})`;

    let mDone = 0;
    METRICS.forEach((m) => { if (metricDone(m.check)) mDone++; });
    const mPct = Math.round((100 * mDone) / METRICS.length);
    document.getElementById("metricsProgressText").textContent =
      `已完成 ${mDone} / ${METRICS.length} 项 · ${mDone} / ${METRICS.length} done`;
    document.getElementById("metricsPctText").textContent = `${mPct}%`;
    document.getElementById("metricsProgressFill").style.width = `${mPct}%`;
    document.getElementById("tabMetricsCount").textContent = `(${mDone}/${METRICS.length})`;
  }

  function filteredIndices() {
    const q = (document.getElementById("searchInput").value || "").trim().toLowerCase();
    const sf = document.getElementById("statusFilter").value;
    const vf = document.getElementById("venueFilter").value;
    const out = [];
    PAPERS.forEach((p, idx) => {
      if (vf !== "all" && p.venue !== vf) return;
      const st = paperStatus(p.record).code;
      if (sf !== "all" && st !== sf) return;
      if (q) {
        const hay = `${p.record} ${p.title} ${p.venue} ${p.year} ${p.authors}`.toLowerCase();
        if (!hay.includes(q)) return;
      }
      out.push(idx);
    });
    return out;
  }

  function renderSidebar() {
    const list = document.getElementById("paperList");
    const idxs = filteredIndices();
    if (idxs.length === 0) {
      list.innerHTML = `<div style="padding:18px;color:var(--muted);text-align:center">无匹配论文 / No matching papers</div>`;
      return;
    }
    list.innerHTML = idxs.map((idx) => {
      const p = PAPERS[idx];
      const st = paperStatus(p.record);
      const pillCls = st.code === "done" ? "pill-done" : st.code === "partial" ? "pill-part" : "pill-todo";
      const pillTxt = st.code === "done" ? "14/14 ✓" : `${st.filled}/14`;
      return `
        <div class="paper-item ${idx === selectedIdx ? "selected" : ""}" data-idx="${idx}">
          <div class="paper-item-head">
            <span><span class="rec-id">${escHtml(p.record)}</span> · ${escHtml(p.venue)} ${escHtml(p.year)}</span>
            <span class="pill ${pillCls}">${pillTxt}</span>
          </div>
          <div class="paper-item-title">${escHtml(p.title)}</div>
        </div>`;
    }).join("");
    list.querySelectorAll(".paper-item").forEach((el) => {
      el.addEventListener("click", () => {
        selectedIdx = Number(el.dataset.idx);
        renderSidebar();
        renderDetail();
      });
    });
  }

  function renderFieldControl(rec, fieldName) {
    const def = FIELD_DEFS[fieldName];
    const cur = ((paperState[rec] || {})[fieldName] || "").trim();
    const btns = def.opts.map(([val, txt]) => `
      <button type="button" class="opt-btn ${cur === val ? "active" : ""}" data-field="${fieldName}" data-val="${val}">
        ${escHtml(txt)}
      </button>`).join("");
    return `
      <div class="field">
        <label>
          ${escHtml(def.zh)}
          <span class="en-title">${escHtml(def.en)}</span>
          <span class="sub">${escHtml(def.sub_zh)}</span>
          <span class="sub-en">${escHtml(def.sub_en)}</span>
        </label>
        <div class="opt-group">${btns}</div>
      </div>`;
  }

  function renderDetail() {
    const p = PAPERS[selectedIdx];
    const st = paperState[p.record] || {};
    const rubricHtml = `
      <ul>
        <li>
          <strong>1. 纳入标准 / Eligibility (<code>included</code> vs <code>text_excluded</code>)：</strong>
          2023–2026 顶会发表，研究对象为可交易金融资产、交易决策、组合/执行或交易市场仿真；若仅为通用时序预测或无交易目标的金融文本可视化 Demo，选 <code>text_excluded</code>。
          <span class="rubric-en">Include 2023–2026 conference reports on tradable assets, trading decisions, execution, or market environments; exclude generic time-series demos or visualization-only tools without trading targets (<code>text_excluded</code>).</span>
        </li>
        <li>
          <strong>2. 市场反馈三轴（独立判定）/ Market Feedback (3 Independent Axes)：</strong>
          仅靠固定比例手续费不计为 <code>positive</code>；须明确下单量增大导致单位成本/滑点上升或成交率下降（轴 1），己方订单改变后续盘口/价格状态（轴 2），或从同一市场起点对比有/无己方订单对另一交易者成交的影响（轴 3）。
          <span class="rubric-en">Flat percentage commissions do not count as <code>positive</code>. Code size-dependent own cost/fill (Axis 1), focal orders altering later market state (Axis 2), and matched with/without-order counterparty fill comparison (Axis 3) independently.</span>
        </li>
        <li>
          <strong>3. LLM 智能体四轴（非互斥）/ Nested LLM Agent Flags (4 Non-Exclusive Axes)：</strong>
          需 LLM 实际参与工具/订单选择、依据反馈迭代优化或向交易阶段移交结构化决策；单纯用 LLM 提情感特征或一次性生成脚本交给固定规则不计为 <code>llm_control=yes</code>。
          <span class="rubric-en">Require evaluated LLM tool/order choice, feedback-driven revision, or structured decision handoff. Exclude static text embeddings/features or one-pass code generation fed into a fixed allocator.</span>
        </li>
        <li>
          <strong>4. 实盘资金与净现金核验 / Live Funded Account Verification：</strong>
          需同时披露真实券商期初/期末余额、逐笔成交日期、费用与出入金流才算 <code>yes</code>；仅报告相对指数超额收益率或模拟资金比赛一律选 <code>not_located</code>。
          <span class="rubric-en">Require opening/closing brokerage balances, dated fills, fees, and external cash flows for <code>yes</code>; index-relative excess percentages or paper-money contests are <code>not_located</code>.</span>
        </li>
      </ul>`;

    const absBlock = p.abstract
      ? `<details class="abstract-box"><summary>查看公开摘要（如索引可用） / View Public Abstract (if indexed)</summary><p style="margin:6px 0 0">${escHtml(p.abstract)}</p></details>`
      : "";

    const container = document.getElementById("paperDetail");
    container.innerHTML = `
      <div class="paper-header">
        <div class="paper-meta">
          <span class="meta-chip" style="background:var(--accent-soft);color:var(--accent)">${escHtml(p.record)}</span>
          <span class="meta-chip">${escHtml(p.venue)} ${escHtml(p.year)}</span>
          ${p.pages ? `<span class="meta-chip">${escHtml(p.pages)} 页 / pp.</span>` : ""}
          ${p.doi ? `<span class="meta-chip mono">DOI: ${escHtml(p.doi)}</span>` : ""}
          <span class="meta-chip">第 ${selectedIdx + 1} / ${PAPERS.length} 篇 · #${selectedIdx + 1} / ${PAPERS.length}</span>
        </div>
        <h2>${escHtml(p.title)}</h2>
        ${p.authors ? `<div class="authors">${escHtml(p.authors)}</div>` : ""}
        <div class="link-row">
          <a class="link-btn pdf" href="${escHtml(p.pdf_url)}" target="_blank" rel="noopener noreferrer">打开论文全文 PDF / Open Full-Text PDF ↗</a>
          <a class="link-btn" href="${escHtml(p.publication)}" target="_blank" rel="noopener noreferrer">打开出版商页面 / Open Publisher Record ↗</a>
          <button type="button" id="quickNonAgentBtn">快捷补齐非LLM/无实盘默认项 / Quick Fill Non-LLM Defaults</button>
          <button type="button" id="clearPaperBtn" class="danger">清空本篇 / Clear This Paper</button>
        </div>
        ${absBlock}
        <details class="rubric-box"><summary>展开双语编码准则与边界定义 / Show Bilingual Coding Rubric &amp; Decision Boundaries</summary>${rubricHtml}</details>
      </div>

      <div class="section-card">
        <h3>
          <span>A. 纳入资格与基础分类 / Eligibility &amp; Core Classification</span>
          <span class="section-hint">阅读全文（含附录）后独立判定主阶段、贡献形式与评估终点 · Read full text (incl. appendices) before coding function, form, and endpoint</span>
        </h3>
        <div class="field-grid">
          ${renderFieldControl(p.record, "eligibility")}
          ${renderFieldControl(p.record, "step")}
          ${renderFieldControl(p.record, "form")}
          ${renderFieldControl(p.record, "endpoint")}
        </div>
      </div>

      <div class="section-card">
        <h3>
          <span>B. 市场反馈机制审计（3 项独立轴） / Market Feedback Mechanisms (3 Independent Axes)</span>
          <span class="section-hint">纯预测或纯理论无交易仿真选 na；其余按全文证据判定 · Choose na if pure forecast/theory without simulated fills; otherwise judge from full text</span>
        </h3>
        <div class="field-grid">
          ${renderFieldControl(p.record, "quantity_changes_unit_cost_or_fill")}
          ${renderFieldControl(p.record, "later_market_state")}
          ${renderFieldControl(p.record, "matched_other_execution")}
        </div>
      </div>

      <div class="section-card">
        <h3>
          <span>C. LLM 智能体授权与重叠指标（4 项非互斥） / Nested LLM Agent Delegation &amp; Overlap (4 Non-Exclusive Axes)</span>
          <span class="section-hint">须有 LLM 评估期决策/迭代/移交；非 LLM 论文选 not_located 或 na · Requires evaluated LLM action/revision/handoff; non-LLM papers choose not_located or na</span>
        </h3>
        <div class="field-grid">
          ${renderFieldControl(p.record, "llm_control")}
          ${renderFieldControl(p.record, "shared_matching")}
          ${renderFieldControl(p.record, "economic_return")}
          ${renderFieldControl(p.record, "matched_other_fill")}
        </div>
      </div>

      <div class="section-card">
        <h3>
          <span>D. 实盘资金与净现金收益核验 / Operational &amp; Live Funded Account Verification</span>
          <span class="section-hint">须披露期初/期末余额、逐笔成交日期、费用与出入金流 · Require opening/closing balances, dated fills, fees, and external flows</span>
        </h3>
        <div class="field-grid">
          ${renderFieldControl(p.record, "capital_verified")}
          ${renderFieldControl(p.record, "net_cash_pnl_verified")}
        </div>
      </div>

      <div class="section-card">
        <h3>
          <span>E. 页码证据定位（必填） / Evidence Page Locators (Required)</span>
          <span class="section-hint">记录支持上述判定的 PDF 页码与章节 · Record PDF pages &amp; sections supporting your judgments (e.g., pp. 2, 6–7; Sec. 4.2)</span>
        </h3>
        <input id="pageLocatorsInput" class="text-input" type="text"
          placeholder="例如 / e.g. pp. 2, 5–7; Sec. 4.2, Table 2（简要证据页码与理由 / page locators &amp; brief rationale）"
          value="${escHtml(st.page_locators || "")}" />
      </div>

      <div class="nav-footer">
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <button type="button" id="prevPaperBtn">← 上一篇 / Prev (K)</button>
          <button type="button" id="nextPaperBtn" class="blue">下一篇 / Next (J) →</button>
        </div>
        <button type="button" id="nextTodoBtn">跳至下一篇未完成 / Jump to Next Incomplete</button>
      </div>
    `;

    container.querySelectorAll(".opt-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const f = btn.dataset.field;
        const v = btn.dataset.val;
        if (!paperState[p.record]) paperState[p.record] = {};
        paperState[p.record][f] = (paperState[p.record][f] === v) ? "" : v;
        saveDraft();
        updateProgress();
        renderSidebar();
        renderDetail();
      });
    });

    document.getElementById("pageLocatorsInput").addEventListener("input", (e) => {
      if (!paperState[p.record]) paperState[p.record] = {};
      paperState[p.record].page_locators = e.target.value;
      saveDraft();
      updateProgress();
      renderSidebar();
    });

    document.getElementById("prevPaperBtn").addEventListener("click", () => stepPaper(-1));
    document.getElementById("nextPaperBtn").addEventListener("click", () => stepPaper(1));
    document.getElementById("nextTodoBtn").addEventListener("click", () => {
      for (let off = 1; off <= PAPERS.length; off++) {
        const i = (selectedIdx + off) % PAPERS.length;
        if (paperStatus(PAPERS[i].record).code !== "done") {
          selectedIdx = i;
          renderSidebar();
          renderDetail();
          return;
        }
      }
      showToast("全部 50 篇已完成！ / All 50 papers completed!");
    });

    document.getElementById("quickNonAgentBtn").addEventListener("click", () => {
      if (!paperState[p.record]) paperState[p.record] = {};
      const defaults = {
        llm_control: "not_located",
        shared_matching: "not_located",
        matched_other_fill: "not_located",
        capital_verified: "not_located",
        net_cash_pnl_verified: "not_located",
      };
      Object.entries(defaults).forEach(([k, v]) => {
        if (!paperState[p.record][k]) paperState[p.record][k] = v;
      });
      saveDraft();
      updateProgress();
      renderSidebar();
      renderDetail();
    });

    document.getElementById("clearPaperBtn").addEventListener("click", () => {
      delete paperState[p.record];
      saveDraft();
      updateProgress();
      renderSidebar();
      renderDetail();
    });
  }

  function stepPaper(delta) {
    const idxs = filteredIndices();
    if (!idxs.length) return;
    const pos = idxs.indexOf(selectedIdx);
    const nextPos = pos === -1 ? 0 : (pos + delta + idxs.length) % idxs.length;
    selectedIdx = idxs[nextPos];
    renderSidebar();
    renderDetail();
  }

  function renderMetrics() {
    const wrap = document.getElementById("metricsList");
    wrap.innerHTML = METRICS.map((m, idx) => {
      const st = metricState[m.check] || {};
      const done = metricDone(m.check);
      return `
        <div class="metric-card" data-check="${escHtml(m.check)}">
          <div class="metric-card-head">
            <h4>#${idx + 1}. ${escHtml(m.check_zh)} <span style="color:var(--accent);font-weight:600">/ ${escHtml(m.check)}</span></h4>
            <span class="pill ${done ? "pill-done" : "pill-todo"}">${done ? "已记录 / Recorded" : "待复算 / Pending"}</span>
          </div>
          <div class="mono">原始输入 / Inputs: ${escHtml(m.inputs)}</div>
          <div style="margin-top:5px;font-size:13px">${escHtml(m.task_zh)}</div>
          <div class="en-line">${escHtml(m.task)}</div>
          <div class="metric-inputs">
            <input class="text-input m-in" data-field="independent_result" placeholder="独立复算结果 / Independent result" value="${escHtml(st.independent_result || "")}" />
            <input class="text-input m-in" data-field="unit" placeholder="单位 / Unit (%, ticks/lot)" value="${escHtml(st.unit || "")}" />
            <input class="text-input m-in" data-field="denominator" placeholder="分母或样本量 / Denominator" value="${escHtml(st.denominator || "")}" />
            <input class="text-input m-in" data-field="method_or_script" placeholder="复算脚本或方法 / Method or script" value="${escHtml(st.method_or_script || "")}" />
            <input class="text-input m-in" data-field="discrepancy" placeholder="差异说明（无填 none）/ Discrepancy" value="${escHtml(st.discrepancy || "")}" />
          </div>
        </div>`;
    }).join("");

    wrap.querySelectorAll(".metric-card").forEach((card) => {
      const chk = card.dataset.check;
      card.querySelectorAll(".m-in").forEach((inp) => {
        inp.addEventListener("input", () => {
          if (!metricState[chk]) metricState[chk] = {};
          metricState[chk][inp.dataset.field] = inp.value;
          saveDraft();
          updateProgress();
          const pill = card.querySelector(".pill");
          const ok = metricDone(chk);
          pill.className = "pill " + (ok ? "pill-done" : "pill-todo");
          pill.textContent = ok ? "已记录 / Recorded" : "待复算 / Pending";
        });
      });
    });
  }

  // RFC-4180 CSV serialization & parsing
  function csvCell(v) {
    const s = String(v ?? "");
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  function toCsv(columns, rows) {
    const lines = [columns.map(csvCell).join(",")];
    rows.forEach((r) => lines.push(columns.map((c) => csvCell(r[c] ?? "")).join(",")));
    return lines.join("\r\n") + "\r\n";
  }

  function parseCsv(text) {
    const clean = text.replace(/^\uFEFF/, "");
    const rows = [];
    let row = [], cell = "", inQuotes = false;
    for (let i = 0; i < clean.length; i++) {
      const ch = clean[i], nxt = clean[i + 1];
      if (inQuotes) {
        if (ch === '"' && nxt === '"') { cell += '"'; i++; }
        else if (ch === '"') { inQuotes = false; }
        else { cell += ch; }
      } else {
        if (ch === '"') { inQuotes = true; }
        else if (ch === ",") { row.push(cell); cell = ""; }
        else if (ch === "\r" && nxt === "\n") { row.push(cell); rows.push(row); row = []; cell = ""; i++; }
        else if (ch === "\n") { row.push(cell); rows.push(row); row = []; cell = ""; }
        else { cell += ch; }
      }
    }
    if (cell.length > 0 || row.length > 0) { row.push(cell); rows.push(row); }
    const header = rows.shift() || [];
    const objs = rows.filter((r) => r.some((x) => x.trim() !== "")).map((r) => {
      const o = {};
      header.forEach((h, idx) => { o[h] = r[idx] ?? ""; });
      return o;
    });
    return { header, rows: objs };
  }

  function downloadFile(filename, content) {
    const blob = new Blob([content], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function ensureReviewerMeta() {
    const codeEl = document.getElementById("reviewerCode");
    const dateEl = document.getElementById("reviewDate");
    const code = codeEl.value.trim();
    const date = dateEl.value.trim();
    codeEl.classList.toggle("req-empty", !code);
    dateEl.classList.toggle("req-empty", !date);
    if (!code || !date) {
      showToast("请先填写右上角评审员代号与日期！ / Please enter Reviewer Code and Date first!");
      codeEl.focus();
      return null;
    }
    return { code, date };
  }

  function exportPapersCsv() {
    const meta = ensureReviewerMeta();
    if (!meta) return;
    const rows = PAPERS.map((p) => {
      const st = paperState[p.record] || {};
      const anyFilled = REQUIRED_PAPER_FIELDS.some((f) => (st[f] || "").trim() !== "");
      const row = {
        record: p.record,
        stratum: p.stratum,
        title: p.title,
        year: p.year,
        venue: p.venue,
        publication: p.publication,
      };
      REQUIRED_PAPER_FIELDS.forEach((f) => { row[f] = (st[f] || "").trim(); });
      row.reviewer_code = anyFilled ? meta.code : "";
      row.review_date = anyFilled ? meta.date : "";
      return row;
    });
    const safeCode = meta.code.replace(/[^A-Za-z0-9_-]+/g, "_");
    downloadFile(`conference_priority_${safeCode}.csv`, toCsv(PRI_COLS, rows));
    showToast(`已导出 / Exported: conference_priority_${safeCode}.csv`);
  }

  function exportMetricsCsv() {
    const meta = ensureReviewerMeta();
    if (!meta) return;
    const mFields = ["independent_result", "unit", "denominator", "method_or_script", "discrepancy"];
    const rows = METRICS.map((m) => {
      const st = metricState[m.check] || {};
      const anyFilled = mFields.some((f) => (st[f] || "").trim() !== "");
      const row = { check: m.check, inputs: m.inputs, task: m.task };
      mFields.forEach((f) => { row[f] = (st[f] || "").trim(); });
      row.reviewer_code = anyFilled ? meta.code : "";
      row.review_date = anyFilled ? meta.date : "";
      return row;
    });
    const safeCode = meta.code.replace(/[^A-Za-z0-9_-]+/g, "_");
    downloadFile(`metrics_${safeCode}.csv`, toCsv(MET_COLS, rows));
    showToast(`已导出 / Exported: metrics_${safeCode}.csv`);
  }

  // Exact unweighted nominal Cohen's kappa and Krippendorff's alpha matching adjudication_irr.py
  function computePairStats(pairs) {
    const n = pairs.length;
    if (n === 0) return { n: 0, agree: 0, pct: null, kappa: null, alpha: null };
    let agree = 0;
    const ca = {}, cb = {}, ct = {};
    pairs.forEach(([x, y]) => {
      if (x === y) agree++;
      ca[x] = (ca[x] || 0) + 1;
      cb[y] = (cb[y] || 0) + 1;
      ct[x] = (ct[x] || 0) + 1;
      ct[y] = (ct[y] || 0) + 1;
    });
    const po = agree / n;
    const cats = new Set([...Object.keys(ca), ...Object.keys(cb)]);
    let pe = 0;
    cats.forEach((k) => { pe += ((ca[k] || 0) * (cb[k] || 0)) / (n * n); });
    const kappa = Math.abs(1 - pe) < 1e-12 ? null : (po - pe) / (1 - pe);

    const nVals = 2 * n;
    const do_ = (n - agree) / n;
    let sumSq = 0;
    Object.values(ct).forEach((v) => { sumSq += v * v; });
    const de = (nVals * nVals - sumSq) / (nVals * (nVals - 1));
    const alpha = Math.abs(de) < 1e-12 ? null : 1 - do_ / de;
    return { n, agree, pct: (100 * agree) / n, kappa, alpha };
  }

  function renderIrr() {
    const out = document.getElementById("irrOutput");
    if (!irrFiles.a || !irrFiles.b) {
      out.innerHTML = "";
      return;
    }
    const fa = irrFiles.a, fb = irrFiles.b;
    if (fa.header.join(",") !== PRI_COLS.join(",") || fb.header.join(",") !== PRI_COLS.join(",")) {
      out.innerHTML = `<p style="color:var(--bad);font-weight:600">CSV 表头必须与 conference_priority.csv（${PRI_COLS.length} 列）完全一致。 / CSV headers must exactly match conference_priority.csv (${PRI_COLS.length} columns).</p>`;
      return;
    }
    const mapA = Object.fromEntries(fa.rows.map((r) => [r.record, r]));
    const mapB = Object.fromEntries(fb.rows.map((r) => [r.record, r]));
    const recIds = Object.keys(mapA).filter((id) => mapB[id]).sort();

    const pooledPairs = [];
    const diffs = [];
    const fieldSummaries = [];
    const completedRecs = new Set();

    NOMINAL_FIELDS.forEach((field) => {
      const pairs = [];
      recIds.forEach((rid) => {
        const va = (mapA[rid][field] || "").trim();
        const vb = (mapB[rid][field] || "").trim();
        if (va && vb) {
          pairs.push([va, vb]);
          pooledPairs.push([va, vb]);
          completedRecs.add(rid);
          if (va !== vb) {
            diffs.push({
              record: rid,
              title: mapA[rid].title,
              field,
              va,
              vb,
              locA: mapA[rid].page_locators || "",
              locB: mapB[rid].page_locators || "",
            });
          }
        }
      });
      fieldSummaries.push({ field, ...computePairStats(pairs) });
    });

    const pooled = computePairStats(pooledPairs);
    const fmt = (v, d = 3) => (v === null ? "n/a" : v.toFixed(d));
    const codesA = [...new Set(fa.rows.map((r) => r.reviewer_code.trim()).filter(Boolean))].join(", ") || "RaterA";
    const codesB = [...new Set(fb.rows.map((r) => r.reviewer_code.trim()).filter(Boolean))].join(", ") || "RaterB";

    out.innerHTML = `
      <div class="stat-grid">
        <div class="stat-card"><div class="k">配对评审员 / Raters</div><div class="v" style="font-size:16px">${escHtml(codesA)} vs ${escHtml(codesB)}</div></div>
        <div class="stat-card"><div class="k">重叠编码篇数 / Paired Papers</div><div class="v">${completedRecs.size} / ${recIds.length}</div></div>
        <div class="stat-card"><div class="k">总配对一致率 / Pooled Agreement</div><div class="v">${pooled.agree}/${pooled.n} (${pooled.pct === null ? "n/a" : pooled.pct.toFixed(1) + "%"})</div></div>
        <div class="stat-card"><div class="k">名义 Cohen's κ</div><div class="v">${fmt(pooled.kappa, 4)}</div></div>
        <div class="stat-card"><div class="k">名义 Krippendorff's α</div><div class="v">${fmt(pooled.alpha, 4)}</div></div>
      </div>

      <h3 style="margin:14px 0 6px;font-size:14px">各字段一致性明细 / Per-Field Reliability Breakdown</h3>
      <table class="data-tbl">
        <thead><tr>
          <th>字段 / Field</th>
          <th>配对数 / Paired N</th>
          <th>一致数 / Agree</th>
          <th>一致率 / Agreement %</th>
          <th>Cohen's κ</th>
          <th>Krippendorff's α</th>
        </tr></thead>
        <tbody>
          ${fieldSummaries.map((s) => `
            <tr>
              <td><span class="mono">${escHtml(s.field)}</span><span class="en-line">${escHtml(FIELD_DEFS[s.field].zh.replace(/\s*\([^)]*\)$/, ""))} / ${escHtml(FIELD_DEFS[s.field].en)}</span></td>
              <td>${s.n}</td>
              <td>${s.agree}</td>
              <td>${s.pct === null ? "n/a" : s.pct.toFixed(1) + "%"}</td>
              <td>${fmt(s.kappa, 4)}</td>
              <td>${fmt(s.alpha, 4)}</td>
            </tr>`).join("")}
        </tbody>
      </table>

      <h3 style="margin:16px 0 6px;font-size:14px">分歧清单（${diffs.length} 处） / Disagreements Requiring Consensus (${diffs.length})</h3>
      ${diffs.length === 0
        ? `<p style="color:var(--ok);font-weight:600">所有已配对单元格 100% 一致，无分歧。 / 100% agreement across all paired cells.</p>`
        : `<table class="data-tbl">
            <thead><tr>
              <th>编号 / Record</th>
              <th>字段 / Field</th>
              <th>${escHtml(codesA)}</th>
              <th>${escHtml(codesB)}</th>
              <th>页码证据 / Page Locators (A | B)</th>
            </tr></thead>
            <tbody>
              ${diffs.map((x) => `
                <tr>
                  <td class="mono">${escHtml(x.record)}</td>
                  <td class="mono">${escHtml(x.field)}</td>
                  <td style="color:var(--accent);font-weight:600">${escHtml(x.va)}</td>
                  <td style="color:var(--purple);font-weight:600">${escHtml(x.vb)}</td>
                  <td>${escHtml(x.locA)} | ${escHtml(x.locB)}</td>
                </tr>`).join("")}
            </tbody>
          </table>`}

      <h3 style="margin:16px 0 6px;font-size:14px">回写论文 Table 3 的离线 CLI 命令 / CLI Command to Regenerate Manuscript Table 3</h3>
      <div class="code-box">python3 -B scripts/adjudication_irr.py --rater-a ${escHtml(fa.name)} --rater-b ${escHtml(fb.name)} --write-tex</div>
    `;
  }

  function renderAll() {
    updateProgress();
    renderSidebar();
    renderDetail();
    renderMetrics();
    renderIrr();
  }

  // Event bindings
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeTab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      ["papers", "metrics", "irr"].forEach((t) => {
        document.getElementById(`panel-${t}`).classList.toggle("hidden", t !== activeTab);
      });
    });
  });

  document.getElementById("searchInput").addEventListener("input", renderSidebar);
  document.getElementById("statusFilter").addEventListener("change", renderSidebar);
  document.getElementById("venueFilter").addEventListener("change", renderSidebar);

  document.getElementById("reviewerCode").addEventListener("change", (e) => {
    const code = e.target.value.trim();
    e.target.classList.toggle("req-empty", !code);
    if (code) {
      loadDraftForReviewer(code);
      saveDraft();
      renderAll();
      showToast(`已切换评审员草稿 / Switched draft profile: ${code}`);
    }
  });
  document.getElementById("reviewDate").addEventListener("change", saveDraft);

  document.getElementById("exportPapersBtn").addEventListener("click", exportPapersCsv);
  document.getElementById("exportMetricsBtn").addEventListener("click", exportMetricsCsv);

  document.getElementById("clearStorageBtn").addEventListener("click", () => {
    const msg = "确定清空当前评审员代号下的本地草稿吗？（已导出的 CSV 不受影响）\n\nReset local draft for the current reviewer code? (Exported CSVs are unaffected.)";
    if (!confirm(msg)) return;
    paperState = {};
    metricState = {};
    saveDraft();
    renderAll();
    showToast("草稿已清空 / Draft cleared");
  });

  document.getElementById("importCsvInput").addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const parsed = parseCsv(String(reader.result || ""));
      if (parsed.header.join(",") === PRI_COLS.join(",")) {
        let loaded = 0;
        let revCode = "", revDate = "";
        parsed.rows.forEach((r) => {
          const obj = {};
          let any = false;
          REQUIRED_PAPER_FIELDS.forEach((f) => {
            const v = (r[f] || "").trim();
            if (v) { obj[f] = v; any = true; }
          });
          if (any) { paperState[r.record] = obj; loaded++; }
          if (!revCode && (r.reviewer_code || "").trim()) revCode = r.reviewer_code.trim();
          if (!revDate && (r.review_date || "").trim()) revDate = r.review_date.trim();
        });
        if (revCode && !document.getElementById("reviewerCode").value.trim()) {
          document.getElementById("reviewerCode").value = revCode;
        }
        if (revDate) document.getElementById("reviewDate").value = revDate;
        saveDraft();
        renderAll();
        showToast(`已导入 ${loaded} 篇论文裁决 / Imported ${loaded} coded papers`);
      } else if (parsed.header.join(",") === MET_COLS.join(",")) {
        const mFields = ["independent_result", "unit", "denominator", "method_or_script", "discrepancy"];
        let loaded = 0;
        parsed.rows.forEach((r) => {
          const obj = {};
          let any = false;
          mFields.forEach((f) => {
            const v = (r[f] || "").trim();
            if (v) { obj[f] = v; any = true; }
          });
          if (any) { metricState[r.check] = obj; loaded++; }
        });
        saveDraft();
        renderAll();
        showToast(`已导入 ${loaded} 项指标复算 / Imported ${loaded} metric checks`);
      } else {
        showToast("CSV 表头与标准模板不匹配 / CSV header does not match standard template");
      }
      e.target.value = "";
    };
    reader.readAsText(file, "utf-8");
  });

  function bindIrrUpload(inputId, slot, statusId) {
    document.getElementById(inputId).addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        const parsed = parseCsv(String(reader.result || ""));
        irrFiles[slot] = { name: file.name, ...parsed };
        document.getElementById(statusId).textContent = `${file.name} (${parsed.rows.length} 行 / rows)`;
        renderIrr();
      };
      reader.readAsText(file, "utf-8");
    });
  }
  bindIrrUpload("raterAFile", "a", "raterAStatus");
  bindIrrUpload("raterBFile", "b", "raterBStatus");

  // Keyboard shortcuts J/K for next/prev paper when not typing inside an input
  document.addEventListener("keydown", (e) => {
    if (activeTab !== "papers") return;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
    if (e.key === "j" || e.key === "ArrowRight") stepPaper(1);
    else if (e.key === "k" || e.key === "ArrowLeft") stepPaper(-1);
  });

  // Init
  document.getElementById("reviewDate").value = todayISO();
  try {
    const last = localStorage.getItem(STORAGE_PREFIX + "__LAST_REVIEWER__");
    if (last) {
      document.getElementById("reviewerCode").value = last;
      loadDraftForReviewer(last);
    }
  } catch (e) {}
  renderAll();
})();
</script>
</body>
</html>
"""

README_MD = """# 独立人工裁决工作台 / Independent Human Adjudication Kit (`human_verdict/`)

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
python3 -B scripts/adjudication_irr.py \
  --rater-a human_verdict/conference_priority_H1.csv \
  --rater-b human_verdict/conference_priority_H2.csv \
  --write-tex
```

## 目录文件说明 / Files in This Folder

| 文件 / File | 说明 / Description |
| --- | --- |
| `index.html` | 单文件离线双盲人工裁决工作台（全程中英文同时对照、本地自动保存、CSV 导入导出、实时 κ/α 计算） / Self-contained offline double-blind workstation (simultaneous ZH+EN display, localStorage autosave, CSV import/export, live κ/α calculator) |
| `conference_priority.csv` | 空白 50 篇 6 顶会优先论文模板（`adjudication_irr.py` 标准格式） / Blank 50-row 6-conference priority template |
| `metrics.csv` | 空白 20 项计算指标复算模板 / Blank 20-row computational recomputation template |
| `README.md` | 本双语说明文档 / This bilingual guide |
"""

def build(out_dir: Path = OUT_DIR) -> None:
    payload = collect_blinded_payload()
    assert len(payload["papers"]) == 50, f"Expected 50 priority papers, got {len(payload['papers'])}"
    assert len(payload["metrics"]) == 20, f"Expected 20 metric checks, got {len(payload['metrics'])}"

    out_dir.mkdir(parents=True, exist_ok=True)
    # Safe JSON embedding inside <script type="application/json">
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", safe_json)

    # Blinding sanity assertion: ensure no AI audit files or labels leaked
    for forbidden in ("feedback_audit.psv", "overlap_audit.psv", "agent_crosscode.psv", "15/15", "59/60"):
        assert forbidden not in html, f"Unexpected non-blinded string in index.html: {forbidden}"

    (out_dir / "index.html").write_text(html, encoding="utf-8")
    shutil.copy2(ADJ / "conference_priority.csv", out_dir / "conference_priority.csv")
    shutil.copy2(ADJ / "metrics.csv", out_dir / "metrics.csv")
    (out_dir / "README.md").write_text(README_MD, encoding="utf-8")
    print(f"Built {out_dir} (index.html={len(html)//1024} KB, 50 papers + 20 metrics, strictly blinded)")


if __name__ == "__main__":
    build()
