# QTAgentBench

**When the Market Answers Back: What Can a Trading-Agent Benchmark Identify?**  
*An empirical study of evaluation practices, identification limits, and market feedback*

**Authors:** Haoyi Xiong, Peng Diao, Yinjie Yaowang, and Yuchen Li

[![Project Website](https://img.shields.io/badge/Website-xhyccc.github.io%2FQTAgentBench-0969da.svg)](https://xhyccc.github.io/QTAgentBench/)
[![Paper PDF](https://img.shields.io/badge/Paper-48%20pp.%20PDF-b91c1c.svg)](https://xhyccc.github.io/QTAgentBench/QTAgentBench_paper.pdf)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0%20(MIT%20DeClaude)-d97706.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Offline Tests](https://img.shields.io/badge/Offline%20Tests-125%20passing-1a7f37.svg)](#offline-reproduction)
[![Checksums](https://img.shields.io/badge/SHA--256%20Pinned-248%20artifacts-6639ba.svg)](qtagentbench/results/evaluation/checksums.json)

---

## Overview

An execution log tells a trading agent what it acquired, not what a competing participant lost or how future liquidity would respond. **QTAgentBench** is an offline-reproducible diagnostic benchmark suite and empirical audit archive designed to measure three formal boundaries of trading-agent evaluation:

1. **Record Identification (RQ2):** When do private execution logs and L1 exchange quotes pin down counterfactual rival displacement versus admit multiple feasible market states?
2. **Policy Identification & Repeatability (RQ3):** When do passing backtests isolate an execution rule over a large discrete policy space ($5.38 \times 10^{13}$ rules), and how do repeat counts ($\mathrm{pass}@k$ vs. $\mathrm{pass}^k$) and endpoint scoring alter model rankings?
3. **Evaluation Closure & Market Feedback (RQ4):** Does closing the market feedback loop reverse the value of episodic LLM memory, and can replacing free-text notes with a zero-error structured venue ledger resolve the reversal?

<p align="center">
  <img src="figures/plates/witnesses.png" alt="Record ambiguity and controller policy equivalence" width="92%" />
</p>

---

## Benchmark Suite & Empirical Findings

Every figure, table, and statistical test reproduces **100% offline** from the ten SHA-256-pinned frontier capture journals (`GPT-6 Luna`, `MAI Code 2`, `Gemini 4 Neon`, `Grok 4.7`) and deterministic market simulators using only Python's standard library and NumPy.

| Track | Module | Scale & Design | Key Empirical Finding |
| --- | --- | --- | --- |
| **Study 1** | Flagship Conference Audit (`scripts/study1_audit.py`) | 6 AI/ML/DM conferences (2023–2026), **122/122 (100.0%)** sought full texts retrieved across all six venues (NeurIPS, ICML, ICLR, IJCAI, AAAI, KDD), $P=80$ ($114$ eligible total), $A=15$ ($17$ total), $E_{\text{catalog}}=66$ | **82.5%** stop at offline replay (**95/114 = 83.3%** across the complete eligible conference census, zero retrieval gap; **2/17 = 11.8%** shared-book agents); **0/59** audited studies (**0/114** overall) and **0/9** public gyms test paired counterparty displacement; **50.0%** of pinned catalog repos lack explicit SPDX licenses. |
| **Study 2.1** | Paired Execution & Coverage (`stress.py`, `transfer.py`) | 7 workflow sizing functions (D/S/P/R/E/V/O), 134 test windows + 14 abstention pairs, 7,168 repeated draws ($k=1\dots 128$) | High $\mathrm{pass}@100$ masks $\mathrm{pass}^{100} < 40\%$; **Full** vs. **Execution** endpoints reverse model rankings for $k \ge 99$. |
| **Study 2.2** | Matched Disclosure & Causal Inspection (`disclosure.py`, `linkage.py`) | 416 disclosure calls + 52 900s timeout follow-ups; 512 causal event inspection calls | Private receipts induce **41 false point claims** (Youden's $J=0.154$–$0.385$); decoupling LLM query selection (95.4% optimal) from a deterministic bounds calculator eliminates all **34 risk-understating arithmetic errors**. |
| **Study 2.3** | NASDAQ LOBSTER L1+L10 Capacity (`depth.py`, `depth_bps.py`) | 98,268 executions / 46,778 parent orders across AAPL, AMZN, GOOG, INTC, MSFT | L1-only feeds suffer **22.2%** misclassification on 1-bp parent-order capacity loss (**19.0%** under disjoint sampling). |
| **Study 2.4** | 512-Tick Policy Compilation (`stream.py`, `policy_support.py`, `response.py`) | 512 compiled controllers across $5.38 \times 10^{13}$ decoder programs; 1,024-path boundary & closure replays | 32,768 ticks leave **144** distinct rules indistinguishable; an **11-check certificate** uniquely identifies the reference; boundary shifts cost **5.2–29.2%** of passes; public depletion costs **2.0–9.8%**. |
| **Study 3.1** | Live $3\times 2$ Memory $\times$ Market Feedback Factorial (`factorial.py`, `factorial_ablation.py`) | **672 frontier episodes** (2,688 scheduled calls) across 28 test windows (14 calendar years, 2009–2022) & 3 memory arms ($m=0$, $m=1_{\text{text}}$, $m=1_{\text{ledger}}$) | Free-text memory flips from a replay gain ($+0.28$ ticks/lot, $p=0.0024$) to a coupled penalty ($-0.29$, $p=0.0306$; $\Gamma_{\text{text}}=-0.57$, $p=0.0027$). Replacing free text with a zero-error structured venue ledger **still leaves $\Gamma_{\text{ledger}}=-0.44$** ($p=0.0110$), halved significantly only on Gemini 4 Neon ($-0.64 \to -0.33$, $p=0.0376$). |
| **Study 3.2** | 25-Year Queue & Liquidation Friction (`book.py`, `book_sensitivity.py`) | 125 paired ECB FX windows (2001–2025), depth shifts $k\in\{-1,0,+1,+6\}$, liquidation friction $\lambda=2$ ticks | Shared execution alters successor fills on **35.3–89.8%** of slices and reverses apparent execution rankings when unfilled residuals carry realistic liquidation friction. |

<p align="center">
  <img src="figures/plates/factorial-ablation.png" alt="Three-arm causal memory ablation across four frontier services" width="92%" />
</p>

---

## Quickstart & Offline Reproduction

No API keys, model endpoints, or network access are required to verify every result in this repository.

### 1. Install minimal dependency (Python 3.11+)

```bash
pip install -r qtagentbench/requirements.txt
# Optional editable install:
# pip install -e .
```

### 2. Run all 125 offline unit tests

```bash
python3 -B -m unittest discover -s qtagentbench -t . -q
```

### 3. Replay all benchmark captures, simulations, and SHA-256 checksums

```bash
# Recreate deterministic window banks and calibration inputs
python3 -B -m qtagentbench build

# Deterministically replay all 10 sealed capture journals, simulations,
# and statistical tests (verifies all 248 SHA-256 hashes in checksums.json)
python3 -B -m qtagentbench evaluate
```

To evaluate a single subsystem only, pass one of: `stress`, `high-k`, `transfer`, `disclosure`, `linkage`, `stream`, `response`, `book`, `display`, `depth`, or `factorial`:

```bash
python3 -B -c 'from qtagentbench.evaluate import evaluate; evaluate("factorial")'
```

### 4. Verify Study 1 empirical audit & inter-rater reliability

```bash
python3 -B scripts/study1_audit.py
python3 -B scripts/adjudication_irr.py
python3 -B scripts/screen_audit.py
python3 -B scripts/unmarked_audit.py
python3 -B scripts/feedback_audit.py
python3 -B scripts/operations_audit.py
python3 -B scripts/bibliographic_checks.py --check
```

---

## Interactive Offline Tools

Both tools are self-contained static HTML applications—open them directly in any browser (`file://`, no server required):

1. **9-Track Execution & Factorial Trace Inspector (`agent-traces.html`)** — Inspect individual turns, JSON outputs, market-book transitions, and all 672 three-arm (`m=0`, `m=1_text`, `m=1_ledger`) factorial trajectories locally. Rebuild anytime via:
   ```bash
   python3 -B scripts/trace_view.py
   ```
2. **Double-Blind Human Adjudication Workstation (`human_verdict/index.html`)** — Strictly blinded, simultaneous Chinese–English bilingual HTML workstation for independent human verification of the **50 flagship-conference priority papers** and **20 computational metric checks**, with localStorage autosave, canonical CSV import/export, and client-side Cohen's $\kappa$ / Krippendorff's $\alpha$ calculation. Score completed CSVs from two independent human raters via:
   ```bash
   python3 -B scripts/adjudication_irr.py      --rater-a human_verdict/conference_priority_H1.csv      --rater-b human_verdict/conference_priority_H2.csv      --write-tex
   ```

---

## Repository Structure

```text
QTAgentBench/
├── qtagentbench/              # Core Python package, 125 unit tests, frozen inputs & 10 sealed capture journals
│   ├── data/                  # Deterministic benchmark specs, ECB/Treasury panels & manifest pin registry
│   ├── results/               # 10 sealed SDK journals + book/stream simulations + evaluation tables & checksums.json
│   └── README.txt             # Detailed schema & experimental specification notes
├── data/                      # Study 1 conference audit ledgers, recovered_v3.psv, qt_resources/, blank adjudication/
├── scripts/                   # Offline audit, IRR, trace-viewer & human-verdict workstation generators
├── docs/                      # Switchable EN/中文 GitHub Pages website (https://xhyccc.github.io/QTAgentBench/)
├── human_verdict/             # Standalone double-blind ZH+EN HTML human adjudication workstation + blank CSVs
├── generated/                 # Deterministic Study 1 LaTeX table fragments
├── figures/                   # Publication-grade standalone vector PDF/SVG & 300-DPI PNG plates + atlas.pdf
├── agent-traces.html          # Portable offline 9-track trace viewer
├── protocol.txt               # Dated pre-specified, follow-up causal ablation & post-hoc boundary log
├── CITATION.cff               # Machine-readable citation metadata
├── LICENSE                    # MIT + NO CLAUDE License (MITNC-1.0 / MIT DeClaude)
└── pyproject.toml             # Python packaging metadata
```

---

## Data Provenance, Safety & Licensing

- **Code & Derived Benchmark Artifacts:** Released under the **MIT + NO CLAUDE License (MITNC-1.0 / MIT DeClaude)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`; see [LICENSE](LICENSE)). This source-available license grants MIT-style permissions to independent researchers and developers while expressly excluding Anthropic, PBC and its affiliates, models, crawlers, and training/evaluation pipelines.
- **No Raw Proprietary Exchange Files:** For NASDAQ LOBSTER (21 June 2012), this repository distributes only deterministic verification code, source hashes, and cell-level aggregates—never raw licensed LOBSTER CSV files.
- **No Redistributed Copyrighted PDFs:** Study 1 distributes metadata, SHA-256 source digests, public URLs, and page-level audit rationales—never third-party publisher PDFs.
- **No Live Orders:** Zero live brokerage accounts received any order during this study.

---

## Citation

If you use **QTAgentBench**, its sealed capture journals, or the Study 1 audit ledgers in your work, please cite:

```bibtex
@misc{xiong2026qtagentbench,
  title  = {When the Market Answers Back: What Can a Trading-Agent Benchmark Identify?},
  author = {Xiong, Haoyi and Diao, Peng and Yaowang, Yinjie and Li, Yuchen},
  year   = {2026},
  url    = {https://github.com/xhyccc/QTAgentBench}
}
```
