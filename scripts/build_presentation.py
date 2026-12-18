"""Build the 18-slide academic presentation from verified Stage 0-5 outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


NAVY = RGBColor(15, 41, 66)
SLATE_BLUE = RGBColor(30, 78, 121)
TEAL = RGBColor(13, 115, 119)
AMBER = RGBColor(200, 109, 31)
BG_LIGHT = RGBColor(247, 249, 252)
WHITE = RGBColor(255, 255, 255)
BORDER_GRAY = RGBColor(214, 220, 229)
TEXT_DARK = RGBColor(31, 41, 55)
TEXT_MUTED = RGBColor(82, 96, 109)
ROW_ALT = RGBColor(238, 243, 248)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 18


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str, slide_num: int) -> None:
    _set_bg(slide, BG_LIGHT)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), SLIDE_W, Inches(0.05))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.12), Inches(11.6), Inches(0.78))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(23)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.name = "Calibri"
    p2.font.size = Pt(12.5)
    p2.font.color.rgb = RGBColor(203, 213, 225)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(10.5), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "DWDM PM2.5 Reproduction (Chowdhury et al., 2026)  |  Branch: krishna  |  Mode: staged_exploratory"
    fp.font.name = "Calibri"
    fp.font.size = Pt(10)
    fp.font.color.rgb = TEXT_MUTED

    sn = slide.shapes.add_textbox(Inches(11.8), Inches(7.12), Inches(1.0), Inches(0.3))
    sp = sn.text_frame.paragraphs[0]
    sp.text = f"{slide_num} / {TOTAL_SLIDES}"
    sp.alignment = PP_ALIGN.RIGHT
    sp.font.name = "Calibri"
    sp.font.size = Pt(10.5)
    sp.font.bold = True
    sp.font.color.rgb = SLATE_BLUE


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: Sequence[str],
    *,
    accent_color: RGBColor = SLATE_BLUE,
    font_size: int = 13,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.02
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1)

    strip = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.36)
    )
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent_color
    strip.line.fill.background()

    htb = slide.shapes.add_textbox(Inches(left + 0.14), Inches(top + 0.04), Inches(width - 0.28), Inches(0.3))
    hp = htb.text_frame.paragraphs[0]
    hp.text = title
    hp.font.name = "Calibri"
    hp.font.size = Pt(13.5)
    hp.font.bold = True
    hp.font.color.rgb = WHITE

    btb = slide.shapes.add_textbox(
        Inches(left + 0.16), Inches(top + 0.44), Inches(width - 0.32), Inches(height - 0.52)
    )
    tf = btb.text_frame
    tf.word_wrap = True
    for idx, line in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = f"• {line}"
        p.space_after = Pt(5)
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.color.rgb = TEXT_DARK


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    col_widths: Sequence[float] | None = None,
    font_size: int = 11.5,
) -> None:
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = shape.table
    if col_widths is not None:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = SLATE_BLUE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = str(h)
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows, start=1):
        bg = WHITE if r_idx % 2 == 1 else ROW_ALT
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Calibri"
            p.font.size = Pt(font_size - 0.5)
            p.font.color.rgb = TEXT_DARK


def _add_figure(
    slide,
    img_path: Path,
    left: float,
    top: float,
    width: float,
    height: float,
    caption: str,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1)

    slide.shapes.add_picture(
        str(img_path),
        Inches(left + 0.08),
        Inches(top + 0.08),
        width=Inches(width - 0.16),
        height=Inches(height - 0.42),
    )
    ctb = slide.shapes.add_textbox(
        Inches(left + 0.1), Inches(top + height - 0.34), Inches(width - 0.2), Inches(0.3)
    )
    cp = ctb.text_frame.paragraphs[0]
    cp.text = caption
    cp.alignment = PP_ALIGN.CENTER
    cp.font.name = "Calibri"
    cp.font.size = Pt(10.5)
    cp.font.italic = True
    cp.font.color.rgb = TEXT_MUTED


def build_deck(out_pptx: Path) -> Path:
    root = Path(__file__).resolve().parents[1]
    figs = root / "outputs" / "figures"

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # 1. Title & Research Identification
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.35), SLIDE_W, Inches(0.08))
    band.fill.solid()
    band.fill.fore_color.rgb = TEAL
    band.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.1), Inches(11.7), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data"
    p.font.name = "Calibri"
    p.font.size = Pt(34)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "\nAcademic Reproduction & Critical Audit of Chowdhury, Ejaz, & Choudhury (Scientific Reports, 2026)"
    p2.font.name = "Calibri"
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(165, 214, 217)

    p3 = tf.add_paragraph()
    p3.text = (
        "\nDWDM Four-Member Reproduction Pipeline  |  Study Area: Edmonton, Alberta (2023–2024)\n"
        "Execution Mode: staged_exploratory (Workstation-Constrained; Exhaustive Grids Preserved in Config)"
    )
    p3.font.name = "Calibri"
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(203, 213, 225)

    sn1 = s1.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(1.0), Inches(0.3))
    sn1.text_frame.paragraphs[0].text = f"1 / {TOTAL_SLIDES}"
    sn1.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    sn1.text_frame.paragraphs[0].font.color.rgb = RGBColor(203, 213, 225)
    sn1.text_frame.paragraphs[0].font.size = Pt(11)

    # 2. Research Background & Motivation
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "Research Background & Motivation", "Why incomplete low-cost PM₂.₅ sensor data requires rigorous imputation analysis", 2)
    _add_card(
        s2, 0.55, 1.25, 5.95, 5.65, "Low-Cost Sensor Deployment & Outages",
        [
            "Dense urban air-quality networks rely on low-cost PurpleAir PA-II sensors alongside sparse regulatory AQMS stations.",
            "Field sensors suffer intermittent Wi-Fi, power, and channel saturation faults, creating temporal gaps.",
            "In 2023–2024 Edmonton data, 8 selected PurpleAir sensors still exhibit 3.37% raw absent hours (up to 9.71% on sensor 53221).",
            "Simple listwise deletion discards contiguous 24-hour forecasting sequences, severely shrinking usable test sets.",
        ],
        accent_color=SLATE_BLUE, font_size=14,
    )
    _add_card(
        s2, 6.8, 1.25, 5.95, 5.65, "Scientific & Engineering Motivation",
        [
            "Chowdhury et al. (2026) evaluate whether spatial imputation (Mean, KNN, Kriging) preserves forecasting accuracy across 90%, 60%, and 30% availability.",
            "Faithful reproduction must separate paper-confirmed methods from undocumented implementation choices.",
            "Preventing train/test leakage, target-population bias, and Channel B sensor faults from distorting metrics is essential for valid DWDM conclusions.",
        ],
        accent_color=TEAL, font_size=14,
    )

    # 3. Problem Statement & Objectives
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "Problem Statement & Reproduction Objectives", "Four-member parallel architecture with strict data-integrity contracts", 3)
    _add_card(
        s3, 0.55, 1.25, 12.2, 1.75, "Core Research Problem",
        [
            "Quantify 1-hour-ahead PM₂.₅ forecasting accuracy (MAE, RMSE, R²) from 24-hour lookback sequences across 3 availability levels (90%, 60%, 30%), 4 missing-data strategies (none, mean, knn, kriging), and 5 model families (RF, XGBoost, CNN, stacked BiLSTM, LSTM-AM).",
        ],
        accent_color=NAVY, font_size=14,
    )
    _add_table(
        s3, 0.55, 3.25, 12.2, 3.6,
        ["Workstream", "Owner / Branch", "Primary Deliverables", "Verification Gate"],
        [
            ["Member 1: Data & ETL", "krishna (c3e9041)", "PurpleAir API v1 + Alberta DMP AQMS, 140,352×26 wide CSV, handoffs", "54 unit tests + coverage audit"],
            ["Member 2: Imputation", "krishna (7ef5e2a)", "Reproducible masks, none/mean/knn/kriging, pm25_observed immutability", "65 unit tests + 12 synthetic runs"],
            ["Member 3: Classical ML", "member3-classical", "Random Forest & XGBoost behind shared build_ml_features & 5-fold CV", "Smoke + reproducibility tests"],
            ["Member 4: Deep Learning", "member4-deep-learning", "PyTorch CUDA CNN, stacked BiLSTM, LSTM-AM on (N, 24, 8) windows", "Shape, CUDA & Duan tests"],
            ["Integration & Audit", "Stages 0–5 (krishna)", "Shared protocol, run_experiments.py, common-target & QC audit", "84/84 unit & integration tests"],
        ],
        col_widths=[2.3, 2.3, 4.9, 2.7], font_size=11.5,
    )

    # 4. Original Paper Methodology
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "Original Paper Methodology vs. Ambiguities", "Faithfully preserving paper specifications while documenting unresolved details", 4)
    _add_table(
        s4, 0.55, 1.25, 12.2, 5.65,
        ["Component", "Paper Specification (Chowdhury et al., 2026)", "Unresolved Ambiguity", "Our Documented Assumption"],
        [
            ["Study Scope", "8 Edmonton PurpleAir + 4 AQMS (2023–2024)", "Timezone convention", "UTC provisional (AQMS MST+7h)"],
            ["PM₂.₅ Target", "PurpleAir PA-II hourly PM₂.₅", "atm vs. cf_1; A/B channel QC", "atm_mean primary + atm_qc sensitivity"],
            ["Availability", "Results tables: 90%, 60%, 30% available", "Methods prose says % missing", "observed_subset availability, random"],
            ["No-Imputation", "Remove missing values for complete data", "Deletion scope", "drop_missing_pm25_rows"],
            ["Mean / KNN / Kriging", ">=50% sensors; Haversine; variogram", "k, weighting, variogram family", "k=3 inv-dist; spherical OK per split"],
            ["Split & Features", "80/20 split; 24h->1h; 8 features", "Chronological vs. random; tensor", "Per-sensor chronological (24, 8)"],
            ["LSTM-AM & Stats", "BiLSTM(64)+Attn+BiLSTM(32); Friedman", "Attn placement; Wilcoxon/Nemenyi", "Table 7 order; report both tests"],
        ],
        col_widths=[2.1, 3.6, 3.1, 3.4], font_size=11,
    )

    # 5. Research Dataset & DWDM Architecture
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "Research Dataset & DWDM Pipeline Architecture", "End-to-end leakage-controlled data warehousing and modeling workflow", 5)
    boxes = [
        (0.55, 1.45, 2.15, 1.2, "Raw Sources\nPurpleAir v1 (40 chunks)\nAlberta DMP (7 CSVs)", SLATE_BLUE),
        (2.95, 1.45, 2.25, 1.2, "ETL & Alignment\nFixed MST -> UTC\nStation Handoffs (Mar 24)", SLATE_BLUE),
        (5.45, 1.45, 2.35, 1.2, "Wide & Canonical\n140,352 x 26 Wide CSV\natm_mean -> 12-Col", TEAL),
        (8.05, 1.45, 2.25, 1.2, "Chronological Split\n68% Train / 12% Val\n20% Test (Per Sensor)", TEAL),
        (10.55, 1.45, 2.2, 1.2, "Shared Masks\n90%, 60%, 30%\nseed=42 (Immutable Flag)", NAVY),
        (1.6, 3.55, 2.9, 1.25, "Leakage-Safe Imputers\nStrategy C Meteo + Split-Isolated\nKriging / KNN / Mean / None", AMBER),
        (5.1, 3.55, 3.1, 1.25, "5 Forecasting Models\nRF, XGBoost (31 feats)\nCNN, BiLSTM, LSTM-AM (24,8)", SLATE_BLUE),
        (8.8, 3.55, 2.9, 1.25, "Aligned Evaluator\nJoin (sensor_id, target_ts)\npm25_observed == True ONLY", TEAL),
    ]
    for x, y, w, h, txt, col in boxes:
        shp = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shp.adjustments[0] = 0.08
        shp.fill.solid()
        shp.fill.fore_color.rgb = col
        shp.line.fill.background()
        tf = shp.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = txt
        p.alignment = PP_ALIGN.CENTER
        p.font.name = "Calibri"
        p.font.size = Pt(11.5)
        p.font.bold = True
        p.font.color.rgb = WHITE

    _add_card(
        s5, 0.55, 5.2, 12.2, 1.7, "Non-Negotiable Data-Integrity Invariants",
        [
            "pm25_observed is an immutable record of original source availability — never overwritten by artificial masking or imputation.",
            "Synthetic dataset (data/synthetic/synthetic_pm25_90d.csv, 17,280 rows) is strictly isolated for software integration tests (84/84 passing).",
            "Kriging pooled_empirical_ols fits variograms strictly within train, validation, and test splits separately (zero test leakage).",
        ],
        accent_color=NAVY, font_size=12.5,
    )

    # 6. Data Acquisition & Preprocessing
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "Data Acquisition, AQMS Handoffs & Meteorological Retention", "Resolving AQMS station 1224 missing wind without losing two sensors", 6)
    _add_card(
        s6, 0.55, 1.25, 5.8, 2.45, "Acquisition & Handoff Verification",
        [
            "PurpleAir: 135,619 / 140,352 hours (96.63%); 0 duplicates.",
            "AQMS Handoffs on 2024-03-01 MST: 1530->1722, 1029->1726, 1671->1724 (0 gap hours, 0 overlap hours).",
            "AQMS 1224 (McIntyre) lacks wind speed/dir for 37.813% of hours, covering the entire final 20% test split.",
        ],
        accent_color=SLATE_BLUE, font_size=12.5,
    )
    _add_card(
        s6, 6.6, 1.25, 6.15, 2.45, "Circular Wind Direction & Strategy C",
        [
            "Arithmetic averaging of degrees fails at 0/360 deg (350+10 -> 180 deg).",
            "Strategy C (spatial_train_median): contemporaneous per-timestamp circular mean via atan2(mean(sin), mean(cos)) mod 360 across available stations, with train-only fallback.",
        ],
        accent_color=TEAL, font_size=12.5,
    )
    _add_table(
        s6, 0.55, 3.95, 12.2, 2.95,
        ["Meteorology Strategy", "Total Valid Windows", "Test Targets", "% of Orig Test (26,258)", "52583 / 53221 Test Targets", "All 8 Sensors?"],
        [
            ["A. Drop incomplete windows (orig)", "118,126", "18,625", "70.93%", "0 / 0", "No"],
            ["B. Drop wind speed & direction", "132,256", "25,601", "97.50%", "3,401 / 3,152", "Yes (loses wind)"],
            ["C. Leakage-safe meteo imp (Primary)", "133,716", "25,728", "97.98%", "3,426 / 3,177", "Yes (8 feats)"],
            ["D. Circular sin/cos + missing flag", "133,716", "25,728", "97.98%", "3,426 / 3,177", "Yes (10 feats)"],
        ],
        col_widths=[3.2, 1.8, 1.5, 2.1, 2.1, 1.5], font_size=11.5,
    )

    # 7. Missingness Simulation & Imputation Methods
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "Missingness Simulation & Spatial Imputation", "Shared deterministic masks and four missing-data conditions", 7)
    _add_card(
        s7, 0.55, 1.25, 3.9, 5.65, "Missingness Masking",
        [
            "Availability levels: 90%, 60%, 30% of originally observed values.",
            "Stratified random masking per sensor (seed=42).",
            "Identical mask DataFrame passed to all 5 models.",
            "Originally missing rows remain NaN and pm25_observed=False.",
        ],
        accent_color=NAVY, font_size=13,
    )
    _add_table(
        s7, 4.7, 1.25, 8.05, 5.65,
        ["Method", "Implemented Mechanism", "Key Configurable Parameters"],
        [
            ["none", "Complete-case row deletion", "deletion_policy: drop_missing_pm25_rows"],
            ["mean", "Cross-sensor mean at matching UTC timestamp", "grouping_key: timestamp; min_sensor_fraction: 0.5"],
            ["knn", "Haversine distance-weighted k-nearest neighbors", "k: 3; inverse_distance (p=1.0); deterministic tie-break"],
            ["kriging", "Ordinary Kriging (SciPy solve + lstsq fallback)", "spherical variogram; local_tangent_km; split-isolated pooled_empirical_ols"],
        ],
        col_widths=[1.3, 3.2, 3.55], font_size=12,
    )

    # 8. Five Forecasting Models
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "Five Forecasting Models (24h Lookback -> 1h Horizon)", "Classical ML (Member 3) and PyTorch CUDA Deep Learning (Member 4)", 8)
    _add_card(
        s8, 0.55, 1.25, 5.95, 2.7, "Member 3: Random Forest & XGBoost",
        [
            "31 tabular features: 24 hourly PM₂.₅ lags + 4 origin meteo + 3 static geo.",
            "RF paper grid: 960 combos; XGBoost paper grid: 61,440 combos + early stopping (20).",
            "Staged exploratory execution: 3 RF candidates (2-fold) & 6 XGBoost candidates (3-fold, hist).",
        ],
        accent_color=SLATE_BLUE, font_size=12.5,
    )
    _add_card(
        s8, 6.8, 1.25, 5.95, 2.7, "Member 4: 1D CNN (PyTorch CUDA)",
        [
            "Input (B, 24, 8): Conv1D(64, k=5, ReLU) -> MaxPool1D(2) -> Dropout(0.3) -> Flatten -> Dense(32, ReLU) -> Dense(1).",
            "Adam(lr=1e-4), batch_size=64; staged budget max_epochs=20, patience=5 (paper: 200 / 10).",
        ],
        accent_color=TEAL, font_size=12.5,
    )
    _add_card(
        s8, 0.55, 4.2, 5.95, 2.7, "Member 4: Stacked BiLSTM (Paper 'LSTM')",
        [
            "BiLSTM(64, return_seq=True) -> Dropout(0.3) -> BiLSTM(32) -> Dropout(0.3) -> Dense(1, L2=0.01).",
            "Adam(lr=1e-3), batch_size=16; staged budget max_epochs=12, patience=4 (GPU-resident batching).",
        ],
        accent_color=TEAL, font_size=12.5,
    )
    _add_card(
        s8, 6.8, 4.2, 5.95, 2.7, "Member 4: LSTM-AM (Attention)",
        [
            "Default variant='table7': BiLSTM(64) -> TemporalAttention -> Linear(128->64) -> BiLSTM(32) -> Dropout(0.3) -> Dense(1).",
            "Adam(lr=1e-3), batch_size=16; staged budget max_epochs=8, patience=3.",
        ],
        accent_color=AMBER, font_size=12.5,
    )

    # 9. Experimental Design & Evaluation Protocol
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "Experimental Design & Execution Status", "60 primary cells plus isolated sensitivity arms and strict target eligibility", 9)
    _add_table(
        s9, 0.55, 1.25, 12.2, 3.3,
        ["Experiment Suite", "Scope", "Status", "Key Observation"],
        [
            ["Primary Matrix", "3 avail × 4 imp × 5 models (seed=42)", "60/60 logged (40 valid, 20 n=0)", "9,004.4s (~150.1 min); 0 duplicates"],
            ["Table 8 Log+Duan", "5 models × none @ 90% (log_duan)", "5/5 completed", "LSTM-AM improved 9.14->6.93; CNN diverged"],
            ["atm_qc Sensitivity", "5 models × mean @ 90% (|A-B|<=50, <=500)", "5/5 completed", "RMSE drops to 4.25–5.64 µg/m³ (n=24,847)"],
            ["Strategy A (meteo=none)", "5 models × mean @ 90% (no meteo imp)", "5/5 completed", "Drops 52583 & 53221 (n=18,296 vs 25,276)"],
        ],
        col_widths=[2.5, 3.7, 2.6, 3.4], font_size=11.5,
    )
    _add_card(
        s9, 0.55, 4.8, 12.2, 2.1, "Why 20 Primary Conditions Have Zero Eligible Targets (n = 0)",
        [
            "At 60% and 30% uniform random availability, 25 consecutive non-missing hours rarely occur (0.6^25 = 2.8e-6).",
            "Thus none (60%, 30%), mean (30%, <50% sensors), and kriging (30%, <3 sensors) yield 0 contiguous 24h->1h windows.",
            "Recorded transparently as completed_zero_targets (n=0, RMSE=NaN) rather than weakening the 24-hour sequence contract.",
        ],
        accent_color=AMBER, font_size=12.5,
    )

    # 10. Overall Results
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "Primary Matrix Results (Condition-Specific Populations)", "Original-scale metrics — note differing sample sizes (n=2,103 vs. n=26,090)", 10)
    _add_figure(s10, figs / "rmse_comparison.png", 0.55, 1.25, 6.0, 4.1, "Mean RMSE by Model and Imputation (Condition-Specific n)")
    _add_figure(s10, figs / "performance_vs_availability.png", 6.75, 1.25, 6.0, 4.1, "Mean RMSE vs. Data Availability by Model")
    _add_card(
        s10, 0.55, 5.5, 12.2, 1.45, "Critical Caveat on Condition-Specific Rankings",
        [
            "Condition-specific lowest RMSE: lstm + none @ 90% (RMSE=7.7353, MAE=2.8792, R²=0.8157, n=2,103 = 8.0% of test targets).",
            "Best full-coverage (n=26,090) @ 90%: rf + kriging (RMSE=43.1956, R²=0.4148) & lstm + kriging (RMSE=44.0077, MAE=5.5204, R²=0.3926).",
        ],
        accent_color=AMBER, font_size=12.5,
    )

    # 11. Fair Common-Target Comparison
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "Fair Common-Target Re-evaluation (90% Availability)", "Removing population-selection bias by intersecting exact (sensor_id, target_timestamp) keys", 11)
    _add_figure(s11, figs / "common_target_rmse_all4.png", 0.55, 1.25, 6.0, 4.1, "All 4 Conditions Intersected (n = 2,103)")
    _add_figure(s11, figs / "common_target_rmse_imputed3.png", 6.75, 1.25, 6.0, 4.1, "Imputed Conditions Intersected (n = 25,276)")
    _add_card(
        s11, 0.55, 5.5, 12.2, 1.45, "Key Stage 4 Audit Discovery",
        [
            "On the exact same 2,103 targets, rf + kriging drops from 43.1956 to 9.0022, lstm + knn is 7.9447, and lstm + kriging is 8.1776 (vs. lstm + none 7.7353).",
            "Over 80% of none's apparent Stage 3 advantage was target-population selection bias; on n=25,276, rf+mean (43.34), rf+kriging (43.85), and lstm+kriging (44.69, lowest MAE=5.59) lead.",
        ],
        accent_color=TEAL, font_size=12.5,
    )

    # 12. Sensor 24491 Quality-Control Investigation
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "Sensor 24491 Quality-Control Investigation", "Why un-QC'd Channel B saturation faults dominate pooled raw RMSE", 12)
    _add_table(
        s12, 0.55, 1.25, 7.3, 5.65,
        ["Sensor ID", "MAE (µg/m³)", "RMSE (µg/m³)", "R²", "Test n"],
        [
            ["24481 (Edmonton East)", "2.876", "5.028", "0.9235", "3,485"],
            ["27709 (St. Albert)", "2.675", "6.751", "0.8128", "3,485"],
            ["53321 (Edmonton McCauley)", "2.855", "7.035", "0.8170", "3,485"],
            ["24513 (Edmonton McCauley)", "2.901", "7.985", "0.7734", "3,485"],
            ["52583 (Edmonton McIntyre)", "3.123", "8.165", "0.8030", "3,485"],
            ["53143 (St. Albert)", "2.991", "9.042", "0.7516", "3,485"],
            ["53221 (Edmonton McIntyre)", "5.461", "16.720", "0.4972", "3,485"],
            ["24491 (Edmonton McCauley)", "21.465", "116.976", "0.3173", "3,485"],
        ],
        col_widths=[2.7, 1.2, 1.3, 1.1, 1.0], font_size=11.5,
    )
    _add_card(
        s12, 8.1, 1.25, 4.65, 5.65, "Root Cause on Sensor 24491 (lstm+kriging @ 90%)",
        [
            "7 of 8 sensors achieve RMSE = 5.03–16.72 µg/m³ (24481 R² = 0.9235).",
            "Sensor 24491 experiences 275 hours > 500 µg/m³ on Channel B (raw atm_mean max = 1,724.7 µg/m³, mean = 45.425 vs. median = 8.25).",
            "A single faulty sensor drives pooled RMSE from ~7 µg/m³ up to 44.01 µg/m³.",
            "Table 8 Log+Duan (none@90%): improved lstm_am (9.14->6.93), lstm (7.74->7.28), rf (14.44->7.69), while cnn diverged (453,631) from 1 outlier window at 4 epochs.",
        ],
        accent_color=AMBER, font_size=12.5,
    )

    # 13. QC Sensitivity Results
    s13 = prs.slides.add_slide(blank)
    _add_header(s13, "PM₂.₅ QC Sensitivity: Three-Population Decomposition", "Separating input/training spike removal from target-population changes (Sensitivity Arm)", 13)
    _add_figure(s13, figs / "qc_sensitivity.png", 0.55, 1.25, 6.2, 4.1, "3-Population QC Decomposition (90% Mean Imputation)")
    _add_table(
        s13, 6.95, 1.25, 5.8, 4.1,
        ["Model", "Raw Pop (25,276)", "Raw on QC (25,193)", "Common Raw / QC (24,134)"],
        [
            ["rf", "43.336", "41.700", "39.229 / 4.220"],
            ["xgboost", "45.326", "28.538", "43.774 / 4.220"],
            ["cnn", "49.966", "33.723", "48.513 / 5.623"],
            ["lstm", "45.244", "29.191", "43.683 / 4.278"],
            ["lstm_am", "46.781", "19.186", "45.536 / 4.329"],
        ],
        col_widths=[1.1, 1.4, 1.5, 1.8], font_size=11,
    )
    _add_card(
        s13, 0.55, 5.5, 12.2, 1.45, "Methodological Conclusion (Not Presented as Primary Result)",
        [
            "Even when evaluated on QC-eligible targets (n=25,193), raw-trained models still suffer RMSE = 19.19–41.70 due to corrupted spikes inside training and 24h input windows.",
            "Removing just 0.24% of extreme A/B fault hours (|A-B|<=50, <=500) drops common-target RMSE by ~90% (4.22–5.62 µg/m³; R² = 0.847–0.913).",
        ],
        accent_color=TEAL, font_size=12,
    )

    # 14. Statistical Analysis
    s14 = prs.slides.add_slide(blank)
    _add_header(s14, "Statistical Analysis & Methodological Audit", "Corrected sensor-blocked Friedman (N=8 sensors) on common imputed targets", 14)
    _add_figure(s14, figs / "statistical_significance.png", 0.55, 1.25, 6.4, 3.85, "Sensor-Blocked Ranks (LSTM @ 90%, n=25,276, N=8 sensors)")
    _add_card(
        s14, 7.15, 1.25, 5.6, 3.85, "Sensor-Blocked vs. Naive Cross-Model",
        [
            "Naive Stage 3 test (N=5 models on mismatched n): Friedman p=0.00357, none ranked #1 (biased by n=2,103).",
            "Corrected Sensor-Blocked test (N=8 sensors, n=25,276): kriging ranks #1 (1.625), mean #2 (1.750), knn #3 (2.625); chi2=4.75, p=0.0930, Kendall W=0.297.",
            "Post-hoc Wilcoxon (p>=0.148) & Nemenyi (CD=1.172, p>=0.112) are non-significant with N=8 stations.",
        ],
        accent_color=SLATE_BLUE, font_size=12,
    )
    _add_card(
        s14, 0.55, 5.3, 12.2, 1.6, "Statistical Limitations",
        [
            "8 Edmonton sensors are spatially correlated and represent a small block count (N=8), limiting post-hoc power.",
            "Table 12's 5-seed repeated LSTM runs (and resolving the paper's Wilcoxon vs. Nemenyi discrepancy) remain outstanding.",
        ],
        accent_color=AMBER, font_size=12.5,
    )

    # 15. Comparison with Original Paper
    s15 = prs.slides.add_slide(blank)
    _add_header(s15, "Comparison with Original Paper (Chowdhury et al., 2026)", "Honest metric comparison across primary raw and QC sensitivity arms", 15)
    _add_table(
        s15, 0.55, 1.25, 12.2, 3.6,
        ["Configuration", "Population / Mode", "MAE (µg/m³)", "RMSE (µg/m³)", "R²"],
        [
            ["Paper Best: LSTM-AM + Kriging @ 90%", "Paper Table (exhaustive, unknown QC)", "1.7815", "4.5208", "0.9602"],
            ["Ours (Primary): lstm + kriging @ 90%", "atm_raw, staged_exploratory (n=26,090)", "5.5204", "44.0077", "0.3926"],
            ["Ours (Primary Common): lstm + kriging @ 90%", "atm_raw, common all4 (n=2,103)", "3.2602", "8.1776", "0.7940"],
            ["Ours (QC Sensitivity): xgboost + mean @ 90%", "atm_qc (n=24,847)", "2.1655", "4.2488", "0.9132"],
            ["Ours (QC Sensitivity): lstm + mean @ 90%", "atm_qc (n=24,847)", "2.3550", "4.3005", "0.9110"],
            ["Ours (QC Sensitivity): lstm_am + mean @ 90%", "atm_qc (n=24,847)", "2.5263", "4.3511", "0.9089"],
        ],
        col_widths=[3.7, 3.7, 1.5, 1.7, 1.6], font_size=11.5,
    )
    _add_card(
        s15, 0.55, 5.1, 12.2, 1.8, "Why One Metric Matches While Others Differ",
        [
            "Under atm_qc, RMSE (4.25–4.35) closely matches the paper's 4.5208, showing that Channel B spike removal is critical.",
            "However, MAE (2.17–2.53 vs. 1.7815) and R² (0.909–0.913 vs. 0.9602) still differ due to staged_exploratory budgets, 1224 missing wind, and unresolved paper details (split method, exact QC, log transform, LSTM-AM ordering).",
        ],
        accent_color=NAVY, font_size=12.5,
    )

    # 16. Limitations & Incomplete Components
    s16 = prs.slides.add_slide(blank)
    _add_header(s16, "Limitations & Incomplete Exact-Reproduction Components", "Clear separation of workstation-constrained results from cluster-scale requirements", 16)
    _add_table(
        s16, 0.55, 1.25, 12.2, 5.65,
        ["Component", "Executed in Stages 0–5", "Remaining for Exact Paper Reproduction", "Resource / Methodological Cause"],
        [
            ["RF Grid Search", "3 staged candidates × 2 folds (n_est<=200)", "960 combos × 5 folds (4,800 fits/cond)", "Measured 466.26s per RF(300) fit (~25+ days/cond)"],
            ["XGBoost Grid Search", "6 staged candidates × 3 folds + ES(20)", "61,440 combos × 5 folds (307,200 fits/cond)", "Measured 3.90s/fit (~14 days/cond)"],
            ["DL Epoch Budgets", "CNN 20/5, BiLSTM 12/4, LSTM-AM 8/3 (PyTorch)", "200 epochs, patience 10 (TF 2.14 / Keras)", "12–15 min/cond on RTX 3050 at 8–12 epochs"],
            ["60% & 30% Cells", "40 non-empty + 20 zero-target (n=0) cells", "20 empty cells under 24h contiguous rule", "0.6^25 = 2.8e-6 probability of 25h contiguous run"],
            ["Table 12 Repeated Runs", "1 seed (42) across 5 models × 4 imputers", "5 seeds (42–46) for LSTM @ 90%", "Compute budget + Wilcoxon vs. Nemenyi ambiguity"],
        ],
        col_widths=[2.2, 3.2, 3.4, 3.4], font_size=11.5,
    )

    # 17. Key Findings & Conclusion
    s17 = prs.slides.add_slide(blank)
    _add_header(s17, "Key Findings & Conclusions", "Actionable insights for incomplete sensor forecasting and DWDM reproduction", 17)
    _add_card(
        s17, 0.55, 1.25, 5.95, 2.7, "1. Rigorous Leakage-Controlled Pipeline",
        [
            "Built reproducible 4-member architecture (84/84 tests passing) with immutable pm25_observed, split-isolated Kriging, and circular wind Strategy C (97.98% target retention).",
        ],
        accent_color=SLATE_BLUE, font_size=13,
    )
    _add_card(
        s17, 6.8, 1.25, 5.95, 2.7, "2. Common-Target Evaluation Is Essential",
        [
            "Condition-specific comparisons severely bias results toward 'none' (n=2,103 spike-free windows vs. n=26,090). Matched evaluation puts kriging & knn on par with none.",
        ],
        accent_color=TEAL, font_size=13,
    )
    _add_card(
        s17, 0.55, 4.2, 5.95, 2.7, "3. Sensor 24491 Faults Drive Raw RMSE",
        [
            "Filtering 0.24% of Channel B saturation faults reduces common-target RMSE by ~90% (39.2–48.5 -> 4.22–5.62 µg/m³), underscoring mandatory A/B QC in PurpleAir pipelines.",
        ],
        accent_color=AMBER, font_size=13,
    )
    _add_card(
        s17, 6.8, 4.2, 5.95, 2.7, "4. Honest Reporting Over Forced Agreement",
        [
            "All staged budgets, zero-target cells, CNN log_duan instability, and statistical power limits are preserved transparently for cluster-scale follow-up.",
        ],
        accent_color=NAVY, font_size=13,
    )

    # 18. References & Reproducibility
    s18 = prs.slides.add_slide(blank)
    _add_header(s18, "References & Reproducibility Package", "Sources, documentation, and exact commands on branch krishna", 18)
    _add_card(
        s18, 0.55, 1.25, 12.2, 2.6, "Primary Sources & Documentation",
        [
            "Chowdhury, R., Ejaz, N., & Choudhury, S. (2026). PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data. Scientific Reports 16, Article 29970. DOI: 10.1038/s41598-026-55848-4.",
            "Data Sources: PurpleAir API v1 (https://develop.purpleair.com/) & Alberta Data Management Platform (https://datamanagementplatform.alberta.ca/).",
            "Project Docs: docs/FINAL_RESULTS_REPORT.md, docs/FINAL_EXPERIMENTAL_PROTOCOL.md, docs/STAGE_4_CRITICAL_AUDIT.md, docs/REPRODUCIBILITY_GUIDE.md.",
        ],
        accent_color=SLATE_BLUE, font_size=12,
    )
    _add_card(
        s18, 0.55, 4.1, 12.2, 2.8, "Reproducibility Commands (Python 3.10.11, PyTorch 2.11.0+cu128, XGBoost 3.2.0)",
        [
            "Install & Test:  pip install -r requirements.txt  &&  python -m unittest discover -s tests -v   (84/84 passing)",
            "Run Experiments: python -m scripts.run_experiments --models all --imputations none mean knn kriging --availabilities 0.9 0.6 0.3 --search-mode staged",
            "Evaluate & Plot: python -m scripts.evaluate   (generates 10 metric CSVs and 10 PNG figures under outputs/)",
            "Exact Exhaustive Mode (Cluster): python -m scripts.run_experiments --models all --search-mode exhaustive",
        ],
        accent_color=TEAL, font_size=12,
    )

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    return out_pptx


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_pptx = root / "outputs" / "presentation" / "PM25_Research_Reproduction_Final.pptx"
    saved = build_deck(out_pptx)
    print(f"Saved {TOTAL_SLIDES}-slide presentation to {saved}")


if __name__ == "__main__":
    main()
