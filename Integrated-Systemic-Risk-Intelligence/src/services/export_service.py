"""
Exports (CSV, Excel, PDF). Every export carries a metadata header: generation
timestamp, analysis period, indicators, data source/status, methodology,
assumptions and limitations. Exports are never labelled audited/regulatory.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone

import pandas as pd

from ..utils.config import DISCLAIMER

LIMITATIONS = [
    "Three historical crises only: lead-time comparisons have no statistical power.",
    "Cross-currency basis is a credit-derived proxy, not market basis data.",
    "Real-data mode substitutes Moody's spreads and CP–T-bill for ICE OAS and TED (FRED availability).",
    "GARCH parameters are full-sample estimates; HAR-RV uses squared daily returns.",
]


def metadata_block(title: str, period: str, indicators: list[str], source: str, status: str,
                   methodology: str, assumptions: list[str] | None = None) -> pd.DataFrame:
    rows = [("Report", title), ("Generated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
            ("Analysis period", period), ("Selected indicators", ", ".join(indicators)),
            ("Data source", source), ("Data status", status), ("Methodology", methodology)]
    rows += [("Assumption", a) for a in (assumptions or [])]
    rows += [("Limitation", l) for l in LIMITATIONS]
    rows.append(("Disclaimer", DISCLAIMER + " Not an independently audited or regulatory report."))
    return pd.DataFrame(rows, columns=["field", "value"])


def to_csv_bytes(df: pd.DataFrame, meta: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    for _, r in meta.iterrows():
        buf.write(f"# {r['field']}: {r['value']}\n")
    df.to_csv(buf)
    return buf.getvalue().encode("utf-8")


def to_excel_bytes(sheets: dict[str, pd.DataFrame], meta: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        meta.to_excel(xw, sheet_name="About", index=False)
        for name, df in sheets.items():
            out = df.copy()
            if isinstance(out.index, pd.DatetimeIndex):
                out.index = out.index.tz_localize(None) if out.index.tz is not None else out.index
            out.to_excel(xw, sheet_name=name[:31])
    return buf.getvalue()


def _latin(s: str) -> str:
    rep = {"—": "-", "–": "-", "−": "-", "→": "->", "×": "x", "≥": ">=", "≤": "<=", "λ": "lambda", "τ": "tau",
           "Δ": "d", "ρ": "rho", "’": "'", "“": '"', "”": '"', "…": "...", "·": "*", "⁺": "+", "β": "beta"}
    for k, v in rep.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def to_pdf_bytes(title: str, meta: pd.DataFrame, tables: dict[str, pd.DataFrame], notes: list[str] | None = None) -> bytes:
    from fpdf import FPDF

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 8, _latin(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    for _, r in meta.iterrows():
        pdf.multi_cell(0, 4.6, _latin(f"{r['field']}: {r['value']}"), new_x="LMARGIN", new_y="NEXT")
    for n in notes or []:
        pdf.ln(1)
        pdf.multi_cell(0, 4.6, _latin(n), new_x="LMARGIN", new_y="NEXT")
    for name, df in tables.items():
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(0, 6, _latin(name), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 7.5)
        d = df.copy().reset_index()
        d = d.iloc[:60, :8]
        width = (pdf.w - 20) / max(len(d.columns), 1)
        for c in d.columns:
            pdf.cell(width, 5, _latin(str(c))[:22], border=1)
        pdf.ln()
        for _, row in d.iterrows():
            for v in row:
                txt = f"{v:.4g}" if isinstance(v, float) else str(v)
                pdf.cell(width, 4.6, _latin(txt)[:22], border=1)
            pdf.ln()
    return bytes(pdf.output())
