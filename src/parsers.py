from __future__ import annotations

import re

import pandas as pd


def parse_scores(text: str) -> pd.DataFrame | None:
    pattern = r"Idea\s+(\d+):\s*F=(\d+),\s*N=(\d+),\s*I=(\d+),\s*Total=(\d+)\s*\|\s*(.+)"
    rows = [
        {
            "Idea": f"Idea {m[0]}",
            "Feasibility": int(m[1]),
            "Novelty": int(m[2]),
            "Impact": int(m[3]),
            "Total": int(m[4]),
            "Notes": m[5].strip(),
        }
        for m in re.findall(pattern, text)
    ]
    return pd.DataFrame(rows) if rows else None


def style_scores(df: pd.DataFrame):
    def highlight_max(s):
        is_max = s == s.max()
        return ["background-color:#1d4ed8;color:white" if v else "" for v in is_max]

    def color_total(val):
        if val >= 22:
            return "color:#4ade80;font-weight:bold"
        if val >= 18:
            return "color:#fb923c"
        return "color:#f87171"

    return (
        df.style.apply(highlight_max, subset=["Feasibility", "Novelty", "Impact"]).map(
            color_total, subset=["Total"]
        )
    )


def extract_verdict(text: str) -> str:
    if "VERDICT: PROCEED" in text:
        return "PROCEED"
    if "VERDICT: REFINE" in text:
        return "REFINE"
    return "UNKNOWN"


def extract_critique(text: str) -> str:
    m = re.search(r"VERDICT: REFINE\s*(.+?)$", text, re.DOTALL)
    return m.group(1).strip() if m else ""
