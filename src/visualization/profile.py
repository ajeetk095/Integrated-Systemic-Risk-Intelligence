"""Developer profile: circular photo and the footer shown on every page. Values come from config.DEVELOPER."""
from __future__ import annotations

import base64
import html
from pathlib import Path

import streamlit as st

from ..utils.config import DEVELOPER

ASSETS = Path(__file__).resolve().parents[2] / "assets"
PHOTO_NAMES = ("developer.jpg", "developer.jpeg", "developer.png", "developer.webp")
MAX_PHOTO_BYTES = 2_000_000
_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}

CSS = """<style>
.dev-avatar{border-radius:50%;object-fit:cover;border:3px solid #4C8DFF;display:block}
.dev-avatar-fallback{border-radius:50%;border:3px solid #4C8DFF;background:#1B2438;color:#E8EDF7;display:flex;
  align-items:center;justify-content:center;font-weight:700;letter-spacing:1px}
.site-footer{margin-top:1.5rem;padding:14px 0 4px;border-top:1px solid rgba(138,148,166,.35);text-align:center;
  font-size:.85rem;color:#8A94A6}
.site-footer a,.dev-link{color:#4C8DFF;text-decoration:none!important;margin:0 .6rem 0 0;display:inline-flex;align-items:center;gap:6px}
.site-footer a{margin:0 .6rem}
.site-footer a:hover{text-decoration:underline}
</style>"""


def photo_path() -> Path | None:
    for n in PHOTO_NAMES:
        p = ASSETS / n
        if p.is_file() and p.stat().st_size <= MAX_PHOTO_BYTES:
            return p
    return None


def avatar_html(size: int = 150) -> str:
    """Circular profile picture (embedded as base64) or an initials badge when no photo file exists."""
    return CSS + _avatar(size)


def _avatar(size: int) -> str:
    p = photo_path()
    if p is not None:
        data = base64.b64encode(p.read_bytes()).decode()
        return (f"<img class='dev-avatar' alt='{html.escape(DEVELOPER['name'])}' width='{size}' height='{size}' "
                f"src='data:{_MIME[p.suffix.lower()]};base64,{data}'/>")
    initials = "".join(w[0] for w in DEVELOPER["name"].split()[:2]).upper()
    return (f"<div class='dev-avatar-fallback' style='width:{size}px;height:{size}px;font-size:{size // 3}px'>"
            f"{html.escape(initials)}</div>")


_GH = ("M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12")
_LI = ("M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433c-1.144 0-2.063-.926-2.063-2.065 0-1.138.92-2.063 2.063-2.063 1.14 0 2.064.925 2.064 2.063 0 1.139-.925 2.065-2.064 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z")
_ICON_FILL = "<svg viewBox='0 0 24 24' width='16' height='16' fill='currentColor' aria-hidden='true'><path d='{d}'/></svg>"
_ICON_STROKE = ("<svg viewBox='0 0 24 24' width='16' height='16' fill='none' stroke='currentColor' stroke-width='2' "
                "stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>{d}</svg>")
ICONS = {
    "LinkedIn": _ICON_FILL.format(d=_LI),
    "GitHub": _ICON_FILL.format(d=_GH),
    "Project repository": _ICON_STROKE.format(d="<path d='M4 19.5A2.5 2.5 0 0 1 6.5 17H20'/><path d='M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z'/>"),
    "Email": _ICON_STROKE.format(d="<rect x='2' y='4' width='20' height='16' rx='2'/><path d='m22 7-10 6L2 7'/>"),
}


def links_html(sep: str = " ") -> str:
    d = DEVELOPER
    items = [("LinkedIn", d["linkedin"]), ("GitHub", d["github"]), ("Project repository", d["repo"]),
             ("Email", f"mailto:{d['email']}")]
    return sep.join(f"<a class='dev-link' href='{html.escape(u, quote=True)}' target='_blank' rel='noopener noreferrer'>"
                    f"{ICONS[t]}<span>{t}</span></a>" for t, u in items)


def profile_footer() -> None:
    """Footer for every page. Call it as the last statement of the page."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"<div class='site-footer'>Built by <b>{html.escape(DEVELOPER['name'])}</b><br>{links_html()}</div>",
                unsafe_allow_html=True)
