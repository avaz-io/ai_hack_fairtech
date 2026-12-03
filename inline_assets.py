"""Inline the design system into static/platform.html.

platform_app.py (port 8010) serves only the page, with no /static route, so the page carries its own copy of the
Open Sans fonts (base64), static/tokens.css and static/platform.css. Run after editing any of them:  py inline_assets.py
"""
import base64
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"
FONTS = [("latin", "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, "
                   "U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD"),
         ("latin-ext", "U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, "
                       "U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C4, U+2113, U+2C60-2C7F, U+A720-A7FF"),
         ("cyrillic", "U+0301, U+0400-045F, U+0490-0491, U+04B0-04B1, U+2116")]


def font_css() -> str:
    out = []
    for name, rng in FONTS:
        b64 = base64.b64encode((STATIC / "fonts" / f"opensans-{name}.woff2").read_bytes()).decode()
        out.append(f'@font-face{{font-family:"Open Sans";font-style:normal;font-weight:400 700;font-display:swap;'
                   f'src:url(data:font/woff2;base64,{b64}) format("woff2");unicode-range:{rng}}}')
    return "\n".join(out)


def put(html: str, tag: str, body: str) -> str:
    pat = re.compile(rf"/\* {tag}:start \*/.*?/\* {tag}:end \*/", re.S)
    if not pat.search(html):
        raise SystemExit(f"marker /* {tag}:start */ not found in the page")
    return pat.sub(lambda _: f"/* {tag}:start */\n{body}\n/* {tag}:end */", html)


PAGES = {"platform.html": ("fonts", "tokens", "platform")}


def main() -> None:
    parts = {"fonts": font_css(), "tokens": (STATIC / "tokens.css").read_text(encoding="utf-8").strip()}
    parts["platform"] = (STATIC / "platform.css").read_text(encoding="utf-8").strip()
    for name, tags in PAGES.items():
        page = STATIC / name
        html = page.read_text(encoding="utf-8")
        for tag in tags:
            html = put(html, tag, parts[tag])
        page.write_text(html, encoding="utf-8", newline="\n")
        print(f"inlined {', '.join(tags)} into {page} ({page.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
