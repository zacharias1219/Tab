"""HTML building blocks. Every value is escaped unless it is already `Raw` markup built here."""

from __future__ import annotations

import html
import math
import re
from typing import Any


class Raw(str):
    """Markup that is safe to insert as is. Data from results.json is never wrapped in this."""


def esc(x: Any) -> str:
    return x if isinstance(x, Raw) else html.escape(str(x))


def num(x: Any, nd: int = 3) -> str:
    """Numbers get `nd` decimals and a real minus sign; None and NaN become a dash."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}".replace("-", "−")
    return esc(x)


def signed(x: float | None, nd: int = 3) -> str:
    return "–" if x is None else f"{x:+.{nd}f}".replace("-", "−")


def interval(d: dict[str, Any], nd: int = 3) -> str:
    if d.get("ci_low") is None or d.get("ci_high") is None:
        return "–"
    return f"{signed(d['ci_low'], nd)} to {signed(d['ci_high'], nd)}"


def pct(x: float | None, nd: int = 1) -> str:
    return "–" if x is None else f"{x:.{nd}%}".replace("-", "−")


def table(headers: list[str], rows: list[list[Any]], cls: str = "") -> Raw:
    th = "".join(f"<th scope='col'>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{num(c)}</td>" for c in r) + "</tr>" for r in rows)
    return Raw(
        f"<div class='table-wrap' tabindex='0'><table class='{cls}'><thead><tr>{th}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def details(summary: str, body: str) -> Raw:
    return Raw(f"<details><summary>{esc(summary)}</summary>{body}</details>")


def _inline(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)


def md(text: str) -> Raw:
    """Tiny markdown subset: ### headings, - bullets, 4-space code blocks, `code`, **bold**."""
    out: list[str] = []
    in_list = in_code = False
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("    ") and not in_list:
            if not in_code:
                out.append("<pre><code>")
                in_code = True
            out.append(html.escape(line[4:]))
            continue
        if in_code:
            out.append("</code></pre>")
            in_code = False
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(line[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if line.startswith("### "):
            out.append(f"<h3>{_inline(line[4:])}</h3>")
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
    if in_list:
        out.append("</ul>")
    if in_code:
        out.append("</code></pre>")
    return Raw("\n".join(out).replace("<pre><code>\n", "<pre><code>"))
