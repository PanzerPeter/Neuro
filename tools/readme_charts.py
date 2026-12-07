"""Render the README benchmark tables as images in assets/.

The numbers stay in README.md: this script parses the two benchmark tables there
and draws them, so rerun it after editing a row.

    python tools/readme_charts.py

Needs google-chrome (or chromium) on PATH for the headless screenshot.
"""

import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIDTH = 1400

CSS = """
* { box-sizing: border-box; margin: 0; }
body { background: #0d1117; color: #e6edf3; width: %dpx; padding: 36px 40px 30px;
  font: 15px/1.35 "Inter", "Segoe UI", "Noto Sans", sans-serif; }
h1 { font-size: 26px; font-weight: 700; letter-spacing: -0.01em; }
.sub { color: #8b949e; margin: 8px 0 26px; font-size: 14px; }
table { width: 100%%; border-collapse: separate; border-spacing: 0;
  border: 1px solid #30363d; border-radius: 10px; overflow: hidden; background: #111820; }
th, td { padding: 13px 16px; text-align: left; vertical-align: top;
  border-bottom: 1px solid #21262d; }
tr:last-child td { border-bottom: 0; }
th { font-weight: 600; font-size: 15px; }
th small, td small { display: block; color: #8b949e; font-weight: 400; font-size: 12px; margin-top: 3px; }
td.name { font-weight: 600; width: 26%%; }
td.name code { font: 600 15px "JetBrains Mono", monospace; }
td.name small code { font: 400 12px "JetBrains Mono", monospace; color: #c9d1d9; }
td.v { font-variant-numeric: tabular-nums; font-size: 16px; }
.neuro { background: #2b2118; border-left: 2px solid #f0883e; border-right: 2px solid #f0883e; }
tr:first-child .neuro { border-top: 2px solid #f0883e; }
tr:last-child .neuro { border-bottom: 2px solid #f0883e; }
th.neuro { color: #f0883e; }
.best { color: #3fb950; font-weight: 700; }
.slow small { color: #f85149; }
tr.startup td { color: #8b949e; background: #0d1117; border-top: 1px dashed #30363d; }
tr.startup td.neuro { background: #1f1912; }
.foot { color: #8b949e; font-size: 12.5px; margin-top: 16px; }
""" % WIDTH


def table_after(text: str, header_start: str) -> list[list[str]]:
    """Rows of the markdown table whose header line starts with header_start."""
    lines = text.splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith(header_start))
    rows = []
    for line in lines[i:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return [rows[0]] + rows[2:]


def ms(cell: str) -> float | None:
    m = re.match(r"([\d.]+)\s*ms", cell)
    return float(m.group(1)) if m else None


def inline(md: str) -> str:
    return re.sub(r"`([^`]*)`", r"<code>\1</code>", html.escape(md))


def page(title: str, sub: str, rows: list[list[str]], foot: str) -> str:
    head, body = rows[0], rows[1:]
    cols = head[2:]
    out = [f"<h1>{title}</h1><p class=sub>{sub}</p><table><tr><th></th>"]
    for k, c in enumerate(cols):
        cls = " class=neuro" if k == 0 else ""
        out.append(f"<th{cls}>{inline(c).replace('<code>', '').replace('</code>', '')}</th>")
    out.append("</tr>")
    for r in body:
        if r[0].lower().startswith("start-up"):
            # Fixed cost already taken out of the rows above: shown, never ranked.
            cells = "".join(f"<td class='v{' neuro' if k == 0 else ''}'>{c}</td>" for k, c in enumerate(r[2:]))
            out.append(f"<tr class=startup><td class=name>{inline(r[0])}<small>{inline(r[1])}</small></td>{cells}</tr>")
            continue
        times = [ms(c) for c in r[2:]]
        best = min(t for t in times if t is not None)
        neuro = times[0]
        out.append(f"<tr><td class=name>{inline(r[0])}<small>{inline(r[1])}</small></td>")
        for k, t in enumerate(times):
            cls = ["v"] + (["neuro"] if k == 0 else [])
            if t is None:
                out.append(f"<td class='{' '.join(cls)}'><span style='color:#484f58'>n/a</span></td>")
                continue
            ratio = "" if k == 0 else f"<small>{t / neuro:.1f}&times; Neuro</small>"
            if k and t / neuro >= 2:
                cls.append("slow")
            val = f"<span class=best>{r[2 + k]}</span>" if t == best else r[2 + k]
            out.append(f"<td class='{' '.join(cls)}'>{val}{ratio}</td>")
        out.append("</tr>")
    out.append(f"</table><p class=foot>{foot}</p>")
    return f"<!DOCTYPE html><meta charset=utf-8><style>{CSS}</style>{''.join(out)}"


def shoot(doc: str, out: Path) -> None:
    chrome = shutil.which("google-chrome-stable") or shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        sys.exit("google-chrome or chromium is needed on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "page.html"
        src.write_text(doc)
        shot = Path(tmp) / "shot.png"
        subprocess.run(
            [chrome, "--headless=new", "--hide-scrollbars", "--force-device-scale-factor=2",
             f"--window-size={WIDTH},2000", "--default-background-color=0d1117ff",
             f"--screenshot={shot}", src.as_uri()],
            check=True, capture_output=True,
        )
        # Trim the empty canvas below the page, keeping a margin.
        subprocess.run(["magick", shot, "-trim", "-bordercolor", "#0d1117", "-border", "40x40",
                        "+repage", out], check=True)
    print(f"wrote {out.relative_to(ROOT)}")


def main() -> None:
    text = (ROOT / "README.md").read_text()
    cpu = table_after(text, "| Benchmark | What it stresses | Neuro `-O 3`")
    gpu = table_after(text, "| Benchmark | What it stresses | Neuro `@gpu`")
    shoot(page(
        "Neuro on the CPU against C++, Rust and Python",
        "Wall time, best of five, lower is better. Fastest per row in green. "
        "Every implementation must print the same output before a time is reported.",
        cpu,
        "Core i5-14600K, generic x86-64 target for all compiled languages, -O3 everywhere. "
        "Reproduce: cd benchmarks &amp;&amp; uv run python run.py --levels 3",
    ), ROOT / "assets" / "bench-cpu.png")
    shoot(page(
        "Neuro @gpu kernels against PyTorch and NumPy",
        "Wall time net of start-up, lower is better. Fastest per row in green. "
        "Each side moves the same data between host and device.",
        gpu,
        "RTX 5070. Each row is the whole-program time minus that side's start-up row: process start, "
        "imports, CUDA context and one tiny kernel. Reproduce: cd benchmarks &amp;&amp; uv run python run.py --levels 3",
    ), ROOT / "assets" / "bench-gpu.png")


if __name__ == "__main__":
    main()
