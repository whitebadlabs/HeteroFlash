#!/usr/bin/env python3
"""Generate docs/machines.svg: single-user decode speed per machine and model.

Standard library only. Numbers are the measured points in the README results table
(technical report: GLM results in section 6, the consumer-PC table, DeepSeek-V4-Pro in 6.13).
Per machine and model, three bars: the stock or standard build, the best HeteroFlash setting
with every expert computed, and the best HeteroFlash setting with fewer experts at a small KL.
Log x axis, so 1.1 and 70 tok/s both read. Every bar carries an SVG <title> (hover text when
the SVG is opened directly). Text sizes are estimated; the script asserts that no label
overlaps another label or a bar and that everything stays inside the canvas.
Run from anywhere:  python3 tools/figures/machines.py
"""
import math
import os
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "machines.svg")

W = 920
XL, XR, V0, V1 = 60, 720, 1.0, 100.0          # x pixels and tok/s range (log scale)
BAR_H, BAR_STEP, HEAD_H, GROUP_GAP = 16, 21, 24, 14
TOP = 104
GREY, LIGHT, BLUE = "#9a9a9a", "#7fa7dd", "#0b3d91"
KINDS = [
    (GREY, "stock / standard build"),
    (LIGHT, "HeteroFlash, every expert computed"),
    (BLUE, "HeteroFlash, fewer experts per token"),
]

# (machine and model, [(tok/s for the bar, label, hover) or None] for the three kinds)
GROUPS = [
    ("GLM-5.3-Flash (320B) · 1 DGX Spark + workstation CPU", [
        (27.5, "27.5 tok/s · KL 0.239",
         "Standard 2-bit build (IQ2_XXS experts), all on the Spark. 27.5 tok/s, KL 0.239."),
        (29.4, "29.4 tok/s · KL 0.036",
         "HeteroFlash accurate: 8-bit attention, top-6 on time + picks 7-8 one layer late. 29.4 tok/s, KL 0.036."),
        (44.1, "44.1 tok/s · KL 0.0996",
         "HeteroFlash fast: top-3 on time + 2 late. 44.1 tok/s, KL 0.0996."),
    ]),
    ("DeepSeek-V4-Pro (1.6T) · 2 RTX PRO 6000 GPUs + 256 GB RAM + NVMe", [
        (1.10, "1.10 tok/s · reference",
         "Stock llama.cpp, experts read from the memory-mapped file. 1.10 tok/s; the KL reference."),
        (5.1, "5.1-5.3 tok/s · KL 0",
         "HeteroFlash tiering (GPU cache, pinned RAM tier, O_DIRECT NVMe reads), every expert computed. "
         "5.1-5.3 tok/s (6.0 on a long answer), lossless."),
        (8.8, "8.8 tok/s · KL 0.023",
         "Same tiering + top-3 only when a pick would be read from NVMe. 8.8 tok/s, KL 0.023."),
    ]),
    ("Qwen3-30B-A3B · consumer gaming PC (8 GB GPU, ~12 GB free RAM)", [
        (30.6, "30.6 tok/s · KL 0.035",
         "Stock llama.cpp, experts of 35 of 48 layers in RAM. 30.6 tok/s, KL 0.035 (the 4-bit build vs BF16)."),
        (36.7, "36.7 tok/s · KL 0.035",
         "Per-expert GPU cache, misses on the CPU, every expert computed. 36.7 tok/s, KL 0.035."),
        (70.6, "70.6 tok/s · KL 0.147",
         "Per-expert GPU cache + top-4, not renormalised. 70.6 tok/s, KL 0.147."),
    ]),
    ("gpt-oss-120b · consumer gaming PC (8 GB GPU, ~12 GB free RAM)", [
        (1.78, "1.78 tok/s · reference",
         "Stock llama.cpp, experts streamed from the SSD. 1.78 tok/s; the KL reference."),
        None,
        (3.73, "3.73 tok/s · KL 0.947*",
         "Top-2 of 4 experts, not renormalised. 3.73 tok/s, KL 0.947 against its own stock output."),
    ]),
]


def px(v):
    return XL + math.log10(v / V0) / math.log10(V1 / V0) * (XR - XL)


o, texts, boxes = [], [], []


def text(x, y, s, size=12, fill="#222", anchor="start", bold=False, record=True):
    w = (0.60 if bold else 0.56) * size * len(s)
    x0 = {"start": x, "middle": x - w / 2, "end": x - w}[anchor]
    if record:
        texts.append((x0, y - 0.8 * size, x0 + w, y + 0.25 * size, s))
    wt = ' font-weight="bold"' if bold else ""
    o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{wt}>{escape(s)}</text>')


YB = TOP + len(GROUPS) * (HEAD_H + 3 * BAR_STEP + GROUP_GAP)
H = YB + 82

o.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="Helvetica,Arial,sans-serif">')
o.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
text(XL, 28, "Decode speed for one user, per machine and model", 19, "#111", bold=True)
text(XL, 48, "Bars: tok/s on a log scale. Labels: KL to that machine's reference (0 = identical output).",
     12.5, "#555")

# legend
lx = XL
for color, name in KINDS:
    o.append(f'<rect x="{lx}" y="64" width="14" height="12" fill="{color}"/>')
    text(lx + 20, 75, name, 12, "#333")
    lx += 20 + 0.56 * 12 * len(name) + 26

# grid and axes
for v in (1, 2, 5, 10, 20, 50, 100):
    o.append(f'<line x1="{px(v):.1f}" y1="{TOP}" x2="{px(v):.1f}" y2="{YB}" stroke="#ececec"/>')
    text(px(v), YB + 18, str(v), 12, "#444", "middle", record=False)
o.append(f'<line x1="{XL}" y1="{YB}" x2="{XR}" y2="{YB}" stroke="#333"/>')
o.append(f'<line x1="{XL}" y1="{TOP}" x2="{XL}" y2="{YB}" stroke="#333"/>')

y = TOP
for title, cells in GROUPS:
    text(XL + 6, y + 16, title, 13, "#111", bold=True)
    y += HEAD_H
    for (color, _), cell in zip(KINDS, cells):
        if cell is None:
            text(XL + 6, y + 12.5, "none: no setting with every expert computed is faster than stock", 11.5, "#999")
        else:
            v, label, tip = cell
            x1 = px(v)
            boxes.append((XL, y, x1, y + BAR_H, label))
            o.append(f'<g><title>{escape(tip)}</title><rect x="{XL}" y="{y}" width="{x1 - XL:.1f}" '
                     f'height="{BAR_H}" fill="{color}"/></g>')
            text(x1 + 6, y + 12.5, label, 12, "#222")
        y += BAR_STEP
    y += GROUP_GAP
assert y == YB, (y, YB)

text((XL + XR) / 2, YB + 38, "decode speed (tok/s, one user, log scale, higher is better)", 13, "#222", "middle")
text(XL, YB + 58, "KL references: GLM, a Q8 copy of the BF16 weights; DeepSeek, stock llama.cpp on the same file; "
                  "Qwen, its BF16 weights.", 11, "#666")
text(XL, YB + 73, "*gpt-oss: KL against its own stock output, inflated on raw text; compare only within its group.",
     11, "#666")
o.append("</svg>")


# ---- layout checks ----
def overlap(a, b, pad=1.0):
    return a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad and b[1] < a[3] + pad


bad = []
for i, a in enumerate(texts):
    if a[0] < 2 or a[2] > W - 2 or a[1] < 2 or a[3] > H - 2:
        bad.append(("outside canvas", a[4]))
    for b in texts[i + 1:]:
        if overlap(a, b):
            bad.append(("text/text", a[4], b[4]))
    for bx in boxes:
        if overlap(a, bx, pad=0):
            bad.append(("text/bar", a[4], bx[4]))
assert not bad, bad

svg = "\n".join(o) + "\n"
ET.fromstring(svg)
with open(OUT, "w") as f:
    f.write(svg)
print("wrote", os.path.normpath(OUT))
