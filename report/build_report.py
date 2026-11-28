"""Builds PhotoRevive_Project_Report.html; print it to PDF with headless Chrome.

Numbers come from ReviveAl/docs/REPORT.md (rounded in the text).
Older versions: long_version/ (22 pages) and six_page_v1/ (first short version with code).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#555555", "#e2e2e2"

# ---------------------------------------------------------------- charts
PSNR = [  # method, random defect mix, all four defects
    ("Damaged", 21.33, 18.74),
    ("Pix2Pix", 24.11, 22.50),
    ("BM3D+Telea", 23.29, 20.89),
    ("DIP", 20.04, 18.06),
    ("Local only", 19.47, 18.10),
    ("Full model", 19.94, 19.00),
    ("No fusion", 19.70, 18.45),
]


def bar_chart():
    W, H = 660, 280
    left, right, top, bottom = 46, 10, 34, 40
    pw, ph = W - left - right, H - top - bottom
    y = lambda v: top + ph * (1 - v / 25.0)
    g = pw / len(PSNR)
    bw = 22
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="PSNR per method">']
    for t in range(0, 26, 5):
        s.append(f'<line x1="{left}" x2="{W-right}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}"/>')
        s.append(f'<text x="{left-8}" y="{y(t)+4:.1f}" text-anchor="end" font-size="11" fill="{INK2}">{t}</text>')
    s.append(f'<text x="12" y="{top+ph/2}" transform="rotate(-90 12 {top+ph/2})" text-anchor="middle" '
             f'font-size="11" fill="{INK2}">PSNR (dB)</text>')
    for i, (name, a, b) in enumerate(PSNR):
        cx = left + g * i + g / 2
        for v, col, dx in ((a, BLUE, -bw - 1), (b, ORANGE, 1)):
            x0, y0, r = cx + dx, y(v), 4
            s.append(f'<path d="M{x0:.1f},{y(0):.1f} V{y0 + r:.1f} Q{x0:.1f},{y0:.1f} {x0 + r:.1f},{y0:.1f} '
                     f'H{x0 + bw - r:.1f} Q{x0 + bw:.1f},{y0:.1f} {x0 + bw:.1f},{y0 + r:.1f} V{y(0):.1f} Z" fill="{col}"/>')
        s.append(f'<text x="{cx:.1f}" y="{H-bottom+17}" text-anchor="middle" font-size="11" fill="{INK}">{name}</text>')
    s.append(f'<line x1="{left}" x2="{W-right}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="{INK2}"/>')
    lx = left
    for col, lab in ((BLUE, "Normal test set"), (ORANGE, "Every image has all four defects")):
        s.append(f'<rect x="{lx}" y="10" width="11" height="11" rx="2" fill="{col}"/>')
        s.append(f'<text x="{lx+16}" y="19.5" font-size="11" fill="{INK}">{lab}</text>')
        lx += 150
    s.append("</svg>")
    return "".join(s)


GAP = [(0, 1.27), (3, 0.98), (6, 0.77), (9, 0.73)]


def line_chart():
    W, H = 420, 220
    left, right, top, bottom = 46, 20, 16, 42
    pw, ph = W - left - right, H - top - bottom
    x = lambda e: left + pw * e / 9
    y = lambda v: top + ph * (1 - v / 1.4)
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Latent gap during VAE1 training">']
    for t in (0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4):
        s.append(f'<line x1="{left}" x2="{W-right}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}"/>')
        s.append(f'<text x="{left-8}" y="{y(t)+4:.1f}" text-anchor="end" font-size="11" fill="{INK2}">{t:.1f}</text>')
    for e in range(10):
        s.append(f'<text x="{x(e):.1f}" y="{H-bottom+16}" text-anchor="middle" font-size="11" fill="{INK2}">{e}</text>')
    s.append(f'<text x="{left+pw/2}" y="{H-6}" text-anchor="middle" font-size="11" fill="{INK2}">training epoch</text>')
    s.append(f'<text x="12" y="{top+ph/2}" transform="rotate(-90 12 {top+ph/2})" text-anchor="middle" '
             f'font-size="11" fill="{INK2}">gap between domains</text>')
    s.append(f'<line x1="{left}" x2="{W-right}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="{INK2}"/>')
    pts = " ".join(f"{x(e):.1f},{y(v):.1f}" for e, v in GAP)
    s.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="2"/>')
    for e, v in GAP:
        s.append(f'<circle cx="{x(e):.1f}" cy="{y(v):.1f}" r="4.5" fill="{BLUE}" stroke="#fff" stroke-width="2"/>')
        lx, anchor = (x(e) + 9, "start") if e == 0 else (x(e), "middle")
        s.append(f'<text x="{lx:.1f}" y="{y(v)-10:.1f}" text-anchor="{anchor}" font-size="11" fill="{INK}">{v:.2f}</text>')
    s.append("</svg>")
    return "".join(s)


def pipeline():
    """Simple left-to-right pipeline with as little text as possible."""
    def photo(x, y, faded):
        fill = "#e9dcc3" if faded else "#dceaf8"
        hill = "#b59b72" if faded else "#5f9be0"
        out = [f'<rect x="{x}" y="{y}" width="74" height="58" rx="4" fill="{fill}" stroke="#5b6573" stroke-width="1.5"/>',
               f'<circle cx="{x+54}" cy="{y+16}" r="7" fill="{"#d9c08f" if faded else "#f5c242"}"/>',
               f'<path d="M{x+4},{y+54} L{x+26},{y+28} L{x+42},{y+44} L{x+52},{y+34} L{x+70},{y+54} Z" fill="{hill}"/>']
        if faded:
            out += [f'<path d="M{x+10},{y+6} q14,20 8,48" stroke="#fff" stroke-width="2" fill="none"/>',
                    f'<path d="M{x+46},{y+40} l20,12" stroke="#fff" stroke-width="1.6"/>']
        return "".join(out)

    def box(x, y, w, label, fill):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="50" rx="10" fill="{fill}" stroke="#5b6573" stroke-width="1.3"/>'
                f'<text x="{x+w/2}" y="{y+30}" text-anchor="middle" font-size="14" fill="{INK}">{label}</text>')

    arrow = lambda x1, y1, x2, y2: (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#4a5568" '
                                     f'stroke-width="1.8" marker-end="url(#pa)"/>')
    s = ['<svg viewBox="0 0 760 175" width="100%" role="img" aria-label="Restoration pipeline">',
         '<defs><marker id="pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         '<path d="M0,0 L10,5 L0,10 z" fill="#4a5568"/></marker></defs>']
    s.append(photo(8, 92, True))
    s.append(f'<text x="45" y="168" text-anchor="middle" font-size="13" fill="{INK2}">old photo</text>')
    s.append(box(120, 96, 110, "Encode", "#dceaf8"))
    s.append(box(275, 96, 150, "Fix in latent space", "#dceaf8"))
    s.append(box(470, 96, 110, "Decode", "#dceaf8"))
    s.append(box(275, 10, 150, "Find scratches", "#fde6d7"))
    s.append(photo(676, 92, False))
    s.append(f'<text x="713" y="168" text-anchor="middle" font-size="13" fill="{INK2}">restored</text>')
    s += [arrow(84, 121, 118, 121), arrow(230, 121, 273, 121), arrow(425, 121, 468, 121), arrow(580, 121, 674, 121),
          f'<path d="M45,90 V35 H271" stroke="#4a5568" stroke-width="1.8" fill="none" marker-end="url(#pa)"/>',
          arrow(350, 60, 350, 94)]
    s.append(f'<text x="358" y="82" font-size="12" fill="{INK2}">mask</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------- sub-pipeline diagrams
STYLE = {  # fill, stroke, dash, radius
    "net": ("#dceaf8", "#2f6fb5", "", 9),
    "train": ("#cfe2fb", "#1d5fb0", "", 9),
    "frozen": ("#eef0f3", "#8a94a3", "5 3", 9),
    "data": ("#ffffff", "#5b6573", "", 4),
    "mask": ("#fff3e0", "#d9773a", "", 4),
    "loss": ("#fde6d7", "#d9773a", "", 15),
}


def node(x, y, w, h, label, sub="", kind="net", size=13):
    fill, stroke, dash, r = STYLE[kind]
    r = min(r, h / 2)
    lines = label.split("\n")
    lh = size + 2
    total = lh * len(lines) + (12 if sub else 0)
    ty = y + h / 2 - total / 2 + size - 2
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" '
           f'stroke-width="{1.8 if kind == "train" else 1.3}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"]
    for i, t in enumerate(lines):
        out.append(f'<text x="{x+w/2}" y="{ty + i*lh:.1f}" text-anchor="middle" font-size="{size}" fill="{INK}">{t}</text>')
    if sub:
        out.append(f'<text x="{x+w/2}" y="{ty + len(lines)*lh - 1:.1f}" text-anchor="middle" font-size="10.5" '
                   f'fill="{INK2}" font-style="italic">{sub}</text>')
    return "".join(out)


def edge(d, dashed=False):
    if isinstance(d, tuple):
        d = f"M{d[0]},{d[1]} L{d[2]},{d[3]}"
    return (f'<path d="{d}" fill="none" stroke="#4a5568" stroke-width="1.6" marker-end="url(#ah)"'
            + (' stroke-dasharray="5 3"' if dashed else "") + "/>")


def note(x, y, t, anchor="middle", size=11):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{INK2}">{t}</text>'


def photo(x, y, kind):
    """Small picture icon. kind: clean, damaged, old."""
    fill, hill, sun = {"clean": ("#dceaf8", "#5f9be0", "#f5c242"),
                       "damaged": ("#dde6ee", "#7c9cc0", "#e8cf8e"),
                       "old": ("#e9dcc3", "#b59b72", "#d9c08f")}[kind]
    out = [f'<rect x="{x}" y="{y}" width="74" height="58" rx="4" fill="{fill}" stroke="#5b6573" stroke-width="1.5"/>',
           f'<circle cx="{x+54}" cy="{y+16}" r="7" fill="{sun}"/>',
           f'<path d="M{x+4},{y+54} L{x+26},{y+28} L{x+42},{y+44} L{x+52},{y+34} L{x+70},{y+54} Z" fill="{hill}"/>']
    if kind != "clean":
        out += [f'<path d="M{x+10},{y+6} q14,20 8,48" stroke="#fff" stroke-width="2" fill="none"/>',
                f'<path d="M{x+46},{y+40} l20,12" stroke="#fff" stroke-width="1.6"/>',
                f'<circle cx="{x+30}" cy="{y+14}" r="5" fill="#f4efe4" stroke="#c9b48a" stroke-width="0.8"/>']
    return "".join(out)


def svg(w, h, body, label):
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{label}">'
            '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#4a5568"/></marker></defs>' + "".join(body) + "</svg>")


def legend():
    items = [("net", "network"), ("train", "being trained"), ("frozen", "frozen"), ("data", "data"),
             ("mask", "mask"), ("loss", "loss")]
    b, x = [], 10
    for k, t in items:
        b.append(node(x, 4, 26, 16, "", kind=k))
        b.append(note(x + 32, 16, t, "start", 11))
        x += 40 + len(t) * 6.2
    return svg(x, 24, b, "Legend")


def degrade_diagram():
    b = [photo(10, 25, "clean"), note(47, 98, "clean photo")]
    for i, t in enumerate(["Scratches\n+ dust", "Holes", "Film grain", "Blur"]):
        x = 115 + i * 130
        b.append(node(x, 29, 105, 50, t, kind="net"))
        b.append(edge((x - 26 if i == 0 else x - 25, 54, x - 2, 54)))
    b += [edge((620, 54, 674, 54)), photo(676, 25, "damaged"), note(713, 98, "damaged photo")]
    b += [node(190, 118, 130, 38, "Defect mask", kind="mask"),
          edge((167, 79, 230, 116), True), edge((297, 79, 280, 116), True),
          note(332, 142, "used to train the scratch detector", "start")]
    return svg(760, 165, b, "How we damage photos")


def vae_diagram():
    b = [photo(10, 60, "damaged"), note(47, 134, "input"),
         node(110, 64, 100, 50, "Encoder"),
         node(250, 46, 56, 32, "&#956;", kind="data", size=15), node(250, 100, 56, 32, "&#963;", kind="data", size=15),
         edge((210, 84, 248, 64)), edge((210, 94, 248, 114)),
         f'<circle cx="360" cy="89" r="24" fill="#fff" stroke="#5b6573" stroke-width="1.3"/>',
         f'<text x="360" y="95" text-anchor="middle" font-size="16" font-style="italic" fill="{INK}">z</text>',
         note(360, 130, "random sample"),
         edge((306, 64, 338, 80)), edge((306, 116, 338, 98)),
         node(420, 64, 100, 50, "Decoder"), edge((384, 89, 418, 89)),
         photo(560, 60, "clean"), note(597, 134, "output"), edge((520, 89, 558, 89)),
         node(662, 64, 92, 50, "Discrim-\ninator", size=12), edge((634, 89, 660, 89)),
         node(318, 2, 84, 26, "KL loss", kind="loss", size=12), edge((360, 65, 360, 30), True),
         node(662, 140, 92, 28, "real or fake?", kind="loss", size=11.5), edge((708, 114, 708, 138), True),
         edge("M22,118 V172 H572 V120", True), note(322, 188, "reconstruction loss: output vs input")]
    return svg(760, 196, b, "How a VAE works")


def align_diagram():
    b = [photo(10, 6, "old"), note(47, 78, "real"), photo(10, 104, "damaged"), note(47, 176, "synthetic"),
         node(140, 60, 120, 56, "Shared\nencoder"), edge((84, 36, 138, 78)), edge((84, 132, 138, 100)),
         node(310, 60, 100, 56, "Latent\ncodes", kind="data"), edge((260, 88, 308, 88)),
         node(460, 60, 120, 56, "Latent\ndiscriminator", size=12.5), edge((410, 88, 458, 88)),
         node(620, 71, 125, 34, "real or synthetic?", kind="loss", size=12), edge((580, 88, 618, 88)),
         edge("M520,116 V160 H200 V118", True), note(360, 176, "encoder is trained to fool it")]
    return svg(760, 184, b, "Latent alignment in Stage I")


def mapping_diagram():
    b = [node(10, 82, 82, 46, "Damaged\ncode", kind="data", size=12.5),
         node(120, 82, 92, 46, "Res blocks"), edge((92, 105, 118, 105)),
         node(250, 18, 125, 50, "Local\nresiduals", "grain, blur", size=12.5),
         node(250, 142, 115, 50, "Global\nattention", "scratches, holes", size=12.5),
         node(395, 144, 100, 46, "Global\nresiduals", size=12.5),
         edge("M212,105 H230 V43 H248"), edge("M212,105 H230 V167 H248"), edge((365, 167, 393, 167)),
         node(530, 82, 92, 46, "Mask\nfusion", kind="mask", size=12.5),
         edge("M375,43 H576 V80"), edge("M495,167 H560 V130"),
         node(250, 224, 115, 30, "scratch mask", kind="mask", size=12), edge((307, 224, 307, 194)),
         edge("M365,239 H592 V130"),
         node(660, 82, 90, 46, "Clean\ncode", kind="data", size=12.5), edge((622, 105, 658, 105))]
    return svg(760, 262, b, "Inside the mapping network")


def stage2_diagram():
    b = [photo(10, 16, "damaged"), note(47, 88, "damaged"),
         node(110, 20, 110, 50, "Encoder", "frozen", kind="frozen"), edge((84, 45, 108, 45)),
         node(260, 20, 110, 50, "Mapping T", "trained", kind="train"), edge((220, 45, 258, 45)),
         node(410, 20, 110, 50, "Decoder", "frozen", kind="frozen"), edge((370, 45, 408, 45)),
         photo(560, 16, "clean"), note(597, 88, "output"), edge((520, 45, 558, 45)),
         node(662, 12, 92, 28, "GAN loss", kind="loss", size=12), node(662, 52, 92, 28, "feature loss", kind="loss", size=12),
         edge((634, 38, 660, 27), True), edge((634, 52, 660, 64), True),
         photo(10, 146, "clean"), note(47, 218, "clean pair"),
         node(110, 150, 110, 50, "Clean encoder", "frozen", kind="frozen", size=12.5), edge((84, 175, 108, 175)),
         node(260, 150, 110, 50, "Target code", kind="data"), edge((220, 175, 258, 175)),
         node(265, 96, 100, 28, "code loss", kind="loss", size=12),
         edge((315, 70, 315, 94), True), edge((315, 150, 315, 126), True)]
    return svg(760, 226, b, "Stage II training")


def detector_diagram():
    b = [photo(10, 18, "damaged"), node(120, 22, 100, 50, "U-Net"), edge((84, 47, 118, 47)),
         node(260, 22, 110, 50, "Predicted\nmask", kind="mask", size=12.5), edge((220, 47, 258, 47)),
         node(410, 32, 100, 30, "focal loss", kind="loss", size=12), edge((370, 47, 408, 47), True),
         node(550, 22, 110, 50, "True mask", "from damage script", kind="mask", size=12.5), edge((548, 47, 512, 47), True)]
    return svg(670, 92, b, "Scratch detector training")


def app_diagram():
    steps = [("Upload\nphoto", "data"), ("Find\nscratches", "net"), ("Fix mask\nwith brush", "mask"),
             ("Restore\n(VAE + T)", "net"), ("Touch-ups", "data"), ("Before / after\nslider", "data")]
    b = []
    for i, (t, k) in enumerate(steps):
        x = 6 + i * 128
        b.append(node(x, 8, 104, 50, t, kind=k, size=12.5))
        if i:
            b.append(edge((x - 24, 33, x - 2, 33)))
    return svg(760, 66, b, "Inference in the web app")



# ---------------------------------------------------------------- result images (added only if the files exist)
EXAMPLES = [  # file in figures/, caption, sentence for the text
    ("synthetic_comparison.png",
     "Example results on the test set. Columns from left: damaged input, Pix2Pix, BM3D + inpainting, Deep Image "
     "Prior, our model with the local branch only, our full model, our model without mask fusion, and the clean photo."),
    ("real_standin_comparison.png",
     "Example results on the stand-in &ldquo;real&rdquo; photos, same column order (there is no clean photo for these)."),
    ("real_photo_before_after.png",
     "One real damaged photo before and after restoring it in our web app with the full model."),
]


def examples(first_no):
    out, n = [], first_no
    for name, cap in EXAMPLES:
        if (HERE / "figures" / name).exists():
            out.append(f'<figure><img src="figures/{name}" alt="" style="width:100%">'
                       f'<figcaption>Figure {n}. {cap}</figcaption></figure>')
            n += 1
    if not out:
        return ""
    return ("<p>The figures below show some of the actual outputs, so the numbers above can be compared with what the "
            "photos look like.</p>" + "".join(out))


# ---------------------------------------------------------------- document
HTML = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>PhotoRevive: Project Report</title>
<style>
@page {{ size: A4; margin: 15mm 17mm 15mm 17mm;
  @bottom-center {{ content: counter(page); font-family: 'Liberation Serif', serif; font-size: 9.5pt; color: #555; }} }}
@page :first {{ @bottom-center {{ content: none; }} }}
html {{ font-family: 'Liberation Serif', 'Times New Roman', serif; font-size: 11pt; color: #191919; line-height: 1.38; }}
body {{ margin: 0; }}
h1, h2 {{ font-family: 'Liberation Sans', sans-serif; color: #111; }}
h2 {{ font-size: 13.5pt; margin: 14pt 0 5pt; break-after: avoid; }}
p {{ margin: 0 0 7pt; text-align: justify; hyphens: auto; }}
ul {{ margin: 0 0 7pt; padding-left: 18pt; }}
li {{ margin-bottom: 2pt; }}
table {{ break-inside: avoid; border-collapse: collapse; width: 100%; margin: 4pt 0 6pt; font-size: 10pt; }}
tr {{ break-inside: avoid; }}
th, td {{ border-bottom: 0.5pt solid #bbb; padding: 3pt 6pt; text-align: left; }}
thead th {{ border-top: 1.1pt solid #333; border-bottom: 0.9pt solid #333; font-family: 'Liberation Sans', sans-serif; font-size: 9.5pt; }}
tbody tr:last-child td {{ border-bottom: 1.1pt solid #333; }}
td.n, th.n {{ text-align: right; }}
tr.best td {{ font-weight: bold; }}
.tcap {{ font-size: 10pt; margin: 8pt 0 1pt; font-weight: bold; font-family: 'Liberation Sans', sans-serif; break-after: avoid; }}
figure {{ margin: 8pt 0 10pt; break-inside: avoid; text-align: center; }}
figure img {{ max-width: 100%; }}
figcaption {{ font-size: 9.5pt; color: #333; margin-top: 3pt; }}
ol.refs {{ font-size: 8.5pt; line-height: 1.25; padding-left: 16pt; margin: 0; }}
ol.refs li {{ margin-bottom: 0; }}

.title-page {{ height: 255mm; display: flex; flex-direction: column; justify-content: space-between; text-align: center; break-after: page; }}
.title-page .course {{ font-family: 'Liberation Sans', sans-serif; font-size: 12pt; color: #333; margin-top: 20mm; }}
.title-page h1 {{ font-size: 24pt; line-height: 1.2; margin: 14mm 0 4mm; }}
.title-page .sub {{ font-size: 14pt; color: #333; }}
.members {{ width: 65%; margin: 0 auto; font-size: 12pt; }}
.members th, .members td {{ padding: 5pt 8pt; }}
.title-page p {{ text-align: center; }}
</style></head><body>

<div class="title-page">
  <div>
    <div class="course">GENERATIVE AI &middot; COURSE PROJECT</div>
    <h1>PhotoRevive</h1>
    <div class="sub">Restoring old, damaged photos with generative models</div>
    <p style="margin-top:9mm;font-family:'Liberation Sans',sans-serif">Final Project Report</p>
  </div>
  <div>
    <p style="font-family:'Liberation Sans',sans-serif;font-weight:bold;margin-bottom:4pt">Group Members</p>
    <table class="members">
      <thead><tr><th>Name</th><th>Roll Number</th></tr></thead>
      <tbody>
        <tr><td>Ali Mobin</td><td>23K-0622</td></tr>
        <tr><td>Usman Ahmed</td><td>23K-0820</td></tr>
        <tr><td>Asfand Ahmed</td><td>23K-0698</td></tr>
      </tbody>
    </table>
  </div>
  <div>
    <p style="font-size:10.5pt;color:#444">Based on the paper &ldquo;Bringing Old Photos Back to Life&rdquo; by Wan et al. (CVPR 2020)</p>
    <p>November 2026</p>
  </div>
</div>

<h2 style="margin-top:0">Abstract</h2>
<p>We rebuilt the old photo restoration system of &ldquo;Bringing Old Photos Back to Life&rdquo; (Wan et al.)
ourselves in PyTorch. It fixes a photo inside the latent space of a VAE rather than on the pixels. We trained it on
images we damaged ourselves, compared it with simpler methods such as Pix2Pix, and built a web app to use it. Some
parts worked as the paper says, but with our short training plain Pix2Pix still gave the best scores, mainly because
of one weak part of our model explained in the results.</p>

<h2>1. Introduction</h2>
<p>Most families have old photos that are scratched, faded or blurry, and fixing them by hand takes a lot of time.
The hard part of doing it automatically is training data: for real old photos the clean version does not exist. The
usual workaround is to add fake scratches and noise to clean photos, but fake damage never looks exactly like real
damage, so a model trained this way can do well on a test set and still fail on a real photo from an album.</p>
<p>The paper we followed puts real old photos and fake damaged photos through the same encoder and forces them into
the same latent space, then learns to repair photos in that space. Since real and fake photos look alike there, the
hope is that what the model learns on fake damage also works on real damage.</p>

<h2>2. Dataset Description</h2>
<p>We used two public datasets. For training we took 5,000 random images from PASCAL VOC 2012 (4,500 for training and
500 for checking progress). For testing we used the 100 validation images from DIV2K, which are clean, high quality
photos. All images were cropped to 256&times;256.</p>
<figure>{degrade_diagram()}<figcaption>Figure 1. How we turn a clean photo into a damaged training photo.</figcaption></figure>
<p>None of these photos are old, so a script adds the damage (Figure 1): random scratches and dust, holes filled with
a paper texture, film grain and blur. It also saves a mask of the scratches and holes for training the scratch
detector. Training photos get new random damage each time they are loaded; the test photos were damaged once and
saved so every method sees the same images. A second, harder test copy has all four kinds of damage on every photo.
We could not collect real old photos, so the &ldquo;real&rdquo; training set is a stand-in of 750 DIV2K images with
effects the training data never has (sepia tint, fading, dark corners). It is still fake, which we keep in mind
below.</p>

<h2>3. Methodology</h2>
<figure>{pipeline()}<figcaption>Figure 2. How a photo is restored, in short.</figcaption></figure>
<p>In short (Figure 2), an encoder turns the photo into a compact code, a mapping network changes it into the code
of a clean photo, and a decoder turns it back into an image, while a separate network gives the mapping network a
mask of the scratches. Figure 3 shows the full model.</p>
<figure style="width:90%;margin-left:auto;margin-right:auto"><img src="figures/architecture.jpg" alt="Architecture of the triplet domain translation network">
<figcaption>Figure 3. Full architecture of our model. Stage I trains the two VAEs; Stage II freezes them and trains
only the mapping network.</figcaption></figure>

<p><b>The generative part: a VAE.</b> Both stages are built on variational autoencoders (Figure 4). The encoder gives
a mean and a spread, the code is a random sample from that range, and the decoder rebuilds the photo from it. Three
losses train it: reconstruction, a KL loss that keeps the codes close to a normal distribution, and a discriminator
that keeps the output from going blurry. Similar photos therefore get similar codes, which the next step needs.</p>
<div style="width:80%;margin:6pt auto 0">{legend()}</div>
<figure>{vae_diagram()}<figcaption>Figure 4. How one VAE learns. The same colours are used in Figures 4 to 9.</figcaption></figure>

<p><b>Stage I: putting real and fake photos in one space.</b> The first VAE takes real and fake damaged photos through
one shared encoder (Figure 5). A latent discriminator tries to tell which kind each code came from, and the encoder
is trained to fool it, so real and fake photos with similar damage end up in the same place. The second VAE is
trained only on clean photos.</p>
<figure>{align_diagram()}<figcaption>Figure 5. Stage I: the latent discriminator pulls real and synthetic photos
together.</figcaption></figure>

<p><b>Stage II: the mapping network.</b> Both VAEs are frozen and only the mapping network T is trained, turning a
damaged code into a clean one (Figure 6). Its local branch (residual blocks) fixes grain and blur from nearby pixels.
Under scratches and holes the content is gone, so the global branch uses attention to copy from undamaged parts of
the photo, with the scratch mask blocking damaged areas. The mask also mixes the branches: global inside a scratch,
local everywhere else.</p>
<figure style="width:92%;margin-left:auto;margin-right:auto">{mapping_diagram()}<figcaption>Figure 6. Inside the
mapping network.</figcaption></figure>
<p>To train T (Figure 7), the clean version of each photo goes through the clean encoder to give the target code. A
code loss compares the two codes, and a GAN loss and feature loss on the decoded image keep it sharp.</p>
<figure>{stage2_diagram()}<figcaption>Figure 7. Stage II training. Only the mapping network is updated.</figcaption></figure>

<p>We compared against Pix2Pix (the same job on pixels), Deep Image Prior, and BM3D denoising plus OpenCV
inpainting, and two cut-down versions of our model: without the global branch, and averaging the branches instead of
using the mask. We scored with PSNR and SSIM (closeness to the clean photo) and LPIPS (closer to human judgement).</p>

<h2>4. Implementation</h2>
<p>Everything was written in Python with PyTorch and trained on one shared GPU (NVIDIA RTX 4000 Ada), which limited
how long we could train.</p>
<p class="tcap">Table 1. Main training settings</p>
<table>
<thead><tr><th>Setting</th><th>Value</th></tr></thead>
<tbody>
<tr><td>Image size</td><td>256 &times; 256</td></tr>
<tr><td>Batch size</td><td>8</td></tr>
<tr><td>Optimizer</td><td>Adam, learning rate 0.0002</td></tr>
<tr><td>Epochs</td><td>Pix2Pix 20, each VAE 10, mapping network 5, scratch detector 6</td></tr>
<tr><td>Loss weights</td><td>same as the paper</td></tr>
</tbody></table>
<p>The paper trains for more than 100 epochs, so our training was much shorter. The scratch detector is a U-Net
(Figure 8) trained against the masks from the damage script. Scratches cover a tiny part of each photo, so we used
focal loss to give the rare scratch pixels more weight. The global branch uses PyTorch&rsquo;s built-in attention with
damaged areas masked out, checked by a test against the paper&rsquo;s formula.</p>
<figure style="width:85%;margin-left:auto;margin-right:auto">{detector_diagram()}<figcaption>Figure 8. Training the
scratch detector.</figcaption></figure>
<p>We also built a Streamlit web app (Figures 9 and 10). You upload a photo, the app finds the scratches, you can
correct the mask with a brush, and the photo goes through the encoder, T and the decoder, followed by optional
touch-ups and a before/after slider. The sidebar picks the preset, the engine (our latent model or classical
baselines) and the strength. Only the inference path (blue arrows in Figure 3) runs here, and it also works on a CPU.</p>
<figure>{app_diagram()}<figcaption>Figure 9. Inference in the web app.</figcaption></figure>
<figure><img src="figures/app_ui.png" alt="Screenshot of the PhotoRevive web app" style="width:82%">
<figcaption>Figure 10. The PhotoRevive web app: restoration settings on the left, upload, crop, mask editor and
restore button on the right.</figcaption></figure>

<h2>5. Results</h2>
<p>Table 2 and Figure 11 show the main results. Pix2Pix came out on top. Our model actually has a lower PSNR than the
damaged photo itself, although its LPIPS is better, so its outputs look closer to the clean photo even though the pixel
values are further off. Adding the global branch helped, by about half a dB on the normal test set and almost 1 dB on
the harder one, so it does its job on scratches and holes.</p>
<p class="tcap">Table 2. Results on the 100 test photos (higher PSNR and SSIM is better, lower LPIPS is better)</p>
<table>
<thead><tr><th>Method</th><th class="n">PSNR (dB)</th><th class="n">SSIM</th><th class="n">LPIPS</th></tr></thead>
<tbody>
<tr><td>Damaged photo, no fixing</td><td class="n">21.3</td><td class="n">0.68</td><td class="n">0.40</td></tr>
<tr class="best"><td>Pix2Pix</td><td class="n">24.1</td><td class="n">0.77</td><td class="n">0.24</td></tr>
<tr><td>BM3D + inpainting</td><td class="n">23.3</td><td class="n">0.70</td><td class="n">0.37</td></tr>
<tr><td>Deep Image Prior</td><td class="n">20.0</td><td class="n">0.59</td><td class="n">0.52</td></tr>
<tr><td>Our model, local branch only</td><td class="n">19.5</td><td class="n">0.62</td><td class="n">0.32</td></tr>
<tr><td>Our model, full</td><td class="n">19.9</td><td class="n">0.63</td><td class="n">0.31</td></tr>
<tr><td>Our model, no mask fusion</td><td class="n">19.7</td><td class="n">0.63</td><td class="n">0.31</td></tr>
</tbody></table>
<figure style="width:80%;margin-left:auto;margin-right:auto">{bar_chart()}<figcaption>Figure 11. PSNR of each method on the normal test set and on the harder set.</figcaption></figure>
<p>To see why our model lost, we passed clean photos through the second VAE unchanged: they came out at only about
22.4 dB, a ceiling already below Pix2Pix, so the under-trained VAE is the main problem. Ten more epochs with a smaller
KL weight raised it to 24.4 dB, but we had no time to retrain the full model on it.</p>
<figure style="width:42%;margin-left:auto;margin-right:auto">{line_chart()}<figcaption>Figure 12. Gap between real and
fake photos in the latent space while training the first VAE.</figcaption></figure>
<p>The latent discriminator worked: the gap between real and fake photo codes fell from 1.27 to 0.73 (Figure 12). The scratch detector found about 70% of the scratch pixels. On the
stand-in &ldquo;real&rdquo; photos, our model removed the sepia tint and fading even though it never saw them during
training, while Pix2Pix left them in. On one real damaged old photo the result was bad: large creases were not
removed and faces got smeared.</p>
<p><b>Real-world photos.</b> We also restored our own real phone photos in the app (Figure 13). The input is
1086&times;1448, processed at 384&times;512 on a CPU in 0.2 s with the classical scratch and dust engine. Noise and
the colour cast are reduced, but fine detail is softened and the carpet and wood get a slightly painted look.</p>
<figure><img src="figures/real_world_result.png" alt="Real photo before, during and after restoration" style="width:68%">
<figcaption>Figure 13. A real-world photo restored in the web app. Left: original. Middle: comparison slider
(before on the left, after on the right). Right: restored result.</figcaption></figure>

{examples(14)}

<h2>6. Observations and Conclusion</h2>
<p>We got the whole system working end to end, and two of the paper&rsquo;s ideas showed up clearly: the latent
discriminator brought real and fake photos closer together, and the global branch helped with scratches and holes.
The paper&rsquo;s main result did not: with our short training, Pix2Pix was better on every score. The biggest lesson
is that the decoder sets the limit; if the clean VAE cannot reconstruct a clean photo, nothing after it can fix that,
and we should have checked it before training the mapping networks. The main limits are the short training, the lack of real old photos, and folds and creases that our damage
script does not create; these are what we would address next, starting with the improved VAE.</p>

<h2 style="margin-top:8pt">References</h2>
<ol class="refs">
<li>Z. Wan et al., &ldquo;Bringing Old Photos Back to Life,&rdquo; CVPR 2020.</li>
<li>P. Isola et al., &ldquo;Image-to-Image Translation with Conditional Adversarial Networks&rdquo; (Pix2Pix), CVPR 2017.</li>
<li>D. P. Kingma and M. Welling, &ldquo;Auto-Encoding Variational Bayes,&rdquo; ICLR 2014.</li>
<li>D. Ulyanov et al., &ldquo;Deep Image Prior,&rdquo; CVPR 2018.</li>
<li>E. Agustsson and R. Timofte, &ldquo;NTIRE 2017 Challenge on Single Image Super-Resolution&rdquo; (DIV2K), CVPRW 2017.</li>
</ol>
</body></html>
"""

(HERE / "PhotoRevive_Project_Report.html").write_text(HTML, encoding="utf-8")
print("written", HERE / "PhotoRevive_Project_Report.html")
