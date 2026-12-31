#!/usr/bin/env python3
"""Draw Figure 1 as a vector PDF using ReportLab."""

import argparse
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
FONTS = {
    "r": "Arial.ttf",
    "b": "Arial Bold.ttf",
    "s": "Times New Roman.ttf",
    "i": "Times New Roman Italic.ttf",
    "u": "Arial Unicode.ttf",
}


def draw_workflow(output: Path, font_dir: Path):
    for name, filename in FONTS.items():
        font = font_dir / filename
        if not font.is_file():
            raise FileNotFoundError(f"Missing font {font}. Use --font-dir to specify the font directory.")
        fm.registerFont(TTFont(name, str(font)))

    W, H = (1200, 785)
    scale = 504 / W
    c = canvas.Canvas(str(output), pagesize=(W * scale, H * scale))
    c.setTitle('Complex-layer construction and sequential feature selection')
    c.scale(scale, scale)
    ink = '#172634'
    line = '#33495A'
    soft = '#536575'
    pale = '#F1F5F8'
    rule = '#A9B7C2'
    white = '#FFFFFF'
    blue, orange, green = ('#216BA8', '#C75A14', '#00846C')

    def colors(edge, fill, width):
        if edge:
            c.setStrokeColor(HexColor(edge))
        if fill:
            c.setFillColor(HexColor(fill))
        c.setLineWidth(width)

    def rect(x, y, w, h, edge=None, fill=white, sw=1.6, r=0):
        colors(edge, fill, sw)
        c.roundRect(x, H - y - h, w, h, r, fill=int(bool(fill)), stroke=int(bool(edge)))

    def path(points, edge=line, sw=2, fill=None):
        colors(edge, fill, sw)
        p = c.beginPath()
        for j, (x, y) in enumerate(points):
            (p.lineTo if j else p.moveTo)(x, H - y)
        if fill:
            p.close()
        c.drawPath(p, stroke=int(bool(edge)), fill=int(bool(fill)))

    def arrow(*pts):
        (x1, y1), (x, y) = pts[-2:]
        a = math.atan2(y - y1, x - x1)
        dx, dy = (math.cos(a), math.sin(a))
        path([*pts[:-1], (x - dx * 6, y - dy * 6)])
        head = [
            (x, y),
            (x - 10 * dx + 5 * dy, y - 10 * dy - 5 * dx),
            (x - 10 * dx - 5 * dy, y - 10 * dy + 5 * dx),
        ]
        path(head, None, 0, line)

    def txt(x, y, text, size=22, font='r', col=ink, align='middle'):
        c.setFillColor(HexColor(col))
        c.setFont(font, size)
        fn = {'middle': c.drawCentredString, 'start': c.drawString, 'end': c.drawRightString}[align]
        fn(x, H - y, text)

    def rich(x, y, pieces):
        w = [fm.stringWidth(s, f, sz) for s, f, sz, dy in pieces]
        x -= sum(w) / 2
        for (s, f, sz, dy), length in zip(pieces, w):
            txt(x, y + dy, s, sz, f, align='start')
            x += length

    rect(0, 0, W, H)
    for x, x2, head in [
        (20, 525, '(a)  Complex-layer construction'),
        (565, 1180, '(b)  Sequential feature selection'),
    ]:
        txt(x, 36, head, 26, 'b', align='start')
        path([(x, 52), (x2, 52)], line, 2)
    mid = 292
    for y, h in [(74, 52), (155, 58), (248, 56), (335, 78)]:
        rect(59, y, 466, h, line, pale if y == 248 else white, 1.8, 5)
    txt(mid, 108, 'Standardize features in the training fold', 22)
    rich(mid, 192, [
        ('Calibrate ', 'r', 21, 0), ('C', 'i', 24, 0),
        (' for target width (5 or 25 features)', 'r', 21, 0),
    ])
    rich(mid, 284, [('Fit a neuron at fixed ', 'b', 23, 0), ('C', 'i', 27, 0)])
    txt(mid, 368, 'If features are selected, retain the neuron', 21)
    txt(mid, 395, 'and remove those features from the pool.', 21)
    for y1, y2 in [(126, 154), (213, 247), (304, 334), (413, 444)]:
        arrow((mid, y1), (mid, y2))
    path([(60, 486), (111, 445), (473, 445), (524, 486), (473, 527), (111, 527)], line, 1.9, pale)
    txt(mid, 480, 'No features selected, pool empty,', 21, 'b')
    txt(mid, 506, 'or 31 neurons retained?', 21, 'b')
    arrow((60, 486), (23, 486), (23, 276), (58, 276))
    txt(48, 469, 'No', 20, 'b')
    arrow((mid, 527), (mid, 573))
    txt(mid + 13, 558, 'Yes', 20, 'b', align='start')

    right = 872.5
    txt(565, 93, 'Example with 20 features and 5 selected per neuron', 22, 'b', align='start')
    features = [{2, 5, 9, 14, 18}, {3, 6, 10, 15, 20}, {1, 7, 12, 16, 19}]
    assert all(len(a) == 5 for a in features) and len(set.union(*features)) == 15
    x0 = 704
    step = 24.4

    def cell(x, y, kind, co=None):
        if kind == 'available':
            rect(x - 9, y - 9, 18, 18, '#778A99', white, 1.6, 1.6)
        elif kind == 'removed':
            path([(x - 6, y), (x + 6, y)], '#9EABB5', 2.4)
        else:
            rect(x - 9.5, y - 9.5, 19, 19, None, co, 0, 1.6)

    txt(565, 137, 'Feature index', 18, 'r', soft, 'start')
    for j in range(20):
        txt(x0 + j * step, 137, str(j + 1), 17, 'r', soft)
    used = set()
    labels = ['Initial pool', 'Neuron 1', 'Neuron 2', 'Neuron 3', 'Remaining']
    for k, (lab, col) in enumerate(zip(labels, [ink, blue, orange, green, ink])):
        y = 168 + k * 48
        txt(565, y + 7, lab, 20 if k in (1, 2, 3) else 21, 'b' if k in (1, 2, 3) else 'r', col, 'start')
        if k in (1, 2, 3):
            txt(659, y + 7, 'F', 24, 'i', col, 'start')
            txt(673, y + 11, str(k), 15, 's', col, 'start')
        current = features[k - 1] if 1 <= k <= 3 else set()
        for j in range(1, 21):
            kind = 'removed' if j in used else 'selected' if j in current else 'available'
            cell(x0 + (j - 1) * step, y, kind, col)
        used.update(current)
        if k in (0, 3):
            path([(565, y + 24), (1180, y + 24)], rule, 1)

    cell(578, 408, 'available')
    txt(600, 415, 'Available', 20, align='start')
    for i, col in enumerate((blue, orange, green)):
        rect(735 + i * 15, 400, 12, 16, None, col, 0, 1)
    txt(788, 415, 'Selected now', 20, align='start')
    cell(950, 408, 'removed')
    txt(967, 415, 'Previously removed', 20, align='start')
    path([(565, 436), (1180, 436)], rule, 1.3)
    rich(right, 476, [
        ('Disjoint feature sets    ', 'b', 21, 0),
        ('F', 'i', 31, 0), ('i', 'i', 19, 6), ('  ∩  ', 'u', 25, 0),
        ('F', 'i', 31, 0), ('j', 'i', 19, 6), ('  =  ', 's', 28, 0),
        ('∅', 'u', 28, 0), ('     (', 's', 25, 0), ('i', 'i', 26, 0),
        (' ≠ ', 'u', 23, 0), ('j', 'i', 26, 0), (')', 's', 25, 0),
    ])
    txt(right, 510, 'Only the first neuron has a target width.', 21)
    txt(right, 536, 'Later neurons may select a different number of features.', 21)

    rect(20, 574, 1160, 49, None, '#DFE9EF', 0, 4)
    txt(600, 607, 'Evaluate the fitted layer', 25, 'b')
    for center, head, body, metric in [
        (303, 'Held-out observations',
         'Apply training-fold scaling and combine predictions by voting.',
         'Balanced accuracy, sensitivity and specificity'),
        (897, 'Synthetic feature indices',
         'Compare selected features with the known source groups.',
         'Feature recovery and source coverage'),
    ]:
        arrow((center, 623), (center, 650))
        txt(center, 677, head, 23, 'b')
        txt(center, 708, body, 19)
        arrow((center, 720), (center, 739))
        txt(center, 765, metric, 20, 'b')
    path([(600, 656), (600, 770)], rule, 1.2)
    c.showPage()
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, default=Path("/System/Library/Fonts/Supplemental"))
    parser.add_argument("--output", type=Path, default=ROOT / "paper" / "figures" / "workflow.pdf")
    args = parser.parse_args()
    draw_workflow(args.output, args.font_dir)
