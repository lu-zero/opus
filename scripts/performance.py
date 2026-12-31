#!/usr/bin/env python3
"""Write the performance figure: scripts/performance.py docs/performance.svg

The measurements decode the twelve official Opus test vectors (20,075
packets, 320.635 s of audio) at 48 kHz stereo floating point with
`examples/bench_packets` against libopus 1.6.1-139.  Values are realtime
factors (audio seconds / decode seconds), medians of repeated runs pinned to
one core:

  aarch64 Ampere-1a : numactl --physcpubind=127 --membind=3 \
                        target/release-opt/examples/bench_packets ...
  POWER9 (sol)      : taskset -c 0 ... (profile release-opt, --features power9)
  SpacemiT K1       : taskset -c 0 ... (profile release-opt, RVV)

Update the tables after a new measurement.
"""
import math
import sys

from svg_theme import STYLE

FONT = "ui-sans-serif,system-ui,Segoe UI,Helvetica,Arial,sans-serif"
W, X0, XEND = 720, 244, 696
BAR_H = 15
SIZE = 12

# (platform label, av-opus x realtime, libopus x realtime)
TOTALS = [
    ("aarch64 Ampere-1a", 617.3, 526.2),
    ("POWER9 (VSX)", 294.4, 264.1),
    ("SpacemiT K1 (RVV)", 88.2, 86.8),
]

# (vector, av-opus x realtime, libopus NEON x realtime) on aarch64
VECTORS = [
    ("tv01", 401.8, 348.6),
    ("tv02", 1457.7, 1072.0),
    ("tv03", 1173.6, 900.5),
    ("tv04", 1053.3, 814.0),
    ("tv05", 592.8, 458.1),
    ("tv06", 540.0, 415.3),
    ("tv07", 654.5, 566.4),
    ("tv08", 712.1, 723.1),
    ("tv09", 391.9, 407.8),
    ("tv10", 400.6, 340.8),
    ("tv11", 542.1, 484.2),
    ("tv12", 1417.6, 1086.1),
]

out = []


def text(x, y, s, anchor="start", colour="muted", weight=None, centred=False, size=SIZE):
    w = f' font-weight="{weight}"' if weight else ""
    c = ' dominant-baseline="central"' if centred else ""
    out.append(
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT}" font-size="{size}" '
        f'class="av-{colour}" text-anchor="{anchor}"{c}{w}>{s}</text>'
    )


def fmt(v):
    if v >= 100:
        return f"{v:.0f}x"
    return f"{v:.1f}x"


def fmt_tick(v):
    return f"{v:g}x"


def panel(title, rows, lo, hi, ticks, label_ratio=False):
    global out
    top = len(out) * 0  # noqa: F841 (kept simple)
    y = Panel.y
    text(10, y, title, colour="accent", weight=600, size=13)
    y += 12
    plot_top = y
    row_h = 2 * BAR_H + 4
    group_gap = 10
    group_h = row_h + group_gap
    bottom = plot_top + len(rows) * group_h

    def xpos(v):
        return X0 + math.log10(v / lo) * (XEND - X0) / (math.log10(hi) - math.log10(lo))

    for tick in ticks:
        x = xpos(tick)
        out.append(
            f'<line x1="{x:.2f}" y1="{plot_top}" x2="{x:.2f}" y2="{bottom}" '
            f'class="av-grid" stroke-width="1"/>'
        )
        text(x, bottom + 16, fmt_tick(tick), "middle")

    for n, (label, av, ref) in enumerate(rows):
        gy = plot_top + n * group_h
        ratio = av / ref
        name = label
        if label_ratio:
            name = f"{label} ({ratio:.2f}x)"
        text(X0 - 8, gy + row_h / 2, name, "end", centred=True)

        for k, (val, cls) in enumerate([(av, "green"), (ref, "partial")]):
            by = gy + k * (BAR_H + 4)
            width = xpos(val) - X0
            out.append(
                f'<rect x="{X0}" y="{by}" width="{max(width, 1.0):.2f}" '
                f'height="{BAR_H}" rx="2" class="av-{cls}"/>'
            )
            text(X0 + width + 6, by + BAR_H / 2, fmt(val), centred=True)
    Panel.y = bottom + 34


class Panel:
    y = 0


out.append("")
# Title and legend
text(10, 20, "Opus decode speed: av-opus against libopus", colour="accent", weight=600, size=16)
text(
    10,
    40,
    "Realtime factor (higher is better); 12 official test vectors, 320.6 s audio, "
    "48 kHz stereo float, one pinned core.",
    size=12,
)
legend_y = 58
out.append(f'<rect x="10" y="{legend_y - 6}" width="12" height="12" rx="2" class="av-green"/>')
text(27, legend_y, "av-opus", centred=True)
out.append(f'<rect x="96" y="{legend_y - 6}" width="12" height="12" rx="2" class="av-partial"/>')
text(113, legend_y, "libopus", centred=True)

Panel.y = 84
panel(
    "All 12 vectors, x realtime (median of repeated runs)",
    TOTALS,
    10,
    1000,
    [10, 30, 100, 300, 1000],
    label_ratio=True,
)
panel(
    "Per vector on aarch64 (Ampere-1a), x realtime",
    VECTORS,
    100,
    2000,
    [100, 200, 500, 1000, 2000],
    label_ratio=True,
)

H = Panel.y - 8
svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" class="av-figure" width="1024" '
    f'height="{round(H * 1024 / W)}" viewBox="0 0 {W} {H}" role="img" '
    f'aria-label="Opus decode speed: av-opus against libopus.">\n{STYLE}\n'
    f'<rect width="{W}" height="{H}" fill="none"/>\n' + "\n".join(out[1:]) + "\n</svg>\n"
)
open(sys.argv[1], "w").write(svg)
