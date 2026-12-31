"""Palette for the generated figures, scoped to the figure so it works inline or as an image.

Light values hold 4.5:1 (text) and 3:1 (marks, bars) on white; dark values the
same on a near-black canvas. The background stays transparent: the embedding
page supplies the canvas."""

STYLE = """<style>
.av-figure {
    --ink: #17181a;
    --muted: #6b6b6b;
    --accent: #2f8f8f;
    --green: #3e8e41;
    --partial: #5f8787;
    --bad: #c95050;
    --warn: #c46a6a;
}
@media (prefers-color-scheme: dark) {
    .av-figure {
        --ink: #e6e6e6;
        --muted: #a8a8a8;
        --accent: #7fd1d1;
        --green: #7fd17f;
        --partial: #afd0d0;
        --bad: #ef7f7f;
        --warn: #e7a0a0;
    }
}
.av-ink { fill: var(--ink); }
.av-muted { fill: var(--muted); }
.av-accent { fill: var(--accent); }
.av-green { fill: var(--green); }
.av-partial { fill: var(--partial); }
.av-bad { fill: var(--bad); }
.av-warn { fill: var(--warn); }
.av-grid { stroke: var(--muted); stroke-opacity: 0.35; }
.av-parity { stroke: var(--accent); stroke-opacity: 0.8; stroke-dasharray: 3 3; }
</style>"""
