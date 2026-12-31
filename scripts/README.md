# Scripts

The figures under `docs/` are generated. Edit the data in the script, then run
it:

```sh
python3 scripts/performance.py docs/performance.svg
```

- `performance.py`: the decode-speed figure in `README.md` (all-12-vectors
  realtime factor on aarch64, POWER9 and K1, and per-vector on aarch64). The
  numbers are measurements with `examples/bench_packets` against libopus
  1.6.1-139; update the `TOTALS` and `VECTORS` tables in the script after a new
  measurement.
- `svg_theme.py`: the light/dark palette shared by the figures, scoped to the
  figure root so the SVG works as an image or inlined in a page.

Only Python 3 is needed.
