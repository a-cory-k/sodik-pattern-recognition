# Debug Viewer — Interactive Pipeline Debugging Tool

An interactive viewer for step-by-step debugging of the railway sign detection pipeline.
Allows inspecting intermediate results at each processing stage, per-side quality metrics
for every GT polygon annotation, and automatically finding the worst-performing frames.

---

## Running

```bash
# Basic viewer (no debug metrics)
uv run sodik -d <dataset> -s <sequence> --viewer

# Debug mode (metrics + stage switching)
uv run sodik -d <dataset> -s <sequence> --viewer --debug

# Annotated frames only
uv run sodik -d <dataset> -s <sequence> --viewer --debug --annotated-only

# Every nth frame
uv run sodik -d <dataset> -s <sequence> --viewer --debug -n 5

# N worst frames by a given pipeline stage
uv run sodik -d <dataset> -s <sequence> --viewer --debug --worst 10 --worst-stage 3
```

---

## CLI Flags

| Flag | Description |
|------|-------------|
| `-d`, `--dataset-root` | Dataset path or alias from `config/settings.json` |
| `-s`, `--sequence` | Sequence name within the dataset |
| `-f`, `--filename` | Process specific file(s), comma-separated |
| `-n`, `--interval` | Every nth frame in the sequence |
| `-a`, `--annotated-only` | Annotated frames only |
| `--viewer` | Open the interactive viewer |
| `--debug` | Enable debug overlay (metrics, stage switching) |
| `--worst N` | Show N worst frames ranked by metric (requires `--debug`) |
| `--worst-stage S` | Stage to rank by: `1`=magnitude `2`=edges `3`=segments `4`=polygons (default: `3`) |
| `-l`, `--list-datasets` | List configured datasets and exit |
| `-ls`, `--list-sequences` | List available sequences and exit |

---

## Keyboard Shortcuts

### Frame Navigation

| Key | Action |
|-----|--------|
| `→` / `d` / `n` / `Space` | Next frame |
| `←` / `a` / `p` | Previous frame |
| `Home` | First frame |
| `End` | Last frame |
| `Esc` | Quit (`q` intentionally does **not** quit) |

### Zoom / Pan

| Input | Action |
|-------|--------|
| Mouse wheel | Zoom in/out (up to 20x), centered on the current pan position |
| `+` / `=` / `-` | Keyboard zoom in/out — use this if trackpad scroll/pinch doesn't reach OpenCV (macOS Cocoa's HighGUI backend doesn't forward the pinch gesture at all, and two-finger scroll isn't always delivered as a wheel event) |
| Left-drag | Pan while zoomed in |
| `z` | Reset zoom and pan |

### Stage Selection (requires `--debug`)

| Key | Stage |
|-----|-------|
| `1` | Original — raw frame with GT polygons |
| `2` | Magnitude — gradient magnitude |
| `3` | Edges — NMS edge mask |
| `4` | Segments — detected Hough segments |
| `5` | Polygons — polygon detection |
| `0` | Raw — original frame with timing overlay |
| `6` | Recognition — sign recognition results |

### Overlay and Plots

| Key | Action |
|-----|--------|
| `o` | Cycle overlay: off → metrics sidebar → HSV visualization (on magnitude stage) |
| `g` / `G` | Open the **plots menu** (see below); navigate with `↑`/`↓`, confirm with Enter |
| `x` | Close any open plot windows (works anytime, not just while the menu is up) |
| `↑` / `↓` | Scroll sidebar |
| `PgUp` / `PgDn` | Fast scroll sidebar |

### Gradient Mode / Score Mode / Normalization Mode

| Key | Action |
|-----|--------|
| `k` | Cycle the gradient estimator: `sobel` → `gaussian_derivative` → `di_zenzo_color`. |
| `m` | Cycle the Hough candidate score: `density` → `contrast` → `combined`. |
| `l` | Cycle magnitude normalization: `global` → `local`. |

These are three **independent** axes (gradient estimation happens first; normalization happens right after, before Canny/Hough even run; scoring happens later, during Hough NMS) — so there are 3 × 2 × 3 = 18 reachable combinations. The current combination is shown in the status bar (`[grad=... norm=... score=...]`).

Each `(norm_mode, score_mode, gradient_mode)` combination is processed once and cached for the rest of the session — the *first* visit to a combination reprocesses all frames from scratch (expect a moment of "queued"/"processing"), but switching back to one you've already fully visited is instant. Switching away before a combination finishes processing discards its partial progress; revisiting it later starts over. Only one combination is ever being processed at a time, by design — running several in parallel would fight over the same numba/prange thread pool. Switching mid-frame briefly blocks the UI (up to the time left on whatever frame was in flight) so the old worker thread's numba call fully exits before a new one starts — numba's threading layer isn't safe to enter from two Python threads at once.

`gradient_mode` (in `processing.py`) controls how the raw gradient (`gx`, `gy`) is estimated — see `internal_documents/report_22_06_2026/chapters/gradient_computation.tex` for the underlying theory:

| Mode | Method | Notes |
|------|--------|-------|
| `sobel` (default) | 3×3 (or `SOBEL_KERNEL_SIZE`) discrete derivative kernel | Compact, fixed support; no continuous scale parameter. |
| `gaussian_derivative` | First derivative of Gaussian, scale `GAUSSIAN_DERIVATIVE_SIGMA` (default 1.5px) | A theoretically cleaner derivative estimate — continuous `sigma` instead of a discrete kernel size. Feeds the exact same `sqrt(gx²+gy²)` / `atan2(gy,gx)` convention as Sobel, so everything downstream (normalization, Canny, Hough) is unaffected by the swap. Uses the derivative-of-Gaussian kernels from `gradient_computation/di_zenzo.py`, but *not* Di Zenzo's own squared-magnitude/double-angle combination formula — see `gradient_computation/di_zenzo.py` if you want the full method instead. |
| `di_zenzo_color` | The real Di Zenzo color structure tensor, over all 3 (BGR) channels, weighted by `DI_ZENZO_COLOR_METRIC` (a diagonal channel-weight matrix — blue up, green down, to de-emphasize grass/foliage clutter which reads mostly through green). Returns a squared ("energy") magnitude and a double-angle (mod π, signless) direction; both are converted back to the same `sqrt`/`atan2` convention as the other modes by reconstructing an equivalent `gx, gy` — see `gradient_computation/di_zenzo.py`. Found-rate on the ArUco test set was slightly lower than `sobel`/`gaussian_derivative` (97.5% vs 99.2%). |

`GRADIENT_MAGNITUDE_NORMALIZATION_PERCENTILE`/`magnitude_normalization_mode` (in `processing.py`) controls how raw gradient magnitude is scaled to `[0,1]`, before Canny thresholds or Hough voting ever see it:

| Mode | Formula | What it measures |
|------|---------|-------------------|
| `global` (default) | `magnitude_raw / percentile(all_pixels, 98)` | One scale factor for the whole frame, based on the 98th percentile of gradient magnitude over every pixel. Doesn't adapt to local illumination — a moderate edge in a shadowed region is judged against the brightest 2% of the *entire* image. |
| `local` | `magnitude_raw / (box_blur(magnitude_raw, window) + eps)` | Each pixel is scaled by a box-filtered local average magnitude around it (`LOCAL_MAGNITUDE_NORM_WINDOW_PX`, default 31px). Roughly illumination-invariant — a moderate edge in a dim region gets boosted relative to its own neighborhood instead of the whole frame. |

`HoughSegmentDetectorConfig.score_mode` controls how a candidate segment window is scored during Hough NMS:

| Mode | Formula | What it measures |
|------|---------|-------------------|
| `density` (default) | `fill_sum / sqrt(length)` | Absolute amount of matching gradient evidence along the segment. Doesn't look at what's around it — a real edge in a cluttered/textured region scores the same as noise of similar density. |
| `contrast` | `fill_sum / (background + eps)` | `background` is `fill_sum` sampled `contrast_rho_offset_bins` off the candidate's own line (same theta, same t-range) — the offset is derived from `rho_epsilon`/`rho_bin_size` so it always lands outside the candidate's own vote-spreading radius. Roughly illumination-invariant, but a single bright pixel over an empty background can score arbitrarily high. |
| `combined` | `max(density_score, contrast_ratio)`, kept if **either** individually clears `score_threshold` | A candidate strong in only one of the two signals still survives; one that's weak in both does not. (An earlier version multiplied the two scores together and checked only the product against the threshold — that let candidates through that were mediocre on both counts, since a product of two sub-threshold numbers can still exceed the threshold.) |

`score_threshold` is calibrated for `density` + `global` by default (the upstream values); switching either mode without re-tuning will generally look too permissive or too strict, since the scales aren't comparable across modes. See `scripts/tune_hough.py --optimize recall` (thread `score_mode`/`magnitude_normalization_mode` through if you tune a non-default combination).

---

## Pipeline Stages

### 1 — Original
Raw frame with GT polygons from annotations.

**Sidebar:** side length for each GT polygon side.

### 2 — Magnitude
Gradient magnitude computed via Sobel operator, normalized to the 98th percentile.

**Overlay (`o`):** HSV visualization — hue = gradient direction, brightness = magnitude.

**Sidebar:**
| Metric | Description |
|--------|-------------|
| `len` | GT side length (px) |
| `mean_mag` | Mean gradient magnitude along the side ∈ [0,1] |

### 3 — Edges
Edge mask — output of NMS (Non-Maximum Suppression) + hysteresis thresholding.

**Sidebar:**
| Metric | Description |
|--------|-------------|
| `len` | Side length (px) |
| `fill` | Fraction of the GT side covered by edge pixels ∈ [0,1] |
| `%` | fill as a percentage |
| `gap` | Largest continuous gap in coverage (px) |
| `ep` | Number of edge pixels within a ±5px band around the side |

### 4 — Segments
Detected Hough segments `[θ, ρ, t0, t1, S]`, colored red→yellow→green by score
percentile. A **"Min segment quality %" slider** on the viewer window (below
the title bar) hides segments below that quality percentile, so the view
isn't dominated by low-quality clutter on busy frames — drag it to 0 to see
every segment again. The bottom-left label shows `segments: shown/total`.

**GT side colors:**
- 🟢 **Green** — a matching Hough segment was found for this side (S > 0)
- 🔴 **Red** — no segment was detected

**Sidebar:**
| Metric | Description |
|--------|-------------|
| `len` | Side length (px) |
| `osf` | Orient side fill — fill weighted by cos(Δθ) ∈ [0,1] |
| `eo` | Edge orientation — mean cos(Δθ) of edges in the band ∈ [0,1] |
| `S` | Score of the best matching Hough segment; `none` (red) = not found |
| `conf` | Combined match confidence ∈ [0,1] (`-` when not found) — see below |

**`conf` — how the "found/not found" call is actually made:**

`conf = angle_score × rho_score × overlap_score × length_score`, each already
in `[0,1]` by construction (a segment that failed one of these outright
wouldn't count as a match at all — see `_best_segment_S` in
`result_viewer.py`):
- **angle_score** = `1 − Δθ/delta_theta` — how close the segment's angle is to the GT side's, relative to the allowed tolerance
- **rho_score** = `1 − Δρ/rho_epsilon` — same, for perpendicular distance
- **overlap_score** = fraction of the GT side's length the segment actually covers
- **length_score** = `min(seg_len, side_len) / max(seg_len, side_len)` — penalizes a segment much longer or shorter than the side itself

It's a **product**, not an average — one weak sub-score drags the whole
thing down even if the others are perfect. This is deliberate: a segment
that's only just inside the rho tolerance (using up most of its "budget")
will show a low `conf` even though it still counts as "found," which is the
right signal — it flags a technically-passing but marginal match, something
a plain green/red dot can't distinguish from a clean one. Low `conf` on a
`found` side is worth a second look; it doesn't necessarily mean anything is
wrong with the pipeline.

### 5 — Polygons
Quadrilateral detection (work in progress).

**Sidebar:**
| Metric | Description |
|--------|-------------|
| `fill` | NMS coverage of the GT side |
| `IoU` | Intersection over Union with GT annotation (threshold 0.3 for TP) |
| Summary | Precision, Recall, F1 |

### 0 — Raw
Original frame with **timing overlay** — per-stage processing time and overall FPS.

### 6 — Recognition
Sign recognition results matched against SVG templates via ZNCC.

---

## Metrics Reference

### Edge Stage Metrics

- **fill** = `covered_length / side_length` — fraction of the GT side covered by NMS edges
- **gap** — largest gap in coverage (large gap = broken edge)
- **ep** — total edge pixels in the ±5px band (can exceed side length in pixels)
- **osf** — fill weighted by `cos(Δθ)` — penalizes edges not parallel to the GT side
- **mean_mag** — mean gradient magnitude along the side axis; if `mean_mag` is high but `fill` is low, NMS filtered out weak edges

### Segment Stage Metrics

- **S(o, p, t1, t2)** — detected segment score: `Σ magnitude[x,y] · w(Δθ, Δρ)` over pixels supporting the segment. Not normalized — depends on segment length and edge strength.
- **eo** — directional agreement between edge pixels and the GT side

### Polygon Stage Metrics

- **IoU** = `|A ∩ B| / |A ∪ B|` — computed via `cv2.intersectConvexConvex`
- **Precision** = matched_detected / total_detected
- **Recall** = matched_gt / total_gt
- **F1** = `2·P·R / (P+R)`

---

## Plots Menu

Press `g` (or `G`) to open a small on-screen menu. Navigate it with **`↑`/`↓`**
and confirm with **Enter**; `Esc` (or any other key) closes the menu without
doing anything. All options except the last one aggregate over **every frame
processed so far** in this session (i.e. what used to be the `G` behavior).

| Menu item | Plot |
|-----------|------|
| NMS vs S (all frames) | NMS vs S, aggregated across all processed frames |
| Undetected lines/pixels — count | Raw counts (detected vs undetected sides, and detected vs undetected side-pixels) |
| Undetected lines/pixels — normalized | Same, as fractions of the total |
| Garbage segments | Detected Hough segments that don't match any GT side |
| Summary table | Detected/undetected/garbage counts in one table |
| NMS vs S (current frame) | NMS vs S for the **current frame only** (old `g` behavior) |

Items 2–5 open in a shared **"Detection Diagnostics"** window (each
selection replaces its content); items 1 and 6 reuse the existing NMS-vs-S
windows.

Plot windows don't have a native close button that reliably works with
OpenCV's HighGUI — press **`x`** at any time (menu open or not) to close
every currently-open plot window. They're also cleaned up automatically when
the viewer exits.

### NMS vs S Plot

- **X axis** — NMS fill ∈ [0,1]
- **Y axis** — S of the best matching Hough segment
- Separate subplot per aruco marker
- Aggregated plot: 🟢 green dots = segment found, 🔴 red × = not found

**Reading the plot:**

| Point position | Meaning |
|---------------|---------|
| Top right | Edges present, segment detected ✅ |
| Bottom left | No edges, no segment ❌ |
| Bottom right | Edges present (high fill) but S=0 — detector missed the segment ⚠️ |
| Top left | Segment detected despite few edges (unstable) |

### Undetected Lines/Pixels

- A GT side counts as **undetected** if no Hough segment matched it (`best_S == 0`, same rule as the red/green coloring on stage `4`).
- **Pixels** = sum of GT side lengths, not individual edge pixels — i.e. "how many px worth of GT sides have no supporting segment."
- The "count" plot has 4 panels: top row is the totals (detected vs undetected, for lines and pixels); bottom row is the **same undetected counts broken out per frame** (x-axis = frame number, in sequence order) — use this to spot which specific frames are driving the total.
- The "normalized" plot shows the top-row totals as fractions of the total.

### Garbage Segments

- A detected Hough segment is **garbage** if it doesn't fall within `(delta_theta, rho_epsilon)` of *any* GT side (the reverse of the `S` matching used for stage `4`) — i.e. it isn't explained by any annotated sign side.
- Real scenes have a lot of non-sign edges (rails, background clutter), so a high garbage ratio is expected; the plot is meant for comparing relative rates across settings, not for hitting zero.

---

## `--worst` Mode

Pre-processes all annotated frames, computes a quality metric for the chosen stage,
then opens the viewer with the N worst frames sorted worst-first.

**Ranking metrics by stage:**

| `--worst-stage` | Metric | Worst = |
|----------------|--------|---------|
| `2` (edges) | Mean fill across GT sides | Lowest fill |
| `3` (segments) | Fraction of GT sides with a detected segment | Fewest found |
