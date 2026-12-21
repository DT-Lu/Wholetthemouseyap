# USVPipeline (sketch)

Detection, bout segmentation, per-syllable features, and individual ("speaker")
discrimination for mouse USVs, in Julia.

```
./
  src/USVPipeline.jl     module entry
  src/audio.jl           WAV I/O, band-limited STFT, noise floor
  src/detect.jl          Part 1a  detection (USV "VAD"), click rejection
  src/bouts.jl           Part 1b  ISI threshold (Otsu on log-ISI) + bout segmentation
  src/features.jl        Part 3a  contour (Legendre) + jitter / shimmer / HNR analogues
  src/speaker.jl         Part 2   ECAPA-lite embedder, batch-effect correction, evaluation
  src/analysis.jl        Part 3b  file runner, two-file comparison, signed group comparisons
  scripts/validate_contour.jl   contour features vs pseudodata ground truth (axis_project)
  scripts/simulate.jl           synthetic multi-mouse / multi-day recordings
  scripts/demo_synthetic.jl     end-to-end check of all three parts
  scripts/compare_h5.jl         compare two recordings (.h5 / .wav), B − A per feature
  run_compare.bat               Windows: double-click → file selectors → comparison
  src/annotations.jl            recording sources: audio + syllable / bout annotations (.jld, X_bouts.jld)
  scripts/bouts_from_jld.jl     bout segmentation of annotated syllables (+ features from .h5)
  run_bouts.bat                 Windows: double-click → select .jld / .h5 files → bouts
```

## Which syllables and bouts are used

Select just the recording (`X.h5` or `X.wav`). Annotation files in the same folder are
found by name (upper/lower case ignored): syllables in `X.jld` (or `X_syllables.jld`), bouts in
`X_bouts.jld` (also `X_bout.jld`, `X-bouts.jld`, `X bouts.jld`, `X_bouts_v2.jld`). A `.jld`
that mentions bouts but doesn't fit the recording's name is reported in a warning. The
`Recordings:` / `Sources:` list printed at the start shows which files were found.

| files present | syllables | bouts |
|---|---|---|
| `X.h5` only | detected automatically | ISI threshold |
| `X.h5` + `X.jld` | `X.jld` (no automatic detection) | ISI threshold |
| `X.h5` + `X.jld` + `X_bouts.jld` | `X.jld` | `X_bouts.jld` |
| `X.h5` + `X_bouts.jld` | detected automatically | `X_bouts.jld` |
| `X.jld` (± `X_bouts.jld`), no audio | `X.jld` | as above; no acoustic features |

- `X_bouts.jld` holds bout boxes in the same format as the GUI's syllable boxes (`x1`, `x2` =
  bout onset / offset in s). Each syllable goes to the bout that contains its midpoint.
  A syllable outside every annotated bout gets `bout = 0`: it stays in `syllables.csv`, is
  left out of bout statistics, and is counted in `files.csv` (`n_outside_bouts`).
- The ISI threshold is chosen once per run, from the recordings without `X_bouts.jld`.
- `files.csv` records, per recording, where its syllables and bouts came from
  (`syllable_source`, `bout_source`).

The same rules apply to the comparison and to the bout script below; both write
`syllables.csv`, `bouts.csv` and `files.csv`.

## Comparing two recordings (file selector)

1. First time only, in a terminal in this folder: `julia --project=. -e "using Pkg; Pkg.instantiate()"`
2. Double-click `run_compare.bat` (Windows), or run `julia --project=. scripts/compare_h5.jl`
3. Pick recording **A** (reference), then recording **B** (`.h5` / `.wav`) in the windows that open
4. Type the microphone channel (Enter = 1)

The table (B − A per feature) is printed, and `syllables.csv`, `bouts.csv`, `files.csv`,
`compare.csv` are saved in a folder next to A: `compare_<A>_vs_<B>`.

**Bouts are compared with bouts of similar length.** Most bout features change with the
number of syllables. A longer bout shows more spread, has steadier correlations, and only
long bouts can show a wave at all. If B simply sang longer bouts, a whole-bout comparison
would report a difference that is only bout length. So `compare_files` sorts bouts into
syllable-count bands (1–3, 4–7, 8–15, 16–31, 32–63, 64+) and compares A with B within each
band. Bands where only one recording has bouts are skipped. The band differences are
averaged, weighted by n_A·n_B/(n_A+n_B), and the CI is a bootstrap within bands.

These rows are marked `≈` in the printout and `matched = "n_syllables bands"` in
`compare.csv`. Their `n_A` / `n_B` count only the bouts in shared bands, so a small n means
the two recordings barely overlap in bout length. The per-band numbers are in
`compare_by_length.csv`.

`n_syllables` and `duration_s` *are* the length, so they are still compared over all bouts.
Options: `compare_files(...; length_by=:duration_s, length_bins=(0, 0.5, 1, 2, 4))` bands by
duration in seconds; `length_bins=nothing` turns matching off. `bout_length.png` (see
below) shows each feature against bout length, with the bands drawn in.

## Bouts for a set of recordings

1. Double-click `run_bouts.bat` (or `julia --project=. scripts/bouts_from_jld.jl`)
2. Select the recordings (`.h5` / `.wav`, Ctrl/Shift-click). Select all recordings of a dataset together: their
   ISIs are pooled to choose one threshold.
3. Type the mic channel (asked only if audio was found; Enter = 1)
4. Type a bout threshold in ms, or press Enter to choose it automatically (valley of the
   log-ISI histogram; 250 ms if the histogram is not bimodal). Not asked when every
   recording has `X_bouts.jld`.

Output in `bouts_out` next to the first file: `syllables.csv` (bout of each syllable,
ISI before it, acoustic features), `bouts.csv` (one row per bout: syllables, duration,
rate, ISI, duty cycle, silence before / after the bout `ibi_before_s` / `ibi_after_s`,
syllable-frequency fluctuation around the recording median, see below) and
`files.csv` (one row per recording: sources, length, counts, rates).

Overlapping syllable boxes (a short box drawn inside a long one) are allowed: each gap is
measured from the latest offset so far, so the inner box cannot split a bout.

Command line: `julia --project=. scripts/bouts_from_jld.jl a.jld b.h5 --channel=2 --threshold=150 --outdir=out`

## Checking bouts by eye

1. Double-click `run_plot.bat` (or `julia --project=. scripts/plot_bouts.jl`)
2. Choose a results folder written by the steps above (`bouts_out` or `compare_<A>_vs_<B>`)

Plots go to `<folder>/plots`:
- `isi_histogram.png`: gaps between consecutive syllables (log scale) with the bout
  threshold, for recordings without `X_bouts.jld`. Two humps with the line in the valley =
  sensible threshold.
- `<recording>_pNN.png`: spectrogram pages. In the strip above: syllables (blue = in a bout,
  red = outside every annotated bout) and numbered bouts (orange = ISI threshold, purple =
  annotated). The title shows that page's time range, counts, and annotation sources.
- `syllable_features.png`: every syllable feature of the comparison, one box per recording
  (median, quartiles, whiskers at 1.5 IQR), plus up to 400 syllables per recording as dots.
- `syllable_scatter.png`: duration × mean frequency and mean frequency × level, one dot per
  syllable, coloured by recording.
- `bout_length.png`: each bout feature against the bout's syllable count (log axis). Dashed
  lines are the length bands the comparison uses; each recording's band medians are drawn
  as lines. The last panel counts bouts per band per recording, so you can see how much
  data the length-matched comparison has.
- `bout_dynamics.png`: the bout dynamics columns, one dot per bout and one column per
  recording (bar = median). Frequency on top, intensity below: spread SD, neighbour
  correlation, trend per s, wave p (red dots = p ≤ `--wave-alpha`, default 0.05).
- `<recording>_seq_pNN.png`: one row per bout (`--seq-rows`, default 6), showing syllable
  mean frequency and level against onset time. Each panel draws the recording median
  (dashed), the fitted trend (black), and the fitted wave (red, only when its p ≤ α). The
  bout's column values are in the panel title. Use these pages to check what a number
  means before you trust it. No audio needed.

By default, **the entire recording** is plotted, in 20-second pages (5 rows × 4 s).
The spectrogram displays **0–125 kHz**, or up to Nyquist if the sampling rate is
below 250 kHz. Use `--t0` / `--t1` to select a time window and `--max-pages=N` to
limit output; `--max-pages=0` (the default) writes all pages.

Command line: `julia --project=. scripts/plot_bouts.jl bouts_out [plots_dir] --files=m01 --t0=10 --t1=40 --row-s=4 --rows=5 --max-pages=3`

## Running

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/validate_contour.jl /path/to/axis_project/pseudodata_261030
julia --project=. -t 4 scripts/demo_synthetic.jl /path/to/scratch_dir
julia --project=. scripts/compare_h5.jl A.h5 B.h5 2 out   # mic on analog channel 2
```

On real data:

```julia
include("src/USVPipeline.jl"); using .USVPipeline
# two WaveSurfer recordings, mic on analog channel 2: B − A per feature
table, results, syl, bts, info = compare_files("A.h5", "B.h5"; channel=2, outdir="out")

# several recordings: pass paths, or NamedTuples with metadata (no manifest file)
files = [(path="m1_ctrl.h5", mouse_id=1, batch_id=1, group="control"),
         (path="m2_trt.h5",  mouse_id=2, batch_id=1, group="treated"), ...]
results, syl, bts, info = run_files(files; channel=2, outdir="out")
compare_groups(syl, :center_khz; a="control", b="treated")   # signed b − a, animal-level CI
```

## Design notes

- **Two-file comparison is descriptive.** `compare_files` bootstraps syllables within each
  recording, so its CI says how different these two files are, not whether the animals or
  conditions differ. With one recording per side, there is no animal-level replication.

- **Batches must be crossed with mice.** `batch_id` is the recording condition (day,
  rig, mic). Batch CMN, the adversarial head and NAP all estimate the condition effect
  from several mice sharing a batch. If one batch = one mouse, use
  `channel_correct(...; mode=:noise_floor)` and accept that identity and channel are
  confounded.
- **Evaluate across batches only.** `verification_eval` reports cross-batch and
  same-batch EER separately; `batch_leak` says how much recording condition survives in
  the embedding.
- **Jitter / shimmer / HNR are frame-level analogues**, not Praat's cycle-level measures
  (≈4 samples per cycle at 70 kHz / 300 kHz). Their timescale is the STFT window
  (512 samples = 1.7 ms). Jitter and shimmer include estimator noise and so depend on SNR:
  keep `snr_db` as a covariate. HNR is computed on noise-floor-subtracted energy, so it
  describes the call, not the recording SNR.
- **Contour coefficients** follow the generator's convention exactly:
  `center = c0`, `sweep = 2·c1`, `arch = −1.5·c2`. `slope_khz_per_s` = sweep / contour
  length: the sweep *rate*, so a short and a long call with the same kHz change differ.
- **Between-syllable frequency and intensity variability** (deviation from the recording
  median, spread, pattern, trend, rhythm): see "Frequency and intensity: what each column
  answers" below. `jitter_rap_pct` / `shimmer_apq3_pct` are the within-syllable versions.
- **Jitter / shimmer / HNR are entangled with FM.** Fast frequency modulation lowers HNR
  (≈ 14 dB in the synthetic sweeps) and raises jitter. Read them together with the contour
  features, not as independent "voice quality" axes.
- **WaveSurfer `.h5`**: `channel` counts *active* analog inputs only (inactive ones are not
  stored). All sweeps are joined back to back (`load_wavesurfer(...; sweeps=1)` for one).
  Old header layouts and files without scaling coefficients are read; for versions before
  0.9125 the sample rate is corrected to the board's real clock (300 kHz → 300 300.3 Hz).
- **Level- and spectrum-shape features are channel-sensitive** (harmonic ratio especially:
  a microphone tilt of a few dB per 10 kHz moves the 2f/f ratio by tens of dB). Use
  `batch_center` before comparing them, if batches are crossed with groups.

## Tests and numerical conventions

Run `julia --project=. test/runtests.jl` after instantiating the project.

- Automatic bout thresholds require both Otsu separability and a visible valley in
  a smoothed log-ISI histogram (valley height ≤80% of the smaller peak); otherwise
  the default is used. This is a conservative heuristic, not a statistical modality test.
- Bout duty cycle measures the union of syllable intervals clipped to the bout;
  overlapping annotations do not count twice.
- CSV tables share a run-local `file_index`, so equal recording names in different
  directories remain distinct. Plots add this index to duplicate output names.
- EER groups tied scores and linearly interpolates the ROC crossing.
- NAP ignores numerically null singular directions. `TrainParams.seed` seeds both
  model initialization and training sampling; training resets Julia's task-local
  default RNG. Identical results assume the same dependencies and CPU execution.

Plot titles containing non-Latin characters require a font supported by Makie
with those glyphs; Unicode file paths do not require such a font.

## Frequency and intensity: what each column answers

Two per-syllable values are analysed the same way:
- **frequency**: `f_mean_khz`, the syllable's mean ridge frequency (prefix `f_`, kHz);
- **intensity**: `snr_db`, the syllable's ridge level in dB above the recording's noise floor
  (prefix `level_`, dB).

Within one recording, level differences are true dB ratios. Across recordings the
absolute level depends on microphone gain and distance, so compare deviations, not levels.

**Compared with the whole recording** (reference = median over all syllables of the
recording, including those outside annotated bouts):

| question | syllables.csv | bouts.csv | files.csv |
|---|---|---|---|
| how far is it from the recording's typical value? | `f_dev_from_rec_khz`, `f_abs_dev_pct`; `level_dev_from_rec_db`, `level_abs_dev_db` | `f_dev_mad_khz`, `f_dev_pct`; `level_dev_mad_db` (mean distance of the bout's syllables) | `f_dev_mad_khz`, `f_dev_pct`; `level_dev_mad_db` |
| does the whole bout sit higher or lower? | | `f_bout_offset_khz`, `level_bout_offset_db` (bout median − recording median), with `f_bout_median_khz`, `level_bout_median_db` | `f_rec_median_khz`, `level_rec_median_db` |

**Within a bout**, in onset order (`bouts.csv`; `*` = `f` / `level`, unit kHz / dB):

| question | column | how to read it |
|---|---|---|
| how much do the syllables vary? | `*_within_sd_*` | SD of the bout's syllable values |
| gradual, random or alternating? | `*_neighbour_corr` | correlation of neighbouring syllables after removing the straight-line trend: **+** each syllable close to the previous (gradual), **≈ 0** random order, **−** up-down alternation. NaN with fewer than 8 neighbouring pairs |
| drifting up or down? | `f_trend_khz_per_s`, `level_trend_db_per_s` | slope over onset time; fitted together with the wave when one is fitted, so an unfinished last cycle is not counted as drift |
| is there a rhythm? | `*_wave_amp_*`, `*_wave_period_s`, `*_wave_r2`, `*_wave_p` | best sinusoid on top of the trend. R² = share of the variance left by the line that the wave explains. **Read `*_wave_p` first**: the search over 300 periods gives noise a high R² (median 0.4 at 12 syllables), and `*_wave_p` is a shuffle test of that R² which accounts for the search. Needs 12 syllables |

Notes:
- Differences and neighbour pairs never span a syllable without a valid value.
- dB differences are already ratios, so the intensity columns have no %-versions.
- Step-size columns (mean |Δ|, RAP, RMS second difference, residual SD) were dropped. On
  mixed synthetic sequences they correlate ≥ 0.9 with each other and with the spread and
  neighbour correlation, which together carry the same information.
- A slow level trend can be the mouse moving relative to the microphone, not a vocal change.
- Within-syllable (frame-to-frame) variability is a different scale: `jitter_rap_pct`
  (frequency) and `shimmer_apq3_pct` (intensity).
- `compare_files` compares at bout level (length-matched) `*_within_sd_*`, `*_neighbour_corr` and the trends,
  `f_abs_dev_pct` and `level_abs_dev_db` at syllable level, and `f_dev_mad_khz` and
  `level_dev_mad_db` at recording level.
