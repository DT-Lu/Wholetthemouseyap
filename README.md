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
- **Syllable frequency vs the recording's middle.** Each syllable's mean frequency
  (`f_mean_khz`) is compared with the median over all syllables of its recording (syllables
  outside annotated bouts included):
  - `syllables.csv`: `f_dev_from_rec_khz` (signed, + = above the middle) and `f_abs_dev_pct`
    (|deviation| as % of the recording median);
  - `bouts.csv`: `f_bout_median_khz`, `f_bout_offset_khz` (bout median − recording median),
    `f_dev_mad_khz` (mean |deviation| of the bout's syllables) and `f_dev_pct`;
  - `files.csv`: `f_rec_median_khz`, `f_dev_mad_khz` and `f_dev_pct` over the whole recording.
  This is between-syllable variability; `jitter_rap_pct` is within-syllable (frame to frame).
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

## Frequency dynamics within a bout

Each row of `bouts.csv` also describes the ordered sequence of syllable
`f_mean_khz` values. The recording-median deviation columns remain unchanged.

- `seq_global_sd_khz` is the sample SD. `seq_local_jitter_pct` uses mean absolute
  first differences and `seq_rap_jitter_pct` uses mean absolute second differences
  divided by three. Both are percentages of the bout mean. `seq_roughness_khz`
  is the RMS second difference. `seq_autocorr_lag1` is the Pearson correlation
  of neighboring values. Strong alternation can give a value near −1.
- `sequence_features(f)` fits a line plus one sinusoid by syllable index.
  See `seq_wave_amplitude_khz`, `seq_wave_period_syll`, `seq_wave_r2`,
  `seq_trend_khz_per_syll` and `seq_residual_{sd_khz,jitter_pct,rap_pct}`.
  Residual percentages still use the original mean.
- `sequence_features(f; t=onsets)` fits the same model using actual onset
  seconds. See `seq_wave_period_s`, `seq_trend_khz_per_s` and the corresponding
  `seq_time_wave_*` and `seq_time_residual_*` columns. Repeated or unordered
  onsets disable only the time fit.

Nonfinite or nonpositive frequencies leave gaps. Differences require intact
pairs or triples. Fits require 12 valid syllables by default; unavailable
statistics are NaN. A flat or linear sequence has zero amplitude and undefined
period and R². The 300-frequency search requires two cycles and at least three
median sample intervals per cycle, excluding a strict two-syllable alternation.
R² measures the reduction in squared error relative to the line alone. Even
shuffled data can yield a high score. For inference, compare with surrogate
sequences using the same full frequency search.

## Intensity: deviation and dynamics, the same way as frequency

Syllable level is `snr_db`: the call's ridge level in dB above the recording's noise
floor. Within one recording, level differences are true dB ratios; across recordings the
absolute level depends on microphone gain and distance, so compare deviations, not levels.

- Deviation from the recording median (same rules as frequency, in dB; no %-columns,
  because dB differences are already ratios):
  - `syllables.csv`: `level_dev_from_rec_db` (signed), `level_abs_dev_db`
  - `bouts.csv`: `level_bout_median_db`, `level_bout_offset_db`, `level_dev_mad_db`, `n_level_valid`
  - `files.csv`: `level_rec_median_db` (setup-dependent), `level_dev_mad_db`, `n_level_valid`
- Dynamics within a bout (`bouts.csv`, prefix `lvl_seq_`): the same statistics as the
  frequency `seq_` columns, with step sizes in dB instead of % of the mean —
  `lvl_seq_global_sd_db`, `lvl_seq_local_step_db` (mean |Δ| between neighbouring syllables),
  `lvl_seq_rap_step_db`, `lvl_seq_roughness_db`, `lvl_seq_autocorr_lag1`, the wave fit by
  syllable index (`lvl_seq_wave_amplitude_db`, `lvl_seq_wave_period_syll`, `lvl_seq_wave_r2`,
  `lvl_seq_trend_db_per_syll`, `lvl_seq_residual_{sd,step,rap}_db`) and by onset time
  (`lvl_seq_wave_period_s`, `lvl_seq_trend_db_per_s`, `lvl_seq_time_wave_*`,
  `lvl_seq_time_residual_*`). The same limits apply: 12 valid syllables for the fits,
  and R² is not a significance test.
- A slow level trend within a bout can be the mouse moving relative to the microphone,
  not a vocal change. `shimmer_apq3_pct` remains the within-syllable (frame-to-frame)
  intensity measure; these columns are between syllables.
- `compare_files` adds `level_abs_dev_db` (syllable level, bootstrap CI) and
  `level_dev_mad_db` (recording level).
