# USVPipeline reference

Methods, options, and how to read every column. **To compare real recordings, start with the
[README](../README.md)**; this file is for looking things up.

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
  src/normalization.jl          pitch ratios and optional voice-quality adjustment
  src/batches.jl                two batches of recordings: animal-level permutation test + FDR
  scripts/compare_batches.jl    compare two batches, plot, list significant changes
  run_compare_batches.bat       Windows: double-click → select batch A, batch B → comparison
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

**Syllables and bouts are compared within bouts of similar length.** Most features change
with bout length. A longer bout shows more spread and steadier correlations, and only long
bouts can show a wave at all. Syllables change too: when the frequency drifts up through a
bout, long bouts reach higher frequencies. If B simply sang longer bouts, a plain comparison
would report a difference that is only bout length.

What is compared, step by step:

1. Every bout gets a length band from its syllable count: 1–3, 4–7, 8–15, 16–31, 32–63, 64+.
   Every syllable gets the band of the bout it belongs to.
2. Bands where only one recording has bouts are skipped, with all their bouts and syllables.
   Syllables outside every annotated bout (bout = 0) have no band and are left out.
3. Within each band that remains:
   - for a **bout feature**, A's bout values are compared with B's (one value per bout);
   - for a **syllable feature**, the syllables of A's bouts in the band are compared with the
     syllables of B's bouts in the band.

   Each band gives median(B) − median(A) and Cliff's δ.
4. The band results are averaged with weight bt_A·bt_B/(bt_A+bt_B), where bt counts the
   *bouts* each side has in the band. A band where both sides have many bouts counts more.
   `median_a` / `median_b` are the same weighted averages of the band medians, so
   B − A = `median_b − median_a`.
5. The 95 % CI is a bootstrap that resamples within each band. For syllable features it
   resamples whole **bouts**, because syllables of one bout are alike and are not independent
   samples.

So a matched row answers: *"In bouts of the same length, do B's bouts (or syllables) differ
from A's?"* It does not answer *"do B's bouts differ overall?"*: that includes the fact that B
makes longer bouts, which `n_syllables` and `duration_s` (compared over all bouts) report on
their own.

In the printout these rows are marked `≈`; in `compare.csv` they have
`matched = "n_syllables bands"`. `n_A` / `n_B` count the values used, and `bt_A` / `bt_B`
(`bouts_a` / `bouts_b`) count the bouts they come from. **Small bt means the recordings barely
overlap in bout length, and the bootstrap CI is then too narrow to trust.** The per-band
numbers are in `compare_by_length.csv`, and `bout_length.png` (below) shows which bands are
shared.

Two cautions:

- Deviation columns are measured from the **median of the recording's syllables in the same
  band** (`f_abs_dev_band_pct`, `level_abs_dev_band_db`, in every `syllables.csv`),
  not from the median over all its syllables (`f_abs_dev_pct`, `level_abs_dev_db`). The
  recording-wide median itself depends on how many long bouts the recording has. On the
  synthetic pair, that alone made B − A = +2.1 %; with band medians it is +0.3 % (CI covers 0).
  The median, not the mean, is used: these columns measure *absolute* distance, which is
  smallest about the median, and one stray ridge frame cannot drag it. With two call types
  (say 50 and 70 kHz) neither centre is typical, and the deviation mostly measures how far
  apart the types are.
- Options: `compare_files(...; length_by=:duration_s, length_bins=(0, 0.5, 1, 2, 4))` bands by
  duration in seconds; `length_bins=nothing` turns matching off.

## Acoustic quality and normalization

Keep a zero-call recording in rate comparisons. Its rates are zero for a known positive
recording duration. An annotation without audio still supplies timing, but its acoustic
values and rates requiring a recording duration are unavailable. WAV input uses the
selected 1-based channel (default 1), so opposite-polarity channels cannot cancel.

For each syllable, `syllables.csv` records `n_valid_frames`, `n_total_frames`,
`valid_frame_fraction`, `longest_ridge_run_ms`, `n_valid_triplets`, `qc_pass` and
`qc_reason`. The defaults require five valid frames, at least 50% coverage and a
continuous ridge for 1 ms (consecutive frame count × hop duration, with no jump
over 8 kHz). A failed syllable retains its timing and count. Its acoustic estimates
are NaN. Compare `n_qc_pass` with `n_syllables` in `files.csv` by group. Calibrate
these provisional thresholds on annotated noise, quiet calls, sweeps and jumps
from held-out animals and recording setups. Set them with `FeatureParams`.

* `f_dev_rec_cents` and `f_dev_band_cents` give signed relative pitch as
  `1200 * log2(f_mean_khz / median_khz)`. References are the recording median and
  the recording's median within the same bout-length band. Absolute kHz and existing
  percent deviations remain available. Sweep and arch keep their sign and kHz units.
* `--adjust-quality` adds `jitter_rap_pct_adj`, `shimmer_apq3_pct_adj` and `hnr_db_adj`
  alongside raw features. For each outcome, fit linear slopes on finite QC-passing
  rows after subtracting each recording's means from outcome and predictors. Predictors
  are SNR in dB, absolute sweep and arch in kHz, and log duration in ms. Subtract
  `(predictors − pooled medians) ⋅ slopes` on the fitted scale, retaining recording
  offsets. Fit positive jitter and shimmer as log percentages and convert back with
  exp. Zero percentages stay in the raw data and have no log-adjusted value. HNR
  stays in dB. `quality_fits.csv` reports response scales, counts, reference values,
  slopes and fit status. Insufficient degrees of freedom, negligible within-recording
  variation or collinear predictors give NaN.
  Use this as a sensitivity analysis. SNR and FM can themselves carry group effects,
  adjusted values can leave the raw range, and intervals condition on the fitted slopes.
  Enabling this option also adds three outcomes to the default FDR family.
* `--wave-band=1.1,3.0` is an example of a prespecified search interval in Hz. The
  default uses each bout's own range (plus the zigzag). `*_wave_search_min_hz` and
  `*_wave_search_max_hz` record that native support (the max is the zigzag's rate). A fixed
  band is searched as given, without the zigzag candidate. A bout must cover the entire requested band to enter
  the denominator. `files.csv` includes the requested limits and counts of tested and
  detected bouts. A common grid cannot equalize power or rule out autocorrelated noise.
  The shuffle test measures evidence against random order.

```julia
pp = PipelineParams(adjust_quality=true, wave_band_hz=(1.1, 3.0),
                    feature=FeatureParams(min_valid_fraction=0.5, min_ridge_run_ms=1.0))
a, b, label_a, label_b = read_batch_manifest("manifest.csv")
table, units, results, syl, bts, info = compare_batches(a, b; label_a, label_b, pp, outdir="out")
```

## Comparing two batches of recordings

Two groups of recordings (control vs treated, day 1 vs day 7, …), several files each.

1. Double-click `run_compare_batches.bat` and select all recordings of batch **A**, then all of
   batch **B** (descriptive recording summaries), **or**
2. write a `manifest.csv` (by hand, or with the manifest tool below) and run
   `julia --project=. scripts/compare_batches.jl manifest.csv [outdir]`:

   | path | batch | mouse_id | channel |
   |---|---|---|---|
   | day1/m1.h5 | control | m1 | 1 |
   | day1/m2.h5 | control | m2 | 1 |
   | day7/m1.h5 | treated | m1 | 1 |
   | day7/m2.h5 | treated | m2 | 1 |

   `path` is relative to the manifest's folder; any of `X.h5` / `X.wav` / `X.jld` works and the
   annotations next to it are used as everywhere else. The first label in the file is A.
   Supply a globally unique `mouse_id` on every row for animal inference. IDs are
   trimmed and read as text, preserving `01` and `1` as distinct values. Import IDs
   as text in downstream software too. A recording can occur only once in this
   comparison, including aliases via companion JLD files or different mic channels.

   **Manifest tool.** Double-click `run_make_manifest.bat` and select the folder holding one
   subfolder per batch, or run
   `julia --project=. scripts/make_manifest.jl DIR [--out=…] [--batch=folder|REGEX] [--mouse=auto|stem|none|REGEX] [--order=A,B] [--channel=N]`.
   - **Batch** = the first subfolder below `DIR` (`--batch="(day\d+)"` reads it from the path
     instead). A is the alphabetically first label; `--order=treated,control` swaps them.
   - **mouse_id**: when every batch folder holds the same file names once each
     (`control/m1.h5`, `treated/m1.h5`, …), the file name is the mouse ID, so the design is
     paired. When the names differ, no IDs are written and the comparison is descriptive.
     Read IDs from the name with `--mouse="(m\d+)"` (first capture group) or `--mouse=stem`.
   - **One row per recording.** `X.h5` is listed, and `X.wav` / `X.jld` / `X_bouts.jld` next
     to it are not (the pipeline finds them). Folders holding pipeline outputs are skipped.
   - **Safety.** An existing manifest is kept as `manifest_backup_<time>.csv`.
   - **Check.** The written file is read back with `compare_batches`' own reader, and the
     table, the design (paired / unpaired / partial overlap / descriptive) and anything
     unusual (e.g. a mouse with several recordings in one batch) are printed. Check the table
     before running the comparison.
   Optional `technical_batch` records a day or equipment ID in `batch_id` (default 1).
   The `batch` column labels the experimental group. No automatic batch centering
   is applied. `batch_center` rejects complete confounding with group.

   Without an ID column, including `--a=a1.h5,a2.h5 --b=b1.h5,b2.h5`, the design is
   `recording`. Results are descriptive, with no animal-level p, q, CI or standardized
   effect. Options include `--channel=1`, `--fdr=0.05`, `--seed=1`, `--design=auto`,
   `--adjust-quality` and `--wave-band=low,high`.

**What is compared**

1. Pool each animal's recordings in a group. Use within-band medians for syllable
   and bout features and the mean of recording rates for that animal. Length features
   use all bouts. Deviation features use the recording's band median.
2. With disjoint IDs, shuffle labels across animals. Average shared band differences
   with weights n_A·n_B/(n_A+n_B). With identical ID sets, average each animal's
   differences over its own shared bands, give each animal equal weight and flip
   signs at animal level. Partial overlap requires explicit `--design=paired` to
   compare only shared animals. `--design=unpaired` rejects overlapping IDs.
3. For `f_is_wave`, `level_is_wave`, `f_is_zigzag` and `level_is_zigzag`, match tested bout counts by sampling without
   replacement before testing percentages. Use the smaller count in each animal-band
   pair, or the smallest across contributing animals in each unpaired band. This
   avoids exchanging percentages with unequal denominators. The subset is fixed
   for the test and bootstrap. Prespecify the seed and check sensitivity to it.
   Severe imbalance can cost substantial power. Correlated bouts and session
   effects still require design-specific validation.
4. Bootstrap animals for the difference and standardized effect. The legacy
   `hedges_g` column holds Hedges' g for independent animals and Cohen's dz for
   pairs, identified by `effect_type`. A missing standardized effect in any required
   band suppresses the pooled standardized effect. Fewer than two contributors per
   side give descriptive estimates only. Intervals require at least 20 valid draws
   and 95% valid resamples.
5. Apply Benjamini–Hochberg to finite p-values across features. A row is significant
   when q ≤ fdr (default 0.05).

**How many animals.** With few animals the permutation test cannot give a small p, however
large the effect: `p_min` (in the table and printed) is the smallest p the design can reach.

| design | animals | p_min |
|---|---|---|
| unpaired | 3 vs 3 | 0.10 |
| unpaired | 4 vs 4 | 0.029 |
| unpaired | 5 vs 5 | 0.0079 |
| paired | 5 mice | 0.0625 |
| paired | 6 mice | 0.031 |
| paired | 8 mice | 0.0078 |

With ~30 features under FDR, one change alone needs p ≲ 0.05/30 ≈ 0.0016 (about 7 vs 7
unpaired, 10–11 mice paired); several changes together pass at larger p. Below that, read the
effect sizes and their CIs, not the significance flag; the script says so when it applies.

**Outputs** go to `outdir`. The default is `compare_batches_out` next to the manifest
or first selected A file, or in the current folder with `--a` and `--b`.

The recording, syllable and bout tables retain IDs and a common `file_index`.
`batch_compare.csv` gives group means, B − A, standardized effects, intervals,
p, q, `bootstrap_valid_fraction`, `enrolled_a/b` (input units), `eligible_a/b`
(finite data in a usable band) and `units_a/b` (actual contributors).
`batch_units.csv` gives the per-unit values, inclusion flag, weight, band counts,
original `raw_hits/raw_n` and used `hits/n` for wave percentages. Per-group weights
sum to one for a compared feature.

`plots/batch_effects.png` shows available standardized effects.
`plots/batch_significant.png` shows contributing units for significant features,
the smallest p-values when none pass, or descriptive differences when no test is
available. Lines join the same mouse. Use `significant_changes(table)` in Julia.

### All features at once: joint test and latent map

The table above tests features one by one. A treatment can instead shift many features a
little each, none passing FDR alone. `compare_batches` also tests **each animal's whole profile
at once** and draws it as a map (`src/cartography.jl`).

1. **Profile.** For every included animal (and side, for paired designs) and every feature,
   the per-animal values of `batch_units.csv` are z-scored *within* (feature, bout-length
   band) across animals, then averaged over bands. So a bout-length difference between the
   groups does not leak into the other features, and every feature has the same scale.
   Features covered by fewer than half the animals are left out; a missing value is 0 (the
   average animal).
2. **Statistic.** The squared distance between the two group centroids, ‖Δ‖², over all
   features. Unpaired: animal labels are permuted (exactly when there are few enough
   relabelings). Paired: each mouse's B − A profile is sign-flipped. This is the two-group
   PERMANOVA with Euclidean distance, on z-scores. `rms_shift_sd` = √(‖Δ‖²/features) is the
   typical shift per feature in SD units, and `shift` lists the per-feature shifts.
3. **Spread.** A distance test can also respond to one group being more variable. Each
   group's spread (mean distance to its own centroid) is reported, with a permutation p for
   its difference (unpaired designs). When `spread_p` is small, the joint p may reflect
   variability rather than a shift.
4. **Two feature sets**, each one test: `all` features, and `sequence pattern`
   (`RHYTHM_FEATURES`: neighbour correlation, wave and zigzag share, wave rate, for frequency
   and level).

Simulations (8 vs 8 animals, 20 features, 2000 runs each):

| scenario | result |
|---|---|
| no difference | joint p ≤ 0.05 in 5.3 % |
| every feature +0.5 SD | joint test 75 % power; any feature at BH q ≤ 0.05: 27 % |
| paired, large animal offsets (SD 3), shift 0.4 SD | paired p = 0.0078 (= p_min); unpaired on the same data p = 0.98 |
| only spread differs (B SD 2.5×) | joint p ≤ 0.05 in 7 %; `spread_p` ≤ 0.05 in 100 % |

**Map.** `latent_map` is a PCA of the same profiles (sign fixed so the largest loading is
positive). The top row of `plots/batch_map.png` places each animal (dots), the batch centroids
(diamonds), the same mouse's two sessions joined (paired), and arrows for the features that load
most on the two shown axes. The title carries the joint p. The bottom row shows every **bout**
in the same kind of space (bout features z-scored within length bands), with one large dot per
animal: descriptive only, since bouts of one animal are not independent.

Outputs: `batch_multivariate.csv` (per set: p, p_min, distance, rms shift, spreads, units),
`batch_map.csv` (animal coordinates), `batch_map_features.csv` (per feature: coverage, shift in SD,
share of ‖Δ‖², PC1 / PC2 loadings).

Read with care:
- Correlated features count more: five versions of one quantity weigh five times. The
  feature list keeps one measure per question, but `all` still contains related pairs
  (e.g. `n_syllables` and `duration_s`).
- The joint tests are **not** in the FDR family of the per-feature table. Choose the set
  before looking; if both sets are confirmatory, halve α (Bonferroni over 2).
- PCA is unsupervised: the axes show where the animals vary most, not necessarily the batch
  difference. A clear separation in the map is not a test; the joint p is.
- No mouse IDs (design `recording`): the map is drawn, without a p.

### Example atlas: what a difference looks like

`julia --project=. scripts/plot_atlas.jl OUTDIR [--level syllable|bout|both] [--axes f1,f2[,f3]] [--dims 2|3] [--n N]`

A grid of spectrograms along the two (or three) features with the smallest p in
`batch_compare.csv` (significant first), or the features named with `--axes`.
- **Corners are real calls.** Each is the call nearest the 10th / 90th percentile of every
  axis feature that is also near the median of the other synthesis parameters, so corners
  differ mainly along the axes.
- **Tiles in between are synthesized.** Each comes from a weighted mix of the corners'
  measured parameters (bilinear, or trilinear with 3 axes), then re-measured: the numbers
  over each tile are what the pipeline measures on it.
- With 3 axes there are three grids: third feature low, middle (all synthetic), high.
- Outputs: `OUTDIR/atlas/<level>_atlas.png`, `<level>_atlas.csv` and `<level>_wav/`, one WAV
  per tile at the recording rate. Slow it down to listen.

**Synthesis** (`src/synthesis.jl`) uses the measured features as an interpretable latent space.
- `synth_syllable(syllable_params(row; envelope))` draws a tone along the Legendre contour
  (c0, c1, c2) for the row's duration, then adds frequency and amplitude perturbations, a 2nd
  harmonic and narrowband noise. Level, jitter, shimmer and HNR are calibrated by
  re-measuring the synthetic call.
- **Envelope.** `syllable_envelope(x, fs, onset, offset)` takes the real call's amplitude
  envelope from its audio: a Hilbert envelope of the 30–110 kHz band, minus the noise power.
  It is measured on the waveform rather than the spectrogram, whose 2 ms frames would smear
  the onsets. The atlas uses each corner's own envelope, and for a bout the median of its
  syllables' envelopes. Without audio, a smooth rise and fall is used.
- The contour runs over the part of the envelope that the pipeline's valid-frame rule would
  keep at that level, as in the measurement.
- If a chance noise peak in a faint edge frame bends the re-measured contour by more than
  0.5 kHz, another noise draw is tried, at most 3 in all, keeping the closest.
- `mix_params(corners, weights)` morphs between calls: duration on a log scale, envelopes
  point by point, the rest linearly.
- For bouts, `bout_params(bout, syllables; envelope)` takes:
  - the mean syllable as a template, with the given envelope;
  - the timing: n, mean ISI, CV of ISI;
  - for frequency (`f_mean_khz`) and level (`snr_db`), the bout's base, trend and wave (sine
    or zigzag, as in `bouts.csv`), plus the residual SD and lag-1 correlation.
- `mix_bout_params` and `synth_bout` morph bouts in the same way: a midpoint between a zigzag
  and a flat bout is a half-height zigzag.

On 150 random rows of the synthetic test data, each resynthesized with its own envelope,
re-measurement matched (median error / 95th percentile):
- centre, sweep and arch: 0.03 / 0.11 kHz;
- level: 0.001 / 0.1 dB;
- HNR: 0.3 / 2.0 dB;
- jitter: 0.002 / 0.006 %;
- shimmer: 0.005 / 0.012 %;
- envelope: RMS 0.002 of the peak.

Without the real envelope, the smooth default left a shimmer floor of about 0.2 %: that floor
was the envelope.

Limits:
- What the features do not hold is not reproduced:
  - contours beyond 2nd order;
  - frequency jumps;
  - bandwidth from outlier frames;
  - background noise colour.
- Corners and in-betweens are therefore not equally "real": compare a corner with its
  resynthesis (`synth_syllable(syllable_params(row))`) before reading a morph.
- Synthetic tiles **illustrate** a feature difference. They are not data: never analyse
  them as recordings.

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
- `cartography_syllables.png`, `cartography_bouts.png`: see "Cartography plots" below.
- `recording_summary.png`: the `files.csv` values, one bar per recording: rates, counts, median
  frequency, spread, wave and zigzag shares, and the bout-length mix (% of its bouts per band).
- `bout_size.png`: syllable count and duration of the bouts, per recording.
- `bout_length.png`: each bout feature against the bout's syllable count (log axis). Dashed
  lines are the length bands the comparison uses; each recording's band medians are drawn
  as lines. For the 0/1 features (`*_is_wave`, `*_is_zigzag`) it is the % of tested
  bouts per band. The last panel is the % of each recording's bouts in each band.
- `band_deviation.png`: per length band and recording, the band median that each syllable's
  deviation is measured from (left; dashed = the recording median it replaces) and the
  syllables' |deviation| from it (right), for frequency and intensity. If the band medians
  climb with bout length, the recording median would have mixed bout length into every
  deviation.
- `bout_dynamics.png`: the bout dynamics columns, one dot per bout and one column per
  recording (bar = median). Frequency on top, intensity below: spread SD, neighbour
  correlation, trend per s, wave p (dashed line = `wave_alpha`, the value in `files.csv` that the
  pipeline used, default 0.05; set it with `PipelineParams(wave_alpha=…)`), and the wave rate
  (cycles/s) of the significant waves. Dot colour = recording; a red ring marks a sine wave, a
  purple ring a zigzag. With up to 8 recordings, the % of tested bouts with a wave (red) and a
  zigzag (purple) stands above each wave p column.
- `<recording>_seq_pNN.png`: one row per bout (`--seq-rows`, default 6), showing syllable
  mean frequency and level against onset time. Each panel draws the recording median
  (dashed), the median of the bout's length band (dotted green), the fitted trend (black), and the fitted wave (red, only when its p ≤ α; a significant zigzag is drawn through the syllables). The
  bout's column values are in the panel title. The y axis is the same for every bout of a
  recording (one range per measure, over all its pages), so bouts compare by eye. Use these pages to check what a number
  means before you trust it. No audio needed.

By default, **the entire recording** is plotted, in 20-second pages (5 rows × 4 s).
The spectrogram displays **0–125 kHz**, or up to Nyquist if the sampling rate is
below 250 kHz. Use `--t0` / `--t1` to select a time window and `--max-pages=N` to
limit output; `--max-pages=0` (the default) writes all pages.

Command line: `julia --project=. scripts/plot_bouts.jl bouts_out [plots_dir] --files=m01 --t0=10 --t1=40 --row-s=4 --rows=5 --max-pages=3`

### Cartography plots (`cartography_syllables.png`, `cartography_bouts.png`)

After Latent Space Cartography (Liu, Jun, Li & Heer 2019; uwdata/latent-space-cartography).

**The space.** Each syllable (bout) is a point in the space of all its compared features.
- Features are robust z-scores (median/MAD).
- Bouts are scored within their length band, as in the comparison.

**The attribute vector** is the treated centroid minus the control centroid in that space.
- Each batch centroid is the mean of its animals' centroids, so every animal weighs the same. An animal's recordings in one batch are pooled. In a paired design only mice present in both batches count.
- The vector is the batch difference as a *direction*: it shows which way the calls moved, not only how far.

**(a) Focus view**
- x = position along the attribute vector, in SD.
- y = the largest variation that the vector does not explain.
- Diamonds mark the batch centroids, and the thick arrow is the vector.
- **Types and representative pairs:** k-means groups the calls into 5 types (×). For each type, the real control call and the real treated call nearest its centre are ringed and joined by an arrow, and their spectrograms are on the right. If a batch has no call of a type, its tile says so and there is no arrow.
- **Row labels:** the % of each batch's calls in that type, and `pair cos`, the cosine between the pair's difference and the vector.

**(b) Walk along the vector**
- The real call nearest each of 7 equally spaced steps, from the 5th to the 95th percentile of x.
- This is LSC's interpolation, with real calls instead of reconstructions.
- It shows what "more control-like" vs "more treated-like" calls look like.
- The frame colour is the batch of the call.

**(c) The vector, feature by feature:** the treated − control shift in robust SD. It shows which features move the calls, and in which direction.

**(d) Vector score** (LSC's pair alignment). It asks whether every animal moves the same way.
- **What is compared:** the cosine between each animal's own control → treated shift and the group vector.
  - Paired designs use each animal's own shift; unpaired designs use every control × treated pair of animals.
  - The animal's own data is left out of the group vector, so the cosine can't be high by construction.
- **Baseline:** differences between two animals *of the same batch*, i.e. with no treatment. Which of the two comes first is arbitrary, so each pair counts in both directions and the grey histogram is symmetric about 0.
- **How to read it:** shifts piled near +1, where the grey baseline has little, mean a consistent direction. A grey baseline that is itself wide (much of it near ±1) means animals of one batch already differ along this same direction, so a high cosine says less. Spread around 0 means the average hides animals going different ways.

**Two recordings (1:1)**, from `run_compare.bat` / `compare_h5.jl`: the same four panels, with recordings A and B in place of the batches (names in the legend).
- There is only one recording per side, so (d) cannot ask about animals. It cuts each recording into up to 5 consecutive parts and asks whether the A → B difference holds throughout.
- Grey = two parts of the *same* recording: how much one recording drifts by itself.
- A → B values near +1, beyond the grey, mean the difference holds from start to end. Values at or below 0 mean there is no stable difference between the two recordings.
- Even a stable difference is between two recordings, not two animals or treatments.

**Caveats**
- The figure is descriptive: calls of one animal are not independent. The animal-level test is the joint test in `batch_multivariate.csv`.
- Without exactly two batches or two recordings, the map falls back to PCA with loading arrows, and only (a) is drawn.
- With too few measurable bouts (fewer than 10, counting only length bands that hold at least 5), the bout figure is skipped, and the script says so.

**Colours** follow the batch:
- each batch has its own hue;
- its recordings are shades of that hue;
- recording names appear only in the legend.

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

## How to read each feature

Signs and sizes, what drives each value, and when not to trust it. The frequency and
intensity deviation and dynamics columns (`f_*`, `level_*`) have their own table in the next
section.

### Syllables (`syllables.csv`): one row per syllable

The **ridge** is the peak frequency of every spectrogram frame (1.7 ms) where the call is at
least 8 dB above the noise floor. Most features are computed from the ridge, so first check that
there is enough of it:

| column | unit | how to read it | caution |
|---|---|---|---|
| `n_valid_frames` | frames | length of the usable ridge | below 5, every spectral feature is NaN; at 5–10, read them as rough |
| `duration_ms` | ms | onset to offset of the syllable box (detected or annotated) | annotated boxes include the margins the annotator drew |
| `snr_db` | dB | median ridge level above the recording's noise floor; also used as the syllable's **level** | depends on microphone gain and the mouse's distance: compare within a recording, or use `level_*` deviations |

**Contour shape.** The ridge is fitted with three Legendre terms over the syllable's
normalised time. This describes the contour as a level, a tilt and a bend:

| column | unit | how to read it | caution |
|---|---|---|---|
| `center_khz` (= `c0_khz`) | kHz | the contour's middle level: *where* in frequency the syllable sits | ≈ `f_mean_khz`. When frequency drifts through bouts, it depends on bout length: compare length-matched |
| `sweep_khz` (= 2·`c1_khz`) | kHz | change from start to end of the fitted line: **+** upward, **−** downward, ≈ 0 flat | a ∩ or U shape with equal ends has sweep ≈ 0; look at `arch_khz` too |
| `slope_khz_per_s` | kHz/s | `sweep_khz` / contour duration: how *fast* it sweeps | the same sweep in a shorter syllable gives a steeper slope; compare it across different durations |
| `arch_khz` (= −1.5·`c2_khz`) | kHz | the bend: **+** ∩ (peak in the middle), **−** U (dip in the middle), ≈ 0 straight | a bend smaller than `fit_rmse_khz` is not a reliable shape |
| `fit_rmse_khz` | kHz | how far the ridge strays from that 3-term curve | large compared with \|`sweep_khz`\| and \|`arch_khz`\| = complex contour (steps, trills, several sweeps), which those numbers simplify |
| `n_jumps` | count | frame-to-frame frequency jumps > 8 kHz: frequency *steps* | > 0 means `f_min_khz`, `f_max_khz` and `bandwidth_khz` span the jump, not a sweep |
| `f_mean_khz`, `f_min_khz`, `f_max_khz` | kHz | mean, lowest and highest ridge frequency | `f_min` / `f_max` come from single frames, so one bad frame moves them |
| `bandwidth_khz` | kHz | `f_max_khz` − `f_min_khz`: the frequency range covered | ≫ \|`sweep_khz`\| (for example 40 vs 8 kHz) means a jump or a stray frame, not a wide sweep: check `n_jumps` |

**Voice quality: how clean the call is**, independent of its shape. Jitter and shimmer are
measured between neighbouring frames, not cycles: a 70 kHz call has too few samples per cycle.

| column | unit | how to read it | caution |
|---|---|---|---|
| `jitter_rap_pct` | % of mean frequency | frame-to-frame **frequency** wobble, after removing the local sweep (3-point form): higher = rougher, less stable pitch | rises with lower SNR (estimator noise): compare at similar `snr_db`, or keep `snr_db` as a covariate |
| `shimmer_apq3_pct` | % of mean amplitude | the same for **amplitude** wobble | the same SNR caution; moving relative to the microphone does not affect it at this timescale |
| `shimmer_local_db` | dB | mean \|level change\| between neighbouring frames | the same as shimmer, in dB |
| `hnr_db` | dB, capped at 40 | energy on the ridge (+ 2nd harmonic) vs the rest of the call band, after subtracting the background: high = clean whistle, low = noisy / broadband call | measures the *call*, not the recording's SNR; values at the cap mean "as clean as can be measured" |
| `harmonic_ratio_db` | dB | energy at 2f relative to f: near 0 = strong harmonic; very negative (−100 or lower) = no harmonic at all | NaN when 2f is above the 150 kHz analysis band (calls above ~75 kHz) or above Nyquist, so it covers only the lower calls |
| `ridge_spread_khz` | kHz | width of the energy around the ridge: wider = more broadband | can grow with sweep speed (the ridge moves within a frame) |
| `flatness` | 0–1 | Wiener entropy of the call band: 0 = pure tone, 1 = white noise | tonal USVs sit near 0 (≈ 10⁻⁵ for clean synthetic tones); compare orders of magnitude |

`f_dev_from_rec_khz`, `f_abs_dev_pct`, `level_dev_from_rec_db` and `level_abs_dev_db`: see the
next section. Every `syllables.csv` (`bouts_from_jld.jl` and `compare_h5.jl`) also has
`f_band_median_khz`, `f_dev_from_band_khz`, `f_abs_dev_band_pct` and `level_band_median_db`,
`level_dev_from_band_db`, `level_abs_dev_band_db`: the same measures, taken from the median of
the recording's syllables in bouts of the same length band (NaN outside bouts). Use these
when comparing recordings.

### Bouts (`bouts.csv`): one row per bout

| column | unit | how to read it | caution |
|---|---|---|---|
| `n_syllables` | count | syllables in the bout | with annotated bouts it can be 0 (an empty box) |
| `duration_s` | s | first onset to last offset, or the annotated box | |
| `syllable_rate_hz` | 1/s | `n_syllables` / `duration_s`: how densely it calls | higher in short bouts: n syllables span only n − 1 gaps. The same holds for `duty_cycle`. Compare length-matched |
| `mean_syll_dur_ms` | ms | mean syllable duration in the bout | |
| `mean_isi_ms` | ms | mean **silent gap** between syllables (offset → next onset) | negative when boxes overlap |
| `cv_isi` | – | SD / mean of those gaps: ≈ 0 metronomic, ~1 irregular | NaN with fewer than 3 syllables; noisy with few gaps |
| `duty_cycle` | 0–1 | fraction of the bout that is sound | ≈ 1 = continuous calling, low = sparse calls with long pauses |
| `ibi_before_s`, `ibi_after_s` | s | silence before / after the bout | NaN for a recording's first / last bout |

Bout frequency and intensity columns (`f_*`, `level_*`): see the next section. Spread,
neighbour correlation and waves need enough syllables (8 neighbouring pairs, 12 syllables), so
they are NaN in short bouts. That is one reason comparisons are length-matched.

### Comparison (`compare.csv`)

| column | how to read it |
|---|---|
| `diff` | B − A of the medians (length-matched: of the band medians, weighted). The sign is the direction: **+** B higher. For `*_is_wave` the "medians" are the % of sinusoidal bouts, so `diff` is in percentage points |
| `ci_lo`, `ci_hi` | 95 % bootstrap interval of `diff`; it excludes 0 = a clear difference *between these two recordings* (not between animals) |
| `cliffs_delta` | P(B > A) − P(B < A), from −1 to +1: overlap of the distributions, regardless of units. ≈ 0.15 small, 0.33 medium, ≥ 0.47 large (conventional bounds) |
| `n_a`, `n_b` | values used: syllables or bouts |
| `bouts_a`, `bouts_b` | bouts those values come from: the honest sample size for matched rows |
| `matched` | `n_syllables bands` = compared within bouts of similar length (see "Comparing two recordings"); empty = all values |

**Bout-length mix** (`bouts_pct_1_3`, `bouts_pct_4_7`, …, `bouts_pct_64plus`, in `files.csv`
and compared as recording-level rows): the % of a recording's bouts in each length band
(by syllable count). Raw bout counts grow with recording length and calling rate. The shares
ask whether the animal produces relatively more short or more long bouts, which is what
changes when bouts get chunked differently.
- In `compare_batches` they are compared per animal like `syllables_per_min`.
- Bands with no bout in any recording are skipped.
- The shares sum to 100, so they move together: a gain in one band is a loss elsewhere.
  Read them as one distribution, not as independent findings.
- For the same reason they are left out of the joint "all" profile, where bout length is
  already represented by `n_syllables` and `duration_s`.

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
| drifting up or down? | `f_trend_khz_per_s`, `level_trend_db_per_s` | slope over onset time: of a plain straight line, unless the wave is significant (`*_wave_p` ≤ `wave_alpha`, default 0.05, recorded in `files.csv`); then of the line fitted together with the wave, so an unfinished last cycle is not counted as drift. Matches the line drawn on the sequence pages |
| is there a rhythm? | `*_wave_amp_*`, `*_wave_r2`, `*_wave_p` | best sinusoid (or zigzag, see `*_wave_shape`) on top of the trend. R² = share of the variance left by the line that the wave explains. **Read `*_wave_p` first**: the search over 300 periods gives noise a high R² (median 0.4 at 12 syllables), and `*_wave_p` is a shuffle test of that R² which accounts for the search. Needs 12 syllables |
| is this bout sinusoidal? | `*_is_wave` | 1 = `*_wave_p` ≤ `wave_alpha`, 0 = tested and not (an exact straight line counts as 0), NaN = untested (including insufficient frequency coverage). Its mean is the share of sinusoidal bouts: per recording in `files.csv` (`*_wave_bouts_pct` of `*_wave_tested_bouts`), and compared as a % within length bands in `compare.csv` |
| how fast is the wave? | `*_wave_hz` | cycles per second, **only for significant waves** (NaN otherwise: the best period of a noise wave means nothing). Sinusoids are searched from 2 cycles per bout to 1 cycle per 3 syllable intervals, plus the zigzag (1 cycle per 2 syllables: `*_wave_hz` = half the syllable rate), so the possible rates depend on bout duration and syllable rate: compare within length bands, and check `syllable_rate_hz` too (syllables per cycle = `syllable_rate_hz` / `*_wave_hz`) |
| smooth wave or zigzag? | `*_wave_shape` | for a significant wave: `sine` = smooth wave in time; `zigzag` = up, down, up, … over syllable order, a **regular** alternation (fitted as ±amplitude around the trend, so uneven gaps between syllables do not spoil it; `*_wave_amp_*` = half the up-down step). Empty when not significant. An alternation with breaks (a run of two highs or two lows) is not regular: the shuffle test rejects it, and `*_neighbour_corr` (negative) still shows the tendency. Zigzags count in `*_is_wave` and the share of sinusoidal bouts; `*_is_zigzag` counts them apart |
| is this bout a zigzag? | `*_is_zigzag` | 1 = significant zigzag, 0 = tested and not (sine waves included), NaN = untested. `*_is_wave − *_is_zigzag` marks sine waves. Its mean is the share of zigzag bouts: per recording in `files.csv` (`*_zigzag_bouts_pct`, out of the same `*_wave_tested_bouts`), and compared as a % within length bands in `compare.csv` / `batch_compare.csv`, with tested bout counts balanced as for `*_is_wave` |

Notes:
- The share of sinusoidal bouts depends on bout length (more syllables, more power to detect
  a wave), and pure noise gives about `wave_alpha` (5 %) sinusoidal bouts. Compare it between
  recordings through the length-matched `*_is_wave` rows, not through `files.csv`'s pooled %.
- The zigzag is one extra candidate in the same shuffle test, not a wider band of sinusoids.
  In simulations (24 syllables, 600 paired runs) it left the false-positive rate (5.3 %) and the
  power for weak slow and fast waves (0.42 vs 0.42, 0.46 vs 0.46) unchanged, and found weak
  zigzags (amplitude = noise SD) 70 % of the time, against 0 % before. It is fitted over
  syllable order rather than as a fast sinusoid in time because a time sinusoid matches a
  zigzag only while the syllables are evenly spaced (one sinusoid at that rate missed a zigzag
  with 15 % gap jitter, and a band of them only just caught one at 30 %, p = 0.05; the
  order-based candidate found both at p = 0.005).
  `sequence_features(...; zigzag=false)` gives the previous search; a fixed `--wave-band`
  searches its band as given, without the zigzag.
- Differences and neighbour pairs never span a syllable without a valid value.
- dB differences are already ratios, so the intensity columns have no %-versions.
- Step-size columns (mean |Δ|, RAP, RMS second difference, residual SD) were dropped. On
  mixed synthetic sequences they correlate ≥ 0.9 with each other and with the spread and
  neighbour correlation, which together carry the same information.
- A slow level trend can be the mouse moving relative to the microphone, not a vocal change.
- Within-syllable (frame-to-frame) variability is a different scale: `jitter_rap_pct`
  (frequency) and `shimmer_apq3_pct` (intensity).
- `compare_files` compares (within length-matched bouts) at bout level `*_within_sd_*`, `*_neighbour_corr` and the trends,
  `f_abs_dev_pct` and `level_abs_dev_db` at syllable level, and `f_dev_mad_khz` and
  `level_dev_mad_db` at recording level.
