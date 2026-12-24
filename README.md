# Who let the mouse yap: comparing mouse USV recordings

Compares ultrasonic vocalizations between two groups of recordings (control vs treated, day 1
vs day 7, …): which features changed, in which direction, by how much, and whether the change
holds across animals.

This page takes you from a folder of recordings to a result. Methods, options and the meaning
of every column are in [docs/reference.md](docs/reference.md).

**In short**

| step | Windows | terminal |
|---|---|---|
| [1. Install](#1-install-once) (once) | – | `julia --project=. -e "using Pkg; Pkg.instantiate()"` |
| [2. Arrange the files](#2-arrange-the-files) | one folder per group | |
| [3. Check the bouts](#3-check-detection-and-bouts-before-comparing) | `run_bouts.bat`, `run_plot.bat` | `bouts_from_jld.jl`, `plot_bouts.jl` |
| [4. Write the manifest](#4-write-the-manifest) | `run_make_manifest.bat` | `make_manifest.jl` |
| [5. Compare](#5-compare) | – (needs the manifest) | `compare_batches.jl` |
| [6. Plot](#6-plot) | `run_plot.bat` | `plot_bouts.jl` |
| [7. Read the result](#7-read-the-result) | | |

Only two recordings? See [Comparing just two recordings](#comparing-just-two-recordings).

## Before you start: is the comparison fair?

The software cannot repair these afterwards.

- **The animal is the sample, not the syllable.** Ten thousand syllables from three mice are
  n = 3. Too few animals cannot reach significance, however large the effect:

  | design | animals | smallest possible p |
  |---|---|---|
  | unpaired | 3 vs 3 | 0.10 |
  | unpaired | 4 vs 4 | 0.029 |
  | unpaired | 5 vs 5 | 0.0079 |
  | paired (same mice in both groups) | 5 | 0.0625 |
  | paired | 6 | 0.031 |
  | paired | 8 | 0.0078 |

  About 30–40 features are tested together with FDR correction. For *one* changed feature to
  survive that, plan about 7 vs 7 animals unpaired, or 10–11 mice paired.
- **Do not mix group with rig or day.** If all controls were recorded on Monday and all
  treated on Tuesday, a treatment effect and a Tuesday effect look the same. Record both groups
  in every session.
- **Keep microphone, gain and distance the same.** `snr_db`, `harmonic_ratio_db`, jitter and
  shimmer depend on them.
- **Get syllables and bouts the same way in both groups.** Annotated controls against
  automatically detected treated recordings compares the annotator with the detector. If you
  annotate by hand, do it blind to the group.
- **Choose your main features before you look.** With this many, something always looks interesting.

## 1. Install (once)

Install [Julia](https://julialang.org/downloads/) (tested with 1.12). In a terminal in this folder:

```bash
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

## 2. Arrange the files

One folder per group. Annotations sit next to their recording and are found by name:

```
experiment/
  control/
    m1.h5            WaveSurfer recording (.wav also works)
    m1.jld           optional: syllables annotated in the GUI
    m1_bouts.jld     optional: annotated bouts
    m2.h5
  treated/
    m1.h5
    m2.h5
```

| next to `m1.h5` | syllables | bouts |
|---|---|---|
| nothing | detected automatically | split at long gaps (threshold chosen from the data) |
| `m1.jld` | your annotation | split at long gaps |
| `m1.jld` and `m1_bouts.jld` | your annotation | your annotation |

- **Keep recordings without any calls.** Zero is data: leaving them out inflates the calling rate.
- Several recordings of one mouse in one group are fine; they are pooled into one animal.

## 3. Check detection and bouts before comparing

Every number depends on this step. In a terminal, list the recordings of **both** groups, so
they share one bout threshold as in the comparison:

```bash
julia --project=. scripts/bouts_from_jld.jl experiment/control/m1.h5 experiment/treated/m1.h5 --channel=1 --outdir=check
```

```bash
julia --project=. scripts/plot_bouts.jl check --max-pages=3
```

Or double-click `run_bouts.bat`, then `run_plot.bat`. The file window selects from one folder at a
time, so run it once per group; each group then gets its own automatic threshold, which is fine
for looking at the detection. Results go to `bouts_out` in that folder.

`--max-pages=3` draws the first pages only; without it the entire recording is drawn, which
takes long for long recordings.

Look in `check` and `check/plots`:

| look at | good | if not |
|---|---|---|
| `<recording>_pNN.png` | blue ticks sit on the calls; few on noise, few calls missed | annotate the syllables in the GUI, for **all** recordings |
| `isi_histogram.png` | two humps, dashed line in the valley | set the threshold (below) or annotate bouts |
| `files.csv`: `syllable_source`, `bout_source` | the same in both groups | add the missing annotations |
| `files.csv`: `n_qc_pass` / `n_syllables` | high, and similar in both groups | many calls are too faint or short to measure; a gap between the groups biases every acoustic feature |

`--threshold=150` (ms) on `bouts_from_jld.jl` tries another bout threshold.
`compare_batches.jl` has no such option: it chooses the threshold itself and prints it. To fix
the boundaries for the comparison, supply `X_bouts.jld` files.

## 4. Write the manifest

The manifest says which recording belongs to which group and which mouse. Double-click
`run_make_manifest.bat` and select `experiment`, or:

```bash
julia --project=. scripts/make_manifest.jl experiment --order=control,treated --channel=1
```

This writes `experiment/manifest.csv`:

| path | batch | mouse_id | channel |
|---|---|---|---|
| control/m1.h5 | control | m1 | 1 |
| control/m2.h5 | control | m2 | 1 |
| treated/m1.h5 | treated | m1 | 1 |
| treated/m2.h5 | treated | m2 | 1 |

`--order` puts the reference group first; every difference is **second − first**. Without it
the order is alphabetical.

**Check `mouse_id` by eye. It decides the statistics.**

| your experiment | what `mouse_id` must be | how |
|---|---|---|
| same mice in both groups (paired) | the same ID in both groups | automatic when the file names match |
| different mice (unpaired) | a different ID for every mouse | `--mouse=stem` (file name = ID), if no name occurs twice |
| the ID is part of the name (`m1_day7.h5`) | `m1` | `--mouse="(m\d+)"` |

> ⚠️ **Same file name means same mouse.** If `control/rec1.h5` and `treated/rec1.h5` are
> *different* animals, the tool still pairs them and the result is wrong. Rename the files, or
> edit `mouse_id` (e.g. `c1`, `t1`).

Without a `mouse_id` column you get differences only, with no p-values.

## 5. Compare

```bash
julia --project=. scripts/compare_batches.jl experiment/manifest.csv
```

Results go to `experiment/compare_batches_out`. Check the first lines of the printout: design
(`paired` / `unpaired`), number of animals per group, and bout threshold.

`run_compare_batches.bat` lets you pick files without a manifest. It knows no mouse IDs, so it
gives **no p-values**; use it for a quick look only.

Useful options:
- `--design=paired`: some mice were recorded in only one group; use the others.
- `--adjust-quality`: adds jitter, shimmer and HNR corrected for loudness and call shape. Use
  it to check whether a voice-quality difference is only a difference in SNR.
- `--fdr=0.05`: the significance level.

## 6. Plot

`compare_batches.jl` has already drawn three figures. The rest come from `run_plot.bat`
(select `compare_batches_out`), or:

```bash
julia --project=. scripts/plot_bouts.jl experiment/compare_batches_out --max-pages=1
```

All figures are in `compare_batches_out/plots`.

## 7. Read the result

In this order:

1. **Is the test able to find anything?** The printout gives the smallest attainable p and
   says "Too few contributors for significance" when it cannot. Then report effect sizes and
   intervals, not significance.
2. **Did the calls change at all?** `batch_multivariate.csv`, row `all`: one test over every
   feature together. It can find many small shifts that no single feature shows.
3. **Which features changed?** `batch_compare.csv` and `batch_effects.png`.

   | column | meaning |
   |---|---|
   | `diff` | second − first group, in the feature's unit. **+** = higher in the second group |
   | `ci_lo`, `ci_hi` | 95 % interval over animals |
   | `hedges_g` | effect size in SD (paired designs: Cohen's dz) |
   | `q`, `significant` | p after correction for testing many features. **Use this, not `p`** |
   | `units_a`, `units_b` | animals that contributed: check that it is not just two or three |

4. **Is it every animal, or one outlier?** `batch_significant.png` shows a dot per animal.
5. **What does it sound like?** `cartography_syllables.png` and `cartography_bouts.png` show
   real calls along the direction of change.
6. **Go back to the spectrograms** of a few calls behind the result before you believe it.

### Which figure answers which question

| question | figure |
|---|---|
| Which features differ, and how strongly? | `batch_effects.png` |
| Do the individual animals agree? | `batch_significant.png` |
| Do the animals separate by group overall? | `batch_map.png` |
| In which direction did the calls move, and what do such calls look like? | `cartography_*.png` |
| Do they call more? Are the bouts longer? | `recording_summary.png`, `bout_size.png` |
| Is a bout feature different at the *same* bout length? | `bout_length.png` |
| Is the pattern within a bout different (drift, wave, zigzag)? | `bout_dynamics.png`, `<recording>_seq_pNN.png` |
| How does each syllable feature spread per recording? | `syllable_features.png` |

### Reading the cartography

- **(a)** Every dot is a call. Left to right is the direction from the first group to the
  second. Strong overlap is normal: groups differ on average, not call by call. The five
  numbered types each show one real call per group, and the % of the group's calls of that type.
- **(b)** Real calls from the "first-group-like" end to the "second-group-like" end.
- **(c)** The features that make up that direction.
- **(d)** Does each animal move the same way? Orange near +1, where there is little grey: yes.
  Orange spread like the grey: the group average is not a shared change.

The cartography illustrates; it is not a test. Quote p-values from `batch_compare.csv` and
`batch_multivariate.csv`.

### Common misreadings

- **Longer bouts change other features too.** Most features depend on bout length, so they are
  compared between bouts of similar length (marked ≈ in the printout). Bout length itself is
  reported by `n_syllables`, `duration_s` and `bouts_pct_*`.
- **The `bouts_pct_*` shares sum to 100 %.** More long bouts means fewer short ones: one finding, not two.
- **Related features move together.** `center_khz`, `f_min_khz` and `f_max_khz` rising is one
  finding: higher pitch.
- **Jitter, shimmer and HNR follow SNR.** If `snr_db` differs too, rerun with `--adjust-quality`.
- **"Not significant" is not "no difference".** Look at the width of the interval.

### What to report

- design, animals per group, recordings per animal;
- how syllables and bouts were obtained (annotated or detected), and the bout threshold;
- `diff`, its 95 % interval, effect size and q for each feature you name, and how many features
  were tested;
- the joint test (p, number of features);
- the version of this code (`git rev-parse --short HEAD`).

## Comparing just two recordings

Double-click `run_compare.bat`, or (the `1` is the microphone channel):

```bash
julia --project=. scripts/compare_h5.jl A.h5 B.h5 1 out
```

Then double-click `run_plot.bat` and select the results folder. `cartography_syllables.png` and
`cartography_bouts.png` show which way the calls move from A to B, with real calls as examples.

This says how two *files* differ (B − A). It says nothing about animals or treatments: any two
recordings of the same mouse differ too.

## When something goes wrong

| message or symptom | cause and fix |
|---|---|
| `channel N requested, file has M active analog channel(s)` | only recorded channels are counted: with one active input, use `--channel=1` |
| almost no syllables, or noise everywhere | often the wrong channel; look at the spectrogram pages and try another |
| `syllable box(es) end after the recording` | the `.jld` belongs to another recording, or the sampling rate is wrong |
| `look like bout file(s) but match no recording` | rename the file to `<recording>_bouts.jld` |
| `partial overlap in mouse IDs` | some mice are in one group only: fix a typo in the IDs, or use `--design=paired` |
| `give mouse_id for every recording or for none`, `empty mouse_id` | fill in every row of the manifest |
| `needs exactly two batch labels` | the comparison takes two groups; write one manifest per pair of groups |
| `No mouse IDs: descriptive recording comparison only` | add `mouse_id` to get p-values |
| many empty (NaN) features | calls too faint or short (`qc_reason` in `syllables.csv`), or bouts too short for the pattern features (waves need 12 syllables) |

## More

[docs/reference.md](docs/reference.md) covers:
- [how to read each feature](docs/reference.md#how-to-read-each-feature);
- [the statistics](docs/reference.md#comparing-two-batches-of-recordings);
- [quality control and normalization](docs/reference.md#acoustic-quality-and-normalization);
- [the example atlas](docs/reference.md#example-atlas-what-a-difference-looks-like) (`plot_atlas.jl`:
  real calls morphed into each other; its synthetic tiles are illustrations, never data);
- using the pipeline from Julia, and running the tests.
