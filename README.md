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
  src/analysis.jl        Part 3b  manifest runner, CSV output, signed group comparisons
  scripts/validate_contour.jl   contour features vs pseudodata ground truth (axis_project)
  scripts/simulate.jl           synthetic multi-mouse / multi-day recordings
  scripts/demo_synthetic.jl     end-to-end check of all three parts
```

## Running

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/validate_contour.jl /path/to/axis_project/pseudodata_261030
julia --project=. -t 4 scripts/demo_synthetic.jl /path/to/scratch_dir
```

On real data:

```julia
include("src/USVPipeline.jl"); using .USVPipeline
# manifest.csv: path, mouse_id, batch_id, group   (mouse_id/batch_id as integers)
results, syl, bts, info = run_manifest("manifest.csv"; outdir="out")
compare_groups(syl, :center_khz; a="control", b="treated")   # signed b − a, animal-level CI
```

## Design notes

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
  `center = c0`, `sweep = 2·c1`, `arch = −1.5·c2`.
- **Level- and spectrum-shape features are channel-sensitive** (harmonic ratio especially:
  a microphone tilt of a few dB per 10 kHz moves the 2f/f ratio by tens of dB). Use
  `batch_center` before comparing them, if batches are crossed with groups.
