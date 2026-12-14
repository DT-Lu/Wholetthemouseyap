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
```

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
  `center = c0`, `sweep = 2·c1`, `arch = −1.5·c2`.
- **Level- and spectrum-shape features are channel-sensitive** (harmonic ratio especially:
  a microphone tilt of a few dB per 10 kHz moves the 2f/f ratio by tens of dB). Use
  `batch_center` before comparing them, if batches are crossed with groups.
