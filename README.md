# USVPipeline (sketch)

Detection, bout segmentation, per-syllable features, and individual ("speaker")
discrimination for mouse USVs, in Julia.

```
./
  src/USVPipeline.jl     module entry
  src/H5Wav.jl           HDF5 (GUI recordings) → WAV converter, standalone (no Flux)
  src/audio.jl           WAV I/O, band-limited STFT, noise floor
  src/detect.jl          Part 1a  detection (USV "VAD"), click rejection
  src/bouts.jl           Part 1b  ISI threshold (Otsu on log-ISI) + bout segmentation
  src/features.jl        Part 3a  contour (Legendre) + jitter / shimmer / HNR analogues
  src/speaker.jl         Part 2   ECAPA-lite embedder, batch-effect correction, evaluation
  src/analysis.jl        Part 3b  manifest runner, CSV output, signed group comparisons
  scripts/validate_contour.jl   contour features vs pseudodata ground truth (axis_project)
  scripts/simulate.jl           synthetic multi-mouse / multi-day recordings
  scripts/demo_synthetic.jl     end-to-end check of all three parts
  scripts/h5_to_wav.jl          command-line HDF5 → WAV conversion
  scripts/detect_bouts.jl       bout onset/offset timestamps only (no features)
  scripts/plot_bouts.jl         visual check: ISI histogram + spectrogram pages with bouts
  test/test_h5wav.jl            converter tests on several HDF5 layouts
  test/test_wavesurfer.jl       WaveSurfer export tests (+ WaveSurfer's own files, optional)
```

## Running

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/validate_contour.jl /path/to/axis_project/pseudodata_261030
julia --project=. -t 4 scripts/demo_synthetic.jl /path/to/scratch_dir
```

On real data, list the recordings in a manifest CSV, one row per WAV file:

| column | meaning | example |
|---|---|---|
| `path` | WAV file (absolute, or relative to where Julia runs) | `wav/m03_d2_sweep_0001.wav` |
| `mouse_id` | integer animal ID | `3` |
| `batch_id` | integer recording condition you want to correct for: day, rig or mic | `2` |
| `group` | experimental group, for `compare_groups` (any text) | `KO` |

```csv
path,mouse_id,batch_id,group
wav/m01_d1_sweep_0001.wav,1,1,WT
wav/m02_d1_sweep_0001.wav,2,1,KO
wav/m01_d2_sweep_0001.wav,1,2,WT
```

Extra columns are carried into the output tables. Several WAVs of the same mouse and
batch (e.g. several WaveSurfer sweeps) are fine as separate rows. Batch corrections need
several mice per batch.

```julia
include("src/USVPipeline.jl"); using .USVPipeline
results, syl, bts, info = run_manifest("manifest.csv"; outdir="out")
compare_groups(syl, :center_khz; a="control", b="treated")   # signed b − a, animal-level CI
```

## Bout timestamps only

When only bout boundaries are needed (no syllable boxes, no features):

```bash
julia --project=. scripts/detect_bouts.jl wav_out/ bouts.csv [--isi-threshold=0.25] [--pad-ms=5] [--min-syllables=2]
```

To check the result by eye:

```bash
julia --project=. scripts/detect_bouts.jl wav_out/ bouts.csv --syllables=syl.csv
julia --project=. scripts/plot_bouts.jl bouts.csv plots/ --syllables=syl.csv --files=m01,m07
```

- `plots/isi_histogram.png` shows the gaps between consecutive syllables (log scale) with
  the bout threshold. Two clear humps with the line in the valley means the threshold is
  sensible. If there is one hump, or the line cuts through a hump, set `--isi-threshold`.
- `plots/<file>_pNN.png` shows the spectrogram (30–110 kHz, dB above the noise floor). Above
  it, syllables are blue ticks and bouts are numbered orange bars; bout edges are orange
  lines. Use `--t0/--t1` for a time window, `--row-s/--rows` for layout, and `--max-pages`
  for long recordings.

The bout CSV has one row per bout: `file, bout, onset_s, offset_s, duration_s, n_syllables`.
Syllables are still detected internally, because a bout is defined by the gaps between
them. The bout threshold is fitted once over all input files. On the synthetic demo set
(300 true bouts), all 300 were matched one-to-one, with 1 false extra. Onset error was
+0.35 ms (median) and 95% of offsets were within 0.5 ms.

## HDF5 → WAV

### WaveSurfer recordings

WaveSurfer `.h5` files are recognised automatically. There is one WAV per sweep,
`<file>_sweep_0001.wav`, ….

```bash
julia --project=. scripts/h5_to_wav.jl ws_data/ wav_out/                     # whole folder
julia --project=. scripts/h5_to_wav.jl rec_0001.h5 wav_out/ --channels=AI0 --join-sweeps
```

- **Default `--units=counts`:** raw Int16 ADC counts → 16-bit PCM, bit-exact. The ADC
  polynomial is essentially linear (≈0.32 mV/count, ~10⁻¹⁴ cubic term), so nothing is lost
  for acoustic analysis.
- **`--units=native`:** float32 in each channel's unit, computed like
  `ws.loadDataFile(…,'double')`: polynomial(`AIScalingCoefficients`, counts) / `AIChannelScales`.
  Old files without coefficients can only be exported as counts.
- **Sample rate** comes from the header. For versions < 0.9125 it is corrected to the rate
  the board actually ran at, 100 MHz / floor(100 MHz / fs), as WaveSurfer's loader does.
  Rates that don't divide 100 MHz are not what you typed: 300 kHz runs at **300,300.3 Hz**
  (100 MHz / 333). 250 kHz is exact. The WAV header holds an integer rate; the exact
  value is logged as `fs_exact` in `conversion_log.csv`.
- **Both header styles** are handled: `header/AI…` (≥ 0.9125) and `header/Acquisition/…`
  (older). Only active channels are exported, named as in the header. `digitalScans`
  are not exported.
- **`--join-sweeps`** concatenates sweeps without representing the gaps between them.

Tests: `julia --project=. test/test_wavesurfer.jl`. Set `WAVESURFER_TESTDATA` to a checkout
of WaveSurfer's `+ws/+test` folder to also check against its real files, including the
sample-rate assertions from its `LoadDataFileTestCase.m`.

### Other HDF5 layouts

The HDF5 layout is detected, not assumed. Inspect a file first:

```bash
julia --project=. scripts/h5_to_wav.jl --inspect recording.h5
julia --project=. scripts/h5_to_wav.jl recordings/ wav_out/            # whole folder
julia --project=. scripts/h5_to_wav.jl rec.h5 wav_out/ --dataset=/session/mic --fs=300000
```

- **Audio dataset:** the largest numeric 1-D/2-D dataset with ≥10k samples, unless
  `--dataset` is given. Per-channel datasets are stacked with `--dataset=/acq/ch0,/acq/ch1`.
- **Sample rate:** searched as attributes or scalar datasets named `fs`, `sample_rate`,
  `SampleRate_kHz`, … (dataset → parent groups → root), else from a `time` vector.
  The source is logged; pass `--fs` if nothing is found.
- **Channels:** the shorter dimension is the channel axis. HDF5.jl shows h5py's
  `(n, ch)` as `(ch, n)`; this is handled.
- **Values:** Int16/Int32 are copied bit-exact to 16/32-bit PCM. Floats go to float32
  WAV, divided by their peak only if it exceeds 1 (e.g. volts). The factor is logged as `gain`.
- **Large files:** read and written in chunks. Output is split before the 4 GiB WAV limit,
  or every `--segment-s` seconds.
- **Log:** folder mode writes `conversion_log.csv` and skips files that fail, reporting them.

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
