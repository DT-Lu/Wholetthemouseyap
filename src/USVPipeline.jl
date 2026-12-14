"""
USVPipeline — detection, bout segmentation, per-syllable features and individual
("speaker") discrimination for mouse ultrasonic vocalizations.

  Part 1  detect.jl, bouts.jl   detection (USV "VAD") + ISI-based bout segmentation
  Part 2  speaker.jl            ECAPA-lite embedder, batch-effect correction, evaluation
  Part 3  features.jl, analysis.jl  contour + jitter/shimmer/HNR analogues, signed comparisons
  Annot.  annotations.jl        bouts from manual GUI annotations (.jld)
"""
module USVPipeline

using FFTW, Statistics, LinearAlgebra, Random, WAV, CSV, HDF5, JLD
using Flux, Optimisers, ChainRulesCore

include("audio.jl")
include("detect.jl")
include("bouts.jl")
include("features.jl")
include("speaker.jl")
include("analysis.jl")
include("annotations.jl")

export load_audio, load_wavesurfer, wavesurfer_nchannels, SpecParams, spectrogram, spec_frames, noise_floor, band_bins,
       DetectParams, USVEvent, detect_usv,
       isis, isi_threshold, segment_bouts, bout_table,
       FeatureParams, syllable_features,
       BoutSample, bout_logspec, log_floor, channel_correct, fit_standardizer, standardize,
       TrainParams, train_embedder, embed, nap_fit, nap_apply, postprocess,
       eer, verification_eval, batch_leak, closed_set_accuracy,
       PipelineParams, FileResult, process_signal, run_files, compare_files,
       assemble_tables, bout_amp_db, batch_center, compare_groups, bout_samples,
       read_jld_syllables, pair_annotation_files, bouts_from_jld, write_bout_jld

end
