"""
USVPipeline — detection, bout segmentation, per-syllable features and individual
("speaker") discrimination for mouse ultrasonic vocalizations.

  Part 1  detect.jl, bouts.jl   detection (USV "VAD") + ISI-based bout segmentation
  Part 2  speaker.jl            ECAPA-lite embedder, batch-effect correction, evaluation
  Part 3  features.jl, analysis.jl  contour + jitter/shimmer/HNR analogues, signed comparisons
  Annot.  annotations.jl        recording sources: audio + syllable / bout annotations (.jld)
"""
module USVPipeline

using FFTW, Statistics, LinearAlgebra, Random, WAV, CSV, HDF5, JLD
using Flux, Optimisers, ChainRulesCore

include("audio.jl")
include("detect.jl")
include("bouts.jl")
include("features.jl")
include("sequence.jl")
include("speaker.jl")
include("annotations.jl")
include("normalization.jl")
include("analysis.jl")
include("batches.jl")
include("cartography.jl")
include("synthesis.jl")
include("manifest.jl")

export load_audio, load_wavesurfer, wavesurfer_nchannels, wavesurfer_header, SpecParams, spectrogram, spec_frames, noise_floor, band_bins,
       DetectParams, USVEvent, detect_usv,
       isis, isi_threshold, segment_bouts, bout_table,
       FeatureParams, syllable_features, sequence_features,
       BoutSample, bout_logspec, log_floor, channel_correct, fit_standardizer, standardize,
       TrainParams, train_embedder, embed, nap_fit, nap_apply, postprocess,
       eer, verification_eval, batch_leak, closed_set_accuracy,
       PipelineParams, FileResult, process_signal, process_recording, bout_ids, run_files, compare_files,
       file_table, freq_deviation, level_deviation,
       BOUT_LENGTH_BINS, LENGTH_FEATURES, length_bin, length_bin_label, length_matched_difference, band_deviation,
       read_batch_manifest, compare_batches, batch_difference, significant_changes, bh_qvalues, BATCH_RECORDING_FEATURES,
       RHYTHM_FEATURES, BOUT_SHARE_FEATURES, batch_profiles, multivariate_difference, latent_map, bout_map, batch_cartography,
       scan_recordings, build_manifest, write_manifest,
       syllable_params, syllable_envelope, mix_params, synth_syllable, bout_params, mix_bout_params, synth_bout,
       assemble_tables, adjust_quality, batch_center, compare_groups, bout_samples,
       read_jld_syllables, read_jld_bouts, recording_sources, pair_annotation_files, bouts_from_jld

end
