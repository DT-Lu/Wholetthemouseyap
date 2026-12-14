# Part 3b — Dataset-level pipeline and signed comparisons.
#
# Input is a list of recordings, no manifest file: either paths (.h5 WaveSurfer or .wav)
# or NamedTuples with at least `path` (optionally `channel`, `mouse_id`, `batch_id`, `group`).
#
# run_files:
#   pass 1  per file: load → noise floors → detect → per-syllable features
#   pool    ISIs over all files → one bout threshold for the dataset
#   pass 2  bouts per file (timing only, no audio needed)
# compare_files(a, b): run_files on two recordings, then signed B − A per feature.
# Outputs syllables.csv, bouts.csv (and compare.csv) in `outdir`.

Base.@kwdef struct PipelineParams
    detect::DetectParams = DetectParams()
    feature::FeatureParams = FeatureParams()
    isi_default::Float64 = 0.25        # s, used when the ISI histogram is not bimodal
end

struct FileResult
    meta::NamedTuple
    fs::Float64
    events::Vector{USVEvent}
    features::Vector{NamedTuple}
    diag::NamedTuple
end

"""Detection + features for one in-memory signal."""
function process_signal(x::AbstractVector, fs; pp::PipelineParams=PipelineParams(), meta=(;))
    events, diag = detect_usv(x, fs; dp=pp.detect)
    ffloor = noise_floor(x, fs, pp.feature.spec)
    feats = NamedTuple[syllable_features(x, fs, e; fp=pp.feature, floor=ffloor) for e in events]
    d = (baseline_db=diag.baseline_db, n_clicks_rejected=diag.n_clicks_rejected,
         n_short_rejected=diag.n_short_rejected)
    return FileResult(meta, Float64(fs), events, feats, d)
end

"""
    run_files(files; channel=1, outdir=nothing, pp=PipelineParams()) -> (results, syllables, bouts, isi_info)

`files` is a vector of paths, or of NamedTuples with at least `path`. Missing metadata is
filled in: `file` (basename), `channel` (default `channel`), `mouse_id` (= file index),
`batch_id` (= 1), `group` (= file name without extension).
"""
function run_files(files::AbstractVector; channel::Int=1, outdir=nothing,
                   pp::PipelineParams=PipelineParams())
    results = FileResult[]
    for (i, f) in enumerate(files)
        r = f isa AbstractString ? (path=String(f),) : f
        name = basename(r.path)
        meta = merge((file=name, channel=channel, mouse_id=i, batch_id=1,
                      group=splitext(name)[1]), r)
        x, fs = load_audio(meta.path; channel=meta.channel)
        meta = merge(meta, (recording_s=length(x) / fs,))
        push!(results, process_signal(x, fs; pp, meta))
        @info "$name (ch $(meta.channel), $(round(meta.recording_s; digits=1)) s): $(length(results[end].events)) syllables"
    end
    syl, bts, info = assemble_tables(results; pp)
    if outdir !== nothing
        mkpath(outdir)
        CSV.write(joinpath(outdir, "syllables.csv"), syl)
        CSV.write(joinpath(outdir, "bouts.csv"), bts)
    end
    return results, syl, bts, info
end

const COMPARE_SYLLABLE_FEATURES = (:duration_ms, :center_khz, :sweep_khz, :arch_khz,
    :bandwidth_khz, :f_min_khz, :f_max_khz, :jitter_rap_pct, :shimmer_apq3_pct,
    :hnr_db, :harmonic_ratio_db, :ridge_spread_khz, :flatness, :snr_db, :amp_mean_db)
const COMPARE_BOUT_FEATURES = (:n_syllables, :duration_s, :syllable_rate_hz, :mean_isi_ms,
    :cv_isi, :duty_cycle, :amp_mean_db)

"""Cliff's delta: P(b > a) − P(b < a). −1 … +1, sign = direction of B relative to A."""
function cliffs_delta(a::AbstractVector, b::AbstractVector)
    s = 0
    for y in b, x in a
        s += (y > x) - (y < x)
    end
    return s / (length(a) * length(b))
end

"""
    compare_files(file_a, file_b; channel=1, channel_b=channel, label_a, label_b,
                  features, bout_features, outdir=nothing, nboot=5000, seed=1, pp)
        -> (table, results, syllables, bouts, isi_info)

Compare two recordings (.h5 WaveSurfer or .wav) directly. Both files are detected with the
same settings and share one bout (ISI) threshold. For each feature, the result row holds:
the medians of A and B, the signed difference `diff = median(B) − median(A)`, a 95%
bootstrap CI (resampling syllables / bouts within each file), Cliff's delta and the counts.
Call rate (syllables per minute) and the bout count are added as single-value rows.

With one file per side, the CI describes these two recordings only: syllables of one
mouse in one session are not independent samples of that mouse, so it is not evidence about
the animals or the conditions. Use several recordings per side with `compare_groups` for that.
"""
function compare_files(file_a::AbstractString, file_b::AbstractString; channel::Int=1,
                       channel_b::Int=channel,
                       label_a::AbstractString=splitext(basename(file_a))[1],
                       label_b::AbstractString=splitext(basename(file_b))[1],
                       features=COMPARE_SYLLABLE_FEATURES, bout_features=COMPARE_BOUT_FEATURES,
                       outdir=nothing, nboot::Int=5000, seed::Int=1,
                       pp::PipelineParams=PipelineParams())
    if label_a == label_b
        label_a, label_b = "A", "B"
    end
    files = [(path=String(file_a), channel=channel, mouse_id=1, group=String(label_a)),
             (path=String(file_b), channel=channel_b, mouse_id=2, group=String(label_b))]
    results, syl, bts, info = run_files(files; outdir, pp)
    rng = Xoshiro(seed)
    table = NamedTuple[]
    function addrow(level, rows, f)
        hasf(r) = haskey(r, f) && getproperty(r, f) isa Real && !isnan(getproperty(r, f))
        va = Float64[getproperty(r, f) for r in rows if r.mouse_id == 1 && hasf(r)]
        vb = Float64[getproperty(r, f) for r in rows if r.mouse_id == 2 && hasf(r)]
        if isempty(va) || isempty(vb)
            push!(table, (level=level, feature=String(f), median_a=isempty(va) ? NaN : median(va),
                          median_b=isempty(vb) ? NaN : median(vb), diff=NaN, ci_lo=NaN, ci_hi=NaN,
                          cliffs_delta=NaN, n_a=length(va), n_b=length(vb)))
            return
        end
        boots = [median(rand(rng, vb, length(vb))) - median(rand(rng, va, length(va))) for _ in 1:nboot]
        push!(table, (level=level, feature=String(f), median_a=median(va), median_b=median(vb),
                      diff=median(vb) - median(va), ci_lo=quantile(boots, 0.025),
                      ci_hi=quantile(boots, 0.975), cliffs_delta=cliffs_delta(va, vb),
                      n_a=length(va), n_b=length(vb)))
    end
    ra, rb = results
    nb(r) = isempty(r.events) ? 0 : length(unique(segment_bouts(r.events, info.threshold_s)))
    for (name, fa, fb) in (("syllables_per_min", 60length(ra.events) / ra.meta.recording_s,
                                                  60length(rb.events) / rb.meta.recording_s),
                           ("n_syllables", length(ra.events), length(rb.events)),
                           ("n_bouts", nb(ra), nb(rb)))
        push!(table, (level="recording", feature=name, median_a=Float64(fa), median_b=Float64(fb),
                      diff=Float64(fb - fa), ci_lo=NaN, ci_hi=NaN, cliffs_delta=NaN, n_a=1, n_b=1))
    end
    foreach(f -> addrow("syllable", syl, f), features)
    foreach(f -> addrow("bout", bts, f), bout_features)
    if outdir !== nothing
        CSV.write(joinpath(outdir, "compare.csv"), table)
    end
    return table, results, syl, bts, info
end

"""
    bout_amp_db(features, ids, b) -> Float64

Mean amplitude of bout `b` (dB re 1 signal unit): the syllables' `amp_mean_db` averaged
as linear amplitude, then converted back to dB. NaN when no syllable has a value.
"""
function bout_amp_db(features, ids, b)
    v = [10^(f.amp_mean_db / 20) for (f, i) in zip(features, ids) if i == b && !isnan(f.amp_mean_db)]
    return isempty(v) ? NaN : 20log10(mean(v))
end

"""Pool ISIs, choose the bout threshold, and build syllable / bout tables."""
function assemble_tables(results::Vector{FileResult}; pp::PipelineParams=PipelineParams())
    all_isi = reduce(vcat, (isis(r.events) for r in results); init=Float64[])
    thr, info = isi_threshold(all_isi; default=pp.isi_default)
    syl = NamedTuple[]
    bts = NamedTuple[]
    for (fi, r) in enumerate(results)
        isempty(r.events) && continue
        ids = segment_bouts(r.events, thr)
        meta = merge(r.meta, (file_index=fi,))
        for (i, (e, f)) in enumerate(zip(r.events, r.features))
            push!(syl, merge(meta, (syllable=i, bout=ids[i], onset_s=e.onset, offset_s=e.offset,
                                    duration_ms=1000 * (e.offset - e.onset)), f))
        end
        for b in bout_table(r.events, ids)
            push!(bts, merge(meta, b, (amp_mean_db=bout_amp_db(r.features, ids, b.bout),)))
        end
    end
    return syl, bts, merge(info, (threshold_s=thr, n_isi=length(all_isi)))
end

"""
    batch_center(rows, features; batch=:batch_id) -> rows

Subtract each batch's median from the given features (feature-level batch correction).
Only valid when batches are crossed with the groups you compare; otherwise it removes
the effect you are looking for.
"""
function batch_center(rows::AbstractVector, features; batch::Symbol=:batch_id)
    out = collect(rows)
    for f in features
        for b in unique(getproperty.(rows, batch))
            idx = findall(r -> getproperty(r, batch) == b, out)
            vals = filter(!isnan, [getproperty(out[i], f) for i in idx])
            isempty(vals) && continue
            m = median(vals)
            for i in idx
                out[i] = merge(out[i], NamedTuple{(f,)}((getproperty(out[i], f) - m,)))
            end
        end
    end
    return out
end

"""
    compare_groups(rows, feature; group=:group, a, b, cluster=:mouse_id, nboot=5000, seed=1)

Signed effect of group `b` relative to group `a` on `feature`:
  per-animal median → mean over animals per group → difference (b − a),
with a 95% CI from a cluster bootstrap that resamples *animals* (not syllables: syllables
of one mouse are not independent). Also returns Hedges' g on animal medians.
"""
function compare_groups(rows::AbstractVector, feature::Symbol; group::Symbol=:group, a, b,
                        cluster::Symbol=:mouse_id, nboot::Int=5000, seed::Int=1)
    animal_meds(g) = begin
        sub = filter(r -> getproperty(r, group) == g && !isnan(getproperty(r, feature)), rows)
        ids = unique(getproperty.(sub, cluster))
        [median([getproperty(r, feature) for r in sub if getproperty(r, cluster) == id]) for id in ids]
    end
    ma, mb = animal_meds(a), animal_meds(b)
    (length(ma) < 2 || length(mb) < 2) && return (feature=feature, diff=NaN, ci_lo=NaN, ci_hi=NaN,
                                                  hedges_g=NaN, n_a=length(ma), n_b=length(mb))
    d = mean(mb) - mean(ma)
    rng = Xoshiro(seed)
    boots = [mean(rand(rng, mb, length(mb))) - mean(rand(rng, ma, length(ma))) for _ in 1:nboot]
    sp = sqrt(((length(ma) - 1) * var(ma) + (length(mb) - 1) * var(mb)) / (length(ma) + length(mb) - 2))
    J = 1 - 3 / (4 * (length(ma) + length(mb)) - 9)
    return (feature=feature, diff=d, ci_lo=quantile(boots, 0.025), ci_hi=quantile(boots, 0.975),
            hedges_g=J * d / sp, n_a=length(ma), n_b=length(mb))
end

"""
    bout_samples(results, thr; sp, nbins) -> (samples, refs)

Re-read each file and build one `BoutSample` per bout for the embedding model, plus the
file's log noise floor (for `channel_correct(...; mode=:noise_floor)`). `mouse_id` and
`batch_id` must be integers (or map them before calling).
"""
function bout_samples(results::Vector{FileResult}, thr::Real; sp::SpecParams=SpecParams(),
                      nbins::Int=64, min_frames::Int=8)
    samples = BoutSample[]
    refs = Vector{Float32}[]
    for r in results
        isempty(r.events) && continue
        x, fs = load_audio(r.meta.path; channel=get(r.meta, :channel, 1))
        ref = log_floor(x, fs; sp, nbins)
        ids = segment_bouts(r.events, thr)
        for b in unique(ids)
            X = bout_logspec(x, fs, r.events[ids .== b]; sp, nbins)
            size(X, 2) < min_frames && continue
            push!(samples, BoutSample(X, r.meta.mouse_id, r.meta.batch_id))
            push!(refs, ref)
        end
    end
    return samples, refs
end
