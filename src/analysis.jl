# Part 3b — Dataset-level pipeline and signed comparisons.
#
# Input is a list of recordings, no manifest file: paths (.h5 WaveSurfer, .wav, X.jld,
# X_bouts.jld; files of one recording are grouped by name, see annotations.jl) or
# NamedTuples with at least `path` (optionally `channel`, `mouse_id`, `batch_id`, `group`).
#
# run_files:
#   pass 1  per recording: syllables from X.jld if present, else detected from the audio;
#           per-syllable features when the audio is there
#   pool    ISIs over the recordings without X_bouts.jld → one bout threshold
#   pass 2  bouts per recording: X_bouts.jld if present, else the ISI threshold
# compare_files(a, b): run_files on two recordings, then signed B − A per feature.
# Outputs syllables.csv, bouts.csv, files.csv (and compare.csv) in `outdir`.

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
    bouts::Union{Nothing,Vector{NTuple{2,Float64}}}   # annotated bouts, or nothing (ISI rule)
end
FileResult(meta, fs, events, features, diag) = FileResult(meta, fs, events, features, diag, nothing)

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
    process_recording(src; channel=1, pp=PipelineParams(), meta=(;)) -> FileResult

One recording from its sources (`recording_sources`): syllables from `src.jld` if present
(no detection), else `detect_usv` on the audio; bouts from `src.bouts` if present;
features for every syllable when the audio is available.
"""
function process_recording(src::RecordingSource; channel::Int=1, pp::PipelineParams=PipelineParams(),
                           meta=(;))
    x, fs, rec_s = nothing, NaN, NaN
    if src.audio !== nothing
        x, fs = load_audio(src.audio; channel)
        rec_s = length(x) / fs
    end
    if src.jld !== nothing
        events = read_jld_syllables(src.jld)
        diag = (baseline_db=NaN, n_clicks_rejected=0, n_short_rejected=0)
        overlaps = count(<(0), isis(events))
        overlaps > 0 && @warn "$(src.name): $overlaps overlapping syllable box pair(s); kept in the same bout"
        late = count(e -> e.offset > rec_s, events)
        x !== nothing && late > 0 &&
            @warn "$(src.name): $late syllable box(es) end after the recording ($(round(rec_s; digits=2)) s): wrong channel/sampling rate, or wrong audio file?"
    else
        events, d = detect_usv(x, fs; dp=pp.detect)
        diag = (baseline_db=d.baseline_db, n_clicks_rejected=d.n_clicks_rejected,
                n_short_rejected=d.n_short_rejected)
    end
    bouts = src.bouts === nothing ? nothing : read_jld_bouts(src.bouts)
    feats = NamedTuple[_NAN_FEATURES for _ in events]
    if x !== nothing
        ffloor = noise_floor(x, fs, pp.feature.spec)
        for (i, e) in enumerate(events)
            e.offset <= rec_s && (feats[i] = syllable_features(x, fs, e; fp=pp.feature, floor=ffloor))
        end
    end
    meta = merge(meta, (recording_s=rec_s,
                        syllable_source=src.jld === nothing ? "detected" : "annotated",
                        bout_source=src.bouts === nothing ? "isi" : "annotated",
                        audio=something(src.audio, ""), jld=something(src.jld, ""),
                        bouts_jld=something(src.bouts, "")))
    return FileResult(meta, Float64(fs), events, feats, diag, bouts)
end

"""
    bout_ids(r::FileResult, threshold_s) -> Vector{Int}

Bout of every syllable: annotated bouts (bout containing the syllable's midpoint; 0 if
none) or, without bout annotations, `segment_bouts` with the ISI threshold.
"""
function bout_ids(r::FileResult, thr)
    isempty(r.events) && return Int[]
    r.bouts === nothing && return segment_bouts(r.events, thr)
    ids = zeros(Int, length(r.events))
    for (i, e) in enumerate(r.events)
        m = (e.onset + e.offset) / 2
        j = findfirst(b -> b[1] <= m <= b[2], r.bouts)
        j === nothing || (ids[i] = j)
    end
    return ids
end

"""
    run_files(files; channel=1, threshold=nothing, outdir=nothing, pp=PipelineParams())
        -> (results, syllables, bouts, isi_info)

`files` is a vector of paths, or of NamedTuples with at least `path`. Paths may be audio
(.h5/.wav), `X.jld` or `X_bouts.jld`; the files of one recording are grouped by name and
used as described in annotations.jl (annotated syllables/bouts win over detection).
Missing metadata is filled in: `file` (recording name), `channel` (default `channel`),
`mouse_id` (= recording index), `batch_id` (= 1), `group` (= recording name).
`threshold` (s) fixes the ISI bout threshold instead of choosing it from the data.
"""
function run_files(files::AbstractVector; channel::Int=1, threshold=nothing, outdir=nothing,
                   pp::PipelineParams=PipelineParams())
    entries = if all(f -> f isa AbstractString, files)
        [(s, (;)) for s in recording_sources(files)]
    else
        [(only(recording_sources([f isa AbstractString ? f : f.path])),
          f isa AbstractString ? (;) : f) for f in files]
    end
    results = FileResult[]
    for (i, (src, r)) in enumerate(entries)
        meta = merge((file=src.name, path=something(src.audio, src.jld), channel=channel,
                      mouse_id=i, batch_id=1, group=src.name), r)
        res = process_recording(src; channel=meta.channel, pp, meta)
        push!(results, res)
        m = res.meta
        @info "$(src.name): $(length(res.events)) syllables ($(m.syllable_source))" *
              (res.bouts === nothing ? "" : ", $(length(res.bouts)) annotated bouts") *
              (src.audio === nothing ? ", no audio: timestamps only" :
               " — ch $(m.channel), $(round(m.recording_s; digits=1)) s")
    end
    syl, bts, info = assemble_tables(results; pp, threshold)
    if outdir !== nothing
        mkpath(outdir)
        CSV.write(joinpath(outdir, "syllables.csv"), syl)
        CSV.write(joinpath(outdir, "bouts.csv"), bts)
        CSV.write(joinpath(outdir, "files.csv"), file_table(results, syl, bts; threshold_s=info.threshold_s))
    end
    return results, syl, bts, info
end

"""
One row per recording: sources, length, counts, per-minute rates, and the ISI bout
threshold used (`bout_threshold_s`; NaN where bouts are annotated).
"""
function file_table(results::Vector{FileResult}, syl, bts; threshold_s::Real=NaN)
    rows = NamedTuple[]
    for r in results
        m = r.meta
        nb = count(b -> b.file == m.file, bts)
        nout = count(s -> s.file == m.file && s.bout == 0, syl)
        push!(rows, (file=m.file, syllable_source=m.syllable_source, bout_source=m.bout_source,
                     audio=m.audio, jld=m.jld, bouts_jld=m.bouts_jld,
                     channel=m.audio == "" ? 0 : m.channel, recording_s=m.recording_s,
                     n_syllables=length(r.events), n_bouts=nb, n_outside_bouts=nout,
                     syllables_per_min=60length(r.events) / m.recording_s,
                     bouts_per_min=60nb / m.recording_s,
                     bout_threshold_s=m.bout_source == "isi" ? Float64(threshold_s) : NaN))
    end
    return rows
end

const COMPARE_SYLLABLE_FEATURES = (:duration_ms, :center_khz, :sweep_khz, :slope_khz_per_s, :arch_khz,
    :bandwidth_khz, :f_min_khz, :f_max_khz, :jitter_rap_pct, :shimmer_apq3_pct,
    :hnr_db, :harmonic_ratio_db, :ridge_spread_khz, :flatness, :snr_db)
const COMPARE_BOUT_FEATURES = (:n_syllables, :duration_s, :syllable_rate_hz, :mean_isi_ms,
    :cv_isi, :duty_cycle, :ibi_before_s, :f_dev_mad_khz, :f_dev_pct)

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

Compare two recordings directly. Each side may be given by any of its files (X.h5 / X.wav,
X.jld, X_bouts.jld): syllables come from X.jld when it exists (no detection), else both are
detected with the same settings; bouts come from X_bouts.jld when it exists, else from one
ISI threshold shared by the sides without bout annotations. For each feature, the result row holds:
the medians of A and B, the signed difference `diff = median(B) − median(A)`, a 95%
bootstrap CI (resampling syllables / bouts within each file), Cliff's delta and the counts.
Call rate (syllables per minute) and the bout count are added as single-value rows.

With one file per side, the CI describes these two recordings only: syllables of one
mouse in one session are not independent samples of that mouse, so it is not evidence about
the animals or the conditions. Use several recordings per side with `compare_groups` for that.
"""
function compare_files(file_a::AbstractString, file_b::AbstractString; channel::Int=1,
                       channel_b::Int=channel,
                       label_a::AbstractString=only(recording_sources([file_a])).name,
                       label_b::AbstractString=only(recording_sources([file_b])).name,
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
    nb(r) = count(b -> b.mouse_id == r.meta.mouse_id, bts)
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

const _NAN_BOUT_FREQ = (f_bout_median_khz=NaN, f_dev_mad_khz=NaN, f_dev_pct=NaN, n_f_valid=0)

"""
    bout_freq_stats(f_mean, ids) -> (dev, bout)

How much each syllable's mean frequency departs from the middle of its bout.
  dev[i]                     f_mean[i] − median of the syllable means in its bout (kHz, signed;
                             NaN outside a bout, for a NaN frequency, or with < 2 valid syllables)
  bout[b].f_bout_median_khz  median of the syllable mean frequencies in bout b
  bout[b].f_dev_mad_khz      mean |dev| over the bout (kHz)
  bout[b].f_dev_pct          the same relative to the bout median (%), comparable across bouts
                             at different frequencies
  bout[b].n_f_valid          syllables with a valid mean frequency
"""
function bout_freq_stats(f::AbstractVector{<:Real}, ids::AbstractVector{Int})
    dev = fill(NaN, length(f))
    bout = Dict{Int,typeof(_NAN_BOUT_FREQ)}()
    for b in unique(ids)
        b == 0 && continue
        idx = [i for i in eachindex(ids) if ids[i] == b && !isnan(f[i])]
        if length(idx) < 2
            bout[b] = merge(_NAN_BOUT_FREQ, (f_bout_median_khz=isempty(idx) ? NaN : f[only(idx)],
                                            n_f_valid=length(idx)))
            continue
        end
        m = median(f[idx])
        dev[idx] .= f[idx] .- m
        mad = mean(abs, dev[idx])
        bout[b] = (f_bout_median_khz=m, f_dev_mad_khz=mad, f_dev_pct=100mad / m, n_f_valid=length(idx))
    end
    return (dev=dev, bout=bout)
end

"""
Pool ISIs over the recordings whose bouts are not annotated, choose the bout threshold
(unless `threshold` is given), and build the syllable / bout tables.
"""
function assemble_tables(results::Vector{FileResult}; pp::PipelineParams=PipelineParams(),
                         threshold=nothing)
    all_isi = reduce(vcat, (isis(r.events) for r in results if r.bouts === nothing); init=Float64[])
    if threshold !== nothing
        thr, info = Float64(threshold), (method=:fixed, reason="", eta=NaN)
    elseif all(r -> r.bouts !== nothing, results)
        thr, info = NaN, (method=:annotated, reason="all bouts annotated", eta=NaN)
    else
        thr, info = isi_threshold(all_isi; default=pp.isi_default)
    end
    syl = NamedTuple[]
    bts = NamedTuple[]
    for (fi, r) in enumerate(results)
        ids = bout_ids(r, thr)
        meta = merge(r.meta, (file_index=fi,))
        g = isis(r.events)
        fstat = bout_freq_stats([f.f_mean_khz for f in r.features], ids)
        for (i, (e, f)) in enumerate(zip(r.events, r.features))
            push!(syl, merge(meta, (syllable=i, bout=ids[i], onset_s=e.onset, offset_s=e.offset,
                                    duration_ms=1000 * (e.offset - e.onset),
                                    isi_before_ms=i == 1 ? NaN : 1000g[i-1]), f,
                             (f_dev_from_bout_khz=fstat.dev[i],)))
        end
        nout = count(==(0), ids)
        nout > 0 && @warn "$(r.meta.file): $nout syllable(s) outside every annotated bout (bout = 0, left out of bout statistics)"
        rows = r.bouts !== nothing ? bout_table(r.events, ids; bounds=r.bouts) :
               isempty(r.events) ? NamedTuple[] : bout_table(r.events, ids)
        for b in rows
            push!(bts, merge(meta, b, get(fstat.bout, b.bout, _NAN_BOUT_FREQ)))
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
        audio = get(r.meta, :audio, r.meta.path)
        isempty(audio) && continue
        x, fs = load_audio(audio; channel=get(r.meta, :channel, 1))
        ref = log_floor(x, fs; sp, nbins)
        ids = bout_ids(r, thr)
        for b in filter(!=(0), unique(ids))
            X = bout_logspec(x, fs, r.events[ids .== b]; sp, nbins)
            size(X, 2) < min_frames && continue
            push!(samples, BoutSample(X, r.meta.mouse_id, r.meta.batch_id))
            push!(refs, ref)
        end
    end
    return samples, refs
end
