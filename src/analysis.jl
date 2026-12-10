# Part 3b — Dataset-level pipeline and signed group comparisons.
#
# Manifest CSV columns (one row per recording):
#   path, mouse_id, batch_id[, group]       batch_id = day / rig / mic (recording condition)
#
# run_manifest:
#   pass 1  per file: load → noise floors → detect → per-syllable features
#   pool    ISIs over all files → one bout threshold for the dataset
#   pass 2  bouts per file (timing only, no audio needed)
# Outputs syllables.csv and bouts.csv in `outdir`.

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

read_manifest(path) = [NamedTuple(r) for r in CSV.File(path; stringtype=String)]

"""
    run_manifest(manifest; outdir=nothing, pp=PipelineParams()) -> (results, syllables, bouts, isi_info)

`manifest` is a CSV path or a vector of NamedTuples with at least `path`, `mouse_id`, `batch_id`.
"""
function run_manifest(manifest; outdir=nothing, pp::PipelineParams=PipelineParams())
    rows = manifest isa AbstractString ? read_manifest(manifest) : manifest
    results = FileResult[]
    for r in rows
        x, fs = load_audio(r.path)
        push!(results, process_signal(x, fs; pp, meta=r))
        @info "$(basename(r.path)): $(length(results[end].events)) syllables"
    end
    syl, bts, info = assemble_tables(results; pp)
    if outdir !== nothing
        mkpath(outdir)
        CSV.write(joinpath(outdir, "syllables.csv"), syl)
        CSV.write(joinpath(outdir, "bouts.csv"), bts)
    end
    return results, syl, bts, info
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
            push!(bts, merge(meta, b))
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
`batch_id` in the manifest must be integers (or map them before calling).
"""
function bout_samples(results::Vector{FileResult}, thr::Real; sp::SpecParams=SpecParams(),
                      nbins::Int=64, min_frames::Int=8)
    samples = BoutSample[]
    refs = Vector{Float32}[]
    for r in results
        isempty(r.events) && continue
        x, fs = load_audio(r.meta.path)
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
