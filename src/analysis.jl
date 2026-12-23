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
    adjust_quality::Bool = false
    wave_band_hz::Union{Nothing,Tuple{Float64,Float64}} = nothing
    wave_alpha::Float64 = 0.05         # a bout's wave counts (and sets the trend) when wave_p ≤ this;
                                       # written to files.csv so plot_bouts.jl uses the same value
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
            feats[i] = 0 <= e.onset < e.offset <= rec_s ?
                syllable_features(x, fs, e; fp=pp.feature, floor=ffloor) :
                merge(_NAN_FEATURES, (qc_reason="outside_recording",))
        end
    end
    low, high = something(pp.wave_band_hz, (NaN, NaN))
    meta = merge(meta, (recording_s=rec_s, wave_band_min_hz=low, wave_band_max_hz=high,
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
                   allow_multiple_channels::Bool=true,
                   pp::PipelineParams=PipelineParams())
    if pp.wave_band_hz !== nothing
        _check_wave_band(pp.wave_band_hz)
    end
    entries = if all(f -> f isa AbstractString, files)
        [(s, (;)) for s in recording_sources(files)]
    else
        [(only(recording_sources([f isa AbstractString ? f : f.path])),
          f isa AbstractString ? (;) : f) for f in files]
    end
    # Resolve companion paths before checking identity. A WAV and its JLD are one source.
    seen = Set{Tuple{String,Int}}()
    for (src, r) in entries
        path = realpath(something(src.audio, src.jld))
        ch = src.audio === nothing ? 0 : get(r, :channel, channel)
        key = (path, allow_multiple_channels ? ch : 0)
        key in seen && throw(ArgumentError("duplicate recording: $path (channel $ch)"))
        push!(seen, key)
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
    syl = band_deviation(syl, bts)
    if pp.adjust_quality
        syl, fits = adjust_quality(syl)
        info = merge(info, (quality_fits=fits,))
    end
    if outdir !== nothing
        mkpath(outdir)
        pp.adjust_quality && CSV.write(joinpath(outdir, "quality_fits.csv"), info.quality_fits)
        CSV.write(joinpath(outdir, "syllables.csv"), syl)
        CSV.write(joinpath(outdir, "bouts.csv"), bts)
        CSV.write(joinpath(outdir, "files.csv"), file_table(results, syl, bts; threshold_s=info.threshold_s,
                                                                  wave_alpha=pp.wave_alpha))
    end
    return results, syl, bts, info
end

"""
One row per recording: sources, length, counts, per-minute rates, the ISI bout threshold
used (`bout_threshold_s`; NaN where bouts are annotated), the wave significance level of the
bout dynamics (`wave_alpha`), and how much syllable mean
frequencies fluctuate around the recording median (`f_rec_median_khz`, `f_dev_mad_khz`,
`f_dev_pct`; see `freq_deviation`) and syllable levels fluctuate around the recording
median (`level_rec_median_db`, `level_dev_mad_db`; see `level_deviation`).
"""
function file_table(results::Vector{FileResult}, syl, bts; threshold_s::Real=NaN, wave_alpha::Real=0.05)
    rows = NamedTuple[]
    for (fi, r) in enumerate(results)
        m = r.meta
        nb = count(b -> b.file_index == fi, bts)
        nout = count(s -> s.file_index == fi && s.bout == 0, syl)
        fr = freq_deviation(_frequencies(r.features), zeros(Int, length(r.features))).rec
        lr = level_deviation(_levels(r.features), zeros(Int, length(r.features))).rec
        push!(rows, merge((file=m.file, file_index=fi, mouse_id=get(m, :mouse_id, fi),
                     batch_id=get(m, :batch_id, 1), n_qc_pass=count(f -> get(f, :qc_pass, false), r.features),
                     syllable_source=m.syllable_source, bout_source=m.bout_source,
                     audio=m.audio, jld=m.jld, bouts_jld=m.bouts_jld,
                     channel=m.audio == "" ? 0 : m.channel, recording_s=m.recording_s,
                     n_syllables=length(r.events), n_bouts=nb, n_outside_bouts=nout,
                     syllables_per_min=60length(r.events) / m.recording_s,
                     bouts_per_min=60nb / m.recording_s,
                     bout_threshold_s=m.bout_source == "isi" ? Float64(threshold_s) : NaN,
                     wave_alpha=Float64(wave_alpha), wave_band_min_hz=get(m, :wave_band_min_hz, NaN),
                     wave_band_max_hz=get(m, :wave_band_max_hz, NaN)), fr, lr, _wave_share(bts, fi),
                     _bout_shares(bts, fi)))
    end
    return rows
end

"""
Share of a recording's bouts with a significant wave: `f_wave_bouts_pct`, `f_wave_tested_bouts`,
`f_wave_detected_bouts`, and of those with a significant zigzag (`f_zigzag_bouts_pct`, out of
the same tested bouts; sine share = wave − zigzag), and the same for `level_…`. Only bouts long
enough to test count (`*_is_wave` not NaN). Pooled over bout
lengths: longer bouts give the test more power, so compare it between recordings within length
bands (`compare_files`' `*_is_wave` rows). Pure noise gives about `wave_alpha` × 100 %.
"""
function _wave_share(bts, fi)
    out = (;)
    for p in ("f", "level")
        c = Symbol(p, "_is_wave")
        v = [Float64(getproperty(b, c)) for b in bts if b.file_index == fi && hasproperty(b, c) &&
             getproperty(b, c) isa Real && isfinite(getproperty(b, c))]
        cz = Symbol(p, "_is_zigzag")
        z = [Float64(getproperty(b, cz)) for b in bts if b.file_index == fi && hasproperty(b, cz) &&
             getproperty(b, cz) isa Real && isfinite(getproperty(b, cz))]
        names = (Symbol(p, "_wave_bouts_pct"), Symbol(p, "_wave_tested_bouts"), Symbol(p, "_wave_detected_bouts"),
                 Symbol(p, "_zigzag_bouts_pct"))
        out = merge(out, NamedTuple{names}((isempty(v) ? NaN : 100 * mean(v), length(v), count(==(1), v),
                                            isempty(z) ? NaN : 100 * mean(z))))
    end
    return out
end

const COMPARE_SYLLABLE_FEATURES = (:duration_ms, :center_khz, :sweep_khz, :slope_khz_per_s, :arch_khz,
    :bandwidth_khz, :f_min_khz, :f_max_khz, :jitter_rap_pct, :shimmer_apq3_pct,
    :hnr_db, :harmonic_ratio_db, :ridge_spread_khz, :flatness, :snr_db, :f_abs_dev_pct,
    :level_abs_dev_db)
_default_features(pp) = pp.adjust_quality ? (COMPARE_SYLLABLE_FEATURES..., ADJUSTED_QUALITY...) : COMPARE_SYLLABLE_FEATURES
const COMPARE_BOUT_FEATURES = (:n_syllables, :duration_s, :syllable_rate_hz, :mean_isi_ms,
    :cv_isi, :duty_cycle, :ibi_before_s,
    :f_within_sd_khz, :f_neighbour_corr, :f_trend_khz_per_s, :f_is_wave, :f_is_zigzag,
    :f_wave_hz, :level_within_sd_db, :level_neighbour_corr, :level_trend_db_per_s, :level_is_wave,
    :level_is_zigzag, :level_wave_hz)
"""Bout columns that are 0/1: compared as the % of bouts with 1 (mean × 100), not by medians."""
const PROPORTION_FEATURES = (:f_is_wave, :level_is_wave, :f_is_zigzag, :level_is_zigzag)

"""
Default bout-length bands for comparing bouts (in syllables): [1, 4), [4, 8), [8, 16), [16, 32),
[32, 64), [64, ∞). Dynamics columns change with bout length (more syllables → more spread
seen, steadier correlations, waves detectable at all), so bouts are only compared within a
band.
"""
const BOUT_LENGTH_BINS = (1, 4, 8, 16, 32, 64)
"""Bout columns that *are* the length: compared over all bouts, not within length bands."""
const LENGTH_FEATURES = (:n_syllables, :duration_s)

"""Index of the half-open band `[edges[k], edges[k+1])` holding `x` (last band open), 0 below the first."""
length_bin(x::Real, edges) = isfinite(x) && x >= first(edges) ? findlast(<=(x), collect(edges)) : 0

"""
Share of a recording's bouts in each bout-length band (`BOUT_LENGTH_BINS`, by syllable count),
as % of all its bouts: `bouts_pct_1_3`, `bouts_pct_4_7`, …, `bouts_pct_64plus`. Raw bout counts
grow with recording length and calling rate; the shares show whether the *mix* of short and
long bouts differs. They sum to 100 per recording, so they are not independent of each other.
"""
const BOUT_SHARE_FEATURES = Tuple(Symbol("bouts_pct_", k == length(BOUT_LENGTH_BINS) ? "$(BOUT_LENGTH_BINS[k])plus" :
                                         "$(BOUT_LENGTH_BINS[k])_$(BOUT_LENGTH_BINS[k+1] - 1)")
                                  for k in eachindex(BOUT_LENGTH_BINS))

function _bout_shares(bts, fi)
    n = [Float64(b.n_syllables) for b in bts if b.file_index == fi]
    k = length_bin.(n, Ref(BOUT_LENGTH_BINS))
    return NamedTuple{BOUT_SHARE_FEATURES}(Tuple(isempty(n) ? NaN : 100 * count(==(j), k) / length(n)
                                                 for j in eachindex(BOUT_LENGTH_BINS)))
end

"""Label of band `k`: `4–7` for integer syllable counts, `[0.5, 1)` otherwise, `64+` for the last."""
function length_bin_label(k::Int, edges; integer::Bool=true)
    lo = edges[k]
    k == length(edges) && return "$(lo)+"
    hi = edges[k+1]
    return integer && lo isa Integer && hi isa Integer ? (hi - 1 == lo ? "$lo" : "$(lo)–$(hi - 1)") : "[$lo, $hi)"
end

"""
    length_matched_difference(va, la, vb, lb; edges=BOUT_LENGTH_BINS, ca=nothing, cb=nothing,
                              rng, nboot=5000)

B − A between bouts of similar length. `va`, `vb` are values, and `la`, `lb` the length of the bout
each value belongs to. Values are put in length bands (`edges`). In every band holding values of
**both** sides, it takes median(B) − median(A) and Cliff's delta. Bands with only one side's
values are left out. The bands are averaged with weight `n_A·n_B / (n_A + n_B)`, the precision of a
difference. `median_a` / `median_b` are the same weighted averages of the band medians, so
`diff = median_b − median_a`. The CI is a bootstrap within bands.

Bout features: one value per bout, `ca = cb = nothing`.
0/1 values (`percent=true`, e.g. `f_is_wave`): the per-band "median" is the % of ones
(100 × mean), so `diff` is in percentage points and Cliff's delta = share_B − share_A.
Syllable features: one value per syllable, with `ca` / `cb` = the bout id of each syllable.
Syllables of one bout are not independent, so the bootstrap then resamples whole **bouts**
within each band, and the band weights count bouts, not syllables.

Returns `(median_a, median_b, diff, ci_lo, ci_hi, cliffs_delta, n_a, n_b, bouts_a, bouts_b, bands)`:
`n` counts values in shared bands, `bouts` the bouts they come from. `bands` holds one
`(band, n_a, n_b, bouts_a, bouts_b, median_a, median_b, diff, cliffs_delta, weight)` per band
used. Without a shared band everything is NaN.
"""
function length_matched_difference(va::AbstractVector{<:Real}, la::AbstractVector{<:Real},
                                   vb::AbstractVector{<:Real}, lb::AbstractVector{<:Real};
                                   edges=BOUT_LENGTH_BINS, ca=nothing, cb=nothing,
                                   rng=Xoshiro(1), nboot::Int=5000, integer::Bool=true,
                                   percent::Bool=false)
    cen(x) = percent ? 100 * mean(x) : median(x)
    (ca === nothing) == (cb === nothing) || throw(ArgumentError("give bout ids for both sides or neither"))
    ca = ca === nothing ? collect(eachindex(va)) : ca      # no ids: every value is its own bout
    cb = cb === nothing ? collect(eachindex(vb)) : cb
    ka, kb = length_bin.(la, Ref(edges)), length_bin.(lb, Ref(edges))
    # per side and band: the values grouped by bout
    groups(v, c, k, band) = (i = findall(==(band), k);
                             [Float64.(v[i[c[i] .== g]]) for g in unique(c[i])])
    bands = NamedTuple[]
    A, B, W = Vector{Vector{Float64}}[], Vector{Vector{Float64}}[], Float64[]
    for k in 1:length(edges)
        ga, gb = groups(va, ca, ka, k), groups(vb, cb, kb, k)
        (isempty(ga) || isempty(gb)) && continue
        a, b = reduce(vcat, ga), reduce(vcat, gb)
        w = length(ga) * length(gb) / (length(ga) + length(gb))
        push!(A, ga); push!(B, gb); push!(W, w)
        push!(bands, (band=length_bin_label(k, edges; integer), n_a=length(a), n_b=length(b),
                      bouts_a=length(ga), bouts_b=length(gb), median_a=cen(a), median_b=cen(b),
                      diff=cen(b) - cen(a), cliffs_delta=cliffs_delta(a, b), weight=w))
    end
    if isempty(W)
        return (median_a=NaN, median_b=NaN, diff=NaN, ci_lo=NaN, ci_hi=NaN, cliffs_delta=NaN,
                n_a=0, n_b=0, bouts_a=0, bouts_b=0, bands=bands)
    end
    wsum(f) = sum(W .* f) / sum(W)
    ma, mb = wsum([bd.median_a for bd in bands]), wsum([bd.median_b for bd in bands])
    resample(g) = cen(reduce(vcat, g[rand(rng, 1:length(g), length(g))]))
    boots = [wsum([resample(gb) - resample(ga) for (ga, gb) in zip(A, B)]) for _ in 1:nboot]
    return (median_a=ma, median_b=mb, diff=mb - ma, ci_lo=quantile(boots, 0.025),
            ci_hi=quantile(boots, 0.975), cliffs_delta=wsum([bd.cliffs_delta for bd in bands]),
            n_a=sum(bd.n_a for bd in bands), n_b=sum(bd.n_b for bd in bands),
            bouts_a=sum(length, A), bouts_b=sum(length, B), bands=bands)
end

"""Cliff's delta: P(b > a) − P(b < a). −1 … +1, sign = direction of B relative to A."""
function cliffs_delta(a::AbstractVector, b::AbstractVector)
    s = 0
    for y in b, x in a
        s += (y > x) - (y < x)
    end
    return s / (length(a) * length(b))
end

"""
    band_deviation(syllables, bouts; edges=BOUT_LENGTH_BINS, length_by=:n_syllables) -> syllables

Adds the deviation of each syllable from the median of **its recording's syllables in bouts
of the same length band** (`length_by` of the bout, banded by `edges`; see
`length_matched_difference`), so a recording's mix of short and long bouts no longer shifts
its reference:
  f_band_median_khz, f_dev_from_band_khz, f_abs_dev_band_pct   (f_mean_khz; % of the band median)
  level_band_median_db, level_dev_from_band_db, level_abs_dev_band_db   (snr_db)
Recordings are told apart by `file_index`. Syllables outside every bout, values that are not
finite, and bands with fewer than 2 valid values get NaN.
The median, not the mean, is the reference: it is the centre that minimises the absolute
deviations these columns measure, and one stray frame cannot move it.
`run_files` adds these columns with the default bands; `compare_files` recomputes them for its
`length_by` / `length_bins`.
"""
function band_deviation(rows::AbstractVector, bouts::AbstractVector; edges=BOUT_LENGTH_BINS,
                        length_by::Symbol=:n_syllables)
    rid(r) = hasproperty(r, :file_index) ? r.file_index : r.mouse_id
    boutlen = Dict((rid(b), b.bout) => Float64(getproperty(b, length_by)) for b in bouts)
    band(r) = r.bout == 0 || !haskey(boutlen, (rid(r), r.bout)) ? 0 :
              length_bin(boutlen[(rid(r), r.bout)], edges)
    val(r, c) = hasproperty(r, c) && getproperty(r, c) isa Real ? Float64(getproperty(r, c)) : NaN
    keys_ = [(rid(r), band(r)) for r in rows]
    function refs(c)
        ref = Dict{Any,Float64}()
        for key in unique(keys_)
            key[2] == 0 && continue
            v = filter(isfinite, [val(rows[i], c) for i in eachindex(rows) if keys_[i] == key])
            ref[key] = length(v) >= 2 ? median(v) : NaN
        end
        return ref
    end
    rf, rl = refs(:f_mean_khz), refs(:snr_db)
    out = Vector{NamedTuple}(undef, length(rows))
    for (i, r) in enumerate(rows)
        k = keys_[i]
        fr, lr = get(rf, k, NaN), get(rl, k, NaN)
        df, dl = val(r, :f_mean_khz) - fr, val(r, :snr_db) - lr
        out[i] = merge(r, (f_band_median_khz=fr, f_dev_from_band_khz=df,
                           f_dev_band_cents=_cents(val(r, :f_mean_khz), fr), f_abs_dev_band_pct=100abs(df) / fr,
                           level_band_median_db=lr, level_dev_from_band_db=dl, level_abs_dev_band_db=abs(dl)))
    end
    return out
end

"""
    compare_files(file_a, file_b; channel=1, channel_b=channel, label_a, label_b,
                  features, bout_features, length_by=:n_syllables,
                  length_bins=BOUT_LENGTH_BINS, outdir=nothing, nboot=5000, seed=1, pp)
        -> (table, results, syllables, bouts, isi_info)

Compare two recordings directly. Each side may be given by any of its files (X.h5 / X.wav,
X.jld, X_bouts.jld): syllables come from X.jld when it exists (no detection), else both are
detected with the same settings; bouts come from X_bouts.jld when it exists, else from one
ISI threshold shared by the sides without bout annotations. For each feature, the result row holds:
the medians of A and B, the signed difference `diff = median(B) − median(A)`, a 95%
bootstrap CI (resampling whole bouts within each file), Cliff's delta and the counts.
Call rate (syllables per minute) and the bout count are added as single-value rows.

Bout and syllable features are compared within **bouts of similar length** only. Bouts are put
in bands of `length_by` (`:n_syllables`, or `:duration_s` with `length_bins` in seconds), and a
syllable goes into the band of the bout it belongs to. `length_matched_difference` combines the
bands that both recordings have. For syllables, its bootstrap resamples whole bouts.
Syllables outside every annotated bout (bout = 0) have no bout length and are left out of
matched rows. Matched rows have `matched = "<length_by> bands"`. Their `n_a` / `n_b` count the
values in shared bands, and `bouts_a` / `bouts_b` count the bouts those values come from.
The deviation features `f_abs_dev_pct` / `level_abs_dev_db` (from the recording's median) are
replaced by `f_abs_dev_band_pct` / `level_abs_dev_band_db` (from the median of the recording's
syllables in the same band; `band_deviation`, in `syllables.csv`), because the
recording median itself depends on the mix of bout lengths.
The length columns themselves (`LENGTH_FEATURES`) are compared over all bouts. Pass
`length_bins=nothing` to compare everything unmatched, as before. The per-band numbers are
written to `compare_by_length.csv`.

With one file per side, the CI describes these two recordings only: syllables of one
mouse in one session are not independent samples of that mouse, so it is not evidence about
the animals or the conditions. Use several recordings per side with `compare_groups` for that.
"""
function compare_files(file_a::AbstractString, file_b::AbstractString; channel::Int=1,
                       channel_b::Int=channel,
                       label_a::AbstractString=only(recording_sources([file_a])).name,
                       label_b::AbstractString=only(recording_sources([file_b])).name,
                       features=nothing, bout_features=COMPARE_BOUT_FEATURES,
                       length_by::Symbol=:n_syllables, length_bins=BOUT_LENGTH_BINS,
                       outdir=nothing, nboot::Int=5000, seed::Int=1,
                       pp::PipelineParams=PipelineParams())
    length_bins === nothing || (issorted(collect(length_bins); lt=<=) && !isempty(length_bins)) ||
        throw(ArgumentError("length_bins must be strictly increasing"))
    if label_a == label_b
        label_a, label_b = "A", "B"
    end
    files = [(path=String(file_a), channel=channel, mouse_id=1, group=String(label_a)),
             (path=String(file_b), channel=channel_b, mouse_id=2, group=String(label_b))]
    features === nothing && (features = _default_features(pp))
    results, syl, bts, info = run_files(files; outdir, pp)
    rng = Xoshiro(seed)
    table = NamedTuple[]
    by_length = NamedTuple[]
    matched_label = "$(length_by) bands"
    # length of every bout, to place each syllable in the band of the bout it belongs to
    boutlen = Dict((b.mouse_id, b.bout) => Float64(getproperty(b, length_by)) for b in bts)
    nbouts(rs) = level_of(rs) == "syllable" ? length(unique(r.bout for r in rs if r.bout != 0)) : length(rs)
    level_of(rs) = isempty(rs) ? "" : hasproperty(first(rs), :syllable) ? "syllable" : "bout"
    function addrow(level, rows, f)
        hasf(r) = haskey(r, f) && getproperty(r, f) isa Real && isfinite(getproperty(r, f))
        sel(m) = [r for r in rows if r.mouse_id == m && hasf(r)]
        ra_, rb_ = sel(1), sel(2)
        match = length_bins !== nothing && !(level == "bout" && f in LENGTH_FEATURES)
        if match && level == "syllable"
            # only syllables inside a bout have a bout length
            inbout(r) = r.bout != 0 && haskey(boutlen, (r.mouse_id, r.bout))
            ra_, rb_ = filter(inbout, ra_), filter(inbout, rb_)
        end
        va = Float64[getproperty(r, f) for r in ra_]
        vb = Float64[getproperty(r, f) for r in rb_]
        if match
            len(rs) = Float64[level == "bout" ? getproperty(r, length_by) : boutlen[(r.mouse_id, r.bout)] for r in rs]
            ids(rs) = level == "bout" ? nothing : [r.bout for r in rs]
            m = length_matched_difference(va, len(ra_), vb, len(rb_); edges=length_bins, ca=ids(ra_),
                                          cb=ids(rb_), rng, nboot, integer=length_by === :n_syllables,
                                          percent=f in PROPORTION_FEATURES)
            push!(table, (level=level, feature=String(f), matched=matched_label, median_a=m.median_a,
                          median_b=m.median_b, diff=m.diff, ci_lo=m.ci_lo, ci_hi=m.ci_hi,
                          cliffs_delta=m.cliffs_delta, n_a=m.n_a, n_b=m.n_b, bouts_a=m.bouts_a,
                          bouts_b=m.bouts_b))
            foreach(bd -> push!(by_length, merge((level=level, feature=String(f), length_by=String(length_by)), bd)),
                    m.bands)
            return
        end
        if isempty(va) || isempty(vb)
            push!(table, (level=level, feature=String(f), matched="",
                          median_a=isempty(va) ? NaN : f in PROPORTION_FEATURES ? 100mean(va) : median(va),
                          median_b=isempty(vb) ? NaN : f in PROPORTION_FEATURES ? 100mean(vb) : median(vb), diff=NaN, ci_lo=NaN, ci_hi=NaN,
                          cliffs_delta=NaN, n_a=length(va), n_b=length(vb), bouts_a=nbouts(ra_),
                          bouts_b=nbouts(rb_)))
            return
        end
        cen(x) = f in PROPORTION_FEATURES ? 100 * mean(x) : median(x)
        if level == "syllable"
            # Keep within-bout dependence even without length matching. Each outside
            # annotation (bout 0) is a singleton, as it has no known cluster.
            clusters(rs) = [r.bout == 0 ? -i : r.bout for (i, r) in enumerate(rs)]
            m = length_matched_difference(va, ones(length(va)), vb, ones(length(vb));
                edges=(1,), ca=clusters(ra_), cb=clusters(rb_), rng, nboot, percent=f in PROPORTION_FEATURES)
            ci_lo, ci_hi = m.ci_lo, m.ci_hi
        else
            boots = [cen(rand(rng, vb, length(vb))) - cen(rand(rng, va, length(va))) for _ in 1:nboot]
            ci_lo, ci_hi = quantile(boots, (0.025, 0.975))
        end
        push!(table, (level=level, feature=String(f), matched="", median_a=cen(va), median_b=cen(vb),
                      diff=cen(vb) - cen(va), ci_lo=ci_lo,
                      ci_hi=ci_hi, cliffs_delta=cliffs_delta(va, vb),
                      n_a=length(va), n_b=length(vb), bouts_a=nbouts(ra_), bouts_b=nbouts(rb_)))
    end
    ra, rb = results
    nb(r) = count(b -> b.mouse_id == r.meta.mouse_id, bts)
    frec(r) = freq_deviation(_frequencies(r.features), zeros(Int, length(r.features))).rec
    lrec(r) = level_deviation(_levels(r.features), zeros(Int, length(r.features))).rec
    for (name, fa, fb) in (("syllables_per_min", 60length(ra.events) / ra.meta.recording_s,
                                                  60length(rb.events) / rb.meta.recording_s),
                           ("n_syllables", length(ra.events), length(rb.events)),
                           ("n_bouts", nb(ra), nb(rb)),
                           ("f_rec_median_khz", frec(ra).f_rec_median_khz, frec(rb).f_rec_median_khz),
                           ("f_dev_mad_khz", frec(ra).f_dev_mad_khz, frec(rb).f_dev_mad_khz),
                           ("level_dev_mad_db", lrec(ra).level_dev_mad_db, lrec(rb).level_dev_mad_db))
        push!(table, (level="recording", feature=name, matched="", median_a=Float64(fa), median_b=Float64(fb),
                      diff=Float64(fb - fa), ci_lo=NaN, ci_hi=NaN, cliffs_delta=NaN, n_a=1, n_b=1,
                      bouts_a=nb(ra), bouts_b=nb(rb)))
    end
    # mix of bout lengths: % of each recording's bouts per length band (bands empty in both skipped)
    share(r) = (n = [Float64(b.n_syllables) for b in bts if b.mouse_id == r.meta.mouse_id];
                k = length_bin.(n, Ref(BOUT_LENGTH_BINS));
                [isempty(n) ? NaN : 100 * count(==(j), k) / length(n) for j in eachindex(BOUT_LENGTH_BINS)])
    sa, sb = share(ra), share(rb)
    for (j, name) in enumerate(BOUT_SHARE_FEATURES)
        (sa[j] > 0 || sb[j] > 0) || continue
        push!(table, (level="recording", feature=String(name), matched="", median_a=sa[j], median_b=sb[j],
                      diff=sb[j] - sa[j], ci_lo=NaN, ci_hi=NaN, cliffs_delta=NaN, n_a=1, n_b=1,
                      bouts_a=nb(ra), bouts_b=nb(rb)))
    end
    if length_bins !== nothing
        # deviations from the recording's median *within the band*, not over all its syllables
        if length_by !== :n_syllables || collect(length_bins) != collect(BOUT_LENGTH_BINS)
            syl = band_deviation(syl, bts; edges=length_bins, length_by)   # run_files used the defaults
            outdir === nothing || CSV.write(joinpath(outdir, "syllables.csv"), syl)
        end
        swap = Dict(:f_abs_dev_pct => :f_abs_dev_band_pct, :level_abs_dev_db => :level_abs_dev_band_db)
        features = [get(swap, f, f) for f in features]
    end
    foreach(f -> addrow("syllable", syl, f), features)
    foreach(f -> addrow("bout", bts, f), bout_features)
    if outdir !== nothing
        CSV.write(joinpath(outdir, "compare.csv"), table)
        isempty(by_length) || CSV.write(joinpath(outdir, "compare_by_length.csv"), by_length)
    end
    return table, results, syl, bts, info
end

const _NAN_BOUT_FREQ = (f_bout_median_khz=NaN, f_bout_offset_khz=NaN, f_dev_mad_khz=NaN,
                        f_dev_pct=NaN, n_f_valid=0)
const _NAN_REC_FREQ = (f_rec_median_khz=NaN, f_dev_mad_khz=NaN, f_dev_pct=NaN, n_f_valid=0)
const _NAN_BOUT_LEVEL = (level_bout_median_db=NaN, level_bout_offset_db=NaN, level_dev_mad_db=NaN,
                         n_level_valid=0)

"""
Deviation of a per-syllable value from the median over all syllables of the recording
(syllables outside annotated bouts included; nonfinite values ignored). Returns
`(ref, dev, bouts, rec)` with `bouts[b] = (median, median − ref, mean |dev|, n)` per bout
and `rec = (ref, mean |dev|, n)`. With fewer than 2 valid values everything is NaN.
"""
function _median_deviation(x::AbstractVector{<:Real}, ids::AbstractVector{Int})
    dev = fill(NaN, length(x))
    bouts = Dict{Int,NTuple{4,Float64}}()
    v = [i for i in eachindex(x) if isfinite(x[i])]
    if length(v) < 2
        for b in unique(ids)
            b == 0 || (bouts[b] = (NaN, NaN, NaN, count(i -> ids[i] == b, v)))
        end
        return NaN, dev, bouts, (NaN, NaN, Float64(length(v)))
    end
    ref = median(x[v])
    dev[v] .= x[v] .- ref
    for b in unique(ids)
        b == 0 && continue
        idx = [i for i in v if ids[i] == b]
        bouts[b] = isempty(idx) ? (NaN, NaN, NaN, 0.0) :
                   (median(x[idx]), median(x[idx]) - ref, mean(abs, dev[idx]), length(idx))
    end
    return ref, dev, bouts, (ref, mean(abs, dev[v]), length(v))
end

"""
    freq_deviation(f_mean, ids) -> (ref, dev, abs_pct, bout, rec)

How much each syllable's mean frequency departs from the median over **all syllables of the
recording** (`ref`; syllables outside annotated bouts included). NaN frequencies are
ignored; with fewer than 2 valid syllables everything is NaN.
  dev[i]       f_mean[i] − ref (kHz, signed: + = above the recording's middle)
  abs_pct[i]   |dev[i]| / ref × 100
  bout[b]      f_bout_median_khz (median of its syllables), f_bout_offset_khz (that − ref, signed),
               f_dev_mad_khz (mean |dev| of its syllables), f_dev_pct (that / ref × 100), n_f_valid
  rec          f_rec_median_khz (= ref), f_dev_mad_khz and f_dev_pct over all syllables, n_f_valid
"""
function freq_deviation(f::AbstractVector{<:Real}, ids::AbstractVector{Int})
    ref, dev, bs, rc = _median_deviation(f, ids)
    bout = Dict{Int,typeof(_NAN_BOUT_FREQ)}(b => (f_bout_median_khz=m, f_bout_offset_khz=o, f_dev_mad_khz=d,
                                                  f_dev_pct=100d / ref, n_f_valid=Int(n))
                                            for (b, (m, o, d, n)) in bs)
    rec = (f_rec_median_khz=rc[1], f_dev_mad_khz=rc[2], f_dev_pct=100rc[2] / rc[1], n_f_valid=Int(rc[3]))
    return (ref=ref, dev=dev, abs_pct=100 .* abs.(dev) ./ ref, bout=bout, rec=rec)
end

"""
    level_deviation(level_db, ids) -> (ref, dev, bout, rec)

The same as `freq_deviation` for syllable level (`snr_db`: ridge level in dB above the
recording's noise floor), in dB. dB differences are already ratios, so there are no
%-columns. Because the reference is the recording's own median, microphone gain and
distance offsets that are constant over the recording cancel; slow changes (the mouse
moving relative to the microphone) do not.
  dev[i]   level[i] − ref (dB, signed)
  bout[b]  level_bout_median_db, level_bout_offset_db (that − ref), level_dev_mad_db
           (mean |dev| of its syllables), n_level_valid
  rec      level_rec_median_db (= ref; depends on the recording setup), level_dev_mad_db,
           n_level_valid
"""
function level_deviation(L::AbstractVector{<:Real}, ids::AbstractVector{Int})
    ref, dev, bs, rc = _median_deviation(L, ids)
    bout = Dict{Int,typeof(_NAN_BOUT_LEVEL)}(b => (level_bout_median_db=m, level_bout_offset_db=o,
                                                   level_dev_mad_db=d, n_level_valid=Int(n))
                                             for (b, (m, o, d, n)) in bs)
    rec = (level_rec_median_db=rc[1], level_dev_mad_db=rc[2], n_level_valid=Int(rc[3]))
    return (ref=ref, dev=dev, bout=bout, rec=rec)
end

_frequencies(features) = Float64[f.f_mean_khz for f in features]
_levels(features) = Float64[get(f, :snr_db, NaN) for f in features]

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
        fstat = freq_deviation(_frequencies(r.features), ids)
        lstat = level_deviation(_levels(r.features), ids)
        for (i, (e, f)) in enumerate(zip(r.events, r.features))
            push!(syl, merge(meta, (syllable=i, bout=ids[i], onset_s=e.onset, offset_s=e.offset,
                                    duration_ms=1000 * (e.offset - e.onset),
                                    isi_before_ms=i == 1 ? NaN : 1000g[i-1]), f,
                             (f_dev_from_rec_khz=fstat.dev[i], f_dev_rec_cents=_cents(f.f_mean_khz, fstat.ref), f_abs_dev_pct=fstat.abs_pct[i],
                              level_dev_from_rec_db=lstat.dev[i], level_abs_dev_db=abs(lstat.dev[i]))))
        end
        nout = count(==(0), ids)
        nout > 0 && @warn "$(r.meta.file): $nout syllable(s) outside every annotated bout (bout = 0, left out of bout statistics)"
        rows = r.bouts !== nothing ? bout_table(r.events, ids; bounds=r.bouts) :
               isempty(r.events) ? NamedTuple[] : bout_table(r.events, ids)
        for b in rows
            idx = findall(==(b.bout), ids)
            on = [r.events[i].onset for i in idx]
            seq = _dynamics_columns([r.features[i].f_mean_khz for i in idx], on; prefix="f", unit="khz",
                                    wave_alpha=pp.wave_alpha, wave_band=pp.wave_band_hz)
            lseq = _dynamics_columns(_levels(r.features[idx]), on; prefix="level", unit="db", positive=false,
                                     wave_alpha=pp.wave_alpha, wave_band=pp.wave_band_hz)
            push!(bts, merge(meta, b, get(fstat.bout, b.bout, _NAN_BOUT_FREQ), seq,
                             get(lstat.bout, b.bout, _NAN_BOUT_LEVEL), lseq))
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
    if !isempty(rows) && all(r -> hasproperty(r, :group), rows)
        groups = unique(r.group for r in rows)
        if length(groups) > 1 && all(b -> length(unique(r.group for r in rows if getproperty(r, batch) == b)) == 1,
                                    unique(getproperty.(rows, batch)))
            throw(ArgumentError("batch is confounded with group; centering would remove condition differences"))
        end
    end
    out = NamedTuple[r for r in rows]
    for f in features
        for b in unique(getproperty.(rows, batch))
            idx = findall(r -> getproperty(r, batch) == b, out)
            vals = filter(isfinite, [getproperty(out[i], f) for i in idx])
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
    members(g) = Set(getproperty(r, cluster) for r in rows if getproperty(r, group) == g)
    isdisjoint(members(a), members(b)) ||
        throw(ArgumentError("compare_groups requires independent animals; use compare_batches for paired data"))
    animal_meds(g) = begin
        sub = filter(r -> getproperty(r, group) == g && isfinite(getproperty(r, feature)), rows)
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
            hedges_g=sp > 0 ? J * d / sp : NaN, n_a=length(ma), n_b=length(mb))
end

"""
    bout_samples(results, thr; sp, nbins) -> (samples, refs)

Re-read each file and build one `BoutSample` per bout for the embedding model, plus the
file's log noise floor (for `channel_correct(...; mode=:noise_floor)`). `mouse_id` and
`batch_id` are mapped to integer labels in order of first appearance when needed.
"""
function bout_samples(results::Vector{FileResult}, thr::Real; sp::SpecParams=SpecParams(),
                      nbins::Int=64, min_frames::Int=8)
    samples = BoutSample[]
    refs = Vector{Float32}[]
    # The model expects integers. Preserve integer labels and encode string IDs consistently.
    function labels(values)
        ids = unique(values)
        return all(x -> x isa Integer, ids) ? Dict(u => Int(u) for u in ids) :
               Dict(u => i for (i, u) in enumerate(ids))
    end
    mice = labels([r.meta.mouse_id for r in results])
    batches = labels([r.meta.batch_id for r in results])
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
            push!(samples, BoutSample(X, mice[r.meta.mouse_id], batches[r.meta.batch_id]))
            push!(refs, ref)
        end
    end
    return samples, refs
end
