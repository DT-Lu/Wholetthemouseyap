# Part 1b — Bout segmentation.
#
# A bout = a run of syllables whose inter-syllable intervals (ISI = next onset − this
# offset) are below a threshold. The threshold is taken from the valley of the log-ISI
# histogram (within-bout gaps ≈ tens of ms vs between-bout pauses ≈ hundreds of ms+),
# found with Otsu's method. Pool ISIs across files of a dataset before choosing it:
# one file rarely has enough between-bout gaps.
#
# Bouts are only *segmented* here, never time-aligned: the embedding model uses
# statistics pooling, which ignores order and alignment.

"""
ISIs (s) between consecutive events of one file (sorted by onset): the next onset minus
the latest offset so far. With overlapping boxes (a short box inside a long one) the gap is
measured from the end of the long box, not the inner one. Negative = overlap.
"""
function isis(events::AbstractVector{USVEvent})
    out = Vector{Float64}(undef, max(length(events) - 1, 0))
    last_off = -Inf
    for i in 1:length(events)-1
        last_off = max(last_off, events[i].offset)
        out[i] = events[i+1].onset - last_off
    end
    return out
end

"""
    isi_threshold(isis; default=0.25, min_n=30, nbins=60, min_separability=0.5)
        -> (threshold_s, info)

Otsu threshold on log10(ISI). Falls back to `default` (s) when there are too few ISIs
or the distribution is not clearly bimodal. Requires Otsu separability ≥
`min_separability` and a valley in a smoothed histogram at most 80% of the
smaller peak. This is a conservative histogram heuristic, not a modality test.
"""
function isi_threshold(isi::AbstractVector{<:Real}; default=0.25, min_n=30, nbins=60,
                       min_separability=0.5)
    v = log10.(filter(>(0), isi))
    if length(v) < min_n
        return default, (method=:default, reason="only $(length(v)) ISIs", eta=NaN)
    end
    lo, hi = extrema(v)
    hi > lo || return default, (method=:default, reason="degenerate ISIs", eta=NaN)
    edges = range(lo, hi; length=nbins + 1)
    centers = (edges[1:end-1] .+ edges[2:end]) ./ 2
    h = zeros(nbins)
    for x in v
        h[clamp(searchsortedlast(edges, x), 1, nbins)] += 1
    end
    p = h ./ sum(h)
    μT = sum(p .* centers)
    σT² = sum(p .* (centers .- μT) .^ 2)
    best_k, best_σb = 1, -1.0
    w0, μ0s = 0.0, 0.0
    for k in 1:nbins-1
        w0 += p[k]
        μ0s += p[k] * centers[k]
        w1 = 1 - w0
        (w0 == 0 || w1 == 0) && continue
        μ0 = μ0s / w0
        μ1 = (μT - μ0s) / w1
        σb = w0 * w1 * (μ0 - μ1)^2
        if σb > best_σb
            best_σb, best_k = σb, k
        end
    end
    η = best_σb / σT²
    thr = 10^edges[best_k+1]
    if η < min_separability
        return default, (method=:default, reason="not bimodal (η=$(round(η; digits=2)))", eta=η, otsu=thr)
    end
    # High Otsu separability alone also occurs for a single Gaussian peak.
    # Smooth sampling noise, then require a substantial dip between the two
    # maxima on opposite sides of the Otsu split.
    smooth = copy(h)
    for _ in 1:2
        smooth = [mean(@view smooth[max(1, i-2):min(nbins, i+2)]) for i in 1:nbins]
    end
    left = argmax(@view smooth[1:best_k])
    right = best_k + argmax(@view smooth[best_k+1:nbins])
    valley = left + argmin(@view smooth[left:right]) - 1
    if right - left < 3 || valley == left || valley == right ||
       smooth[valley] > 0.8 * min(smooth[left], smooth[right])
        return default, (method=:default, reason="no clear log-ISI valley", eta=η, otsu=thr)
    end
    # Centre a flat valley rather than selecting its first empty bin.
    lows = findall(==(smooth[valley]), @view smooth[left:right])
    valley_center = (centers[left + first(lows) - 1] + centers[left + last(lows) - 1]) / 2
    return 10^valley_center, (method=:otsu, reason="", eta=η, otsu=thr)
end

"""
    segment_bouts(events, threshold_s) -> Vector{Int}

Bout index (1, 2, …) for every event; a new bout starts whenever ISI > threshold.
"""
function segment_bouts(events::AbstractVector{USVEvent}, thr::Real)
    ids = Vector{Int}(undef, length(events))
    g = isis(events)
    b = 0
    for i in eachindex(events)
        (i == 1 || g[i-1] > thr) && (b += 1)
        ids[i] = b
    end
    return ids
end

# Length of the union of event intervals, clipped to the bout bounds.
function active_duration(events, onset, offset)
    total, last_off = 0.0, onset
    for e in sort(collect(events); by=e -> e.onset)
        a, b = max(onset, e.onset), min(offset, e.offset)
        total += max(0.0, b - max(a, last_off))
        last_off = max(last_off, b)
    end
    return total
end

"""
    bout_table(events, ids; bounds=nothing) -> rows

Per-bout summary rows (timing features kept separately from spectral features).
Without `bounds`, a bout spans its first onset to its latest offset. With `bounds`
(annotated bouts, vector of (onset, offset)), bout `j` spans `bounds[j]` and holds the
events with `ids .== j` (it may hold none); events with id 0 are outside every bout.
`ibi_before_s` / `ibi_after_s`: silence between this bout and the previous / next one
(onset − previous bout's offset); NaN for the first / last bout of a file.
"""
function bout_table(events::AbstractVector{USVEvent}, ids::AbstractVector{Int}; bounds=nothing)
    rows = NamedTuple[]
    if bounds === nothing
        bs = unique(ids)
        on = [minimum(e.onset for e in events[ids .== b]) for b in bs]
        off = [maximum(e.offset for e in events[ids .== b]) for b in bs]
    else
        bs = collect(1:length(bounds))
        on, off = first.(bounds), last.(bounds)
    end
    nanmean(v) = isempty(v) ? NaN : mean(v)
    for (j, b) in enumerate(bs)
        ev = events[ids .== b]
        g = isis(ev)
        durs = [e.offset - e.onset for e in ev]
        span = off[j] - on[j]
        push!(rows, (bout=b, onset=on[j], offset=off[j], n_syllables=length(ev),
                     duration_s=span, syllable_rate_hz=length(ev) / span,
                     mean_syll_dur_ms=1000nanmean(durs),
                     mean_isi_ms=1000nanmean(g),
                     cv_isi=length(g) < 2 || minimum(g) < 0 || mean(g) <= 0 ? NaN : std(g) / mean(g),
                     duty_cycle=span > 0 ? active_duration(ev, on[j], off[j]) / span : NaN,
                     ibi_before_s=j == 1 ? NaN : on[j] - off[j-1],
                     ibi_after_s=j == length(bs) ? NaN : on[j+1] - off[j]))
    end
    return rows
end
