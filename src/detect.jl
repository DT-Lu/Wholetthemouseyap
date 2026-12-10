# Part 1a — USV detection ("VAD" for ultrasonic calls).
#
# Pipeline per file:
#   band-limited STFT → whiten by per-bin noise floor → per-frame statistics
#   → hysteresis thresholding → merge short gaps → drop too-short events and clicks.
#
# Per-frame statistics (computed on the whitened spectrogram W = S ./ noise_floor):
#   peak_db  : 10log10 of the max over frequency of W smoothed over 3 bins.
#              Robust for narrow-band calls; band-mean energy would dilute a 3-bin ridge.
#   coverage : fraction of band bins with W > 10 dB. Broadband clicks light up most of
#              the band; USVs (even noisy ones) light up a small fraction.
#   flatness : Wiener entropy of W (geometric/arithmetic mean). ≈0.56 for pure noise,
#              → 0 for a pure tone. Stored for diagnostics, not used for gating, because
#              noisy/broadband USV components are kept on purpose.

Base.@kwdef struct DetectParams
    spec::SpecParams = SpecParams()
    base_q::Float64 = 0.25         # baseline = this quantile of per-frame peak_db (noise level)
    hi_db::Float64 = 10.0          # seed threshold, dB above baseline
    lo_db::Float64 = 5.0           # extension threshold (hysteresis)
    merge_gap_ms::Float64 = 8.0    # bridge dropouts shorter than this (frequency jumps, fades)
    min_dur_ms::Float64 = 3.0
    click_coverage::Float64 = 0.5  # event is a click if median coverage ≥ this …
    click_max_dur_ms::Float64 = 6.0  # … and it is shorter than this
    chunk_frames::Int = 1 << 14    # frames per chunk (≈7 s at 300 kHz / hop 128)
end

struct USVEvent
    onset::Float64     # s
    offset::Float64    # s
    peak_db::Float64   # max peak_db within the event (dB above baseline)
    coverage::Float64  # median coverage within the event
end

"""
    frame_stats(x, fs, dp; floor=noise_floor(...)) -> (peak_db, coverage, flatness)

Per-frame detection statistics, computed chunk by chunk so long recordings fit in memory.
"""
function frame_stats(x, fs, dp::DetectParams; floor=noise_floor(x, fs, dp.spec))
    p = dp.spec
    nf = nframes(length(x), p)
    peak = Vector{Float64}(undef, nf)
    cov = similar(peak)
    flat = similar(peak)
    for j0 in 1:dp.chunk_frames:nf
        frames = j0:min(nf, j0 + dp.chunk_frames - 1)
        W = spec_frames(x, fs, p, frames) ./ floor
        nb = size(W, 1)
        for (c, j) in enumerate(frames)
            w = @view W[:, c]
            best = 0.0
            for b in 2:nb-1
                best = max(best, (w[b-1] + w[b] + w[b+1]) / 3)
            end
            peak[j] = 10log10(best + 1e-12)
            cov[j] = count(>(10.0), w) / nb
            m = mean(w)
            flat[j] = exp(mean(log.(w .+ 1e-12))) / (m + 1e-12)
        end
    end
    return peak, cov, flat
end

"""Runs of `true` in a Bool vector as a vector of UnitRanges."""
function runs(mask::AbstractVector{Bool})
    out = UnitRange{Int}[]
    i = 1
    n = length(mask)
    while i <= n
        if mask[i]
            j = i
            while j < n && mask[j+1]
                j += 1
            end
            push!(out, i:j)
            i = j + 1
        else
            i += 1
        end
    end
    return out
end

"""
    detect_usv(x, fs; dp=DetectParams()) -> (events::Vector{USVEvent}, diag::NamedTuple)

Detect USV syllables in a mono signal. Thresholds are relative to a low quantile of
`peak_db` (the noise level), so they adapt to recording gain and background level.
"""
function detect_usv(x::AbstractVector, fs; dp::DetectParams=DetectParams(),
                    floor=noise_floor(x, fs, dp.spec))
    p = dp.spec
    peak, cov, flat = frame_stats(x, fs, dp; floor)
    base = quantile(peak, dp.base_q)
    rel = peak .- base
    hop_ms = 1000 * p.hop / fs

    # hysteresis: keep runs above lo that contain at least one frame above hi
    cand = [r for r in runs(rel .> dp.lo_db) if any(>(dp.hi_db), @view rel[r])]

    # merge runs separated by short gaps
    gap_frames = round(Int, dp.merge_gap_ms / hop_ms)
    merged = UnitRange{Int}[]
    for r in cand
        if !isempty(merged) && first(r) - last(merged[end]) - 1 <= gap_frames
            merged[end] = first(merged[end]):last(r)
        else
            push!(merged, r)
        end
    end

    events = USVEvent[]
    n_click = 0
    n_short = 0
    for r in merged
        dur_ms = length(r) * hop_ms
        c = median(@view cov[r])
        if dur_ms < dp.min_dur_ms
            n_short += 1
            continue
        elseif c >= dp.click_coverage && dur_ms < dp.click_max_dur_ms
            n_click += 1
            continue
        end
        push!(events, USVEvent(frame_time(first(r), fs, p), frame_time(last(r), fs, p) + p.hop / fs,
                               maximum(@view rel[r]), c))
    end
    diag = (baseline_db=base, n_candidates=length(merged), n_clicks_rejected=n_click,
            n_short_rejected=n_short, peak_db=peak, coverage=cov, flatness=flat)
    return events, diag
end
