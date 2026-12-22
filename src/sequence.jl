# Dynamics of an ordered per-syllable value within a bout: mean frequency (kHz) or level (dB).
#
# Each bout gets one column per question (prefix f_ or level_, unit khz or db):
#   how much?          *_within_sd       SD of the bout's syllable values
#   in what pattern?   *_neighbour_corr  correlation of neighbouring syllables after removing the
#                                        straight-line trend: + gradual, 0 random order,
#                                        − alternating (needs ≥ min_pairs neighbouring pairs)
#   drifting?          *_trend_*_per_s   slope over onset time: of the line fitted together with
#                                        the wave when the wave is significant (p ≤ wave_alpha),
#                                        else of a plain straight line
#   rhythmic?          *_wave_amp, *_wave_r2, *_wave_p
#                                        best sinusoid on top of the line; R² = share of the
#                                        variance left by the line that the wave explains;
#                                        p = shuffle test of that R² (needs ≥ min_n syllables)
#   is it a wave?      *_is_wave         1 when p ≤ wave_alpha, 0 when not (a straight line: 0),
#                                        NaN when untested; its mean is the share of sinusoidal bouts
#   how fast?          *_wave_hz         cycles per second of the wave, only when it is significant
#                                        (the best period of a noise wave means nothing): NaN otherwise
# Step-size measures (mean |Δ|, RAP, RMS second difference, residual SD) were dropped: on
# mixed synthetic sequences they correlate ≥ 0.9 with each other and with within_sd /
# neighbour_corr, which together carry the same information.

function _check_wave_band(band)
    length(band) == 2 || throw(ArgumentError("wave_band needs two bounds"))
    a, b = band
    0 < a < b && isfinite(b) || throw(ArgumentError("wave_band must be positive, finite and increasing"))
end

"""
    sequence_features(v; t=0:length(v)-1, positive=true, min_pairs=8, min_n=12,
                      n_grid=300, n_perm=199, seed=1, wave_alpha=0.05, wave_band=nothing)

Dynamics of the ordered values `v` (one per syllable, in onset order) at times `t`.
Nonfinite values are gaps, and so are nonpositive ones unless `positive=false` (dB).
Neighbouring pairs never span a gap. Times must increase for the trend and wave fits;
otherwise those are NaN. The wave is searched from 2 cycles per bout up to one cycle per 3
median syllable intervals (`n_grid` candidates); `wave_p` is the share of `n_perm` shuffles
of the values (same times) whose best R² is at least as high, so it accounts for that search.
With `wave_band=(low, high)` in cycles per time unit, search the same grid in all bouts.
Bouts unable to cover the entire band are untested. The returned limits describe the
native support before applying this restriction.
`trend_per_t` is the slope of a plain straight line, unless the wave is significant
(`wave_p ≤ wave_alpha`): then it is the slope of the line fitted together with the wave, so an
unfinished last cycle is not counted as drift. A wave that is only noise does not change the
trend. Set it with `PipelineParams(wave_alpha=…)`: it is written to `files.csv`, and
`plot_bouts.jl` draws waves with that same value.

Returns `(n_valid, within_sd, neighbour_corr, trend_per_t, wave_amplitude, wave_period,
wave_r2, wave_p, search_min, search_max)`; unavailable statistics are NaN. A straight or flat sequence has
`wave_amplitude = 0`.
"""
function sequence_features(v::AbstractVector; t=0:length(v)-1, positive::Bool=true,
                           min_pairs::Int=8, min_n::Int=12, n_grid::Int=300, n_perm::Int=199,
                           seed::Integer=1, wave_alpha::Real=0.05, wave_band=nothing)
    wave_band === nothing || _check_wave_band(wave_band)
    length(t) == length(v) || throw(DimensionMismatch("one time per syllable required"))
    min_n >= 5 && n_grid >= 2 && min_pairs >= 2 ||
        throw(ArgumentError("require min_n ≥ 5, n_grid ≥ 2, min_pairs ≥ 2"))
    idx = findall(i -> isfinite(v[i]) && (!positive || v[i] > 0) && isfinite(t[i]), eachindex(v))
    y = Float64[v[i] for i in idx]
    x = Float64[t[i] for i in idx]
    n = length(y)
    out = (n_valid=n, within_sd=n >= 2 ? std(y) : NaN, neighbour_corr=NaN, trend_per_t=NaN,
           wave_amplitude=NaN, wave_period=NaN, wave_r2=NaN, wave_p=NaN, search_min=NaN, search_max=NaN)
    n < 3 && return out

    # neighbour correlation of what is left after a straight line over syllable order
    P = hcat(ones(n), Float64.(idx))
    r = y .- P * (P \ y)
    k = findall(==(1), diff(idx))
    if length(k) >= min_pairs && sum(abs2, r) > eps(Float64)^2 * sum(abs2, y) * 100   # not a straight line
        a, b = r[k], r[k .+ 1]
        out = merge(out, (neighbour_corr=std(a) > 0 && std(b) > 0 ? cor(a, b) : NaN,))
    end

    all(>(0), diff(x)) || return out
    xc = x .- first(x)
    X = hcat(ones(n), xc)
    line = X \ y
    out = merge(out, (trend_per_t=line[2],))
    n < min_n && return out
    lo, hi = 2 / last(xc), 1 / (3 * median(diff(xc)))
    out = merge(out, (search_min=lo, search_max=hi))
    hi >= lo || return out
    # A fixed-band comparison must be able to search the entire requested interval.
    if wave_band !== nothing
        a, b = wave_band
        (lo <= a || isapprox(lo, a)) && (b <= hi || isapprox(b, hi)) || return out
        lo, hi = a, b
    end
    base = sum(abs2, y - X * line)
    base <= eps(Float64)^2 * sum(abs2, y) * 100 && return merge(out, (wave_amplitude=0.0,))

    # SSE of each model from orthonormal bases, so a shuffle costs one product per candidate
    νs = range(lo, hi; length=n_grid)
    Q0 = Matrix(qr(X).Q)
    Qs = [Matrix(qr(hcat(X, sinpi.(2ν .* xc), cospi.(2ν .* xc))).Q) for ν in νs]
    function fit(z)                        # z centred → (best R², best candidate or 0)
        zz = sum(abs2, z)
        b0 = zz - sum(abs2, Q0' * z)
        j, s = 0, b0
        for (i, Q) in enumerate(Qs)
            si = zz - sum(abs2, Q' * z)
            if si < s
                j, s = i, si
            end
        end
        return (b0 > 0 ? clamp(1 - s / b0, 0.0, 1.0) : 0.0), j
    end
    yc = y .- mean(y)
    r2, j = fit(yc)
    j == 0 && return merge(out, (wave_amplitude=0.0, wave_r2=0.0, wave_p=1.0))
    ν = νs[j]
    c = hcat(X, sinpi.(2ν .* xc), cospi.(2ν .* xc)) \ y
    rng = MersenneTwister(seed)
    p = n_perm > 0 ? (1 + count(_ -> first(fit(shuffle(rng, yc))) >= r2, 1:n_perm)) / (1 + n_perm) : NaN
    # only a significant wave takes over the drift (its joint fit keeps a partial last cycle from
    # tilting the line); a noise wave leaves the plain line's slope
    return merge(out, (trend_per_t=isfinite(p) && p <= wave_alpha ? c[2] : line[2], wave_amplitude=hypot(c[3], c[4]), wave_period=1 / ν,
                       wave_r2=r2, wave_p=p))
end

"""
    _dynamics_columns(v, onsets; prefix, unit, positive=true, wave_alpha=0.05)

Bout columns `<prefix>_within_sd_<unit>`, `<prefix>_neighbour_corr`,
`<prefix>_trend_<unit>_per_s`, `<prefix>_wave_amp_<unit>`, `<prefix>_wave_r2`, `<prefix>_wave_p`,
`<prefix>_is_wave` and `<prefix>_wave_hz` from `sequence_features(v; t=onsets, wave_alpha)`.

`is_wave` is 1.0 when `wave_p ≤ wave_alpha`, 0.0 when the wave was tested and is not
significant (or the bout is an exact straight line), NaN when the bout is too short to test.
`wave_hz` = 1 / period, only for significant waves (NaN otherwise). The testable rates run
from 2 cycles per bout to 1 cycle per 3 syllable intervals, so they depend on bout duration and
syllable rate: compare them within bout-length bands (as `compare_files` does).
"""
function _dynamics_columns(v, onsets; prefix::AbstractString, unit::AbstractString, positive::Bool=true,
                           wave_alpha::Real=0.05, wave_band=nothing)
    s = sequence_features(Float64[x for x in v]; t=Float64[x for x in onsets], positive, wave_alpha, wave_band)
    P, U = prefix, unit
    sig = isfinite(s.wave_p) && s.wave_p <= wave_alpha
    is_wave = isfinite(s.wave_p) ? Float64(sig) : s.wave_amplitude == 0 ? 0.0 : NaN
    names = Symbol.(("$(P)_within_sd_$U", "$(P)_neighbour_corr", "$(P)_trend_$(U)_per_s",
                     "$(P)_wave_amp_$U", "$(P)_wave_r2", "$(P)_wave_p", "$(P)_is_wave", "$(P)_wave_hz",
                     "$(P)_wave_search_min_hz", "$(P)_wave_search_max_hz"))
    return NamedTuple{names}((s.within_sd, s.neighbour_corr, s.trend_per_t, s.wave_amplitude,
                              s.wave_r2, s.wave_p, is_wave, sig ? 1 / s.wave_period : NaN, s.search_min, s.search_max))
end
