# Compute differences only within uninterrupted runs of measured syllables.
function _differences(y, indices)
    pairs = diff(indices) .== 1
    triples = pairs[1:end-1] .& pairs[2:end]
    d = diff(y)
    return d[pairs], diff(d)[triples]
end

_mean_abs(d) = isempty(d) ? NaN : mean(abs, d)

"""
    sequence_features(f; t=0:length(f)-1, min_n=12, n_grid=300, positive=true)

Analyze an ordered per-syllable value: mean frequency (kHz) or level (dB). Period and
slope use the units of t. Nonfinite values are gaps, and so are nonpositive ones unless
`positive=false` (for dB levels). Duplicate or unordered times suppress the fit but leave
order-based statistics available. Wave R² measures improvement over a linear trend, not
statistical significance.

Step sizes are returned both in the value's own units (`local_step`, `rap_step`,
`residual_step`, `residual_rap_step`) and as % of the mean (`*_jitter_pct`, `*_rap_pct`);
use the former for dB, where a % of the mean has no meaning.
"""
function sequence_features(f::AbstractVector; t=0:length(f)-1, min_n=12, n_grid=300, positive::Bool=true)
    length(t) == length(f) || throw(DimensionMismatch("one time per syllable required"))
    min_n >= 5 && n_grid >= 2 || throw(ArgumentError("require min_n ≥ 5 and n_grid ≥ 2"))
    idx = findall(i -> isfinite(f[i]) && (!positive || f[i] > 0) && isfinite(t[i]), eachindex(f))
    y = Float64[f[i] for i in idx]
    x = Float64[t[i] for i in idx]
    n = length(y)
    scale = n == 0 ? NaN : 100 / mean(y)
    d, dd = _differences(y, idx)
    pairs = findall(==(1), diff(idx))
    a, b = y[pairs], y[pairs .+ 1]
    lag1 = length(a) >= 2 && !allequal(a) && !allequal(b) ? cor(a, b) : NaN
    raw = (n_syllables=n, global_sd_khz=n >= 2 ? std(y) : NaN,
           local_step=_mean_abs(d), rap_step=_mean_abs(dd) / 3,
           local_jitter_pct=scale * _mean_abs(d), rap_jitter_pct=scale * _mean_abs(dd) / 3,
           roughness_khz=isempty(dd) ? NaN : sqrt(mean(abs2, dd)), autocorr_lag1=lag1)
    unavailable = (trend=NaN, wave_amplitude_khz=NaN, wave_frequency=NaN,
                   wave_period=NaN, wave_r2=NaN, residual_sd_khz=NaN,
                   residual_step=NaN, residual_rap_step=NaN,
                   residual_jitter_pct=NaN, residual_rap_pct=NaN)
    if n < min_n || !all(>(0), diff(x))
        return merge(raw, unavailable)
    end

    x .-= first(x)
    X = hcat(ones(n), x)
    linear = X \ y
    residual = y - X * linear
    baseline = sum(abs2, residual)
    if baseline <= eps(Float64)^2 * sum(abs2, y) * 100
        return merge(raw, unavailable, (trend=linear[2], wave_amplitude_khz=0.0,
                     residual_sd_khz=0.0, residual_step=0.0, residual_rap_step=0.0,
                     residual_jitter_pct=0.0, residual_rap_pct=0.0))
    end

    # Search at least two cycles, with at least three median intervals per cycle.
    lo, hi = 2 / last(x), 1 / (3 * median(diff(x)))
    best = baseline
    slope, amplitude, frequency = linear[2], 0.0, NaN
    if hi >= lo
        M = hcat(X, zeros(n, 2))
        for ν in range(lo, hi; length=n_grid)
            M[:, 3] .= sinpi.(2ν .* x)
            M[:, 4] .= cospi.(2ν .* x)
            c = M \ y
            r = y - M * c
            sse = sum(abs2, r)
            if sse < best
                best, residual = sse, r
                slope, amplitude, frequency = c[2], hypot(c[3], c[4]), ν
            end
        end
    end
    rd, rdd = _differences(residual, idx)
    return merge(raw, (trend=slope, wave_amplitude_khz=amplitude,
                       wave_frequency=frequency, wave_period=1 / frequency,
                       wave_r2=hi >= lo ? 1 - best / baseline : NaN,
                       residual_sd_khz=std(residual),
                       residual_step=_mean_abs(rd), residual_rap_step=_mean_abs(rdd) / 3,
                       residual_jitter_pct=scale * _mean_abs(rd),
                       residual_rap_pct=scale * _mean_abs(rdd) / 3))
end

function _sequence_columns(f, onsets)
    s = sequence_features(f)
    time = sequence_features(f; t=onsets)
    return (seq_global_sd_khz=s.global_sd_khz, seq_local_jitter_pct=s.local_jitter_pct,
            seq_rap_jitter_pct=s.rap_jitter_pct, seq_roughness_khz=s.roughness_khz,
            seq_autocorr_lag1=s.autocorr_lag1,
            seq_wave_amplitude_khz=s.wave_amplitude_khz, seq_wave_period_syll=s.wave_period,
            seq_wave_r2=s.wave_r2, seq_trend_khz_per_syll=s.trend,
            seq_residual_sd_khz=s.residual_sd_khz, seq_residual_jitter_pct=s.residual_jitter_pct,
            seq_residual_rap_pct=s.residual_rap_pct,
            seq_wave_period_s=time.wave_period, seq_trend_khz_per_s=time.trend,
            seq_time_wave_amplitude_khz=time.wave_amplitude_khz, seq_time_wave_r2=time.wave_r2,
            seq_time_residual_sd_khz=time.residual_sd_khz,
            seq_time_residual_jitter_pct=time.residual_jitter_pct,
            seq_time_residual_rap_pct=time.residual_rap_pct)
end

"""
Bout columns for the ordered syllable levels (dB above the noise floor, `snr_db`): the
same statistics as `_sequence_columns`, with step sizes in dB instead of % of the mean.
"""
function _level_sequence_columns(L, onsets)
    s = sequence_features(L; positive=false)
    time = sequence_features(L; t=onsets, positive=false)
    return (lvl_seq_global_sd_db=s.global_sd_khz, lvl_seq_local_step_db=s.local_step,
            lvl_seq_rap_step_db=s.rap_step, lvl_seq_roughness_db=s.roughness_khz,
            lvl_seq_autocorr_lag1=s.autocorr_lag1,
            lvl_seq_wave_amplitude_db=s.wave_amplitude_khz, lvl_seq_wave_period_syll=s.wave_period,
            lvl_seq_wave_r2=s.wave_r2, lvl_seq_trend_db_per_syll=s.trend,
            lvl_seq_residual_sd_db=s.residual_sd_khz, lvl_seq_residual_step_db=s.residual_step,
            lvl_seq_residual_rap_db=s.residual_rap_step,
            lvl_seq_wave_period_s=time.wave_period, lvl_seq_trend_db_per_s=time.trend,
            lvl_seq_time_wave_amplitude_db=time.wave_amplitude_khz, lvl_seq_time_wave_r2=time.wave_r2,
            lvl_seq_time_residual_sd_db=time.residual_sd_khz,
            lvl_seq_time_residual_step_db=time.residual_step,
            lvl_seq_time_residual_rap_db=time.residual_rap_step)
end
