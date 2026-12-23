# Synthesis from measured features: re-create a syllable (or a bout) from its numbers, and
# morph between real ones by interpolating those numbers.
#
# The feature vector is used as an interpretable "latent space": contour (Legendre c0, c1, c2:
# centre, sweep, arch), duration, level, HNR, 2nd-harmonic level, jitter and shimmer. A tone
# follows the contour; noise, harmonic, frequency and amplitude perturbations are set so that
# `syllable_features` measures the target values again (calibrated by re-measuring the
# synthetic syllable). The amplitude envelope is taken from the real call's audio when it is
# available (`syllable_envelope`), otherwise a smooth rise and fall. What the features do not
# hold is not reproduced: frequency jumps (n_jumps), contours beyond 2nd order. Compare a
# real syllable with its re-synthesis before reading a morph.

const ENVELOPE_POINTS = 48
# default envelope: smooth rise and fall over 15 % of the call at each end
const DEFAULT_ENVELOPE = [sinpi(clamp(min(u, 1 - u) / 0.15, 0, 0.5)) for u in range(0, 1; length=ENVELOPE_POINTS)]

"""
    syllable_envelope(x, fs, onset, offset; band=(30e3, 110e3), k=48, smooth_s=2.5e-4) -> Vector

Amplitude envelope of a call: Hilbert envelope of the audio band-limited to `band`, smoothed
over `smooth_s`, with the noise power (from 3 ms of margin on each side) subtracted, sampled at
`k` points from onset to offset and scaled to a maximum of 1. Taken from the waveform rather
than the spectrogram, whose 2 ms frames would smear the onsets. Returns `DEFAULT_ENVELOPE`
(resampled to `k`) when the call cannot be read.
"""
function syllable_envelope(x::AbstractVector, fs::Real, onset::Real, offset::Real;
                           band=(30e3, 110e3), k::Integer=ENVELOPE_POINTS, smooth_s::Real=2.5e-4)
    pad = 0.003
    a = max(1, round(Int, (onset - pad) * fs) + 1)
    b = min(length(x), round(Int, (offset + pad) * fs))
    i0, i1 = round(Int, onset * fs) + 1 - a + 1, round(Int, offset * fs) - a + 1
    default = _resample(DEFAULT_ENVELOPE, k)
    (1 <= i0 && i0 + 8 <= i1 <= b - a + 1) || return default     # at least 8 samples of call
    seg = Float64.(@view x[a:b])
    n = length(seg)
    X = fft(seg)
    f = (0:n-1) .* fs ./ n                       # negative-frequency bins lie above fs/2: dropped
    X .*= [(band[1] <= fi <= min(band[2], fs / 2)) ? 2.0 : 0.0 for fi in f]
    e2 = abs2.(ifft(X))
    w = max(1, round(Int, smooth_s * fs / 2))
    cs = vcat(0.0, cumsum(e2))
    e2s = [(cs[min(n, i + w)+1] - cs[max(1, i - w)]) / (min(n, i + w) - max(1, i - w) + 1) for i in 1:n]
    margin = vcat(e2s[1:max(1, i0 - 1)], e2s[min(n, i1 + 1):n])
    noise = isempty(margin) ? 0.0 : median(margin)
    env = sqrt.(max.(e2s[i0:i1] .- noise, 0.0))
    mx = maximum(env)
    mx > 0 || return default
    r = _resample(env, k)
    return r ./ maximum(r)
end

_resample(v, k) = (length(v) == k ? collect(Float64, v) :
                   [(j = 1 + (i - 1) * (length(v) - 1) / (k - 1); l = clamp(floor(Int, j), 1, length(v) - 1);
                     v[l] + (j - l) * (v[l+1] - v[l])) for i in 1:k])
#
# Synthetic syllables are illustrations of what a feature difference sounds / looks like.
# They are not data: never analyse them as recordings.

"""
    syllable_params(row; envelope=nothing)

Synthesis parameters of one syllable (kHz, ms, dB, %) from a syllables.csv row. Pass the
call's `syllable_envelope` (from its audio) as `envelope`; without it the default smooth rise
and fall is used.
"""
function syllable_params(r; envelope=nothing)
    g(k, d) = (hasproperty(r, k) && getproperty(r, k) isa Real && isfinite(getproperty(r, k))) ?
              Float64(getproperty(r, k)) : d
    return (duration_ms=g(:duration_ms, 20.0), c0_khz=g(:c0_khz, g(:f_mean_khz, 70.0)), c1_khz=g(:c1_khz, 0.0),
            c2_khz=g(:c2_khz, 0.0), snr_db=g(:snr_db, 30.0), hnr_db=g(:hnr_db, 30.0),
            harmonic_ratio_db=g(:harmonic_ratio_db, -60.0), jitter_rap_pct=g(:jitter_rap_pct, 0.0),
            shimmer_apq3_pct=g(:shimmer_apq3_pct, 0.0),
            envelope=envelope === nothing ? copy(DEFAULT_ENVELOPE) : _resample(envelope, ENVELOPE_POINTS))
end

"""
    mix_params(ps, ws) -> params

Weighted combination of syllable parameters (weights sum to 1): duration on a log scale,
levels in dB, the rest linearly; envelopes point by point over normalized time (rescaled to a
maximum of 1). Bilinear morphs use four corners with weights
(1−u)(1−v), u(1−v), (1−u)v, uv.
"""
function mix_params(ps::AbstractVector, ws::AbstractVector)
    w = ws ./ sum(ws)
    lin(k) = sum(wi * getproperty(p, k) for (p, wi) in zip(ps, w))
    return (duration_ms=exp(sum(wi * log(p.duration_ms) for (p, wi) in zip(ps, w))),
            c0_khz=lin(:c0_khz), c1_khz=lin(:c1_khz), c2_khz=lin(:c2_khz), snr_db=lin(:snr_db),
            hnr_db=lin(:hnr_db), harmonic_ratio_db=lin(:harmonic_ratio_db),
            jitter_rap_pct=lin(:jitter_rap_pct), shimmer_apq3_pct=lin(:shimmer_apq3_pct),
            envelope=(e = sum(wi .* _envelope(p) for (p, wi) in zip(ps, w)); e ./ max(maximum(e), eps())))
end

_envelope(p) = hasproperty(p, :envelope) ? p.envelope : DEFAULT_ENVELOPE

# raw synthesis with explicit knobs; the call sits at [pad, pad + duration]
function _synth_raw(p, knobs; fs, pad_s, noise, seed)
    rng = Xoshiro(seed)
    T = p.duration_ms / 1000
    n = round(Int, (T + 2pad_s) * fs)
    x = noise .* randn(rng, n)
    i0 = round(Int, pad_s * fs) + 1
    m = max(8, round(Int, T * fs))
    envp = _envelope(p)
    env = _resample(envp, m)
    # A detected call can still be loud at its onset / offset; cutting it there would click
    # (broadband splatter, read as a frequency jump). Taper the last 0.25 ms at both ends.
    nt = min(m ÷ 4, max(1, round(Int, 2.5e-4 * fs)))
    for i in 1:nt
        g = sinpi(0.5 * (i - 0.5) / nt)^2
        env[i] *= g; env[m-i+1] *= g
    end
    # The measured contour spans the valid frames: ridge ≥ valid_db above the floor, and the
    # level (`snr_db`) is the median ridge dB over them. So the synthetic contour runs over the
    # part of the envelope that would pass that rule at this level, not over silent margins.
    loud = filter(>(0.05), env)
    ref = isempty(loud) ? 1.0 : median(loud)
    thr = ref * 10^((FeatureParams().valid_db - p.snr_db) / 20)
    v = findall(>=(thr), env)
    v0, v1 = isempty(v) ? (1, m) : (first(v), last(v))
    τ = [v1 > v0 ? clamp(2 * (i - v0) / (v1 - v0) - 1, -1, 1) : 0.0 for i in 1:m]
    f = 1e3 .* (p.c0_khz .+ p.c1_khz .* τ .+ p.c2_khz .* (3 .* τ .^ 2 .- 1) ./ 2)
    # jitter / shimmer: smooth random perturbations on a ~1 ms grid. Faster ones put FM / AM
    # sidebands kHz away from the ridge (a visible halo) that real calls do not show.
    step = max(1, round(Int, 1e-3 * fs))
    k = cld(m, step) + 2
    # linear interpolation between random points: steps would splatter broadband energy (= noise)
    smooth(r) = [(j = (i - 1) / step; l = floor(Int, j); r[l+1] + (j - l) * (r[l+2] - r[l+1])) for i in 1:m]
    jit = smooth(randn(rng, k))
    shm = smooth(randn(rng, k))
    f = f .* (1 .+ knobs.jitter .* jit)
    ϕ = 2π .* cumsum(f) ./ fs
    a = knobs.amp .* env .* max.(0.0, 1 .+ knobs.shimmer .* shm)
    s = a .* sin.(ϕ)
    knobs.h2 > 0 && (s .+= knobs.h2 .* a .* (2f .< fs / 2) .* sin.(2 .* ϕ .+ 0.7))
    # tonal noise: narrowband noise riding on the contour (lowers HNR, keeps the band)
    if knobs.nz > 0
        nb = randn(rng, m)
        w = max(3, round(Int, 2e-4 * fs))                   # ~5 kHz wide band
        nb = [mean(@view nb[max(1, i - w):min(m, i + w)]) for i in 1:m]
        nb ./= max(std(nb), eps())
        s .+= knobs.nz .* a .* nb .* sin.(ϕ .+ 1.3)
    end
    x[i0:i0+m-1] .+= s
    return x, (i0 - 1) / fs, (i0 - 1 + m) / fs
end

"""
    synth_syllable(p; fs=250e3, pad_s=0.01, noise=1e-3, seed=1, calibrate=true, fp=FeatureParams())
        -> (x, onset_s, offset_s, measured, knobs)

Waveform of one syllable with parameters `p` (`syllable_params` / `mix_params`), in white
noise of SD `noise`. With `calibrate`, level, jitter, shimmer and HNR are adjusted over a
few rounds until `syllable_features` measures them close to the targets; `measured` holds the
final measurement (compare it with `p`); `knobs` are the calibrated synthesis settings. The
same `seed` gives the same noise: morph frames then differ only by their parameters.
"""
function synth_syllable(p; fs::Real=250e3, pad_s::Real=0.01, noise::Real=1e-3, seed::Integer=1,
                        calibrate::Bool=true, fp::FeatureParams=FeatureParams())
    best = _synth_syllable(p; fs, pad_s, noise, seed, calibrate, fp)
    calibrate || return best
    # A chance noise peak in a faint edge frame can pass the valid-frame rule and bend the
    # measured contour (it happens in recordings too). If the re-measured contour misses by
    # more than 0.5 kHz, try other noise draws (at most 3 in all) and keep the closest.
    miss(r) = (ft = r[4]; ft.qc_pass ? abs(ft.c0_khz - p.c0_khz) + abs(ft.c1_khz - p.c1_khz) + abs(ft.c2_khz - p.c2_khz) : Inf)
    for k in 1:2
        miss(best) <= 0.5 && break
        r = _synth_syllable(p; fs, pad_s, noise, seed=seed + 7919k, calibrate, fp)
        miss(r) < miss(best) && (best = r)
    end
    return best
end

function _synth_syllable(p; fs, pad_s, noise, seed, calibrate, fp)
    knobs = (amp=noise * 10^(p.snr_db / 20) / 4, jitter=min(0.01, p.jitter_rap_pct / 100 * 2),
             shimmer=min(0.3, p.shimmer_apq3_pct / 100 * 2.0), h2=10^(p.harmonic_ratio_db / 20),
             nz=0.0)        # start clean: the HNR estimator itself tops out near real values
    local x, on, off, ft
    # Caps keep the call tonal: frame-level jitter / shimmer and HNR are partly estimator
    # noise (SNR-dependent), so some targets cannot be reached with a clean tone. The rest
    # of the mismatch is reported in `measured`, not hidden.
    jmax, smax = 0.01, 0.3
    for round in 1:(calibrate ? 5 : 1)
        x, on, off = _synth_raw(p, knobs; fs, pad_s, noise, seed)
        calibrate || break
        ft = syllable_features(x, fs, USVEvent(on, off, NaN, NaN); fp)
        ft.qc_pass || break
        ratio(target, got) = (isfinite(got) && got > 1e-6 && target > 1e-6) ? clamp(target / got, 0.1, 10.0) : 1.0
        nz = knobs.nz
        if isfinite(ft.hnr_db)
            nz = ft.hnr_db > p.hnr_db + 1 ? max(nz, 0.01) * 10^((ft.hnr_db - p.hnr_db) / 20) :
                 nz * 10^((ft.hnr_db - p.hnr_db) / 20)        # lower noise; a clean tone is the limit
        end
        knobs = (amp=knobs.amp * 10^((p.snr_db - ft.snr_db) / 20),
                 jitter=min(jmax, knobs.jitter * ratio(p.jitter_rap_pct, ft.jitter_rap_pct)),
                 shimmer=min(smax, knobs.shimmer * ratio(p.shimmer_apq3_pct, ft.shimmer_apq3_pct)),
                 h2=knobs.h2, nz=clamp(nz, 0.0, 3.0))
    end
    ft = syllable_features(x, fs, USVEvent(on, off, NaN, NaN); fp)
    return x, on, off, ft, knobs
end

# ── bouts ─────────────────────────────────────────────────────────────

"""
    bout_params(bout, syllables; envelope=nothing) -> params

Synthesis parameters of one bout: its syllable template (mean syllable parameters; pass the
syllables' typical `syllable_envelope` as `envelope`, else the default rise and fall), timing
(mean ISI, CV of ISI, number of syllables), and for the syllable centre frequency and the
level: base, trend per s, wave (sine: period and its sin / cos amplitudes, zigzag: amplitude
over syllable order, as in `sequence_features`) and the residual SD and lag-1 correlation.
`syllables` are that bout's rows of syllables.csv in onset order.
"""
function bout_params(b, syls; envelope=nothing)
    ss = sort(collect(syls); by=s -> s.onset_s)
    n = length(ss)
    on = Float64[s.onset_s for s in ss]
    isi = diff(on)
    tmpl = mix_params([syllable_params(s) for s in ss], ones(n))
    envelope === nothing || (tmpl = merge(tmpl, (envelope=_resample(envelope, ENVELOPE_POINTS),)))
    num(r, k) = hasproperty(r, k) && getproperty(r, k) isa Real ? Float64(getproperty(r, k)) : NaN
    shape(p) = hasproperty(b, Symbol(p, "_wave_shape")) ? string(coalesce(getproperty(b, Symbol(p, "_wave_shape")), "")) : ""
    function seq(p, col)
        y = Float64[num(s, col) for s in ss]
        ok = isfinite.(y)
        x = on .- first(on)
        hz = num(b, Symbol(p, "_wave_hz"))
        kind = shape(p) == "zigzag" ? :zigzag : isfinite(hz) ? :sine : :none
        cols = [ones(n) x]
        kind === :sine && (cols = hcat(cols, sinpi.(2hz .* x), cospi.(2hz .* x)))
        kind === :zigzag && (cols = hcat(cols, Float64.((-1) .^ (0:n-1))))
        count(ok) >= size(cols, 2) + 1 || return (base=count(ok) > 0 ? mean(y[ok]) : NaN, trend=0.0,
                                                 period=NaN, a_sin=0.0, a_cos=0.0, a_zig=0.0, sd=0.0, rho=0.0)
        c = _wave_coef(cols[ok, :], y[ok])
        r = y[ok] .- cols[ok, :] * c
        rho = length(r) >= 4 && std(r) > 0 ? clamp(cor(r[1:end-1], r[2:end]), -0.9, 0.9) : 0.0
        return (base=c[1], trend=c[2], period=kind === :sine ? 1 / hz : NaN,
                a_sin=kind === :sine ? c[3] : 0.0, a_cos=kind === :sine ? c[4] : 0.0,
                a_zig=kind === :zigzag ? c[3] : 0.0, sd=std(r), rho=rho)
    end
    return (n=n, isi_s=isempty(isi) ? 0.075 : mean(isi), cv_isi=length(isi) >= 2 ? std(isi) / mean(isi) : 0.0,
            syllable=tmpl, f=seq("f", :f_mean_khz), level=seq("level", :snr_db))
end

function _mix_seq(qs, w)
    lin(k) = sum(wi * getproperty(q, k) for (q, wi) in zip(qs, w))
    # a sine's period: weighted log-mean over the corners that have one (amplitudes still mix to 0)
    pw = [(q.period, wi) for (q, wi) in zip(qs, w) if isfinite(q.period)]
    period = isempty(pw) ? NaN : exp(sum(wi * log(pq) for (pq, wi) in pw) / sum(last, pw))
    return (base=lin(:base), trend=lin(:trend), period=period, a_sin=lin(:a_sin), a_cos=lin(:a_cos),
            a_zig=lin(:a_zig), sd=sqrt(max(0.0, lin(:sd)^2)), rho=lin(:rho))
end

"""Weighted combination of bout parameters (see `mix_params`); n rounds to a whole syllable."""
function mix_bout_params(bs::AbstractVector, ws::AbstractVector)
    w = ws ./ sum(ws)
    return (n=max(2, round(Int, sum(wi * b.n for (b, wi) in zip(bs, w)))),
            isi_s=exp(sum(wi * log(b.isi_s) for (b, wi) in zip(bs, w))),
            cv_isi=sum(wi * b.cv_isi for (b, wi) in zip(bs, w)),
            syllable=mix_params([b.syllable for b in bs], w),
            f=_mix_seq([b.f for b in bs], w), level=_mix_seq([b.level for b in bs], w))
end

"""
    synth_bout(bp; fs=250e3, pad_s=0.05, noise=1e-3, seed=1) -> (x, onsets)

Waveform of a bout: `bp.n` syllables (template `bp.syllable`), ISIs with mean `bp.isi_s` and
CV `bp.cv_isi`; each syllable's centre frequency and level follow base + trend + wave (+ AR(1)
residuals with the bout's SD and lag-1 correlation). The same `seed` gives the same random
parts, so morph frames differ only by their parameters.
"""
function synth_bout(bp; fs::Real=250e3, pad_s::Real=0.05, noise::Real=1e-3, seed::Integer=1)
    rng = Xoshiro(seed)
    n = bp.n
    isi = bp.isi_s .* max.(0.3, 1 .+ bp.cv_isi .* randn(rng, n - 1))
    on = vcat(0.0, cumsum(isi))
    z = randn(rng, n, 2)
    function series(q, j)
        e = zeros(n)
        for i in 1:n
            e[i] = i == 1 ? z[i, j] : q.rho * e[i-1] + sqrt(1 - q.rho^2) * z[i, j]
        end
        wave = isfinite(q.period) ? q.a_sin .* sinpi.(2on ./ q.period) .+ q.a_cos .* cospi.(2on ./ q.period) : zeros(n)
        return q.base .+ q.trend .* on .+ wave .+ q.a_zig .* (-1) .^ (0:n-1) .+ q.sd .* e
    end
    fc, lv = series(bp.f, 1), series(bp.level, 2)
    T = last(on) + bp.syllable.duration_ms / 1000 + 2pad_s
    x = noise .* randn(rng, round(Int, T * fs))
    # calibrate the template syllable once in the same noise, then scale its level per syllable
    _, _, _, _, knobs = synth_syllable(bp.syllable; fs, noise, seed)
    for i in 1:n
        L0 = isfinite(lv[i]) ? lv[i] : bp.syllable.snr_db
        p = merge(bp.syllable, (c0_khz=fc[i],))
        k = merge(knobs, (amp=knobs.amp * 10^((L0 - bp.syllable.snr_db) / 20),))
        s, _, _ = _synth_raw(p, k; fs, pad_s=0.0, noise=0.0, seed=seed + i)
        i0 = round(Int, (pad_s + on[i]) * fs) + 1
        L = min(length(s), length(x) - i0 + 1)
        x[i0:i0+L-1] .+= s[1:L]
    end
    return x, on .+ pad_s
end
