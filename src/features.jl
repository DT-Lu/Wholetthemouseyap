# Part 3a — Per-syllable features: contour shape + voice-quality analogues.
#
# Contour: per-frame ridge (peak frequency, parabolic interpolation), fitted with
# Legendre polynomials on normalized time t ∈ [-1, 1]:
#     f(t) ≈ c0·P0 + c1·P1(t) + c2·P2(t),   P1 = t,  P2 = (3t² − 1)/2
# In the pseudodata generator's convention (f = center + sweep(u−½) + arch(q − q̄)):
#     center = c0,  sweep = 2·c1,  arch = −1.5·c2       (exact for that generator)
#     slope_khz_per_s = sweep / contour length (s)   — sweep rate, comparable across durations
#
# Voice-quality analogues. Praat's jitter/shimmer are cycle-to-cycle measures; a 70 kHz
# call sampled at 300 kHz has ~4 samples per cycle, so cycles cannot be measured.
# They are defined here at frame level (timescale ≈ STFT window, 1.7 ms here):
#   jitter_rap_pct    : mean |f_i − mean(f_{i−1}, f_i, f_{i+1})| / mean f × 100   (Praat RAP form)
#   shimmer_apq3_pct  : same 3-point form on ridge amplitude                     (Praat APQ3 form)
#   shimmer_local_db  : mean |20 log10(A_{i+1}/A_i)|
# The 3-point form cancels the call's own linear sweep / ramp locally. Pairs across a
# frequency jump are excluded. Both are SNR-dependent (estimator noise) — compare at
# matched SNR or keep `snr_db` as a covariate.
#   hnr_db            : ridge(+2nd harmonic) energy vs the rest of the call band, all after
#                       subtracting the background noise floor, so it measures how tonal vs
#                       noisy the *call* is, not the recording SNR.
#   harmonic_ratio_db : energy at 2f relative to f (frames where 2f < band top / Nyquist)
#   ridge_spread_khz  : energy-weighted spectral spread around the ridge (broadband-ness)
#   flatness          : Wiener entropy of the noise-subtracted call band

Base.@kwdef struct FeatureParams
    spec::SpecParams = SpecParams(nfft=512, hop=64, fmin=25e3, fmax=150e3)
    ridge_fmin::Float64 = 30e3
    ridge_fmax::Float64 = 110e3
    valid_db::Float64 = 8.0          # frame enters the contour if ridge is ≥ this above floor
    jump_khz::Float64 = 8.0          # |Δf| between frames that counts as a frequency jump
    harm_halfwidth::Int = 2          # ± bins summed around f and 2f
    hnr_cap_db::Float64 = 40.0
    min_valid_frames::Int = 5
    min_valid_fraction::Float64 = 0.5
    min_ridge_run_ms::Float64 = 1.0
end

const _NAN_FEATURES = (n_valid_frames=0, n_total_frames=0, valid_frame_fraction=NaN,
    longest_ridge_run_ms=NaN, n_valid_triplets=0, qc_pass=false, qc_reason="no_audio",
    snr_db=NaN, f_mean_khz=NaN, f_min_khz=NaN,
    f_max_khz=NaN, bandwidth_khz=NaN, c0_khz=NaN, c1_khz=NaN, c2_khz=NaN,
    center_khz=NaN, sweep_khz=NaN, arch_khz=NaN, slope_khz_per_s=NaN, fit_rmse_khz=NaN, n_jumps=NaN,
    jitter_rap_pct=NaN, shimmer_apq3_pct=NaN, shimmer_local_db=NaN, hnr_db=NaN,
    harmonic_ratio_db=NaN, ridge_spread_khz=NaN, flatness=NaN)

"""
    syllable_features(x, fs, ev; fp=FeatureParams(), floor=noise_floor(x, fs, fp.spec))

Feature NamedTuple for one detected event. Pass `floor` explicitly when processing many
events of the same file (it must be computed with `fp.spec`).
"""
function syllable_features(x, fs, ev::USVEvent; fp::FeatureParams=FeatureParams(),
                           floor=noise_floor(x, fs, fp.spec))
    fp.min_valid_frames >= 3 || throw(ArgumentError("min_valid_frames must be at least 3"))
    0 <= fp.min_valid_fraction <= 1 || throw(ArgumentError("min_valid_fraction must be in [0, 1]"))
    fp.min_ridge_run_ms >= 0 || throw(ArgumentError("min_ridge_run_ms must be nonnegative"))
    p = fp.spec
    frames = time_to_frame(ev.onset, fs, p):time_to_frame(ev.offset, fs, p)
    S = spec_frames(x, fs, p, frames)
    W = S ./ floor
    _, freqs = band_bins(fs, p)
    df = freqs[2] - freqs[1]
    rsel = findall(f -> fp.ridge_fmin <= f <= fp.ridge_fmax, freqs)
    nb, nt = size(S)
    h = fp.harm_halfwidth
    tiny = 1e-30

    f = fill(NaN, nt); A = fill(NaN, nt); snr = fill(NaN, nt)
    hnr = fill(NaN, nt); hr = fill(NaN, nt); spread = fill(NaN, nt); flat = fill(NaN, nt)
    for c in 1:nt
        wr = @view W[rsel, c]
        kk = argmax(wr)
        k = rsel[kk]
        pk_db = 10log10(W[k, c] + tiny)
        pk_db < fp.valid_db && continue
        snr[c] = pk_db
        δ = 0.0
        if 1 < k < nb
            a, b, d = log(W[k-1, c] + tiny), log(W[k, c] + tiny), log(W[k+1, c] + tiny)
            den = a - 2b + d
            δ = den < 0 ? clamp(0.5 * (a - d) / den, -0.5, 0.5) : 0.0
        end
        f[c] = (freqs[k] + δ * df) / 1000
        lo, hi = max(1, k - h), min(nb, k + h)
        A[c] = sqrt(sum(@view S[lo:hi, c]))

        E = max.(@view(S[:, c]) .- floor, 0.0)          # call energy above background
        H1 = sum(@view E[lo:hi])
        H = H1
        k2 = searchsortedfirst(freqs, 2 * freqs[k])
        if k2 + h <= nb && abs(freqs[min(k2, nb)] - 2freqs[k]) <= df
            H2 = sum(@view E[k2-h:k2+h])
            H += H2
            hr[c] = 10log10((H2 + tiny) / (H1 + tiny))
        end
        N = max(sum(E) - H, 0.0)
        hnr[c] = min(10log10((H + tiny) / (N + tiny)), fp.hnr_cap_db)
        Er = @view E[rsel]
        tot = sum(Er)
        if tot > 0
            fr = @view freqs[rsel]
            spread[c] = sqrt(sum(Er .* (fr .- freqs[k]) .^ 2) / tot) / 1000
            flat[c] = exp(mean(log.(Er .+ tot * 1e-6 / length(Er)))) / (tot / length(Er))
        end
    end

    v = findall(!isnan, f)
    # Isolated noise peaks can easily exceed valid_db in a wide search band.
    # Count a run only while the ridge remains contiguous in time and frequency.
    fv = f[v]
    adjacent = diff(v) .== 1
    jump = abs.(diff(fv)) .> fp.jump_khz
    ok_pair = adjacent .& .!jump
    longest = run = isempty(v) ? 0 : 1
    triples = 0
    for ok in ok_pair
        run = ok ? run + 1 : 1
        longest = max(longest, run)
        triples += run >= 3
    end
    run_ms = longest * p.hop * 1000 / fs
    fraction = length(v) / nt
    reason = length(v) < fp.min_valid_frames ? "few_frames" :
             fraction < fp.min_valid_fraction ? "low_coverage" :
             run_ms < fp.min_ridge_run_ms ? "short_ridge" : "ok"
    qc = (n_valid_frames=length(v), n_total_frames=nt, valid_frame_fraction=fraction,
          longest_ridge_run_ms=run_ms, n_valid_triplets=triples, qc_pass=reason == "ok", qc_reason=reason)
    qc.qc_pass || return merge(_NAN_FEATURES, qc)

    t = 2 .* (v .- v[1]) ./ (v[end] - v[1]) .- 1
    X = hcat(ones(length(t)), t, (3 .* t .^ 2 .- 1) ./ 2)
    coef = X \ fv
    rmse = sqrt(mean(abs2, fv .- X * coef))
    # linear trend per unit time: sweep (= 2·c1, change across the contour) / contour length
    T = (v[end] - v[1]) * p.hop / fs
    slope = T > 0 ? 2coef[2] / T : NaN

    # consecutive valid frames without a jump between them
    n_jumps = count(adjacent .& jump)
    Av = A[v]
    jit = Float64[]; shim = Float64[]
    for i in 2:length(v)-1
        (ok_pair[i-1] && ok_pair[i]) || continue
        push!(jit, abs(fv[i] - (fv[i-1] + fv[i] + fv[i+1]) / 3))
        push!(shim, abs(Av[i] - (Av[i-1] + Av[i] + Av[i+1]) / 3))
    end
    shim_db = [abs(20log10(Av[i+1] / Av[i])) for i in 1:length(v)-1 if ok_pair[i]]
    nanmean(z) = isempty(z) ? NaN : mean(z)
    nanmedian(z) = (z2 = filter(!isnan, z); isempty(z2) ? NaN : median(z2))

    return (; qc..., snr_db=median(snr[v]),
            f_mean_khz=mean(fv), f_min_khz=minimum(fv), f_max_khz=maximum(fv),
            bandwidth_khz=maximum(fv) - minimum(fv),
            c0_khz=coef[1], c1_khz=coef[2], c2_khz=coef[3],
            center_khz=coef[1], sweep_khz=2coef[2], arch_khz=-1.5coef[3],
            slope_khz_per_s=slope,
            fit_rmse_khz=rmse, n_jumps=n_jumps,
            jitter_rap_pct=100 * nanmean(jit) / mean(fv),
            shimmer_apq3_pct=100 * nanmean(shim) / mean(Av),
            shimmer_local_db=nanmean(shim_db),
            hnr_db=nanmedian(hnr[v]), harmonic_ratio_db=nanmedian(hr[v]),
            ridge_spread_khz=nanmedian(spread[v]), flatness=nanmedian(flat[v]))
end
