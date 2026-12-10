# Synthetic multi-mouse, multi-day USV recordings with known ground truth, for testing
# the pipeline end to end. Not a model of real mouse vocal behaviour — just enough
# structure (individual traits, bouts, channel effects, clicks) to exercise every stage.

using Random, Statistics, FFTW

Base.@kwdef struct MouseTraits
    f_center::Float64     # kHz
    sweep::Float64        # kHz, generator convention (end − start)
    arch::Float64         # kHz
    fm_jitter::Float64    # kHz rms of fast FM perturbation  (→ jitter)
    am_shimmer::Float64   # relative rms of fast AM          (→ shimmer)
    noise_frac::Float64   # amplitude of the noisy component (→ lower HNR, more spread)
    harmonic::Float64     # relative amplitude of 2f         (→ harmonic ratio)
    dur_ms::Float64
    isi_ms::Float64       # typical within-bout gap
end

rand_mouse(rng) = MouseTraits(f_center=58 + 22rand(rng), sweep=10randn(rng), arch=6randn(rng),
    fm_jitter=0.1 + 1.1rand(rng), am_shimmer=0.03 + 0.27rand(rng), noise_frac=0.5rand(rng),
    harmonic=0.4rand(rng), dur_ms=25 + 45rand(rng), isi_ms=30 + 40rand(rng))

Base.@kwdef struct DayChannel
    tilt_db::Float64      # dB per 10 kHz around 70 kHz (microphone/room response)
    bump_khz::Float64     # resonance centre
    bump_db::Float64
    noise_rms::Float64
    click_rate::Float64   # clicks per second
end

rand_day(rng) = DayChannel(tilt_db=3randn(rng), bump_khz=40 + 60rand(rng), bump_db=4randn(rng),
                           noise_rms=0.004 + 0.008rand(rng), click_rate=0.5 + 2rand(rng))

"""Unit-variance Gaussian noise low-passed by a moving average of `L` samples."""
function smooth_noise(rng, n, L)
    z = cumsum(randn(rng, n + L))
    y = (z[L+1:end] .- z[1:end-L])
    return y ./ std(y)
end

function synth_syllable(rng, m::MouseTraits, fs)
    dur = m.dur_ms * exp(0.2randn(rng)) / 1000
    n = round(Int, dur * fs)
    u = range(0, 1; length=n)
    q = 1 .- 4 .* (u .- 0.5) .^ 2
    c = m.f_center + 2.5randn(rng); s = m.sweep + 4randn(rng); a = m.arch + 3randn(rng)
    f = c .+ s .* (u .- 0.5) .+ a .* (q .- mean(q))
    f = clamp.(f, 33, 107) .+ m.fm_jitter .* smooth_noise(rng, n, round(Int, 2e-4fs))
    ϕ = 2π .* cumsum(1000 .* f) ./ fs .+ 2π * rand(rng)
    ramp = max(2, round(Int, 0.1n))
    env = ones(n)
    edge = 0.5 .- 0.5 .* cos.(range(0, π; length=ramp))
    env[1:ramp] .= edge; env[end-ramp+1:end] .= reverse(edge)
    env .*= max.(1 .+ m.am_shimmer .* smooth_noise(rng, n, round(Int, 3e-4fs)), 0)
    y = env .* sin.(ϕ)
    harm_ok = 2000 .* f .< 0.45fs
    y .+= m.harmonic .* env .* harm_ok .* sin.(2 .* ϕ)
    L = round(Int, fs / 3000)                       # ≈ ±3 kHz noisy band around the ridge
    y .+= m.noise_frac .* env .* (smooth_noise(rng, n, L) .* sin.(ϕ) .+ smooth_noise(rng, n, L) .* cos.(ϕ)) ./ sqrt(2)
    return y
end

"""Apply the day's frequency response (tilt + resonance) to a signal via FFT."""
function apply_channel(x, fs, d::DayChannel)
    X = rfft(x)
    f = (0:length(X)-1) .* fs ./ length(x) ./ 1000
    gdb = d.tilt_db .* (f .- 70) ./ 10 .+ d.bump_db .* exp.(-0.5 .* ((f .- d.bump_khz) ./ 8) .^ 2)
    return irfft(X .* 10 .^ (gdb ./ 20), length(x))
end

"""
    simulate_recording(rng, mouse, day; dur_s=8.0, fs=300e3)
        -> (x, truth::Vector{NamedTuple(onset, offset, bout)})
"""
function simulate_recording(rng, m::MouseTraits, d::DayChannel; dur_s=8.0, fs=300e3)
    n = round(Int, dur_s * fs)
    x = zeros(n)
    truth = NamedTuple[]
    t = 0.1 + 0.3rand(rng)
    bout = 0
    while true
        bout += 1
        amp = 0.15 + 0.35rand(rng)                  # distance to the mic, per bout
        for _ in 1:rand(rng, 3:10)
            y = synth_syllable(rng, m, fs)
            i0 = round(Int, t * fs) + 1
            i0 + length(y) > n && @goto done
            x[i0:i0+length(y)-1] .+= amp * (0.8 + 0.4rand(rng)) .* y
            push!(truth, (onset=t, offset=t + length(y) / fs, bout=bout))
            t += length(y) / fs + m.isi_ms * exp(0.3randn(rng)) / 1000
        end
        t += 0.35 + 0.8rand(rng)                     # between-bout pause
    end
    @label done
    x .+= d.noise_rms .* randn(rng, n)               # ambient noise, shaped by the mic too
    for _ in 1:round(Int, d.click_rate * dur_s)      # cage clicks: short broadband bursts
        i0 = rand(rng, 1:n-200)
        k = 0:149
        x[i0 .+ k] .+= 0.3 .* randn(rng, 150) .* exp.(-k ./ 30)
    end
    x = apply_channel(x, fs, d)
    x .+= 0.002 .* randn(rng, n)                     # electronic noise (after the mic)
    return x, truth
end
