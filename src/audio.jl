# Audio I/O and band-limited STFT.

"""
    load_audio(path; channel=1) -> (x::Vector{Float64}, fs::Float64)

Read one recording as a mono signal.
  * `.h5`  WaveSurfer file: analog input `channel` (1-based), scaled to volts.
  * `.wav` mixed down to mono (`channel` ignored).
"""
function load_audio(path::AbstractString; channel::Int=1)
    if lowercase(splitext(path)[2]) in (".h5", ".hdf5")
        return load_wavesurfer(path; channel)
    end
    y, fs = wavread(path)
    x = size(y, 2) == 1 ? vec(Float64.(y)) : vec(mean(Float64.(y); dims=2))
    return x, Float64(fs)
end

"""Number of analog channels in a WaveSurfer `.h5` file."""
wavesurfer_nchannels(path::AbstractString) =
    h5open(fid -> length(read(fid["header"]["AIChannelScales"])), path, "r")

"""
    load_wavesurfer(path; channel=1, fs_default=250e3) -> (x, fs)

Read one analog channel from a WaveSurfer `.h5` recording (same layout and scaling as
`loadNIDAQdataFromh5` in USV_registration_GUI). The first `sweep_*` group in the file is
used. `fs` comes from `header/AcquisitionSampleRate` when present, else `fs_default`.
"""
function load_wavesurfer(path::AbstractString; channel::Int=1, fs_default::Real=250e3)
    h5open(path, "r") do fid
        sweeps = sort(filter(k -> startswith(k, "sweep_"), keys(fid)))
        isempty(sweeps) && error("$path: no sweep_* group (not a WaveSurfer file?)")
        raw = read(fid[sweeps[1]]["analogScans"])
        hdr = fid["header"]
        scales = vec(Float64.(read(hdr["AIChannelScales"])))
        coefs = Float64.(read(hdr["AIScalingCoefficients"]))
        nch = length(scales)
        # orient as (scans × channels) and (coefficients × channels)
        data = size(raw, 2) == nch ? raw : permutedims(raw)
        sc = size(coefs, 2) == nch ? coefs : permutedims(coefs)
        1 <= channel <= nch || error("$path: channel $channel requested, file has $nch")
        fs = haskey(hdr, "AcquisitionSampleRate") ?
             Float64(only(vec(read(hdr["AcquisitionSampleRate"])))) : Float64(fs_default)
        # ADC counts → volts: polynomial in counts (Horner), divided by the channel scale
        c = @view sc[:, channel]
        x = Vector{Float64}(undef, size(data, 1))
        @inbounds for i in eachindex(x)
            v = Float64(data[i, channel])
            acc = c[end]
            for k in length(c)-1:-1:1
                acc = c[k] + v * acc
            end
            x[i] = acc / scales[channel]
        end
        return x, fs
    end
end

"""
STFT settings. `fmin`/`fmax` select the frequency band kept (Hz).
Frame `j` is centred on sample `(j-1)*hop + 1` (signal zero-padded by nfft/2 on both sides).
"""
Base.@kwdef struct SpecParams
    nfft::Int = 512          # 300 kHz → 586 Hz bins, 1.7 ms window
    hop::Int = 128           # 0.43 ms at 300 kHz
    fmin::Float64 = 30e3
    fmax::Float64 = 110e3
end

hann_periodic(n) = 0.5 .- 0.5 .* cos.(2π .* (0:n-1) ./ n)

nframes(nsamples::Integer, p::SpecParams) = 1 + nsamples ÷ p.hop
frame_time(j, fs, p::SpecParams) = (j - 1) * p.hop / fs
time_to_frame(t, fs, p::SpecParams) = clamp(round(Int, t * fs / p.hop) + 1, 1, typemax(Int))

"""Indices of rfft bins (1-based) and their frequencies inside [fmin, fmax]."""
function band_bins(fs, p::SpecParams)
    freqs = (0:p.nfft÷2) .* fs ./ p.nfft
    idx = findall(f -> p.fmin <= f <= min(p.fmax, fs / 2), freqs)
    return idx, collect(freqs[idx])
end

"""
    spec_frames(x, fs, p, frames) -> S::Matrix{Float64} (nbins × length(frames))

Power spectrogram of the requested frame range, restricted to the band.
Only those frames are computed, so long files can be processed chunk by chunk.
"""
function spec_frames(x::AbstractVector, fs, p::SpecParams, frames::AbstractVector{<:Integer})
    n = p.nfft
    w = hann_periodic(n)
    wnorm = sum(abs2, w)
    idx, _ = band_bins(fs, p)
    S = Matrix{Float64}(undef, length(idx), length(frames))
    buf = zeros(n)
    plan = plan_rfft(buf)
    N = length(x)
    for (col, j) in enumerate(frames)
        s0 = (j - 1) * p.hop - n ÷ 2          # 0-based start sample of this frame
        @inbounds for k in 1:n
            i = s0 + k
            buf[k] = (1 <= i <= N) ? x[i] * w[k] : 0.0
        end
        X = plan * buf
        @inbounds for (r, b) in enumerate(idx)
            S[r, col] = abs2(X[b]) / wnorm
        end
    end
    return S
end

spectrogram(x, fs, p::SpecParams) = spec_frames(x, fs, p, 1:nframes(length(x), p))

"""
    noise_floor(x, fs, p; q=0.25, max_frames=20_000) -> Vector{Float64}

Estimated mean background power per band bin. Uses the per-bin `q`-quantile over (a
uniform subsample of) all frames, rescaled by 1/(−ln(1−q)) — exact for the exponential
distribution of STFT power of Gaussian noise — so `S ./ floor` is ≈1 on pure noise.
A low quantile keeps the estimate valid even where calls occupy many frames of a bin
(dense bouts, constant-frequency calls, short clips). For long recordings with drifting
noise, call this per chunk instead.
"""
function noise_floor(x, fs, p::SpecParams; q::Float64=0.25, max_frames::Int=20_000)
    nf = nframes(length(x), p)
    step = max(1, nf ÷ max_frames)
    S = spec_frames(x, fs, p, 1:step:nf)
    floor_ = [quantile(view(S, b, :), q) for b in axes(S, 1)] ./ (-log(1 - q))
    return max.(floor_, eps() * max(maximum(floor_), 1e-30))
end
