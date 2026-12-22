# Audio I/O and band-limited STFT.

"""
    load_audio(path; channel=1) -> (x::Vector{Float64}, fs::Float64)

Read one recording as a mono signal.
  * `.h5`  WaveSurfer file: analog input `channel` (1-based), scaled to volts.
  * `.wav` one input channel (1-based).
"""
function load_audio(path::AbstractString; channel::Int=1)
    if lowercase(splitext(path)[2]) in (".h5", ".hdf5")
        return load_wavesurfer(path; channel)
    end
    y, fs = wavread(path)
    1 <= channel <= size(y, 2) || throw(ArgumentError("$path: WAV has $(size(y, 2)) channels, requested $channel"))
    x = Float64.(y[:, channel])
    return x, Float64(fs)
end

"""Number of *active* analog input channels in a WaveSurfer `.h5` file (what `channel` indexes)."""
wavesurfer_nchannels(path::AbstractString) = h5open(fid -> wavesurfer_header(fid).n_active, path, "r")

_hread(f, p) = haskey(f, p) ? read(f[p]) : nothing
_first(x) = x isa AbstractArray ? first(x) : x

function _ws_version(f)
    v = _hread(f, "header/VersionString")
    v === nothing && return 0.0
    m = match(r"^(\d+)\.(\d+)", String(_first(v)))   # "0.913", "0.97", "1.0.2" → 0.913, 0.97, 1.0
    return m === nothing ? 0.0 : parse(Float64, m.captures[1] * "." * m.captures[2])
end

"""
    wavesurfer_header(fid; fs_default=250e3) -> NamedTuple

Header of an open WaveSurfer file, for both header layouts:

    v ≥ 0.9125: header/AcquisitionSampleRate, AIChannelScales, IsAIChannelActive, AIScalingCoefficients
    v < 0.9125: header/Acquisition/SampleRate, AnalogChannelScales, IsAnalogChannelActive,
                AnalogScalingCoefficients (may be missing)

Channel scales and scaling coefficients are subset to the *active* channels, because
`analogScans` only holds those. For files older than 0.9125 the sample rate is replaced by
the rate the board really used, 100 MHz / floor(100 MHz / fs) (as `ws.loadDataFile`):
a nominal 300 kHz is really 300 300.3 Hz.
"""
function wavesurfer_header(f; fs_default::Real=250e3)
    haskey(f, "header") || error("no header group (not a WaveSurfer file?)")
    ver = _ws_version(f)
    new = haskey(f, "header/AcquisitionSampleRate")
    pick(newkey, oldkey) = new ? _hread(f, "header/" * newkey) : _hread(f, "header/Acquisition/" * oldkey)
    fsr = pick("AcquisitionSampleRate", "SampleRate")
    fs = fsr === nothing ? Float64(fs_default) : Float64(_first(fsr))
    if fsr !== nothing && ver < 0.9125
        ticks = 100e6 / fs
        ticks != round(ticks) && (fs = 100e6 / floor(ticks))
    end
    act = pick("IsAIChannelActive", "IsAnalogChannelActive")
    scales = pick("AIChannelScales", "AnalogChannelScales")
    scales = scales === nothing ? nothing : Float64.(vec(scales))
    nall = act !== nothing ? length(act) : scales !== nothing ? length(scales) : 0
    active = act === nothing ? trues(nall) : vec(act) .!= 0
    nact = count(active)
    scales = scales === nothing ? ones(nact) : length(scales) == nall ? scales[active] : scales
    coef = pick("AIScalingCoefficients", "AnalogScalingCoefficients")
    if coef !== nothing
        coef = Float64.(coef)
        ndims(coef) == 1 && (coef = reshape(coef, :, 1))
        size(coef, 2) != nall && size(coef, 1) == nall && (coef = permutedims(coef))
        if size(coef, 2) == nall && nall != nact
            coef = coef[:, active]
        elseif size(coef, 2) != nact
            @warn "scaling coefficients are $(size(coef)), expected (nCoeff × $nact active channels); ignored"
            coef = nothing
        end
    end
    sweeps = sort(filter(k -> occursin(r"^(sweep|trial)_\d+$", k) && haskey(f[k], "analogScans"), keys(f));
                  by=k -> parse(Int, split(k, "_")[2]))
    return (version=ver, fs=fs, n_active=nact, scales=scales, coef=coef, sweeps=sweeps)
end

"""
    load_wavesurfer(path; channel=1, fs_default=250e3, sweeps=:all) -> (x, fs)

Read one analog input from a WaveSurfer `.h5` recording, scaled like
`ws.scaledDoubleAnalogDataFromRaw`: polynomial in ADC counts (Horner) / channel scale.

  * `channel` is 1-based among the *active* channels (inactive ones are not stored).
  * All sweeps are joined back to back (`sweeps=:all`), or give sweep numbers, e.g. `1:3`.
    Gaps between sweeps are not represented; times in sweep 1 are unchanged.
  * Files without scaling coefficients give ADC counts / channel scale (with a warning).
  * `fs` comes from the header (timebase-corrected for old versions), else `fs_default`.
"""
function load_wavesurfer(path::AbstractString; channel::Int=1, fs_default::Real=250e3, sweeps=:all)
    h5open(path, "r") do fid
        hd = wavesurfer_header(fid; fs_default)
        isempty(hd.sweeps) && error("$path: no sweep_* group with analogScans (not a WaveSurfer file?)")
        1 <= channel <= hd.n_active ||
            error("$path: channel $channel requested, file has $(hd.n_active) active analog channel(s)")
        names = sweeps === :all ? hd.sweeps :
                [k for k in hd.sweeps if parse(Int, split(k, "_")[2]) in sweeps]
        isempty(names) && error("$path: none of sweeps $sweeps found (have $(hd.sweeps))")
        hd.coef === nothing && @warn "$path: no scaling coefficients; using ADC counts / channel scale"
        parts = Vector{Vector{Float64}}()
        for s in names
            d = fid[s]["analogScans"]
            sz = size(d)
            col = if length(sz) == 1
                hd.n_active == 1 || error("$path/$s: 1-D analogScans but $(hd.n_active) active channels")
                read(d)
            elseif sz[2] == hd.n_active
                d[:, channel]
            elseif sz[1] == hd.n_active
                d[channel, :]
            else
                error("$path/$s: analogScans is $sz, but the header lists $(hd.n_active) active channel(s)")
            end
            push!(parts, _ws_scale(vec(col), hd.coef === nothing ? nothing : @view(hd.coef[:, channel]),
                                   hd.scales[channel]))
        end
        length(names) > 1 && @info "$(basename(path)): joined $(length(names)) sweeps"
        return reduce(vcat, parts), hd.fs
    end
end

function _ws_scale(raw::AbstractVector, c, scale::Float64)
    x = Vector{Float64}(undef, length(raw))
    if c === nothing || eltype(raw) <: AbstractFloat
        x .= Float64.(raw) ./ (eltype(raw) <: AbstractFloat ? 1.0 : scale)
        return x
    end
    @inbounds for i in eachindex(x)
        v = Float64(raw[i])
        acc = c[end]
        for k in length(c)-1:-1:1
            acc = c[k] + v * acc
        end
        x[i] = acc / scale
    end
    return x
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
