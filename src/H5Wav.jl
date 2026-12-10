"""
H5Wav — convert audio stored in HDF5 files (e.g. saved by a recording GUI) to WAV.

The layout of the HDF5 file is discovered, not assumed:
  * `h5_tree(path)`            print groups / datasets / attributes, to see what the GUI saved
  * `find_audio_datasets(f)`   numeric 1-D or 2-D datasets long enough to be audio
  * `find_sample_rate(f, ds)`  attributes or scalar datasets named fs / sample_rate / …,
                               on the dataset, its parent groups or the root; else a time vector
  * `h5_to_wav(h5, outdir)`    convert one file;  `convert_dir(indir, outdir)` for a folder
  * WaveSurfer (Janelia) files are recognised and exported per sweep, with the header's
    sample rate (timebase-corrected for old versions), active channels and optional
    scaling to native units: see `wavesurfer_to_wav`
Everything detected can be overridden (`dataset=`, `fs=`, `channel_dim=`).

Data are read and written in chunks, so recordings larger than RAM work, and output is
split into parts before the 4 GiB RIFF size limit (or every `segment_s` seconds).

Orientation note: HDF5.jl reports dimensions in reverse order from h5py/MATLAB. A Python
array saved as (n_samples, n_channels) appears here as (n_channels, n_samples). By default
the shorter dimension is taken as channels.
"""
module H5Wav

using HDF5, Statistics, Printf

export h5_tree, find_audio_datasets, find_sample_rate, h5_to_wav, convert_dir,
       is_wavesurfer, wavesurfer_info, wavesurfer_to_wav

# ─────────────────────────── inspection ───────────────────────────

function _attr_string(a)
    s = try
        string(a)
    catch
        "<unreadable>"
    end
    return length(s) > 60 ? s[1:57] * "..." : s
end

"""Print the tree of an HDF5 file: groups, datasets (size, element type), attributes."""
function h5_tree(path::AbstractString; io::IO=stdout)
    h5open(path, "r") do f
        println(io, path)
        _print_attrs(io, f, "  ")
        _tree(io, f, "  ")
    end
    return nothing
end

function _print_attrs(io, obj, indent)
    for k in keys(attrs(obj))
        v = try
            attrs(obj)[k]
        catch
            "<unreadable>"
        end
        println(io, indent, "@", k, " = ", _attr_string(v))
    end
end

function _tree(io, g, indent)
    for k in keys(g)
        obj = g[k]
        if obj isa HDF5.Group
            println(io, indent, k, "/")
            _print_attrs(io, obj, indent * "  ")
            _tree(io, obj, indent * "  ")
        elseif obj isa HDF5.Dataset
            T = try
                eltype(obj)
            catch
                "?"
            end
            println(io, indent, k, "  ", size(obj), "  ", T)
            _print_attrs(io, obj, indent * "    ")
        end
    end
end

"""All dataset paths in the file (recursive)."""
function _datasets(g, prefix="")
    out = String[]
    for k in keys(g)
        obj = g[k]
        p = prefix * "/" * k
        if obj isa HDF5.Group
            append!(out, _datasets(obj, p))
        elseif obj isa HDF5.Dataset
            push!(out, p)
        end
    end
    return out
end

const TIME_NAMES = Set(["t", "time", "times", "timestamp", "timestamps", "timevector", "tvec"])
_norm(s) = lowercase(replace(String(s), r"[\s_\-\.]" => ""))
_leaf(p) = split(p, "/")[end]

_numeric(d) = try
    eltype(d) <: Real
catch
    false
end

"""
    find_audio_datasets(f; min_samples=10_000, max_channels=32) -> Vector{String}

Numeric 1-D/2-D datasets whose long dimension has ≥ `min_samples` and (for 2-D) whose short
dimension is ≤ `max_channels`. Time-vector-like names are excluded. Largest first.
"""
function find_audio_datasets(f::HDF5.File; min_samples::Int=10_000, max_channels::Int=32)
    c = String[]
    for p in _datasets(f)
        d = f[p]
        _numeric(d) || continue
        _norm(_leaf(p)) in TIME_NAMES && continue
        sz = size(d)
        if length(sz) == 1
            sz[1] >= min_samples && push!(c, p)
        elseif length(sz) == 2
            maximum(sz) >= min_samples && minimum(sz) <= max_channels && push!(c, p)
        end
    end
    return sort(c; by=p -> -length(f[p]))
end

# ─────────────────────────── sample rate ───────────────────────────

const FS_KEYS = Set(["fs", "fshz", "samplerate", "sampleratehz", "samplingrate", "samplingratehz",
                     "samplingfrequency", "samplefrequency", "samplefreq", "sr", "srate", "rate",
                     "fsample", "framerate", "acquisitionrate", "samplespersecond",
                     "fskhz", "sampleratekhz", "samplingratekhz"])

function _as_number(v)
    v isa AbstractString && return tryparse(Float64, strip(v))
    v isa Real && return Float64(v)
    v isa AbstractArray && length(v) == 1 && v[1] isa Real && return Float64(v[1])
    return nothing
end

function _fs_value(key, v)
    x = _as_number(v)
    (x === nothing || !(x > 0)) && return nothing
    occursin("khz", _norm(key)) && return 1000x
    return x
end

"""
    find_sample_rate(f, dataset) -> (fs::Union{Float64,Nothing}, source::String)

Search, nearest first: attributes of the dataset, then of each parent group up to the root;
scalar datasets with a sample-rate name in those groups; finally a time vector dataset
(t / time / timestamps) of matching length → 1 / median(Δt).
"""
function find_sample_rate(f::HDF5.File, dataset::AbstractString)
    d = f[dataset]
    for (k, v) in _safe_attrs(d)
        _norm(k) in FS_KEYS && (fs = _fs_value(k, v)) !== nothing && return fs, "attr $dataset@$k"
    end
    parts = split(strip(dataset, '/'), "/")
    for depth in length(parts)-1:-1:0
        gpath = "/" * join(parts[1:depth], "/")
        g = depth == 0 ? f : f[gpath]
        for (k, v) in _safe_attrs(g)
            _norm(k) in FS_KEYS && (fs = _fs_value(k, v)) !== nothing && return fs, "attr $gpath@$k"
        end
        for k in keys(g)
            obj = g[k]
            obj isa HDF5.Dataset && _norm(k) in FS_KEYS && _numeric(obj) && length(obj) == 1 || continue
            fs = _fs_value(k, read(obj))
            fs !== nothing && return fs, "dataset $(rstrip(gpath, '/'))/$k"
        end
    end
    n = maximum(size(d))
    for depth in length(parts)-1:-1:0
        g = depth == 0 ? f : f["/" * join(parts[1:depth], "/")]
        for k in keys(g)
            obj = g[k]
            (obj isa HDF5.Dataset && _norm(k) in TIME_NAMES && _numeric(obj) && length(obj) == n) || continue
            t = obj[1:min(n, 10_001)]
            dt = median(diff(Float64.(t)))
            dt > 0 && return 1 / dt, "time vector $k (1/median Δt)"
        end
    end
    return nothing, "not found"
end

function _safe_attrs(obj)
    out = Pair{String,Any}[]
    for k in keys(attrs(obj))
        v = try
            attrs(obj)[k]
        catch
            continue
        end
        push!(out, k => v)
    end
    return out
end

# ─────────────────────────── streaming WAV writer ───────────────────────────

const MAX_DATA_BYTES = 4_000_000_000   # stay under the 4 GiB RIFF limit with margin

mutable struct WavStream
    io::IOStream
    path::String
    nch::Int
    bytes_per_sample::Int
    ndata::Int
end

function open_wav(path, fs::Integer, nch::Int, format::Symbol)
    fmt_code, bits = format === :float32 ? (3, 32) : format === :pcm32 ? (1, 32) : (1, 16)
    io = open(path, "w")
    bps = bits ÷ 8
    write(io, "RIFF", htol(UInt32(0)), "WAVE")
    write(io, "fmt ", htol(UInt32(16)), htol(UInt16(fmt_code)), htol(UInt16(nch)),
          htol(UInt32(fs)), htol(UInt32(fs * nch * bps)), htol(UInt16(nch * bps)), htol(UInt16(bits)))
    write(io, "data", htol(UInt32(0)))
    return WavStream(io, path, nch, bps, 0)
end

"""Write an (nch × n) block, already converted to the output element type."""
function write_frames!(w::WavStream, M::AbstractMatrix)
    # column-major (nch × n) is already frame-interleaved; WAV is little-endian
    A = Array(M)
    write(w.io, ENDIAN_BOM == 0x04030201 ? A : htol.(A))
    w.ndata += length(M) * w.bytes_per_sample
end

function close_wav!(w::WavStream)
    seek(w.io, 4); write(w.io, htol(UInt32(36 + w.ndata)))
    seek(w.io, 40); write(w.io, htol(UInt32(w.ndata)))
    close(w.io)
end

# ─────────────────────────── conversion ───────────────────────────

_sanitize(s) = replace(strip(String(s), '/'), r"[^A-Za-z0-9_\-]" => "_")

"""
    h5_to_wav(h5path, outdir; dataset=nothing, fs=nothing, channel_dim=:auto, channels=:all,
              format=:auto, scale=:auto, segment_s=nothing, chunk_samples=2^20,
              all_datasets=false, verbose=true) -> Vector{NamedTuple}

Convert audio dataset(s) of one HDF5 file to WAV in `outdir`. Returns one log row per dataset.

  dataset      path ("/group/data"), a vector of 1-D dataset paths of equal length (stacked
               as channels), or `nothing` = largest detected audio dataset
  all_datasets with `dataset=nothing`: convert every detected audio dataset, one WAV each
  fs           sample rate in Hz; overrides detection (required if none is found)
  channel_dim  2-D datasets only: 1 or 2 = which dimension (as HDF5.jl reports it) indexes
               channels; `:auto` = the shorter one
  channels     `:all` or a vector of 1-based channel indices to keep
  format       :pcm16, :pcm32, :float32, or :auto (Int16 → pcm16, Int32 → pcm32, else float32)
  scale        :auto   integers passed through when the WAV format matches; otherwise
                       integers → divided by typemax; floats kept as-is unless their peak
                       exceeds 1, then divided by the peak (factor logged in `gain`)
               :none   no scaling (floats > 1 are clipped in PCM output, kept in float32)
               number  multiply by this factor (e.g. 1/10 for a ±10 V DAQ range)
  segment_s    split the output every `segment_s` seconds (parts _part001, …); output is also
               split automatically before the 4 GiB WAV limit
  wavesurfer   :auto (default) hands WaveSurfer files to `wavesurfer_to_wav` (with `units`,
               `sweeps`, `join_sweeps`, `channels`); :off forces the generic path
"""
function h5_to_wav(h5path::AbstractString, outdir::AbstractString; dataset=nothing, fs=nothing,
                   channel_dim=:auto, channels=:all, format::Symbol=:auto, scale=:auto,
                   segment_s=nothing, chunk_samples::Int=2^20, all_datasets::Bool=false,
                   wavesurfer::Symbol=:auto, units::Symbol=:counts, sweeps=:all,
                   join_sweeps::Bool=false, verbose::Bool=true)
    if wavesurfer === :auto && dataset === nothing && h5open(is_wavesurfer, h5path, "r")
        fs === nothing || @warn "fs=$fs ignored: WaveSurfer files carry their own sample rate"
        return wavesurfer_to_wav(h5path, outdir; sweeps, channels, units, join_sweeps,
                                 segment_s, chunk_samples, verbose)
    end
    mkpath(outdir)
    logs = NamedTuple[]
    h5open(h5path, "r") do f
        targets = if dataset === nothing
            cands = find_audio_datasets(f)
            isempty(cands) && error("no audio-like dataset in $h5path; inspect with h5_tree and pass `dataset=`")
            all_datasets ? [[c] for c in cands] : [[cands[1]]]
        elseif dataset isa AbstractString
            [[dataset]]
        else
            [collect(String, dataset)]
        end
        stem = splitext(basename(h5path))[1]
        for t in targets
            suffix = length(targets) > 1 ? "__" * _sanitize(t[1]) : ""
            push!(logs, _convert_one(f, h5path, t, joinpath(outdir, stem * suffix);
                                     fs, channel_dim, channels, format, scale, segment_s,
                                     chunk_samples, verbose))
        end
    end
    return logs
end

# A source of frames: `nsamp`, `nch_src`, and `read_block(range) -> nch_src × length(range)` Float64/raw
function _source(f, paths::Vector{String}, channel_dim)
    if length(paths) == 1
        d = f[paths[1]]
        sz = size(d)
        T = eltype(d)
        if length(sz) == 1
            return (n=sz[1], nch=1, T=T, read=r -> reshape(d[r], 1, :))
        elseif length(sz) == 2
            cd = channel_dim === :auto ? (sz[1] <= sz[2] ? 1 : 2) : Int(channel_dim)
            if cd == 1
                return (n=sz[2], nch=sz[1], T=T, read=r -> d[:, r])
            else
                return (n=sz[1], nch=sz[2], T=T, read=r -> permutedims(d[r, :]))
            end
        end
        error("dataset $(paths[1]) has $(length(sz)) dimensions; only 1-D or 2-D supported")
    end
    ds = [f[p] for p in paths]
    all(d -> ndims(d) == 1, ds) || error("stacking needs 1-D datasets")
    n = length(ds[1])
    all(d -> length(d) == n, ds) || error("stacked datasets differ in length")
    T = promote_type((eltype(d) for d in ds)...)
    return (n=n, nch=length(ds), T=T, read=r -> reduce(vcat, (reshape(T.(d[r]), 1, :) for d in ds)))
end

function _convert_one(f, h5path, paths, outstem; fs, channel_dim, channels, format, scale,
                      segment_s, chunk_samples, verbose)
    src = _source(f, paths, channel_dim)
    fs_val, fs_src = fs === nothing ? find_sample_rate(f, paths[1]) : (Float64(fs), "argument")
    fs_val === nothing && error("sample rate not found for $(paths[1]) in $h5path; pass fs=…")
    fs_int = round(Int, fs_val)
    abs(fs_val - fs_int) > 1e-6 * fs_val &&
        @warn "non-integer sample rate $fs_val Hz rounded to $fs_int Hz for the WAV header"
    fs_val < 8000 && @warn "sample rate $fs_val Hz looks implausibly low for audio (source: $fs_src)"

    chans = channels === :all ? collect(1:src.nch) : collect(Int, channels)
    all(c -> 1 <= c <= src.nch, chans) || error("channels $chans out of range 1:$(src.nch)")
    T = src.T
    fmt = format !== :auto ? format :
          T === Int16 ? :pcm16 : T === Int32 ? :pcm32 : :float32
    fmt in (:pcm16, :pcm32, :float32) || error("format must be :pcm16, :pcm32, :float32 or :auto")

    passthrough = scale === :auto && ((T === Int16 && fmt === :pcm16) || (T === Int32 && fmt === :pcm32))
    gain = if passthrough
        1.0
    elseif scale isa Real
        Float64(scale)
    elseif scale === :none
        1.0
    elseif scale === :auto
        if T <: Integer
            1.0 / Float64(typemax(T))
        else
            pk = _peak(src, chans, chunk_samples)
            pk > 1 ? 1 / pk : 1.0
        end
    else
        error("scale must be :auto, :none or a number")
    end

    bps = fmt === :pcm16 ? 2 : 4
    seg = segment_s === nothing ? typemax(Int) : max(1, round(Int, segment_s * fs_int))
    seg = min(seg, MAX_DATA_BYTES ÷ (bps * length(chans)))
    nparts = cld(src.n, seg)
    outs = String[]
    nclip = 0
    for part in 1:nparts
        a = (part - 1) * seg + 1
        b = min(src.n, part * seg)
        path = nparts == 1 ? outstem * ".wav" : @sprintf("%s_part%03d.wav", outstem, part)
        w = open_wav(path, fs_int, length(chans), fmt)
        for c0 in a:chunk_samples:b
            r = c0:min(b, c0 + chunk_samples - 1)
            X = src.read(r)[chans, :]
            Y, k = _encode(X, fmt, gain, passthrough)
            nclip += k
            write_frames!(w, Y)
        end
        close_wav!(w)
        push!(outs, path)
    end
    nclip > 0 && @warn "$nclip samples clipped while converting $(paths[1]) (gain $gain); consider scale=…"
    verbose && @info @sprintf("%s:%s → %s  (%d ch, %.2f s @ %d Hz, %s, fs from %s)",
        basename(h5path), join(paths, "+"), join(basename.(outs), ", "), length(chans),
        src.n / fs_int, fs_int, fmt, fs_src)
    return (source=h5path, dataset=join(paths, "+"), outputs=join(outs, ";"), fs=fs_int,
            fs_exact=fs_val, fs_source=fs_src, n_channels=length(chans),
            channel_names=join(string.(chans), "|"), units="", n_samples=src.n,
            duration_s=src.n / fs_int, source_type=string(T), format=string(fmt), gain=gain,
            n_clipped=nclip)
end

function _peak(src, chans, chunk)
    pk = 0.0
    for c0 in 1:chunk:src.n
        X = src.read(c0:min(src.n, c0 + chunk - 1))
        pk = max(pk, maximum(abs, @view(X[chans, :]); init=0.0))
    end
    return pk
end

function _encode(X, fmt, gain, passthrough)
    passthrough && return X, 0
    v = Float64.(X) .* gain
    if fmt === :float32
        return Float32.(v), 0
    end
    nclip = count(x -> abs(x) > 1, v)
    m = fmt === :pcm16 ? 32767.0 : 2147483647.0
    T = fmt === :pcm16 ? Int16 : Int32
    return T.(round.(clamp.(v, -1.0, 1.0) .* m)), nclip
end

# ─────────────────────────── WaveSurfer (Janelia) files ───────────────────────────
#
# Layout (both header styles handled):
#   header/                         v ≥ 0.9125 ("new")          v < 0.9125 ("old")
#     sample rate                   AcquisitionSampleRate        Acquisition/SampleRate
#     channel names / units         AIChannelNames / …Units      Acquisition/AnalogChannelNames / …Units
#     V per native unit             AIChannelScales              Acquisition/AnalogChannelScales
#     active mask (all AI channels) IsAIChannelActive            Acquisition/IsAnalogChannelActive
#     ADC counts → V polynomial     AIScalingCoefficients        Acquisition/AnalogScalingCoefficients
#                                   (nCoeff × nChannels; may be absent in old files)
#   sweep_NNNN/analogScans          Int16 ADC counts, (nScans × nActiveChannels) as Julia sees it
#   sweep_NNNN/digitalScans         digital lines (not exported)
# Scaling follows ws.scaledDoubleAnalogDataFromRaw:
#   value = (Σ_k c[k] · counts^(k−1)) / channelScale     (Horner evaluation)
# Sample rate follows ws.loadDataFile: for files older than 0.9125 the stored nominal rate
# is replaced by the rate the board really used, 100 MHz / floor(100 MHz / fs).

"""True if the file looks like a WaveSurfer data file."""
is_wavesurfer(f::HDF5.File) = haskey(f, "header") &&
    (haskey(f, "header/VersionString") || haskey(f, "header/AcquisitionSampleRate") ||
     haskey(f, "header/Acquisition/SampleRate")) &&
    any(k -> occursin(r"^(sweep|trial)_\d+$", k), keys(f))

_hread(f, p) = haskey(f, p) ? read(f[p]) : nothing
_first(x) = x isa AbstractArray ? first(x) : x
_strvec(x) = x === nothing ? nothing : String[strip(String(s)) for s in vec(x)]

function _ws_version(f)
    v = _hread(f, "header/VersionString")
    v === nothing && return 0.0
    s = String(_first(v))
    m = match(r"^(\d+)\.(\d+)", s)          # "0.913", "0.97", "1.0.2" → 0.913, 0.97, 1.0
    return m === nothing ? 0.0 : parse(Float64, m.captures[1] * "." * m.captures[2])
end

"""
    wavesurfer_info(f) -> NamedTuple

Version, corrected sample rate, active-channel names/units/scales, scaling coefficients
(subset to active channels, or `nothing` if the file has none) and sorted sweep groups.
"""
function wavesurfer_info(f::HDF5.File)
    ver = _ws_version(f)
    new = haskey(f, "header/AcquisitionSampleRate")
    pick(newkey, oldkey) = new ? _hread(f, "header/" * newkey) : _hread(f, "header/Acquisition/" * oldkey)
    fs_nominal = Float64(_first(pick("AcquisitionSampleRate", "SampleRate")))
    fs = fs_nominal
    fs_note = "header"
    if ver < 0.9125
        ticks = 100e6 / fs_nominal
        if ticks != round(ticks)
            fs = 100e6 / floor(ticks)
            fs_note = "header, corrected for timebase (v$ver < 0.9125: 100 MHz / floor(ticks))"
        end
    end
    active_raw = pick("IsAIChannelActive", "IsAnalogChannelActive")
    names_all = _strvec(pick("AIChannelNames", "AnalogChannelNames"))
    units_all = _strvec(pick("AIChannelUnits", "AnalogChannelUnits"))
    scales_all = pick("AIChannelScales", "AnalogChannelScales")
    scales_all = scales_all === nothing ? nothing : Float64.(vec(scales_all))
    nall = active_raw === nothing ? (names_all === nothing ? 0 : length(names_all)) : length(active_raw)
    active = active_raw === nothing ? trues(nall) : vec(active_raw) .!= 0
    sel(v) = v === nothing ? nothing : length(v) == length(active) ? v[active] : v
    coef = pick("AIScalingCoefficients", "AnalogScalingCoefficients")
    nact = count(active)
    if coef !== nothing
        coef = Float64.(coef)
        ndims(coef) == 1 && (coef = reshape(coef, :, 1))
        if size(coef, 2) == nall && nall != nact
            coef = coef[:, active]                 # stored for all AI channels → keep active ones
        elseif size(coef, 2) != nact
            @warn "scaling coefficients are $(size(coef)), expected (nCoeff × $nact); ignoring them"
            coef = nothing
        end
    end
    sweeps = sort(filter(k -> occursin(r"^(sweep|trial)_\d+$", k) && haskey(f[k], "analogScans"), keys(f));
                  by=k -> parse(Int, split(k, "_")[2]))
    return (version=ver, fs=fs, fs_nominal=fs_nominal, fs_note=fs_note, n_active=nact,
            names=something(sel(names_all), ["AI$(i-1)" for i in 1:nact]),
            units=something(sel(units_all), fill("V", nact)),
            scales=something(sel(scales_all), ones(nact)), coef=coef, sweeps=sweeps)
end

"""Counts → native units, as ws.scaledDoubleAnalogDataFromRaw (X is nch × n)."""
function _ws_scale(X::AbstractMatrix, coef::AbstractMatrix, scales::AbstractVector)
    Y = Matrix{Float64}(undef, size(X))
    nc = size(coef, 1)
    for j in axes(X, 1)                     # channel
        c = @view coef[:, j]
        inv_s = 1 / scales[j]
        for i in axes(X, 2)
            x = Float64(X[j, i])
            v = c[nc]
            for k in nc-1:-1:1
                v = c[k] + x * v
            end
            Y[j, i] = inv_s * v
        end
    end
    return Y
end

"""
    wavesurfer_to_wav(h5path, outdir; sweeps=:all, channels=:all, units=:counts,
                      join_sweeps=false, segment_s=nothing, chunk_samples=2^20, verbose=true)

Export analog channels of a WaveSurfer file.
  units = :counts   raw Int16 ADC counts → 16-bit PCM, bit-exact (default; the ADC transfer
                    function is ~linear, so nothing is lost for acoustic analysis)
          :native   float32 WAV in each channel's native unit (V, or V/scale), exactly as
                    ws.loadDataFile(…, 'double'); needs scaling coefficients in the file
  sweeps            :all or a collection of sweep numbers (e.g. 2:7)
  channels          :all, 1-based indices among *active* channels, or channel names ("AI0")
  join_sweeps       one WAV with all selected sweeps back to back (gaps between sweeps are
                    NOT represented); default writes `<stem>_sweep_0001.wav`, …
One log row per written WAV (same columns as `h5_to_wav`).
"""
function wavesurfer_to_wav(h5path::AbstractString, outdir::AbstractString; sweeps=:all,
                           channels=:all, units::Symbol=:counts, join_sweeps::Bool=false,
                           segment_s=nothing, chunk_samples::Int=2^20, verbose::Bool=true)
    units in (:counts, :native) || error("units must be :counts or :native")
    mkpath(outdir)
    rows = NamedTuple[]
    h5open(h5path, "r") do f
        info = wavesurfer_info(f)
        isempty(info.sweeps) && error("no sweeps with analogScans in $h5path")
        if units === :native && info.coef === nothing
            error("$h5path has no scaling coefficients (old WaveSurfer file); use units=:counts")
        end
        sw = sweeps === :all ? info.sweeps :
             [s for s in info.sweeps if parse(Int, split(s, "_")[2]) in sweeps]
        isempty(sw) && error("none of sweeps $sweeps present; file has $(info.sweeps)")
        chans = channels === :all ? collect(1:info.n_active) :
                eltype(channels) <: AbstractString ? [findfirst(==(c), info.names) for c in channels] :
                collect(Int, channels)
        any(isnothing, chans) && error("unknown channel name in $channels; file has $(info.names)")
        all(c -> 1 <= c <= info.n_active, chans) || error("channels $chans out of 1:$(info.n_active)")

        fs_int = round(Int, info.fs)
        fmt = units === :counts ? :pcm16 : :float32
        stem = splitext(basename(h5path))[1]
        groups = join_sweeps ? [sw] : [[s] for s in sw]
        for g in groups
            outstem = joinpath(outdir, join_sweeps ? stem : stem * "_" * g[1])
            srcs = [_ws_source(f[s * "/analogScans"], info.n_active) for s in g]
            ntot = sum(s.n for s in srcs)
            seg = segment_s === nothing ? typemax(Int) : max(1, round(Int, segment_s * fs_int))
            seg = min(seg, MAX_DATA_BYTES ÷ ((fmt === :pcm16 ? 2 : 4) * length(chans)))
            outs = String[]
            w = nothing; written = 0; part = 0
            newpart() = (part += 1;
                         p = (cld(ntot, seg) == 1) ? outstem * ".wav" : @sprintf("%s_part%03d.wav", outstem, part);
                         push!(outs, p); open_wav(p, fs_int, length(chans), fmt))
            for s in srcs, c0 in 1:chunk_samples:s.n
                r = c0:min(s.n, c0 + chunk_samples - 1)
                X = s.read(r)[chans, :]
                Y = units === :counts ? Int16.(X) :
                    Float32.(_ws_scale(X, info.coef[:, chans], info.scales[chans]))
                k = 1
                while k <= size(Y, 2)       # split across parts at exact sample boundaries
                    if w === nothing || written == seg
                        w === nothing || close_wav!(w)
                        w = newpart(); written = 0
                    end
                    take = min(size(Y, 2) - k + 1, seg - written)
                    write_frames!(w, Y[:, k:k+take-1])
                    written += take; k += take
                end
            end
            w === nothing || close_wav!(w)
            verbose && @info @sprintf("%s [%s] → %s  (%s, %.2f s @ %d Hz, %s)", basename(h5path),
                join(g, ","), join(basename.(outs), ", "), join(info.names[chans], "+"),
                ntot / fs_int, fs_int, units === :counts ? "pcm16 ADC counts" : "float32 " * join(unique(info.units[chans]), "/"))
            push!(rows, (source=h5path, dataset=join(g, "+"), outputs=join(outs, ";"), fs=fs_int,
                         fs_exact=info.fs, fs_source="WaveSurfer v$(info.version) $(info.fs_note)",
                         n_channels=length(chans), channel_names=join(info.names[chans], "|"),
                         units=units === :counts ? "ADC counts" : join(info.units[chans], "|"),
                         n_samples=ntot, duration_s=ntot / fs_int, source_type="Int16",
                         format=string(fmt), gain=1.0, n_clipped=0))
        end
    end
    return rows
end

"""analogScans reader returning (nActive × n) blocks whatever the stored orientation."""
function _ws_source(d, nact)
    sz = size(d)
    if length(sz) == 1
        return (n=sz[1], read=r -> reshape(d[r], 1, :))
    end
    # MATLAB writes (nScans × nCh), which HDF5.jl also reports as (nScans, nCh)
    chdim = sz[2] == nact ? 2 : sz[1] == nact ? 1 : (sz[1] >= sz[2] ? 2 : 1)
    return chdim == 2 ? (n=sz[1], read=r -> permutedims(d[r, :])) : (n=sz[2], read=r -> d[:, r])
end

"""
    convert_dir(indir, outdir; recursive=true, log="conversion_log.csv", kwargs...)

Convert every *.h5 / *.hdf5 / *.hdf file under `indir`. Mirrors subfolders in `outdir`,
continues past files that fail (reported at the end), and writes a CSV log.
"""
function convert_dir(indir::AbstractString, outdir::AbstractString; recursive::Bool=true,
                     log::AbstractString="conversion_log.csv", kwargs...)
    files = String[]
    if recursive
        for (root, _, fs) in walkdir(indir), fn in fs
            occursin(r"\.(h5|hdf5|hdf)$"i, fn) && push!(files, joinpath(root, fn))
        end
    else
        append!(files, filter(p -> occursin(r"\.(h5|hdf5|hdf)$"i, p), readdir(indir; join=true)))
    end
    rows = NamedTuple[]
    failed = Pair{String,String}[]
    for p in sort(files)
        sub = dirname(relpath(p, indir))
        try
            append!(rows, h5_to_wav(p, joinpath(outdir, sub); kwargs...))
        catch e
            push!(failed, p => sprint(showerror, e))
            @error "failed: $p" exception = e
        end
    end
    mkpath(outdir)
    if !isempty(rows)
        open(joinpath(outdir, log), "w") do io
            ks = keys(rows[1])
            println(io, join(ks, ","))
            for r in rows
                println(io, join((_csv(getproperty(r, k)) for k in ks), ","))
            end
        end
    end
    @info "converted $(length(rows)) dataset(s) from $(length(files)) file(s); $(length(failed)) failed"
    return rows, failed
end

_csv(x) = (s = string(x); occursin(r"[,\"\n]", s) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s)

end
