"""
H5Wav — convert audio stored in HDF5 files (e.g. saved by a recording GUI) to WAV.

The layout of the HDF5 file is discovered, not assumed:
  * `h5_tree(path)`            print groups / datasets / attributes, to see what the GUI saved
  * `find_audio_datasets(f)`   numeric 1-D or 2-D datasets long enough to be audio
  * `find_sample_rate(f, ds)`  attributes or scalar datasets named fs / sample_rate / …,
                               on the dataset, its parent groups or the root; else a time vector
  * `h5_to_wav(h5, outdir)`    convert one file;  `convert_dir(indir, outdir)` for a folder
Everything detected can be overridden (`dataset=`, `fs=`, `channel_dim=`).

Data are read and written in chunks, so recordings larger than RAM work, and output is
split into parts before the 4 GiB RIFF size limit (or every `segment_s` seconds).

Orientation note: HDF5.jl reports dimensions in reverse order from h5py/MATLAB. A Python
array saved as (n_samples, n_channels) appears here as (n_channels, n_samples). By default
the shorter dimension is taken as channels.
"""
module H5Wav

using HDF5, Statistics, Printf

export h5_tree, find_audio_datasets, find_sample_rate, h5_to_wav, convert_dir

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
"""
function h5_to_wav(h5path::AbstractString, outdir::AbstractString; dataset=nothing, fs=nothing,
                   channel_dim=:auto, channels=:all, format::Symbol=:auto, scale=:auto,
                   segment_s=nothing, chunk_samples::Int=2^20, all_datasets::Bool=false,
                   verbose::Bool=true)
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
            fs_source=fs_src, n_channels=length(chans), n_samples=src.n, duration_s=src.n / fs_int,
            source_type=string(T), format=string(fmt), gain=gain, n_clipped=nclip)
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
