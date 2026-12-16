# Recording sources: audio, syllable annotations and bout annotations, paired by name.
#
# For a recording X (same folder):
#   X.h5 / X.hdf5 / X.wav   audio (WaveSurfer .h5 or WAV)
#   X.jld                   syllable boxes from USV_registration_GUI ("liness" => Vector{USVBox})
#   X_bouts.jld             bout boxes, same box type (x1, x2 = bout onset / offset in s)
#
# What each recording gets (`syllable_source` / `bout_source` columns):
#   syllables  :annotated  from X.jld (no detection is run)
#              :detected   from the audio (detect_usv), when there is no X.jld
#   bouts      :annotated  from X_bouts.jld; each syllable goes to the bout that contains its
#                          midpoint, syllables outside every bout get bout = 0 (kept in the
#                          syllable table, left out of bout statistics, counted in files.csv)
#              :isi        from gaps between syllables > the ISI threshold, chosen once for
#                          all :isi recordings of the run (Otsu on pooled log-ISI)
# Acoustic features need the audio; without it they are NaN (timestamps only).

_num(v) = v isa Real ? Float64(v) : _num(getfield(v, 1))   # UserUnit(val) / XY wrappers → Float64

function _box_times(b)
    fn = fieldnames(typeof(b))
    if :x1 in fn && :x2 in fn
        t1, t2 = _num(getfield(b, :x1)), _num(getfield(b, :x2))
    elseif b isa AbstractVector && length(b) >= 2
        t1, t2 = _num(getfield(b[1], :x)), _num(getfield(b[2], :x))
    else
        error("unsupported box type $(typeof(b))")
    end
    return minmax(t1, t2)
end

"""
    read_jld_syllables(path) -> Vector{USVEvent}

Box onsets/offsets (s) from a USV_registration_GUI `.jld` file, sorted by onset.
`peak_db` and `coverage` are NaN (no audio is read).
"""
function read_jld_syllables(path::AbstractString)
    d = JLD.load(path)
    raw = haskey(d, "liness") ? d["liness"] : (isempty(d) ? Any[] : first(values(d)))
    ev = USVEvent[]
    for b in raw
        t1, t2 = _box_times(b)
        push!(ev, USVEvent(t1, t2, NaN, NaN))
    end
    sort!(ev; by=e -> e.onset)
    return ev
end

"""
    read_jld_bouts(path) -> Vector{NTuple{2,Float64}}

Bout (onset, offset) in s from an `X_bouts.jld` file (same box format as syllables),
sorted by onset. Overlapping bout boxes are merged (with a warning).
"""
function read_jld_bouts(path::AbstractString)
    b = NTuple{2,Float64}[(e.onset, e.offset) for e in read_jld_syllables(path)]
    out = NTuple{2,Float64}[]
    for x in b
        if !isempty(out) && x[1] <= out[end][2]
            out[end] = (out[end][1], max(out[end][2], x[2]))
        else
            push!(out, x)
        end
    end
    length(out) < length(b) && @warn "$(basename(path)): $(length(b) - length(out)) overlapping bout box(es) merged"
    return out
end

const AUDIO_EXTS = (".h5", ".hdf5", ".wav")
const RecordingSource = NamedTuple{(:name, :audio, :jld, :bouts),
                                   Tuple{String,Union{String,Nothing},Union{String,Nothing},Union{String,Nothing}}}

"""
    recording_sources(paths) -> Vector{RecordingSource}

Group any mix of audio (`.h5`, `.hdf5`, `.wav`), `X.jld` and `X_bouts.jld` paths by
recording: selecting any one file of a recording finds the others next to it. One entry
per recording, in the order first seen; missing files are `nothing`.
"""
function recording_sources(paths)
    out = RecordingSource[]
    seen = Set{String}()
    for p in paths
        base, ext = splitext(String(p))
        ext = lowercase(ext)
        ext == ".jld" || ext in AUDIO_EXTS || error("$p: select .h5, .wav or .jld files")
        ext == ".jld" && endswith(base, "_bouts") && (base = base[1:end-6])
        base in seen && continue
        push!(seen, base)
        cands = [base * e for e in (AUDIO_EXTS..., uppercase.(AUDIO_EXTS)...)]
        i = findfirst(isfile, cands)
        audio = ext in AUDIO_EXTS ? String(p) : i === nothing ? nothing : cands[i]
        j, bj = base * ".jld", base * "_bouts.jld"
        src = (name=basename(base), audio=audio, jld=isfile(j) ? j : nothing, bouts=isfile(bj) ? bj : nothing)
        src.audio === nothing && src.jld === nothing &&
            error("$(src.name): no audio and no syllable .jld" * (src.bouts === nothing ? "" : " (X_bouts.jld alone has no syllables)"))
        push!(out, src)
    end
    return out
end

"""Backward-compatible pairing: `(name, jld, h5)` per recording (`h5` = audio file)."""
pair_annotation_files(paths) = [(name=s.name, jld=s.jld, h5=s.audio) for s in recording_sources(paths)]

"""
    bouts_from_jld(paths; channel=1, threshold=nothing, default=0.25, outdir=nothing,
                   fp=FeatureParams()) -> (syllables, bouts, files, info)

Bouts and features for a set of recordings: `run_files` with the sources described at the
top of this file (annotated syllables / bouts where present, detection otherwise). Kept for
the `bouts_from_jld.jl` script; writes `syllables.csv`, `bouts.csv`, `files.csv`.
"""
function bouts_from_jld(paths::AbstractVector{<:AbstractString}; channel::Int=1, threshold=nothing,
                        default::Real=0.25, outdir=nothing, fp::FeatureParams=FeatureParams())
    pp = PipelineParams(feature=fp, isi_default=Float64(default))
    results, syl, bts, info = run_files(paths; channel, threshold, outdir, pp)
    return syl, bts, file_table(results, syl, bts; threshold_s=info.threshold_s), info
end
