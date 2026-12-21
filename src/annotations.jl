# Recording sources: audio, syllable annotations and bout annotations, paired by name.
#
# For a recording X (same folder):
#   X.h5 / X.hdf5 / X.wav   audio (WaveSurfer .h5 or WAV)
#   X.jld                   syllable boxes from USV_registration_GUI ("liness" => Vector{USVBox})
#   X_bouts.jld             bout boxes, same box type (x1, x2 = bout onset / offset in s)
#                           (also X_bout.jld, X-bouts.jld, …; names are matched case-insensitively)
# Selecting X.h5 alone is enough: the annotation files next to it are picked up.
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
    # jldopen, not JLD.load: FileIO picks the format by extension and rejects ".JLD"
    raw = JLD.jldopen(path, "r") do f
        ks = names(f)
        "liness" in ks ? read(f, "liness") : isempty(ks) ? Any[] : read(f, first(ks))
    end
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

# Names after the recording's own name X that mark annotation files (case-insensitive):
#   syllables  X.jld, X_syllables.jld, X_syl.jld
#   bouts      X_bouts.jld, X_bout.jld, X-bouts.jld, X bouts.jld, X_Bouts_v2.jld, …
const _SYL_SUFFIX = r"^([ _.-]*(syl|syllables?))?$"i
const _BOUT_SUFFIX = r"^[ _.-]*bouts?([ _.-].*)?$"i
const _BOUT_TAIL = r"[ _.-]*bouts?([ _.-].*)?$"i

_stem(f) = splitext(f)[1]
_isjld(f) = lowercase(splitext(f)[2]) == ".jld"
_isaudio(f) = lowercase(splitext(f)[2]) in AUDIO_EXTS

"""Annotation files of recording `name` among the file names `files` of its folder."""
function _annotations(dir, name, files)
    syl = String[]; bts = String[]
    for f in filter(_isjld, files)
        st = _stem(f)
        # String indices are UTF-8 byte offsets, not character counts.
        prefix = first(st, length(name))
        lowercase(prefix) == lowercase(name) || continue
        suf = chop(st; head=length(prefix), tail=0)
        occursin(_SYL_SUFFIX, suf) && push!(syl, joinpath(dir, f))
        occursin(_BOUT_SUFFIX, suf) && push!(bts, joinpath(dir, f))
    end
    pick(v, what) = isempty(v) ? nothing : length(v) == 1 ? only(v) :
        error("$name: several $what files: $(join(basename.(v), ", ")) — keep one, or rename the others")
    return pick(sort(syl; by=length), "syllable .jld"), pick(bts, "bout .jld")
end

"""
    recording_sources(paths) -> Vector{RecordingSource}

Group any mix of audio (`.h5`, `.hdf5`, `.wav`) and annotation `.jld` paths by recording.
Selecting only the audio is enough: annotation files of a recording X in the same folder
are found by name (case-insensitive): syllables `X.jld` (or `X_syllables.jld`), bouts
`X_bouts.jld` (or `X_bout.jld`, `X-bouts.jld`, …). One entry per recording, in the order
first seen; missing files are `nothing`. A `.jld` whose name mentions bouts but matches no
recording in the folder is reported with a warning.
"""
function recording_sources(paths)
    out = RecordingSource[]
    seen = Set{String}()
    listing = Dict{String,Vector{String}}()
    warned = Set{String}()
    for p in paths
        p = String(p)
        dir, f = dirname(p), basename(p)
        _isjld(f) || _isaudio(f) || error("$p: select .h5, .wav or .jld files")
        files = get!(() -> readdir(isempty(dir) ? "." : dir), listing, dir)
        name = _isaudio(f) ? _stem(f) : replace(replace(_stem(f), _BOUT_TAIL => ""), r"[ _.-]*(syl|syllables?)$"i => "")
        key = lowercase(joinpath(dir, name))
        key in seen && continue
        push!(seen, key)
        audio = _isaudio(f) ? p : begin
            i = findfirst(g -> _isaudio(g) && lowercase(_stem(g)) == lowercase(name), files)
            i === nothing ? nothing : joinpath(dir, files[i])
        end
        jld, bj = _annotations(dir, name, files)
        if !(dir in warned)                 # once per folder: bout files that fit no recording
            push!(warned, dir)
            stems = Set(lowercase(_stem(h)) for h in files if _isaudio(h) || (_isjld(h) && !occursin(r"bout"i, h)))
            orphans = [g for g in files if _isjld(g) && occursin(r"bout"i, g) &&
                       !(lowercase(replace(_stem(g), _BOUT_TAIL => "")) in stems)]
            isempty(orphans) || @warn "$(isempty(dir) ? "." : dir): $(join(orphans, ", ")) look like bout file(s) but match no recording (expected <recording>_bouts.jld); not used"
        end
        src = (name=name, audio=audio, jld=jld, bouts=bj)
        src.audio === nothing && src.jld === nothing &&
            error("$name: no audio and no syllable .jld" * (bj === nothing ? "" : " (a bout file alone has no syllables)"))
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
    return syl, bts, file_table(results, syl, bts; threshold_s=info.threshold_s, wave_alpha=pp.wave_alpha), info
end
