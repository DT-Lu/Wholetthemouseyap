# Bouts from manual annotations (.jld saved by USV_registration_GUI).
#
# The GUI saves `"liness" => Vector{USVBox}` with USVBox(x1, y1, x2, y2):
#   x1, x2 = onset / offset in seconds, y = screen units (not used here).
# Older files may hold [[XY(x1,y1), XY(x2,y2)], ...] instead; both are read.
# Only the timestamps are used: bouts come from the gaps between annotated syllables.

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

Syllable onsets/offsets (s) from a USV_registration_GUI `.jld` file, sorted by onset.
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
    bouts_from_jld(files; threshold=nothing, default=0.25, outdir=nothing)
        -> (syllables, bouts, info)

Bout segmentation of manually annotated syllables. ISIs are pooled over all `files` and
the threshold is chosen by Otsu on log-ISI (`isi_threshold`), unless `threshold` (s) is
given. Writes `syllable_bouts.csv` (one row per syllable, with its bout) and `bouts.csv`
(one row per bout) to `outdir`.
"""
function bouts_from_jld(files::AbstractVector{<:AbstractString}; threshold=nothing,
                        default::Real=0.25, outdir=nothing)
    evs = [read_jld_syllables(f) for f in files]
    all_isi = reduce(vcat, (isis(e) for e in evs); init=Float64[])
    if threshold === nothing
        thr, info = isi_threshold(all_isi; default)
    else
        thr, info = Float64(threshold), (method=:fixed, reason="", eta=NaN)
    end
    info = merge(info, (threshold_s=thr, n_isi=length(all_isi)))
    syl = NamedTuple[]
    bts = NamedTuple[]
    for (f, ev) in zip(files, evs)
        name = basename(f)
        overlaps = count(<(0), isis(ev))
        overlaps > 0 && @warn "$name: $overlaps overlapping box pair(s) (negative ISI); kept in the same bout"
        if isempty(ev)
            @info "$name: no syllables"
            continue
        end
        ids = segment_bouts(ev, thr)
        for (i, e) in enumerate(ev)
            push!(syl, (file=name, syllable=i, bout=ids[i], onset_s=e.onset, offset_s=e.offset,
                        duration_ms=1000 * (e.offset - e.onset),
                        isi_before_ms=i == 1 ? NaN : 1000 * (e.onset - ev[i-1].offset)))
        end
        for b in bout_table(ev, ids)
            push!(bts, merge((file=name,), b))
        end
        @info "$name: $(length(ev)) syllables → $(maximum(ids)) bouts"
    end
    if outdir !== nothing
        mkpath(outdir)
        CSV.write(joinpath(outdir, "syllable_bouts.csv"), syl)
        CSV.write(joinpath(outdir, "bouts.csv"), bts)
    end
    return syl, bts, info
end
