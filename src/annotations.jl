# Bouts from manual annotations (.jld saved by USV_registration_GUI).
#
# The GUI saves `"liness" => Vector{USVBox}` with USVBox(x1, y1, x2, y2):
#   x1, x2 = onset / offset in seconds, y = screen units (not used here).
# Older files may hold [[XY(x1,y1), XY(x2,y2)], ...] instead; both are read.
# Bouts come from the gaps between annotated syllables (timestamps only), and are saved
# back as X_bout.jld (one box per bout) to check them in the GUI. If the matching
# .h5 is found, acoustic features are added for each annotated syllable.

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

const BOUT_SUFFIX = "_bout"

# Fallback box type with the GUI's field layout. Scripts define `USVBox` in Main (like the
# GUI does), and that type is used when present, so the GUI loads the file without
# "reconstructing" warnings.
struct USVBox
    x1::Float64
    y1::Float64
    x2::Float64
    y2::Float64
end
_boxtype() = isdefined(Main, :USVBox) && fieldnames(Main.USVBox) == (:x1, :y1, :x2, :y2) ? Main.USVBox : USVBox

"""
    write_bout_jld(path, bouts; fs=250e3, flow=15e3, fhigh=110e3)

Save bouts as GUI boxes (`"liness" => Vector{USVBox}`, `"y_unit" => "ratio"`): one box per bout from its first
onset to its last offset (s), spanning `flow`–`fhigh` like the GUI's automatic detection
(y = 1 − f/(fs/2), 0 = top of the spectrogram).
"""
function write_bout_jld(path::AbstractString, bouts; fs::Real=250e3, flow::Real=15e3, fhigh::Real=110e3)
    fmax = fs / 2
    y1, y2 = clamp(1 - fhigh / fmax, 0, 1), clamp(1 - flow / fmax, 0, 1)
    T = _boxtype()
    boxes = [T(Float64(b.onset), y1, Float64(b.offset), y2) for b in bouts]
    JLD.save(path, "liness", boxes, "y_unit", "ratio")   # same keys as the GUI (Jwi-eak) saves
    return path
end

"""
    pair_annotation_files(paths) -> Vector{(name, jld, h5)}

Pair annotations with recordings the way USV_registration_GUI does: `X.jld` belongs to
`X.h5` in the same folder. Any mix of `.jld` and `.h5` paths can be given; selecting
either file of a pair (or both) gives one entry. `jld` / `h5` is `nothing` when that
file does not exist. Selecting `X_bout.jld` (written by `bouts_from_jld`) counts as `X`.
"""
function pair_annotation_files(paths)
    out = NamedTuple{(:name, :jld, :h5),Tuple{String,Union{String,Nothing},Union{String,Nothing}}}[]
    seen = Set{String}()
    for p in paths
        base, ext = splitext(String(p))
        lowercase(ext) in (".jld", ".h5") || error("$p: select .jld or .h5 files")
        endswith(base, BOUT_SUFFIX) && (base = base[1:end-length(BOUT_SUFFIX)])   # our own output
        base in seen && continue
        push!(seen, base)
        j, h = base * ".jld", base * ".h5"
        push!(out, (name=basename(base), jld=isfile(j) ? j : nothing, h5=isfile(h) ? h : nothing))
    end
    return out
end

"""
    bouts_from_jld(paths; channel=1, threshold=nothing, default=0.25, outdir=nothing,
                   bout_jld=true, fp=FeatureParams()) -> (syllables, bouts, files, info)

Bout segmentation of manually annotated syllables (GUI `.jld`). `paths` may be `.jld`
and/or `.h5` files; they are paired by name (`pair_annotation_files`). A recording
without a `.jld` is skipped (nothing annotated).

ISIs are pooled over all files and the threshold is chosen by Otsu on log-ISI
(`isi_threshold`), unless `threshold` (s) is given.

When the `.h5` is found, analog input `channel` is loaded and every annotated syllable
also gets acoustic features (`syllable_features`, measured between its onset and
offset), and the file row gets the recording length and per-minute rates. Without the
`.h5`, those columns are NaN.

Writes to `outdir`: `syllable_bouts.csv` (one row per syllable), `bouts.csv` (one row
per bout), `files.csv` (one row per recording).

With `bout_jld=true`, also writes `X_bout.jld` next to each `X.jld`: one GUI box per bout,
same bouts as `bouts.csv`. Open it in USV_registration_GUI to check the bouts on the
spectrogram (the GUI finds `X.h5` for it). An existing `X_bout.jld` is overwritten.
"""
function bouts_from_jld(paths::AbstractVector{<:AbstractString}; channel::Int=1, threshold=nothing,
                        default::Real=0.25, outdir=nothing, bout_jld::Bool=true,
                        fp::FeatureParams=FeatureParams())
    pairs = pair_annotation_files(paths)
    for p in pairs
        p.jld === nothing && @warn "$(p.name): no .jld annotation next to $(p.h5); skipped"
    end
    pairs = filter(p -> p.jld !== nothing, pairs)
    isempty(pairs) && error("no .jld annotations among the selected files")
    evs = [read_jld_syllables(p.jld) for p in pairs]
    all_isi = reduce(vcat, (isis(e) for e in evs); init=Float64[])
    if threshold === nothing
        thr, info = isi_threshold(all_isi; default)
    else
        thr, info = Float64(threshold), (method=:fixed, reason="", eta=NaN)
    end
    info = merge(info, (threshold_s=thr, n_isi=length(all_isi)))
    syl, bts, files = NamedTuple[], NamedTuple[], NamedTuple[]
    for (p, ev) in zip(pairs, evs)
        overlaps = count(<(0), isis(ev))
        overlaps > 0 && @warn "$(p.name): $overlaps overlapping box pair(s) (negative ISI); kept in the same bout"
        ids = isempty(ev) ? Int[] : segment_bouts(ev, thr)
        nb = isempty(ids) ? 0 : maximum(ids)
        feats = fill(_NAN_FEATURES, length(ev))
        rec_s, fs = NaN, 250e3
        if p.h5 !== nothing
            x, fs = load_audio(p.h5; channel)
            rec_s = length(x) / fs
            late = count(e -> e.offset > rec_s, ev)
            late > 0 && @warn "$(p.name): $late box(es) end after the recording ($(round(rec_s; digits=2)) s): wrong channel/sampling rate, or wrong .h5?"
            floor_ = noise_floor(x, fs, fp.spec)
            feats = [e.offset <= rec_s ? syllable_features(x, fs, e; fp, floor=floor_) : _NAN_FEATURES for e in ev]
        end
        for (i, e) in enumerate(ev)
            push!(syl, merge((file=p.name, syllable=i, bout=ids[i], onset_s=e.onset, offset_s=e.offset,
                              duration_ms=1000 * (e.offset - e.onset),
                              isi_before_ms=i == 1 ? NaN : 1000 * (e.onset - ev[i-1].offset)), feats[i]))
        end
        btab = isempty(ev) ? NamedTuple[] : bout_table(ev, ids)
        foreach(b -> push!(bts, merge((file=p.name,), b, (amp_mean_db=bout_amp_db(feats, ids, b.bout),))), btab)
        bjld = ""
        if bout_jld
            bjld = splitext(p.jld)[1] * BOUT_SUFFIX * ".jld"
            write_bout_jld(bjld, btab; fs)
        end
        push!(files, (file=p.name, jld=p.jld, h5=something(p.h5, ""), bout_jld=bjld, channel=p.h5 === nothing ? 0 : channel,
                      recording_s=rec_s, n_syllables=length(ev), n_bouts=nb,
                      syllables_per_min=60length(ev) / rec_s, bouts_per_min=60nb / rec_s))
        @info "$(p.name): $(length(ev)) syllables → $nb bouts" * (p.h5 === nothing ? " (no .h5: timestamps only)" : " (+ audio features, ch $channel)")
    end
    if outdir !== nothing
        mkpath(outdir)
        CSV.write(joinpath(outdir, "syllable_bouts.csv"), syl)
        CSV.write(joinpath(outdir, "bouts.csv"), bts)
        CSV.write(joinpath(outdir, "files.csv"), files)
    end
    return syl, bts, files, info
end
