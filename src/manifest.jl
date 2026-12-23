# Writing manifest.csv for compare_batches from a folder of recordings.
#
# Layout it expects by default: one subfolder per batch, the same file name for the same mouse
#     experiment/control/m1.h5   experiment/treated/m1.h5   …
# Other layouts: take the batch and the mouse ID from the path with a regular expression.

const _AUDIO_EXT = (".h5", ".hdf5", ".wav")
const _scan_duplicates = Ref(0)      # files skipped by the last scan as another format of a listed one

"""
    scan_recordings(dir) -> Vector{String}

Recordings under `dir` (recursive), one per folder and file stem: `.h5` / `.hdf5` preferred to
a `.wav` of the same name (a conversion of it), and a syllable `.jld` only when no audio of
that name sits next to it. `X_bouts.jld` files are bout annotations of `X`, never recordings.
Pipeline output folders (holding `files.csv` or `batch_compare.csv`, e.g. the atlas WAVs) are
skipped with everything below them.
"""
function scan_recordings(dir::AbstractString)
    isdir(dir) || throw(ArgumentError("$dir is not a folder"))
    best = Dict{Tuple{String,String},String}()
    _scan_duplicates[] = 0
    rank(ext) = ext in (".h5", ".hdf5") ? 1 : ext == ".wav" ? 2 : 3
    outputs = String[]
    for (root, _, files) in walkdir(dir)
        any(o -> root == o || startswith(root, o * Base.Filesystem.path_separator), outputs) && continue
        if "files.csv" in files || "batch_compare.csv" in files
            push!(outputs, root)
            continue
        end
        for f in files
            stem, ext = splitext(f)
            ext = lowercase(ext)
            (ext in _AUDIO_EXT || (ext == ".jld" && !endswith(stem, "_bouts"))) || continue
            startswith(f, ".") && continue
            key = (root, stem)
            haskey(best, key) && (_scan_duplicates[] += 1)
            if !haskey(best, key) || rank(ext) < rank(lowercase(splitext(best[key])[2]))
                best[key] = joinpath(root, f)
            end
        end
    end
    return sort(collect(values(best)))
end

_capture(re::Regex, s) = (m = match(re, s); m === nothing ? nothing :
                          String(isempty(m.captures) || m.captures[1] === nothing ? m.match : m.captures[1]))

"""
    build_manifest(dir; batch="folder", mouse="auto", order=nothing, channel=nothing)
        -> (rows, notes)

Rows `(path, batch, mouse_id, channel)` for every recording under `dir` (`scan_recordings`),
with `path` relative to `dir`.

- `batch`: `"folder"` = the first folder below `dir`; otherwise a regular expression on the
  relative path (first capture group, or the whole match), e.g. `"(day\\d+)"`.
- `mouse`: `"auto"` = the file stem when each batch holds every stem exactly once (the same
  mice recorded in both batches: paired), no IDs otherwise; `"stem"`; `"none"`; or a regular
  expression on the file stem, e.g. `"(m\\d+)"`.
- `order`: the two batch labels, A first (default: sorted).
- `channel`: a channel for every row (default: none, i.e. channel 1).

Errors unless exactly two batches are found or when a file matches no pattern. `notes` lists
what the caller should know (collapsed duplicates, unpaired mice, the design this gives).
"""
function build_manifest(dir::AbstractString; batch::AbstractString="folder", mouse::AbstractString="auto",
                        order=nothing, channel=nothing)
    files = scan_recordings(dir)
    isempty(files) && throw(ArgumentError("no recordings (.h5, .wav, .jld) under $dir"))
    notes = String[]
    rel = [replace(relpath(f, dir), '\\' => '/') for f in files]
    stems = [splitext(basename(r))[1] for r in rel]
    function batch_of(r)
        if batch == "folder"
            parts = split(r, '/')
            length(parts) >= 2 || throw(ArgumentError(
                "$r is not in a batch subfolder; put each batch in its own folder or pass a --batch pattern"))
            return String(parts[1])
        end
        b = _capture(Regex(batch), r)
        b === nothing && throw(ArgumentError("--batch pattern $(repr(batch)) does not match $r"))
        return b
    end
    batches = batch_of.(rel)
    labels = unique(batches)
    if length(labels) != 2
        listing = join(("$l ($(count(==(l), batches)) file$(count(==(l), batches) == 1 ? "" : "s"))" for l in sort(labels)), ", ")
        throw(ArgumentError("need exactly two batches, found $(length(labels)): $listing. " *
                            "Point to a folder holding just the two batch folders, or pass a --batch pattern."))
    end
    if order === nothing
        labels = sort(labels)
    else
        o = String.(collect(order))
        sort(o) == sort(labels) || throw(ArgumentError("--order $(join(o, ",")) does not name the batches found: $(join(sort(labels), ", "))"))
        labels = o
    end
    ids = if mouse == "none"
        fill("", length(rel))
    elseif mouse == "stem"
        stems
    elseif mouse == "auto"
        sets = [sort(stems[batches .== l]) for l in labels]
        if sets[1] == sets[2] && allunique(sets[1])
            push!(notes, "mouse_id = file name: every batch holds the same $(length(sets[1])) names once each (paired)")
            stems
        else
            push!(notes, "no mouse_id: file names differ between the batches. Results are then descriptive only; " *
                         "pass --mouse=REGEX (e.g. --mouse=\"(m\\d+)\") or --mouse=stem for animal-level tests")
            fill("", length(rel))
        end
    else
        re = Regex(mouse)
        map(zip(stems, rel)) do (s, r)
            m = _capture(re, s)
            m === nothing && throw(ArgumentError("--mouse pattern $(repr(mouse)) does not match $r"))
            m
        end
    end
    has_ids = !all(isempty, ids)
    if has_ids
        sa, sb = Set(ids[batches .== labels[1]]), Set(ids[batches .== labels[2]])
        design = isempty(intersect(sa, sb)) ? "unpaired (different mice)" :
                 sa == sb ? "paired (the same mice in both)" :
                 "partial overlap: compare_batches needs --design=paired (shared mice only) or separate IDs"
        push!(notes, "design: $design")
        for l in labels
            m = ids[batches .== l]
            allunique(m) || push!(notes, "$l: $(length(m) - length(unique(m))) mouse ID(s) with more than one recording; " *
                                         "they are pooled per animal (check that this is intended)")
        end
    else
        push!(notes, "design: recording (descriptive, no animal-level p)")
    end
    order_idx = sortperm(collect(zip(indexin(batches, labels), ids, rel)))
    rows = [(path=rel[i], batch=batches[i], mouse_id=ids[i], channel=channel === nothing ? "" : string(channel))
            for i in order_idx]
    dup = _scan_duplicates[]
    dup > 0 && push!(notes, "$dup file(s) are another format of a listed recording " *
                            "(e.g. X.wav next to X.h5, or its syllable X.jld) and were not listed again")
    push!(notes, "batch A = $(labels[1]) ($(count(==(labels[1]), batches)) recordings), " *
                 "batch B = $(labels[2]) ($(count(==(labels[2]), batches)) recordings); B − A is reported")
    return rows, notes
end

"""
    write_manifest(rows, path; backup=true) -> backup path or nothing

Write `rows` (from `build_manifest`) as CSV: `path,batch` plus `mouse_id` / `channel` when
any row has one. Paths must be relative to the manifest's folder. An existing file is renamed
to `<name>_backup_<timestamp>.csv` first (`backup=false`: error instead).
"""
function write_manifest(rows, path::AbstractString; backup::Bool=true)
    saved = nothing
    if isfile(path)
        backup || throw(ArgumentError("$path exists"))
        stem, ext = splitext(path)
        saved = string(stem, "_backup_", round(Int, time()), ext)
        mv(path, saved)
    end
    cols = [:path, :batch]
    any(r -> !isempty(r.mouse_id), rows) && push!(cols, :mouse_id)
    any(r -> !isempty(r.channel), rows) && push!(cols, :channel)
    esc(v) = (s = string(v); occursin(r"[\",\n]", s) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s)
    open(path, "w") do io
        println(io, join(cols, ","))
        for r in rows
            println(io, join((esc(getproperty(r, c)) for c in cols), ","))
        end
    end
    return saved
end
