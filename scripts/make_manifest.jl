# Write manifest.csv for compare_batches.jl from a folder of recordings.
#
#   julia --project=. scripts/make_manifest.jl DIR [--out=DIR/manifest.csv] [--batch=folder|REGEX]
#                                                  [--mouse=auto|stem|none|REGEX] [--order=A,B] [--channel=N]
#
# Without DIR (double-click run_make_manifest.bat) a folder selector opens and the defaults apply.
#
# Default layout: one subfolder per batch, the same file name for the same mouse:
#     DIR/control/m1.h5  DIR/control/m2.h5  DIR/treated/m1.h5  DIR/treated/m2.h5
# gives batch = control / treated (A = control, alphabetically; --order=treated,control to swap)
# and mouse_id = m1, m2 (paired). When the names differ between batches no mouse_id is written
# (descriptive comparison) unless --mouse says how to read it from the file name:
#     --mouse="(m\d+)"          first capture group of a regular expression on the file stem
#     --mouse=stem              the whole file stem
# Other layouts: --batch="(day\d+)" reads the batch from the relative path instead.
#
# One recording per folder and name: X.h5 is listed and X.wav / X.jld next to it are not (the
# pipeline finds them). Pipeline output folders are skipped. An existing manifest is kept as
# manifest_backup_<time>.csv. The written file is read back with the same reader compare_batches
# uses, and the table is printed: check it, then run compare_batches.jl on it.

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline

function parse_cli(args)
    o = Dict{Symbol,Any}(:out => nothing, :batch => "folder", :mouse => "auto", :order => nothing, :channel => nothing)
    pos = String[]
    for a in args
        if startswith(a, "--")
            kv = split(a[3:end], "="; limit=2)
            k = Symbol(kv[1])
            haskey(o, k) || error("unknown option $a\noptions: " * join(("--$k=…" for k in sort(collect(keys(o)))), " "))
            length(kv) == 2 && !isempty(kv[2]) || error("$a needs a value, e.g. --$(kv[1])=" *
                Dict(:out => "manifest.csv", :batch => "\"(day\\d+)\"", :mouse => "\"(m\\d+)\"", :order => "control,treated",
                     :channel => "1")[k])
            v = String(kv[2])
            o[k] = k === :order ? String.(split(v, ",")) :
                   k === :channel ? (c = tryparse(Int, v); c === nothing || c < 1 ? error("--channel must be a positive integer, got $v") : c) : v
        else
            push!(pos, a)
        end
    end
    return pos, o
end

pos, o = parse_cli(ARGS)
if isempty(pos)
    using NativeFileDialog
    d = pick_folder()
    isempty(d) && error("no folder selected")
    pos = [d]
end
dir = abspath(pos[1])
out = abspath(something(o[:out], joinpath(dir, "manifest.csv")))

rows, notes = build_manifest(dir; batch=o[:batch], mouse=o[:mouse], order=o[:order], channel=o[:channel])
# paths are relative to the manifest's folder
base = dirname(out)
rows = [merge(r, (path=replace(relpath(joinpath(dir, r.path), base), '\\' => '/'),)) for r in rows]
mkpath(base)
saved = write_manifest(rows, out)

# read it back as compare_batches will
a, b, la, lb = read_batch_manifest(out)
println("\nWrote $out")
saved === nothing || println("(the previous manifest is kept as $saved)")
w = maximum(length(r.path) for r in rows)
wb = max(5, maximum(length(r.batch) for r in rows))
wm = max(8, maximum(length(r.mouse_id) for r in rows))
ids, chans = any(r -> !isempty(r.mouse_id), rows), any(r -> !isempty(r.channel), rows)
line(p, b, m, c) = println("  ", rpad(p, w), "  ", rpad(b, wb), ids ? "  " * rpad(m, wm) : "", chans ? "  " * c : "")
println()
line("path", "batch", "mouse_id", "channel")
foreach(r -> line(r.path, r.batch, r.mouse_id, r.channel), rows)
println()
foreach(n -> println("• ", n), notes)
println("\nRead back: $(length(a)) recording(s) in A ($la), $(length(b)) in B ($lb).")
println("Next: julia --project=. scripts/compare_batches.jl \"$out\"")
