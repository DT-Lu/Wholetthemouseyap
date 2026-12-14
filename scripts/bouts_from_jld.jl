# Bouts from manually registered syllables (.jld files saved by USV_registration_GUI).
# Only the syllable timestamps are used; the .h5 audio is not needed.
#
# Interactive (file selector window):
#   julia --project=. scripts/bouts_from_jld.jl          (or double-click run_bouts.bat)
#   1. select one or more .jld files (Ctrl/Shift-click for several)
#   2. type a bout threshold in ms, or press Enter to choose it automatically
#   Results go to a folder next to the first file: bouts_out
#
# Command line:
#   julia --project=. scripts/bouts_from_jld.jl a.jld b.jld ... [--threshold=ms] [--outdir=dir]
#
# Pick all recordings of one dataset together: ISIs are pooled to choose one threshold
# (one file rarely has enough between-bout pauses to find it on its own).

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline, Printf, NativeFileDialog

# Same type as USV_registration_GUI (Necessities/GUItype.jl), so JLD loads boxes without
# "reconstructing" warnings.
struct USVBox
    x1::Float64
    y1::Float64
    x2::Float64
    y2::Float64
end

function ask_threshold()
    while true
        print("Bout threshold in ms [Enter = automatic]: ")
        s = strip(readline())
        isempty(s) && return nothing
        v = tryparse(Float64, s)
        v !== nothing && v > 0 && return v / 1000
        println("  enter a positive number of milliseconds, or press Enter")
    end
end

opts = filter(a -> startswith(a, "--"), ARGS)
paths = filter(a -> !startswith(a, "--"), ARGS)
optval(k) = (i = findfirst(a -> startswith(a, "--$k="), opts); i === nothing ? nothing : split(opts[i], "=", limit=2)[2])

if isempty(paths)
    println("Select the .jld annotation file(s) in the window that just opened (Ctrl/Shift-click for several)")
    paths = pick_multi_file(; filterlist="jld")
    isempty(paths) && (println("Cancelled."); exit(1))
    foreach(p -> println("  ", p), paths)
    threshold = ask_threshold()
    outdir = joinpath(dirname(paths[1]), "bouts_out")
else
    t = optval("threshold")
    threshold = t === nothing ? nothing : parse(Float64, t) / 1000
    o = optval("outdir")
    outdir = o === nothing ? joinpath(pwd(), "bouts_out") : o
end

syl, bts, info = bouts_from_jld(paths; threshold, outdir)

println()
if info.method == :fixed
    @printf("Bout threshold %.0f ms (given)\n", 1000info.threshold_s)
elseif info.method == :otsu
    @printf("Bout threshold %.0f ms (automatic: valley of the ISI histogram, separability η = %.2f)\n",
            1000info.threshold_s, info.eta)
else
    @printf("Bout threshold %.0f ms (default: %s)\n", 1000info.threshold_s, info.reason)
end
println("$(info.n_isi) ISIs from $(length(paths)) file(s)\n")
@printf("%-28s %10s %7s %14s %14s %16s\n", "file", "syllables", "bouts", "syll/bout med", "bout dur med s", "mean ISI med ms")
for f in unique(basename.(paths))
    s = [r for r in syl if r.file == f]
    b = [r for r in bts if r.file == f]
    if isempty(b)
        @printf("%-28s %10d %7d\n", f, length(s), 0)
        continue
    end
    med(v) = (v = filter(!isnan, v); isempty(v) ? NaN : sort(v)[(length(v)+1)÷2])
    @printf("%-28s %10d %7d %14.1f %14.3f %16.1f\n", f, length(s), length(b),
            med(Float64[r.n_syllables for r in b]), med(Float64[r.duration_s for r in b]),
            med(Float64[r.mean_isi_ms for r in b]))
end
println("\nWritten to $outdir: syllable_bouts.csv (bout of each syllable), bouts.csv (one row per bout)")
