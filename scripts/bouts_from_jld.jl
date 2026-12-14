# Bouts from manually registered syllables (.jld files saved by USV_registration_GUI).
#
# Select .jld and/or .h5 files: like the GUI, X.jld and X.h5 in the same folder belong
# together, so selecting either one (or both) loads the pair.
#   - bouts always come from the .jld syllable timestamps
#   - if the .h5 is there, each syllable also gets acoustic features (measured between
#     its annotated onset and offset), plus recording length and calls / bouts per minute
#   - an .h5 without a .jld is skipped (nothing annotated)
#   - X_bout.jld is written next to each X.jld: one box per bout, to check the bouts
#     visually in USV_registration_GUI (it finds X.h5 for it). Overwritten on each run.
#
# Interactive (file selector window):
#   julia --project=. scripts/bouts_from_jld.jl          (or double-click run_bouts.bat)
#   1. select files (Ctrl/Shift-click for several)
#   2. type the mic channel (asked only if an .h5 was found; Enter = 1)
#   3. type a bout threshold in ms, or press Enter to choose it automatically
#   Results go to a folder next to the first file: bouts_out
#
# Command line:
#   julia --project=. scripts/bouts_from_jld.jl a.jld b.h5 ... [--channel=2] [--threshold=ms] [--outdir=dir]
#
# Select all recordings of one dataset together: ISIs are pooled to choose one threshold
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

function ask(prompt, parse_ok)
    while true
        print(prompt)
        s = strip(readline())
        isempty(s) && return nothing
        v = parse_ok(s)
        v !== nothing && return v
        println("  invalid input")
    end
end

opts = filter(a -> startswith(a, "--"), ARGS)
paths = filter(a -> !startswith(a, "--"), ARGS)
optval(k) = (i = findfirst(a -> startswith(a, "--$k="), opts); i === nothing ? nothing : split(opts[i], "=", limit=2)[2])
interactive = isempty(paths)

if interactive
    println("Select .jld and/or .h5 file(s) in the window that just opened (Ctrl/Shift-click for several)")
    paths = pick_multi_file(; filterlist="jld,h5")
    isempty(paths) && (println("Cancelled."); exit(1))
end

pairs = pair_annotation_files(paths)
println("\nFiles:")
for p in pairs
    @printf("  %-28s .jld %-4s .h5 %-4s %s\n", p.name, p.jld === nothing ? "—" : "✓", p.h5 === nothing ? "—" : "✓",
            p.jld === nothing ? "(skipped: not annotated)" : p.h5 === nothing ? "(timestamps only)" : "")
end
with_h5 = [p.h5 for p in pairs if p.jld !== nothing && p.h5 !== nothing]

if interactive
    channel = 1
    if !isempty(with_h5)
        n = minimum(wavesurfer_nchannels, with_h5)
        c = ask("Microphone channel (1–$n) [Enter = 1]: ", s -> (v = tryparse(Int, s); v !== nothing && 1 <= v <= n ? v : nothing))
        channel = something(c, 1)
    end
    t = ask("Bout threshold in ms [Enter = automatic]: ", s -> (v = tryparse(Float64, s); v !== nothing && v > 0 ? v : nothing))
    threshold = t === nothing ? nothing : t / 1000
    first_dir = dirname(something(pairs[1].jld, pairs[1].h5))
    outdir = joinpath(first_dir, "bouts_out")
else
    c = optval("channel"); channel = c === nothing ? 1 : parse(Int, c)
    t = optval("threshold"); threshold = t === nothing ? nothing : parse(Float64, t) / 1000
    o = optval("outdir"); outdir = o === nothing ? joinpath(pwd(), "bouts_out") : o
end

println()
syl, bts, files, info = bouts_from_jld(paths; channel, threshold, outdir)

println()
if info.method == :fixed
    @printf("Bout threshold %.0f ms (given)\n", 1000info.threshold_s)
elseif info.method == :otsu
    @printf("Bout threshold %.0f ms (automatic: valley of the ISI histogram, separability η = %.2f)\n",
            1000info.threshold_s, info.eta)
else
    @printf("Bout threshold %.0f ms (default: %s)\n", 1000info.threshold_s, info.reason)
end
println("$(info.n_isi) ISIs from $(length(files)) file(s)\n")

med(v) = (v = sort(filter(!isnan, Float64.(v))); isempty(v) ? NaN : (v[(end+1)÷2] + v[end÷2+1]) / 2)
@printf("%-24s %8s %6s %9s %10s %11s %8s %10s %10s %9s\n", "file", "syll", "bouts", "syll/bout",
        "bout dur s", "ISI ms", "amp dB", "rec min", "syll/min", "bouts/min")
for f in files
    b = [r for r in bts if r.file == f.file]
    @printf("%-24s %8d %6d %9.1f %10.3f %11.1f %8.1f %10.2f %10.1f %9.2f\n", f.file, f.n_syllables, f.n_bouts,
            med([r.n_syllables for r in b]), med([r.duration_s for r in b]), med([r.mean_isi_ms for r in b]),
            med([r.amp_mean_db for r in b]), f.recording_s / 60, f.syllables_per_min, f.bouts_per_min)
end
println("(medians over bouts; amp dB re 1 V; amp and rec/rates need the .h5)")
println("\nWritten to $outdir:")
println("  syllable_bouts.csv  bout of each syllable, ISI before it", isempty(with_h5) ? "" : ", acoustic features")
println("  bouts.csv           one row per bout")
println("  files.csv           one row per recording")
println("\nBout boxes for the GUI (open to check the bouts on the spectrogram):")
foreach(f -> println("  ", f.bout_jld), files)
