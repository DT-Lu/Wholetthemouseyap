# Compare two recordings directly (no manifest file).
#
# Interactive (file selector windows):
#   julia --project=. scripts/compare_h5.jl          (or double-click run_compare.bat)
#   1. pick recording A   2. pick recording B   3. type the mic channel (Enter = 1)
#   Results go to a folder next to A: compare_<A>_vs_<B>
#
# Command line:
#   julia --project=. scripts/compare_h5.jl A.h5 B.h5 [channel] [outdir]
#
# A and B are WaveSurfer .h5 files (.wav also works). `channel` is the analog input that
# carries the microphone (1-based; use the same index as in the GUI).
# Prints B − A per feature and writes syllables.csv, bouts.csv, compare.csv to `outdir`.

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline, Printf, NativeFileDialog

nch(path) = lowercase(splitext(path)[2]) in (".h5", ".hdf5") ? wavesurfer_nchannels(path) : 1

function pick_recording(prompt, startdir)
    println(prompt, " — choose a file in the window that just opened")
    p = pick_file(startdir; filterlist="h5,hdf5,wav")
    isempty(p) && (println("Cancelled."); exit(1))
    println("  ", p)
    return p
end

function ask_channel(n)
    while true
        print("Microphone channel (1–$n) [Enter = 1]: ")
        s = strip(readline())
        isempty(s) && return 1
        c = tryparse(Int, s)
        c !== nothing && 1 <= c <= n && return c
        println("  enter a number from 1 to $n")
    end
end

if isempty(ARGS)
    file_a = pick_recording("Recording A (reference)", "")
    file_b = pick_recording("Recording B (compared to A)", dirname(file_a))
    n = min(nch(file_a), nch(file_b))
    channel = n == 1 ? 1 : ask_channel(n)
    outdir = joinpath(dirname(file_a), "compare_$(splitext(basename(file_a))[1])_vs_$(splitext(basename(file_b))[1])")
else
    length(ARGS) >= 2 || error("usage: julia --project=. scripts/compare_h5.jl [A.h5 B.h5 [channel] [outdir]]")
    file_a, file_b = ARGS[1], ARGS[2]
    channel = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
    outdir = length(ARGS) >= 4 ? ARGS[4] : joinpath(pwd(), "compare_out")
end

println("\nRunning detection and features…")
table, results, syl, bts, info = compare_files(file_a, file_b; channel, outdir)

@printf("\nA = %s\nB = %s\nchannel %d, bout threshold %.0f ms (%s)\n\n",
        file_a, file_b, channel, 1000info.threshold_s, info.method)
@printf("%-10s %-20s %10s %10s %10s  %-23s %7s %6s %6s\n",
        "level", "feature", "A", "B", "B − A", "95% CI", "Cliff δ", "n_A", "n_B")
for r in table
    ci = isnan(r.ci_lo) ? "" : @sprintf("[%+.3f, %+.3f]", r.ci_lo, r.ci_hi)
    δ = isnan(r.cliffs_delta) ? "" : @sprintf("%+.2f", r.cliffs_delta)
    @printf("%-10s %-20s %10.3f %10.3f %+10.3f  %-23s %7s %6d %6d\n",
            r.level, r.feature, r.median_a, r.median_b, r.diff, ci, δ, r.n_a, r.n_b)
end
println("\nCIs resample syllables/bouts within each recording: they describe these two files,")
println("not the animals. Results written to $outdir")
