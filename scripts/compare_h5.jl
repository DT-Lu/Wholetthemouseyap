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
# Pick the recordings (X.h5 WaveSurfer, or X.wav). Annotation files next to each one are
# found by name: X.jld (syllables) and X_bouts.jld (bouts; also X_bout.jld, X-bouts.jld, …).
# On the command line X.jld may be given instead of the audio. Per recording:
#   syllables  from X.jld if it exists (no automatic detection), else detected from X.h5
#   bouts      from X_bouts.jld if it exists, else from the ISI threshold (shared by A and B)
# `channel` is the analog input that carries the microphone (1-based, as in the GUI).
# Prints B − A per feature and writes syllables.csv, bouts.csv, files.csv, compare.csv,
# compare_by_length.csv. Syllable and bout features are compared within bouts of similar
# length (syllable-count bands 1–3, 4–7, 8–15, 16–31, 32–63, 64+), marked ≈ in the printout.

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

function nch(path)
    a = only(recording_sources([path])).audio
    a !== nothing && lowercase(splitext(a)[2]) in (".h5", ".hdf5") ? wavesurfer_nchannels(a) : 1
end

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

println("\nSources:")
for (side, f) in (("A", file_a), ("B", file_b))
    s = only(recording_sources([f]))
    println("  $side ($(s.name)): syllables ", s.jld === nothing ? "detected from $(basename(s.audio))" : "from $(basename(s.jld))",
            ", bouts ", s.bouts === nothing ? "from ISI threshold" : "from $(basename(s.bouts))",
            s.audio === nothing ? "  (no audio: timestamps only)" : "")
end
println("\nRunning…")
table, results, syl, bts, info = compare_files(file_a, file_b; channel, outdir)

@printf("\nA = %s\nB = %s\nchannel %d, bout threshold %s\n\n", file_a, file_b, channel,
        info.method == :annotated ? "— (bouts annotated)" :
        @sprintf("%.0f ms (%s; for recordings without _bouts.jld)", 1000info.threshold_s, info.method))
@printf("%-10s %-22s %10s %10s %10s  %-23s %7s %6s %6s %5s %5s\n",
        "level", "feature", "A", "B", "B − A", "95% CI", "Cliff δ", "n_A", "n_B", "bt_A", "bt_B")
for r in table
    ci = isnan(r.ci_lo) ? "" : @sprintf("[%+.3f, %+.3f]", r.ci_lo, r.ci_hi)
    δ = isnan(r.cliffs_delta) ? "" : @sprintf("%+.2f", r.cliffs_delta)
    @printf("%-10s %-22s %10.3f %10.3f %+10.3f  %-23s %7s %6d %6d %5d %5d\n",
            r.level, r.feature * (isempty(r.matched) ? "" : " ≈"), r.median_a, r.median_b, r.diff,
            ci, δ, r.n_a, r.n_b, r.bouts_a, r.bouts_b)
end
bands = join((length_bin_label(k, BOUT_LENGTH_BINS) for k in eachindex(BOUT_LENGTH_BINS)), ", ")
println("\n≈ = compared within bouts of similar length: bands of $bands syllables that both")
println("  recordings have, weighted by bt_A·bt_B/(bt_A+bt_B). A syllable counts in the band of its bout;")
println("  syllables outside every bout are left out. n = values used, bt = bouts they come from.")
println("  Syllable CIs resample whole bouts. Per band: compare_by_length.csv.")
println("  n_syllables and duration_s (the bout length itself) compare all bouts.")
println("\nCIs resample syllables/bouts within each recording: they describe these two files,")
println("not the animals. Results written to $outdir")
