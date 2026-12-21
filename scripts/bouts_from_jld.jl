# Bouts (and features) for a set of recordings, from annotations where they exist.
#
# Select the recordings (X.h5 WaveSurfer, or X.wav). Annotation files next to each one are
# found by name: X.jld (syllables) and X_bouts.jld (bouts; also X_bout.jld, X-bouts.jld, …).
# On the command line X.jld / X_bouts.jld may be given instead of the audio. Per recording:
#   syllables  from X.jld (GUI syllable boxes) if it exists, else detected from the audio
#   bouts      from X_bouts.jld (bout boxes) if it exists, else from the ISI threshold
#   features   for every syllable when the audio is there (else timestamps only)
#
# Interactive (file selector window):
#   julia --project=. scripts/bouts_from_jld.jl          (or double-click run_bouts.bat)
#   1. select the .h5 / .wav files (Ctrl/Shift-click for several)
#   2. type the mic channel (asked only if audio was found; Enter = 1)
#   3. type a bout threshold in ms, or press Enter to choose it automatically
#      (asked only if some recording has no X_bouts.jld)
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
    println("Select the recordings (.h5 / .wav) in the window that just opened (Ctrl/Shift-click for several)")
    paths = pick_multi_file(; filterlist="h5,hdf5,wav")
    isempty(paths) && (println("Cancelled."); exit(1))
end

srcs = recording_sources(paths)
println("\nRecordings:")
mark(x) = x === nothing ? "—" : "✓"
for s in srcs
    @printf("  %-28s audio %-2s .jld %-2s _bouts.jld %-2s  syllables %-9s bouts %s\n", s.name, mark(s.audio),
            mark(s.jld), mark(s.bouts), s.jld === nothing ? "detected" : "annotated",
            s.bouts === nothing ? "ISI threshold" : "annotated")
end
with_h5 = [s.audio for s in srcs if s.audio !== nothing && lowercase(splitext(s.audio)[2]) in (".h5", ".hdf5")]
need_thr = any(s -> s.bouts === nothing, srcs)

if interactive
    channel = 1
    if !isempty(with_h5)
        n = minimum(wavesurfer_nchannels, with_h5)
        c = ask("Microphone channel (1–$n) [Enter = 1]: ", s -> (v = tryparse(Int, s); v !== nothing && 1 <= v <= n ? v : nothing))
        channel = something(c, 1)
    end
    t = need_thr ? ask("Bout threshold in ms [Enter = automatic]: ", s -> (v = tryparse(Float64, s); v !== nothing && v > 0 ? v : nothing)) : nothing
    threshold = t === nothing ? nothing : t / 1000
    first_dir = dirname(something(srcs[1].jld, srcs[1].audio))
    outdir = joinpath(first_dir, "bouts_out")
else
    c = optval("channel"); channel = c === nothing ? 1 : parse(Int, c)
    t = optval("threshold"); threshold = t === nothing ? nothing : parse(Float64, t) / 1000
    o = optval("outdir"); outdir = o === nothing ? joinpath(pwd(), "bouts_out") : o
end

println()
syl, bts, files, info = bouts_from_jld(paths; channel, threshold, outdir)

println()
if info.method == :annotated
    println("All bouts annotated (X_bouts.jld): no threshold used")
elseif info.method == :fixed
    @printf("Bout threshold %.0f ms (given)\n", 1000info.threshold_s)
elseif info.method == :otsu
    @printf("Bout threshold %.0f ms (automatic: valley of the ISI histogram, separability η = %.2f)\n",
            1000info.threshold_s, info.eta)
else
    @printf("Bout threshold %.0f ms (default: %s)\n", 1000info.threshold_s, info.reason)
end
println("$(info.n_isi) ISIs from $(count(f -> f.bout_source == "isi", files)) recording(s) without _bouts.jld\n")

med(v) = (v = sort(filter(!isnan, Float64.(v))); isempty(v) ? NaN : (v[(end+1)÷2] + v[end÷2+1]) / 2)
@printf("%-24s %8s %6s %9s %10s %11s %10s %10s %9s\n", "file", "syll", "bouts", "syll/bout",
        "bout dur s", "ISI ms", "rec min", "syll/min", "bouts/min")
for f in files
    b = [r for r in bts if r.file == f.file]
    @printf("%-24s %8d %6d %9.1f %10.3f %11.1f %10.2f %10.1f %9.2f\n", f.file, f.n_syllables, f.n_bouts,
            med([r.n_syllables for r in b]), med([r.duration_s for r in b]), med([r.mean_isi_ms for r in b]),
            f.recording_s / 60, f.syllables_per_min, f.bouts_per_min)
end
println("(medians over bouts; rec/rates need the audio)")
println("\nWritten to $outdir:")
println("  syllables.csv  one row per syllable: bout (0 = outside annotated bouts), ISI before it",
        all(s -> s.audio === nothing, srcs) ? "" : ", acoustic features, deviation from the recording median and from the\n" *
        "                 median of its bout-length band (*_band_*: compare recordings with these)")
println("  bouts.csv      one row per bout")
println("  files.csv      one row per recording, with the source of syllables and bouts")
