# Detect bouts in WAV recordings and write only their onset/offset timestamps.
#
#   julia --project=. scripts/detect_bouts.jl <wav file or folder> <out.csv> [options]
#
# Options:
#   --isi-threshold=0.25   fixed between-bout gap in s (default: Otsu on log-ISI, pooled
#                          over all input files; falls back to 0.25 s if not bimodal)
#   --pad-ms=0             widen every bout by this much on both sides (clipped to the file;
#                          bouts that then overlap are merged)
#   --min-syllables=1      drop bouts with fewer syllables
#   --syllables=syl.csv    also write the detected syllables (file, syllable, bout, onset_s,
#                          offset_s; bout = 0 if its bout was dropped), e.g. for plot_bouts.jl
#
# Output CSV, one row per bout:
#   file, bout, onset_s, offset_s, duration_s, n_syllables
# Syllables are detected internally (needed to find bouts); written only with --syllables.

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline, Printf

function parse_cli(args)
    pos = String[]; isi = nothing; pad = 0.0; minsyl = 1; sylcsv = nothing
    for a in args
        if startswith(a, "--isi-threshold=")
            isi = parse(Float64, split(a, "=")[2])
        elseif startswith(a, "--pad-ms=")
            pad = parse(Float64, split(a, "=")[2]) / 1000
        elseif startswith(a, "--min-syllables=")
            minsyl = parse(Int, split(a, "=")[2])
        elseif startswith(a, "--syllables=")
            sylcsv = String(split(a, "="; limit=2)[2])
        elseif startswith(a, "--")
            error("unknown option $a")
        else
            push!(pos, a)
        end
    end
    length(pos) == 2 || error("usage: detect_bouts.jl <wav|dir> <out.csv> [options]")
    return pos[1], pos[2], isi, pad, minsyl, sylcsv
end

src, outcsv, isi_fixed, pad, minsyl, sylcsv = parse_cli(ARGS)
files = isdir(src) ? sort([joinpath(r, f) for (r, _, fs) in walkdir(src) for f in fs
                           if occursin(r"\.wav$"i, f)]) : [src]
isempty(files) && error("no .wav files under $src")

# pass 1: syllable events per file (+ duration, for clipping padded bouts)
dets = map(files) do p
    x, fs = load_audio(p)
    ev, _ = detect_usv(x, fs)
    @info @sprintf("%s: %d syllables", basename(p), length(ev))
    (path=p, events=ev, dur=length(x) / fs)
end

# bout threshold: pooled over files unless fixed
thr, how = if isi_fixed === nothing
    t, info = isi_threshold(reduce(vcat, (isis(d.events) for d in dets); init=Float64[]))
    t, info.method === :otsu ? @sprintf("Otsu on pooled log-ISI (η=%.2f)", info.eta) :
                                "default ($(info.reason))"
else
    isi_fixed, "fixed"
end
@info @sprintf("bout threshold %.0f ms (%s)", 1000thr, how)

# pass 2: bouts → timestamps
nb = 0
sylrows = String[]
mkpath(dirname(abspath(outcsv)))
sylcsv === nothing || mkpath(dirname(abspath(sylcsv)))
open(outcsv, "w") do io
    println(io, "file,bout,onset_s,offset_s,duration_s,n_syllables")
    for d in dets
        isempty(d.events) && continue
        ids = segment_bouts(d.events, thr)
        spans = Tuple{Float64,Float64,Int}[]
        for b in unique(ids)
            ev = d.events[ids .== b]
            length(ev) < minsyl && continue
            on, off = max(0.0, ev[1].onset - pad), min(d.dur, ev[end].offset + pad)
            if !isempty(spans) && on <= spans[end][2]            # padding made them touch
                spans[end] = (spans[end][1], off, spans[end][3] + length(ev))
            else
                push!(spans, (on, off, length(ev)))
            end
        end
        for (i, (on, off, n)) in enumerate(spans)
            @printf(io, "%s,%d,%.6f,%.6f,%.6f,%d\n", d.path, i, on, off, off - on, n)
            global nb += 1
        end
        for (j, e) in enumerate(d.events)
            b = something(findfirst(sp -> sp[1] <= e.onset < sp[2], spans), 0)
            push!(sylrows, @sprintf("%s,%d,%d,%.6f,%.6f", d.path, j, b, e.onset, e.offset))
        end
    end
end
@info "wrote $nb bouts from $(length(files)) file(s) to $outcsv"
if sylcsv !== nothing
    open(sylcsv, "w") do io
        println(io, "file,syllable,bout,onset_s,offset_s")
        foreach(r -> println(io, r), sylrows)
    end
    @info "wrote $(length(sylrows)) syllables to $sylcsv"
end
