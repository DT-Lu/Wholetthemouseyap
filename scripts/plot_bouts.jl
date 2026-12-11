# Visual check of detect_bouts.jl output.
#
#   julia --project=. scripts/detect_bouts.jl wavs/ bouts.csv --syllables=syl.csv
#   julia --project=. scripts/plot_bouts.jl bouts.csv plots/ --syllables=syl.csv [options]
#
# Writes
#   plots/isi_histogram.png     (needs --syllables) gaps between consecutive syllables,
#                               log scale, with the bout threshold. Two clear humps with the
#                               line in the valley = the threshold is sensible.
#   plots/<file>_pNN.png        spectrogram pages (30–110 kHz, dB above the noise floor),
#                               syllables as blue ticks and numbered bouts as orange bars in a
#                               strip above the spectrogram, bout edges as orange lines. Each page = `--rows` rows of `--row-s` seconds.
# Options
#   --syllables=syl.csv   syllable CSV from detect_bouts.jl --syllables
#   --files=m01,m03       only files whose name contains one of these strings
#   --t0=12 --t1=30       only this time window (s) of each file
#   --row-s=4             seconds per row          --rows=5   rows per page
#   --max-pages=3         pages per file (long recordings produce many)
#   --isi-threshold=0.2   threshold drawn on the histogram (default: recomputed with the
#                         same Otsu rule as detect_bouts.jl; pass the value if you fixed it)
#   --db-max=30           colour scale top, dB above noise floor

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline, CSV, CairoMakie, Statistics, Printf

function parse_cli(args)
    pos = String[]
    o = Dict{Symbol,Any}(:syllables => nothing, :files => nothing, :t0 => 0.0, :t1 => Inf,
                         :row_s => 4.0, :rows => 5, :max_pages => 3, :isi_threshold => nothing,
                         :db_max => 30.0)
    for a in args
        if startswith(a, "--")
            k, v = split(a[3:end], "="; limit=2)
            k = Symbol(replace(k, "-" => "_"))
            haskey(o, k) || error("unknown option --$k")
            o[k] = k === :syllables ? String(v) : k === :files ? String.(split(v, ",")) :
                   k in (:rows, :max_pages) ? parse(Int, v) : parse(Float64, v)
        else
            push!(pos, a)
        end
    end
    length(pos) == 2 || error("usage: plot_bouts.jl bouts.csv outdir [options]")
    return pos[1], pos[2], o
end

boutcsv, outdir, o = parse_cli(ARGS)
mkpath(outdir)
bouts = collect(CSV.File(boutcsv; stringtype=String))
syls = o[:syllables] === nothing ? [] : collect(CSV.File(o[:syllables]; stringtype=String))

# ── ISI histogram ─────────────────────────────────────────────────────
if !isempty(syls)
    gaps = Float64[]
    for f in unique(r.file for r in syls)
        s = sort([r for r in syls if r.file == f]; by=r -> r.onset_s)
        append!(gaps, [s[i+1].onset_s - s[i].offset_s for i in 1:length(s)-1])
    end
    thr, info = o[:isi_threshold] === nothing ? isi_threshold(gaps) :
                (o[:isi_threshold], (method=:fixed, eta=NaN))
    lg = log10.(filter(>(0), gaps))
    fig = Figure(size=(800, 420))
    axh = Axis(fig[1, 1]; xlabel="gap between consecutive syllables", ylabel="count",
              title=@sprintf("%d gaps from %d files — bout threshold %.0f ms (%s%s)", length(lg),
                             length(unique(r.file for r in syls)), 1000thr, info.method,
                             isnan(info.eta) ? "" : @sprintf(", η=%.2f", info.eta)),
              xticks=(log10.([0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]),
                      ["3 ms", "10 ms", "30 ms", "100 ms", "0.3 s", "1 s", "3 s", "10 s"]))
    edges = range(minimum(lg), maximum(lg); length=61)
    hist!(axh, filter(<=(log10(thr)), lg); bins=edges, color=(:steelblue, 0.8), label="within bout")
    hist!(axh, filter(>(log10(thr)), lg); bins=edges, color=(:darkorange, 0.8), label="between bouts")
    vlines!(axh, [log10(thr)]; color=:black, linestyle=:dash, linewidth=2)
    axislegend(axh; position=:rt)
    save(joinpath(outdir, "isi_histogram.png"), fig)
    @info "isi_histogram.png: threshold $(round(1000thr; digits=1)) ms"
end

# ── spectrogram pages ─────────────────────────────────────────────────
sp = SpecParams()
files = unique(vcat([r.file for r in bouts], [r.file for r in syls]))
o[:files] === nothing || filter!(f -> any(p -> occursin(p, basename(f)), o[:files]), files)

"""Downsample columns of M to at most `n` by max-pooling (keeps short calls visible)."""
function pool_cols(M, n)
    size(M, 2) <= n && return M, 1
    k = cld(size(M, 2), n)
    return reduce(hcat, [maximum(@view(M[:, i:min(end, i + k - 1)]); dims=2) for i in 1:k:size(M, 2)]), k
end

for f in files
    isfile(f) || (@warn "missing audio $f"; continue)
    x, fs = load_audio(f)
    floor_ = noise_floor(x, fs, sp)
    _, freqs = band_bins(fs, sp)
    dur = length(x) / fs
    t0, t1 = max(0.0, o[:t0]), min(dur, o[:t1])
    B = [r for r in bouts if r.file == f && r.offset_s > t0 && r.onset_s < t1]
    S = [r for r in syls if r.file == f && r.offset_s > t0 && r.onset_s < t1]
    rows = collect(t0:o[:row_s]:t1-1e-9)
    pages = Iterators.partition(rows, o[:rows])
    stem = splitext(basename(f))[1]
    for (pi, page) in enumerate(pages)
        pi > o[:max_pages] && (@info "$stem: $(length(pages) - o[:max_pages]) more page(s) not drawn (--max-pages)"; break)
        fig = Figure(size=(1500, 230 * length(page) + 60))
        Label(fig[0, 1], @sprintf("%s — %d bouts, %d syllables in %.1f–%.1f s", basename(f),
                                  length(B), length(S), t0, t1); fontsize=16, tellwidth=false)
        local hm
        for (ri, r0) in enumerate(page)
            r1 = min(r0 + o[:row_s], t1)
            fr = USVPipeline.time_to_frame(r0, fs, sp):min(USVPipeline.time_to_frame(r1, fs, sp), USVPipeline.nframes(length(x), sp))
            Z = clamp.(10 .* log10.(spec_frames(x, fs, sp, fr) ./ floor_ .+ 1e-12), 0, o[:db_max])
            Zp, k = pool_cols(Z, 2400)
            tt = r0 .+ ((0:size(Zp, 2)-1) .* k .* sp.hop ./ fs)
            top = freqs[end] / 1000
            strip = 0.30 * (top - freqs[1] / 1000)          # annotation strip above the band
            ax = Axis(fig[ri, 1]; ylabel="kHz", xlabel=ri == length(page) ? "time (s)" : "",
                      limits=((r0, r0 + o[:row_s]), (freqs[1] / 1000, top + strip)),
                      yticks=0:20:Int(floor(top)))
            hm = heatmap!(ax, tt, freqs ./ 1000, permutedims(Zp); colormap=:grays,
                          colorrange=(0, o[:db_max]))
            seg = Point2f[]
            for s in S
                (s.offset_s > r0 && s.onset_s < r1) || continue
                push!(seg, Point2f(s.onset_s, top + 0.18strip), Point2f(s.offset_s, top + 0.18strip))
            end
            isempty(seg) || linesegments!(ax, seg; color=:dodgerblue, linewidth=5)
            for b in B
                (b.offset_s > r0 && b.onset_s < r1) || continue
                vlines!(ax, [b.onset_s, b.offset_s]; ymax=1.0, color=(:darkorange, 0.9), linewidth=1.5)
                linesegments!(ax, [Point2f(b.onset_s, top + 0.45strip), Point2f(b.offset_s, top + 0.45strip)];
                              color=:darkorange, linewidth=7)
                text!(ax, max(b.onset_s, r0), top + 0.45strip; text=string(b.bout), align=(:left, :bottom),
                      color=:black, fontsize=13, offset=(2, 4))
            end
        end
        Colorbar(fig[1:length(page), 2], hm; label="dB above noise floor")
        out = joinpath(outdir, @sprintf("%s_p%02d.png", stem, pi))
        save(out, fig)
        @info "wrote $out"
    end
end
