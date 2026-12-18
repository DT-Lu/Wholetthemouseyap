# Visual check of syllables and bouts from a results folder of the pipeline
# (bouts_out from bouts_from_jld.jl / run_bouts.bat, or compare_<A>_vs_<B> from compare_h5.jl).
#
# Interactive (folder selector window):
#   julia --project=. scripts/plot_bouts.jl            (or double-click run_plot.bat)
#   choose the results folder; plots go to <folder>/plots
#
# Command line:
#   julia --project=. scripts/plot_bouts.jl results_dir [plots_dir] [options]
#
# Reads syllables.csv, bouts.csv, files.csv (audio path + channel of each recording) and writes
#   isi_histogram.png   gaps between consecutive syllables (log scale) with the bout threshold,
#                       for recordings whose bouts come from the ISI threshold. Two clear humps
#                       with the line in the valley = the threshold is sensible.
#   <rec>_pNN.png       spectrogram pages (0–125 kHz, limited by Nyquist; dB above the noise floor). In a strip
#                       above the band: syllables as ticks (blue = in a bout, red = outside
#                       every annotated bout), numbered bouts as orange bars (solid = from the
#                       ISI threshold, purple = annotated in X_bouts.jld); bout edges as lines.
#                       Each page = `--rows` rows of `--row-s` seconds. The page title says
#                       where the syllables and bouts came from (annotated / detected).
# Options
#   --files=m01,m03   only recordings whose name contains one of these strings
#   --t0=12 --t1=30   only this time window (s) of each recording
#   --row-s=4         seconds per row          --rows=5   rows per page
#   --max-pages=3     optional page limit per recording (default 0 = all pages)
#   --db-max=30       colour scale top, dB above noise floor

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline, CSV, CairoMakie, Statistics, Printf

function parse_cli(args)
    pos = String[]
    o = Dict{Symbol,Any}(:files => nothing, :t0 => 0.0, :t1 => Inf, :row_s => 4.0, :rows => 5,
                         :max_pages => 0, :db_max => 30.0)
    for a in args
        if startswith(a, "--")
            k, v = split(a[3:end], "="; limit=2)
            k = Symbol(replace(k, "-" => "_"))
            haskey(o, k) || error("unknown option --$k")
            o[k] = k === :files ? String.(split(v, ",")) :
                   k in (:rows, :max_pages) ? parse(Int, v) : parse(Float64, v)
        else
            push!(pos, a)
        end
    end
    o[:row_s] > 0 && isfinite(o[:row_s]) || error("--row-s must be positive and finite")
    o[:rows] > 0 || error("--rows must be positive")
    o[:max_pages] >= 0 || error("--max-pages must be nonnegative (0 = all pages)")
    return pos, o
end

pos, o = parse_cli(ARGS)
if isempty(pos)
    using NativeFileDialog
    println("Choose the results folder (bouts_out or compare_…) in the window that just opened")
    d = pick_folder()
    isempty(d) && (println("Cancelled."); exit(1))
    pos = [d]
end
resdir = pos[1]
outdir = length(pos) >= 2 ? pos[2] : joinpath(resdir, "plots")
for f in ("syllables.csv", "bouts.csv", "files.csv")
    isfile(joinpath(resdir, f)) || error("$resdir has no $f: choose a folder written by run_bouts / run_compare")
end
mkpath(outdir)
readcsv(f) = (p = joinpath(resdir, f); filesize(p) == 0 ? [] : collect(CSV.File(p; stringtype=String)))
syls, bouts, recs = readcsv("syllables.csv"), readcsv("bouts.csv"), readcsv("files.csv")
o[:files] === nothing || filter!(r -> any(p -> occursin(p, r.file), o[:files]), recs)
isempty(recs) && error("no recordings to plot")
num(v) = v === missing ? NaN : Float64(v)
# Older result folders have no file_index. Refuse ambiguous legacy names.
indexed = all(r -> hasproperty(r, :file_index), vcat(recs, syls, bouts))
if !indexed && length(unique(r.file for r in recs)) != length(recs)
    error("ambiguous recording names in legacy CSVs; rerun the pipeline to add file_index")
end
recording_key(r) = indexed ? r.file_index : r.file
name_counts = Dict(n => count(r -> r.file == n, recs) for n in unique(r.file for r in recs))

# ── ISI histogram (recordings with ISI-threshold bouts) ──────────────
isi_recs = [r for r in recs if r.bout_source == "isi"]
if !isempty(isi_recs)
    names = Set(recording_key(r) for r in isi_recs)
    gaps = [num(s.isi_before_ms) / 1000 for s in syls if recording_key(s) in names]
    lg = log10.(filter(g -> !isnan(g) && g > 0, gaps))
    thr = num(first(isi_recs).bout_threshold_s)
    if length(lg) >= 2 && !isnan(thr)
        local fig = Figure(size=(800, 420))
        axh = Axis(fig[1, 1]; xlabel="gap between consecutive syllables", ylabel="count",
                   title=@sprintf("%d gaps from %d recording(s) — bout threshold %.0f ms",
                                  length(lg), length(names), 1000thr),
                   xticks=(log10.([0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]),
                           ["3 ms", "10 ms", "30 ms", "100 ms", "0.3 s", "1 s", "3 s", "10 s"]))
        edges = range(min(minimum(lg), log10(thr)) - 0.05, max(maximum(lg), log10(thr)) + 0.05; length=61)
        within, between = filter(<=(log10(thr)), lg), filter(>(log10(thr)), lg)
        isempty(within) || hist!(axh, within; bins=edges, color=(:steelblue, 0.8), label="within bout")
        isempty(between) || hist!(axh, between; bins=edges, color=(:darkorange, 0.8), label="between bouts")
        vlines!(axh, [log10(thr)]; color=:black, linestyle=:dash, linewidth=2)
        axislegend(axh; position=:rt)
        save(joinpath(outdir, "isi_histogram.png"), fig)
        @info "isi_histogram.png: threshold $(round(1000thr; digits=1)) ms, $(length(lg)) gaps"
    end
end

# ── spectrogram pages ─────────────────────────────────────────────────
sp = SpecParams(fmin=0.0, fmax=125e3)

"""Downsample columns of M to at most `n` by max-pooling (keeps short calls visible)."""
function pool_cols(M, n)
    size(M, 2) <= n && return M, 1
    k = cld(size(M, 2), n)
    return reduce(hcat, [maximum(@view(M[:, i:min(end, i + k - 1)]); dims=2) for i in 1:k:size(M, 2)]), k
end

for rec in recs
    audio = rec.audio === missing ? "" : rec.audio
    if isempty(audio) || !isfile(audio)
        @warn "$(rec.file): audio not found ($(isempty(audio) ? "none in files.csv" : audio)); no spectrogram"
        continue
    end
    x, fs = load_audio(audio; channel=max(1, rec.channel))
    floor_ = noise_floor(x, fs, sp)
    _, freqs = band_bins(fs, sp)
    dur = length(x) / fs
    t0, t1 = max(0.0, o[:t0]), min(dur, o[:t1])
    B = [b for b in bouts if recording_key(b) == recording_key(rec) && b.offset > t0 && b.onset < t1]
    S = [s for s in syls if recording_key(s) == recording_key(rec) && s.offset_s > t0 && s.onset_s < t1]
    bcol = rec.bout_source == "annotated" ? :purple : :darkorange
    rows = collect(t0:o[:row_s]:t1-1e-9)
    pages = collect(Iterators.partition(rows, o[:rows]))
    for (pi, page) in enumerate(pages)
        if o[:max_pages] > 0 && pi > o[:max_pages]
            @info "$(rec.file): $(length(pages) - o[:max_pages]) more page(s) not drawn (--max-pages); omitted time $(first(page))–$(t1) s"
            break
        end
        page_t0, page_t1 = first(page), min(last(page) + o[:row_s], t1)
        page_bouts = count(b -> b.offset > page_t0 && b.onset < page_t1, B)
        page_syllables = count(s -> s.offset_s > page_t0 && s.onset_s < page_t1, S)
        local fig = Figure(size=(1500, 230 * length(page) + 60))
        Label(fig[0, 1], @sprintf("%s (ch %d) — syllables %s, bouts %s — %d bouts, %d syllables in %.1f–%.1f s",
                                  rec.file, rec.channel, rec.syllable_source,
                                  rec.bout_source == "isi" ? "from ISI threshold" : "annotated",
                                  page_bouts, page_syllables, page_t0, page_t1); fontsize=16, tellwidth=false)
        local hm
        for (ri, r0) in enumerate(page)
            r1 = min(r0 + o[:row_s], t1)
            fr = USVPipeline.time_to_frame(r0, fs, sp):min(USVPipeline.time_to_frame(r1, fs, sp),
                                                          USVPipeline.nframes(length(x), sp))
            Z = clamp.(10 .* log10.(spec_frames(x, fs, sp, fr) ./ floor_ .+ 1e-12), 0, o[:db_max])
            Zp, k = pool_cols(Z, 2400)
            tt = r0 .+ ((0:size(Zp, 2)-1) .* k .* sp.hop ./ fs)
            top = min(sp.fmax, fs / 2) / 1000
            strip = 0.30 * (top - freqs[1] / 1000)          # annotation strip above the band
            ax = Axis(fig[ri, 1]; ylabel="kHz", xlabel=ri == length(page) ? "time (s)" : "",
                      limits=((r0, r0 + o[:row_s]), (freqs[1] / 1000, top + strip)),
                      yticks=0:25:125)
            hm = heatmap!(ax, tt, freqs ./ 1000, permutedims(Zp); colormap=:grays,
                          colorrange=(0, o[:db_max]))
            for (sel, col) in ((s -> s.bout != 0, :dodgerblue), (s -> s.bout == 0, :red))
                seg = Point2f[]
                for s in S
                    (sel(s) && s.offset_s > r0 && s.onset_s < r1) || continue
                    push!(seg, Point2f(s.onset_s, top + 0.18strip), Point2f(s.offset_s, top + 0.18strip))
                end
                isempty(seg) || linesegments!(ax, seg; color=col, linewidth=5)
            end
            for b in B
                (b.offset > r0 && b.onset < r1) || continue
                vlines!(ax, [b.onset, b.offset]; ymax=1.0, color=(bcol, 0.9), linewidth=1.5)
                linesegments!(ax, [Point2f(b.onset, top + 0.45strip), Point2f(b.offset, top + 0.45strip)];
                              color=bcol, linewidth=7)
                text!(ax, max(b.onset, r0), top + 0.45strip; text=string(b.bout), align=(:left, :bottom),
                      color=:black, fontsize=13, offset=(2, 4))
            end
        end
        Colorbar(fig[1:length(page), 2], hm; label="dB above noise floor")
        stem = name_counts[rec.file] > 1 ? "$(rec.file)_file$(rec.file_index)" : rec.file
        out = joinpath(outdir, @sprintf("%s_p%02d.png", stem, pi))
        save(out, fig)
        @info "wrote $out"
    end
end
println("Plots written to $outdir")
