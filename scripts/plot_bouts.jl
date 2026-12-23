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
#   syllable_features.png  each syllable feature of compare.csv (and *_adj when the pipeline ran
#                       with --adjust-quality), one box per recording
#                       (median, quartiles; dots = syllables, up to 400 per recording).
#   syllable_scatter.png   duration × mean frequency and mean frequency × level, one dot per
#                       syllable, colour = recording.
#   bout_length.png     each bout feature against the bout's syllable count (log axis), with the
#                       length bands that compare_files compares within (dashed) and each
#                       recording's band medians (0/1 features *_is_wave / *_is_zigzag: the % of
#                       tested bouts per band, as compared); last panel = % of each recording's
#                       bouts per band (number above a bar = bouts).
#   bout_size.png       bout syllable count and duration per recording (compared over all bouts).
#   recording_summary.png  files.csv per recording: syllable and bout rates and counts, the
#                       recording's median frequency and the spread around it (frequency, level),
#                       the share of bouts with a wave / a zigzag, and the bout-length mix (% of
#                       the recording's bouts in each length band: bouts_pct_*).
#   band_deviation.png  per length band and recording: the median each syllable's deviation is
#                       measured from (left, with the recording median dashed) and the
#                       syllables' |deviation| from it (right), frequency and intensity.
#   bout_dynamics.png   the bout dynamics columns of bouts.csv, one dot per bout and one column
#                       per recording (bar = median): frequency on top, intensity below;
#                       spread (*_within_sd), neighbour correlation (+ gradual, 0 random,
#                       − alternating), trend per s, wave p (dashed line = wave_alpha; above each
#                       column: % of the tested bouts with a significant wave, and with a
#                       significant zigzag), and the wave rate in cycles/s of the significant
#                       waves (red dots = sine waves, purple = zigzags).
#   <rec>_seq_pNN.png   one row per bout: syllable mean frequency and level against onset time,
#                       the recording median (dashed), the median of the bout's length band
#                       (dotted green), the fitted trend, and the fitted wave
#                       when its p ≤ wave_alpha; the row title gives the bout's columns.
#                       The y axis is the same for every bout of a recording (per measure), so
#                       bouts can be compared by eye across rows and pages.
#                       wave_alpha is read from files.csv: the value the pipeline used for the
#                       trend column (PipelineParams(wave_alpha=…), default 0.05), so the drawn
#                       line and the trend column always agree.
#                       Needs no audio.
# Options
#   --files=m01,m03   only recordings whose name contains one of these strings
#   --t0=12 --t1=30   only this time window (s) of each recording
#   --row-s=4         seconds per row          --rows=5   rows per page
#   --max-pages=3     optional page limit per recording (default 0 = all pages)
#   --db-max=30       colour scale top, dB above noise floor
#   --seq-rows=6      bouts per sequence page

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline, CSV, CairoMakie, Statistics, Printf, Random
# larger text everywhere: these figures are read on screen and in slides
set_theme!(Theme(fontsize=17, Axis=(titlesize=16, titlefont=:bold, xlabelsize=16, ylabelsize=16,
                                    xticklabelsize=14, yticklabelsize=14),
                 Legend=(labelsize=15, framevisible=false)))

function parse_cli(args)
    pos = String[]
    o = Dict{Symbol,Any}(:files => nothing, :t0 => 0.0, :t1 => Inf, :row_s => 4.0, :rows => 5,
                         :max_pages => 0, :db_max => 30.0, :seq_rows => 6)
    usage = "options: " * join(("--" * replace(String(k), "_" => "-") * "=…" for k in sort(collect(keys(o)))), " ")
    for a in args
        if startswith(a, "--")
            kv = split(a[3:end], "="; limit=2)
            k = Symbol(replace(kv[1], "-" => "_"))
            k === :wave_alpha && error("--wave-alpha is gone: the plot uses the wave_alpha in files.csv, " *
                                       "the value that set the trend column (PipelineParams(wave_alpha=…))")
            haskey(o, k) || error("unknown option $a\n$usage")
            (length(kv) == 2 && !isempty(kv[2])) ||
                error("$a needs a value, e.g. --$(kv[1])=$(k === :files ? "m01,m03" : o[k] isa Int ? 3 : 1.5)")
            v = kv[2]
            if k === :files
                o[k] = String.(split(v, ","))
            else
                T = k in (:rows, :max_pages, :seq_rows) ? Int : Float64
                x = tryparse(T, v)
                x === nothing && error("$a: '$v' is not $(T === Int ? "a whole number" : "a number")")
                o[k] = x
            end
        else
            push!(pos, a)
        end
    end
    o[:row_s] > 0 && isfinite(o[:row_s]) || error("--row-s must be positive and finite")
    o[:rows] > 0 || error("--rows must be positive")
    o[:max_pages] >= 0 || error("--max-pages must be nonnegative (0 = all pages)")
    o[:seq_rows] > 0 || error("--seq-rows must be positive")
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
# the wave significance level the pipeline used for the trend column (older folders: 0.05)
alphas = unique(Float64(r.wave_alpha) for r in recs if hasproperty(r, :wave_alpha) && r.wave_alpha !== missing)
length(alphas) > 1 && error("files.csv mixes wave_alpha values $(alphas): rerun the pipeline")
o[:wave_alpha] = isempty(alphas) ? 0.05 : only(alphas)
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

stem_of(rec) = name_counts[rec.file] > 1 ? "$(rec.file)_file$(rec.file_index)" : rec.file

# ── bout dynamics (columns of bouts.csv) ─────────────────────────────
# (variable prefix, unit in the column name, axis unit, syllable column, recording-median column)
const DYN = (("f", "khz", "kHz", :f_mean_khz, :f_rec_median_khz, "frequency"),
             ("level", "db", "dB", :snr_db, :level_rec_median_db, "intensity"))
col(r, c) = hasproperty(r, c) ? num(getproperty(r, c)) : NaN
recbouts = [[b for b in bouts if recording_key(b) == recording_key(rec) &&
             b.offset > o[:t0] && b.onset < o[:t1]] for rec in recs]
has_dyn = !isempty(bouts) && hasproperty(first(bouts), :f_within_sd_khz)
has_dyn || @warn "bouts.csv has no dynamics columns (f_within_sd_khz, …): rerun the pipeline; no dynamics plots"

# ── syllable features ────────────────────────────────────────────────
# distinct colours: Wong's 7 (colour-blind safe) up to 7 recordings, tab20 beyond
const TAB20 = Makie.to_colormap(:tab20)
# with batches (compare_batches folders): each batch its own hue, recordings as shades of it,
# so the batch difference shows at a glance and the legend still names each recording
const BATCH_COL = hasproperty(first(recs), :batch) && length(unique(string(r.batch) for r in recs)) >= 2
const BATCHES = BATCH_COL ? unique(string(r.batch) for r in recs) : String[]
const BATCH_MAPS = (:Blues, :Oranges, :Greens, :Purples)
function reccolor(i)
    if BATCH_COL && length(BATCHES) <= 4
        b = string(recs[i].batch)
        members = findall(r -> string(r.batch) == b, recs)
        k = findfirst(==(i), members)
        t = length(members) == 1 ? 0.75 : 0.45 + 0.5 * (k - 1) / (length(members) - 1)
        return cgrad(BATCH_MAPS[findfirst(==(b), BATCHES)])[t]
    end
    return length(recs) <= 7 ? Makie.wong_colors()[i] : TAB20[mod1(i, 20)]
end
labels = [stem_of(r) for r in recs]
"""Recording names live only here: a colour legend under the panels (no names on the axes)."""
function rec_legend!(pos)
    Legend(pos, [PolyElement(color=reccolor(i)) for i in eachindex(recs)], labels;
           orientation=:horizontal, nbanks=cld(length(recs), 6), tellheight=true, tellwidth=false)
end
"""Axis without x tick labels: recordings are told apart by colour (see the legend)."""
noxlabels!(ax) = (ax.xticksvisible = false; ax.xticklabelsvisible = false; ax)
recsyls = [[s for s in syls if recording_key(s) == recording_key(rec) &&
            s.offset_s > o[:t0] && s.onset_s < o[:t1]] for rec in recs]

"""Value of column `c` per recording, finite values only."""
values_by_rec(groups, c) = [filter(isfinite, [col(r, c) for r in g]) for g in groups]

"""
One panel per column: box (median, quartiles, whiskers 1.5 IQR) per recording, with up to
`max_dots` of its values as dots. `units` maps a column to its axis label.
"""
function plot_distributions(file, groups, columns, title; ncol=4, max_dots=400, units=Dict())
    cols = [c for c in columns if any(!isempty, values_by_rec(groups, c))]
    isempty(cols) && return false
    nrow = cld(length(cols), ncol)
    fig = Figure(size=(min(2600, max(1300, ncol * (110 + 45length(groups)))), 330nrow + 160))
    Label(fig[0, 1:min(ncol, length(cols))], title; fontsize=16, tellwidth=false)
    rng = Xoshiro(1)
    for (i, c) in enumerate(cols)
        ax = noxlabels!(Axis(fig[cld(i, ncol), mod1(i, ncol)]; title=string(c), ylabel=get(units, c, "")))
        for (ri, v) in enumerate(values_by_rec(groups, c))
            isempty(v) && continue
            boxplot!(ax, fill(ri, length(v)), v; color=(reccolor(ri), 0.35), show_outliers=false,
                     width=0.6, whiskerwidth=0.4)
            d = length(v) > max_dots ? v[randperm(rng, length(v))[1:max_dots]] : v
            scatter!(ax, ri .+ 0.5 .* (rand(rng, length(d)) .- 0.5), d; color=(reccolor(ri), 0.45),
                     markersize=5)
        end
        xlims!(ax, 0.4, length(groups) + 0.6)
    end
    rec_legend!(fig[nrow+1, 1:min(ncol, length(cols))])
    save(joinpath(outdir, file), fig)
    @info "wrote $file"
    return true
end

if !isempty(syls)
    # the compared features, plus the quality-adjusted ones when the pipeline wrote them (--adjust-quality)
    sylcols = [c for c in (USVPipeline.COMPARE_SYLLABLE_FEATURES..., :f_abs_dev_band_pct, :level_abs_dev_band_db,
                           USVPipeline.ADJUSTED_QUALITY...)
               if hasproperty(first(syls), c)]
    unit_of(c) = (s = replace(string(c), r"_adj$" => ""); endswith(s, "_per_s") ? "kHz/s" : endswith(s, "_khz") ? "kHz" :
                  endswith(s, "_ms") ? "ms" : endswith(s, "_db") ? "dB" : endswith(s, "_pct") ? "%" : "")
    sylunits = Dict(c => unit_of(c) for c in sylcols)
    plot_distributions("syllable_features.png", recsyls, sylcols,
                       "Syllable features per recording — box = median and quartiles, dots = syllables " *
                       "(up to 400 per recording)"; units=sylunits) ||
        @warn "syllables.csv has no feature columns (no audio?): no syllable feature plot"
    # An annotated syllable can retain timing while failing acoustic QC.
    # A scatter panel and its legend need at least one finite pair in view.
    pairs = [(x, y) for (x, y) in ((:duration_ms, :f_mean_khz), (:f_mean_khz, :snr_db))
             if any(g -> any(s -> isfinite(col(s, x)) && isfinite(col(s, y)), g), recsyls)]
    if !isempty(pairs)
        local fig = Figure(size=(650length(pairs) + 100, 720))
        Label(fig[0, 1:length(pairs)], "Syllables — one dot per syllable, colour = recording"; fontsize=16, tellwidth=false)
        for (pi_, (x, y)) in enumerate(pairs)
            ax = Axis(fig[1, pi_]; xlabel="$x ($(unit_of(x)))", ylabel="$y ($(unit_of(y)))")
            for (ri, g) in enumerate(recsyls)
                xs, ys = [col(s, x) for s in g], [col(s, y) for s in g]
                k = isfinite.(xs) .& isfinite.(ys)
                any(k) && scatter!(ax, xs[k], ys[k]; color=(reccolor(ri), 0.5), markersize=6)
            end
        end
        rec_legend!(fig[2, 1:length(pairs)])
        save(joinpath(outdir, "syllable_scatter.png"), fig)
        @info "wrote syllable_scatter.png"
    end
end

# ── bout features against bout length (what the length-matched comparison compares) ──
if !isempty(bouts) && hasproperty(first(bouts), :n_syllables)
    edges = collect(USVPipeline.BOUT_LENGTH_BINS)
    bcols = [c for c in USVPipeline.COMPARE_BOUT_FEATURES
             if !(c in USVPipeline.LENGTH_FEATURES) && hasproperty(first(bouts), c)]
    ncol = 4
    nrow = cld(length(bcols) + 1, ncol)
    local fig = Figure(size=(1700, 320nrow + 150))
    Label(fig[0, 1:ncol], "Bout features against bout length — dashed = length bands compared in " *
          "compare.csv, line = band median per recording\n0/1 features (*_is_wave, *_is_zigzag): % of tested bouts per band" *
          (length(recs) <= 6 ? " (number = tested bouts)" : "");
          fontsize=16, tellwidth=false)
    lens = [[col(b, :n_syllables) for b in B] for B in recbouts]
    xt = [e for e in edges if e <= max(2, maximum(vcat(0, filter(isfinite, reduce(vcat, lens; init=Float64[])))))]
    for (i, c) in enumerate(bcols)
        ax = Axis(fig[cld(i, ncol), mod1(i, ncol)]; title=string(c), titlesize=13, xscale=log2,
                  xticks=(Float64.(xt), string.(xt)), xlabel=i > length(bcols) - ncol ? "syllables in bout" : "")
        vlines!(ax, Float64[e for e in edges[2:end]]; color=:gray70, linestyle=:dash)
        prop = c in USVPipeline.PROPORTION_FEATURES
        prop && (ax.title = "$c: % of tested bouts"; ax.ylabel = "%"; ylims!(ax, -3, 103))
        for (ri, B) in enumerate(recbouts)
            n, v = lens[ri], [col(b, c) for b in B]
            k = isfinite.(n) .& isfinite.(v) .& (n .>= 1)
            any(k) || continue
            if prop
                # 0/1 per bout: a band median could only be 0 or 1. Plot each band's % (what
                # the comparison compares), with the number of tested bouts.
                bk = length_bin.(n[k], Ref(edges))
                xs, ys = Float64[], Float64[]
                for band in sort(unique(bk))
                    band == 0 && continue
                    lo = Float64(edges[band]); hi = band == length(edges) ? 2lo : Float64(edges[band+1])
                    vb = v[k][bk .== band]
                    push!(xs, sqrt(lo * hi)); push!(ys, 100mean(vb))
                    length(recs) <= 6 && text!(ax, sqrt(lo * hi), 100mean(vb); text=string(length(vb)), fontsize=11,
                                               color=reccolor(ri), offset=(4, 4))
                end
                scatterlines!(ax, xs, ys; color=reccolor(ri), markersize=8, linewidth=2)
                continue
            end
            jit = n[k] .* 2 .^ (0.15 .* (((1:count(k)) .* 0.618034) .% 1 .- 0.5))
            scatter!(ax, jit, v[k]; color=(reccolor(ri), 0.5), markersize=6)
            bk = length_bin.(n[k], Ref(edges))
            for band in unique(bk)
                band == 0 && continue
                lo = Float64(edges[band]); hi = band == length(edges) ? 2lo : Float64(edges[band+1])
                lines!(ax, [lo, hi], fill(median(v[k][bk .== band]), 2); color=reccolor(ri), linewidth=3)
            end
        end
    end
    # last panel: how many bouts each recording has per band (the comparison's n)
    # as % of each recording's bouts (raw counts grow with recording length); number = bouts
    axn = Axis(fig[cld(length(bcols) + 1, ncol), mod1(length(bcols) + 1, ncol)]; title="bouts per band (% of recording)", xticks=(1:length(edges), [length_bin_label(k, edges) for k in 1:length(edges)]),
              xlabel="syllables in bout", ylabel="% of bouts")
    w = 0.8 / length(recs)
    for (ri, n) in enumerate(lens)
        nf = filter(isfinite, n)
        cnt = [count(==(k), length_bin.(nf, Ref(edges))) for k in 1:length(edges)]
        pct = isempty(nf) ? zeros(length(edges)) : 100 .* cnt ./ length(nf)
        xs = (1:length(edges)) .+ (ri - (length(recs) + 1) / 2) * w
        barplot!(axn, xs, pct; width=w, color=reccolor(ri))
        # counts above the bars only while they fit
        length(recs) <= 6 && text!(axn, xs[cnt .> 0], pct[cnt .> 0]; text=string.(cnt[cnt .> 0]), fontsize=11,
                                   align=(:center, :bottom))
    end
    rec_legend!(fig[nrow+1, 1:ncol])
    save(joinpath(outdir, "bout_length.png"), fig)
    @info "wrote bout_length.png"
end

# ── bout size: compared over all bouts (not within length bands), so drawn as distributions ──
if !isempty(bouts)
    plot_distributions("bout_size.png", recbouts, [c for c in USVPipeline.LENGTH_FEATURES if hasproperty(first(bouts), c)],
                       "Bout size per recording — compared over all bouts (not within length bands); " *
                       "box = median and quartiles, dots = bouts"; ncol=2,
                       units=Dict(:n_syllables => "syllables", :duration_s => "s"))
end

# ── recording-level values (files.csv): one bar per recording ─────────
let RC = ((:syllables_per_min, "syllables / min"), (:bouts_per_min, "bouts / min"), (:n_syllables, "syllables"),
          (:n_bouts, "bouts"), (:f_rec_median_khz, "kHz"), (:f_dev_mad_khz, "kHz"), (:level_dev_mad_db, "dB"),
          (:f_wave_bouts_pct, "% of tested bouts"), (:f_zigzag_bouts_pct, "% of tested bouts"),
          (:level_wave_bouts_pct, "% of tested bouts"), (:level_zigzag_bouts_pct, "% of tested bouts"))
    cols = [(c, u) for (c, u) in RC if any(r -> isfinite(col(r, c)), recs)]
    if !isempty(cols)
        ncol = 4
        shares = [c for c in USVPipeline.BOUT_SHARE_FEATURES if any(r -> col(r, c) > 0, recs)]
        npanel = length(cols) + !isempty(shares)
        local fig = Figure(size=(min(2400, max(1600, ncol * (140 + 30length(recs)))), 360cld(npanel, ncol) + 200))
        Label(fig[0, 1:min(ncol, npanel)], "Recording-level values (files.csv) — one bar per recording\n" *
              "wave shares pooled over bout lengths (within bands: bout_length.png); bout-length mix = % of the recording's bouts per band";
              fontsize=18, tellwidth=false)
        for (i, (c, u)) in enumerate(cols)
            ax = noxlabels!(Axis(fig[cld(i, ncol), mod1(i, ncol)]; title=string(c), ylabel=u))
            v = [col(r, c) for r in recs]
            k = findall(isfinite, v)
            barplot!(ax, k, v[k]; color=[reccolor(ri) for ri in k])
            length(recs) <= 10 && text!(ax, k, v[k]; text=[abs(x) >= 100 ? @sprintf("%.0f", x) : @sprintf("%.3g", x) for x in v[k]],
                                        align=(:center, :bottom), fontsize=12, offset=(0, 2))
            lo, hi = min(0.0, minimum(v[k])), max(0.0, maximum(v[k]))
            hi - lo > 0 ? ylims!(ax, 1.1lo, 1.15hi) : ylims!(ax, 0, 1)      # all zero: a plain 0–1 axis
            xlims!(ax, 0.4, length(recs) + 0.6)
        end
        if !isempty(shares)
            # grouped bars: one group per bout-length band, one bar per recording
            ax = Axis(fig[cld(npanel, ncol), mod1(npanel, ncol):ncol]; title="bout-length mix",
                      ylabel="% of bouts", xlabel="syllables in bout",
                      xticks=(1:length(shares), [replace(replace(string(c), "bouts_pct_" => ""), "_" => "–", "plus" => "+") for c in shares]))
            w = 0.8 / length(recs)
            for (ri, r) in enumerate(recs)
                v = [col(r, c) for c in shares]
                ok = isfinite.(v)
                barplot!(ax, findall(ok) .+ (ri - (length(recs) + 1) / 2) * w, v[ok]; width=w, color=reccolor(ri))
            end
            ylims!(ax, 0, nothing)
        end
        rec_legend!(fig[cld(npanel, ncol)+1, 1:min(ncol, npanel)])
        save(joinpath(outdir, "recording_summary.png"), fig)
        @info "wrote recording_summary.png"
    end
end

# ── deviation from the bout-length band median (syllables.csv *_band_* columns) ──
if !isempty(syls) && hasproperty(first(syls), :f_band_median_khz) && !isempty(bouts)
    edges = collect(USVPipeline.BOUT_LENGTH_BINS)
    nsyl = Dict((recording_key(b), b.bout) => col(b, :n_syllables) for b in bouts)
    sband(s) = s.bout == 0 ? 0 : length_bin(get(nsyl, (recording_key(s), s.bout), NaN), edges)
    used = sort(unique(filter(>(0), [sband(s) for g in recsyls for s in g
                                     if isfinite(col(s, :f_band_median_khz)) || isfinite(col(s, :level_band_median_db))])))
    if !isempty(used)
        local fig = Figure(size=(max(1400, 280 * length(used) + 600), 900))
        Label(fig[0, 1:2], "Syllables against the median of their bout-length band — left: the band " *
              "medians (the references); right: each syllable's distance from it"; fontsize=16, tellwidth=false)
        xt = (1:length(used), [length_bin_label(k, edges) for k in used])
        w = 0.8 / length(recs)
        for (row, (ref, dev, rc, U, what)) in enumerate(((:f_band_median_khz, :f_abs_dev_band_pct, :f_rec_median_khz, "kHz", "frequency"),
                                                       (:level_band_median_db, :level_abs_dev_band_db, :level_rec_median_db, "dB", "intensity")))
            axr = Axis(fig[row, 1]; title="$what: band median (dashed = recording median)", ylabel=U,
                       xticks=xt, xlabel=row == 2 ? "syllables in bout" : "")
            axd = Axis(fig[row, 2]; title="$what: |deviation from band median|",
                       ylabel=U == "kHz" ? "% of band median" : "dB", xticks=xt, xlabel=row == 2 ? "syllables in bout" : "")
            for (ri, g) in enumerate(recsyls)
                x0 = ri - (length(recs) + 1) / 2
                refs = [(xi, first(filter(isfinite, [col(s, ref) for s in g if sband(s) == k]))) for (xi, k) in enumerate(used)
                        if any(s -> sband(s) == k && isfinite(col(s, ref)), g)]
                if !isempty(refs)
                    scatterlines!(axr, first.(refs) .+ x0 * w, last.(refs); color=reccolor(ri), markersize=10)
                end
                m = col(recs[ri], rc)
                isfinite(m) && hlines!(axr, [m]; color=(reccolor(ri), 0.6), linestyle=:dash)
                xs, ys = Float64[], Float64[]
                for (xi, k) in enumerate(used), s in g
                    v = col(s, dev)
                    sband(s) == k && isfinite(v) && (push!(xs, xi + x0 * w); push!(ys, v))
                end
                isempty(ys) || boxplot!(axd, xs, ys; width=w * 0.9, color=(reccolor(ri), 0.5), show_outliers=false)
            end
        end
        rec_legend!(fig[3, 1:2])
        save(joinpath(outdir, "band_deviation.png"), fig)
        @info "wrote band_deviation.png"
    end
end

"""1 / 0 / NaN: the bout's wave is significant / not / untested (older folders: from wave_p)."""
function wave_flag(b, p)
    v = col(b, Symbol(p, "_is_wave"))
    isfinite(v) && return v
    hasproperty(b, Symbol(p, "_is_wave")) && return NaN
    wp = col(b, Symbol(p, "_wave_p"))
    return isfinite(wp) ? Float64(wp <= o[:wave_alpha]) : NaN
end

"""1 / 0 / NaN: the bout's wave is a significant zigzag / not / untested (older folders: NaN)."""
zigzag_flag(b, p) = col(b, Symbol(p, "_is_zigzag"))

"""Period (s) of a bout's significant wave; NaN if none (older folders: *_wave_period_s)."""
function wave_period(b, p)
    hz = col(b, Symbol(p, "_wave_hz"))
    isfinite(hz) && return 1 / hz
    return wave_flag(b, p) == 1 ? col(b, Symbol(p, "_wave_period_s")) : NaN
end

if has_dyn
    panels = ((p, u) -> ("$(p)_within_sd_$u", "spread SD"),
              (p, u) -> ("$(p)_neighbour_corr", "neighbour corr"),
              (p, u) -> ("$(p)_trend_$(u)_per_s", "trend / s"),
              (p, u) -> ("$(p)_wave_p", "wave p"),
              (p, u) -> ("$(p)_wave_hz", "wave rate (sig.)"))
    labels = [stem_of(r) for r in recs]
    local fig = Figure(size=(min(2600, max(1900, 5 * 40 * length(recs) + 400)), 950))
    Label(fig[0, 1:5], "Bout dynamics — one dot per bout (colour = recording), bar = median; " *
          "ring on wave panels: red = sine wave, purple = zigzag (p ≤ $(o[:wave_alpha]))" *
          (length(recs) <= 8 ? ";\nnumbers above the wave p columns: % of tested bouts with a wave (red) / a zigzag (purple)" : "");
          fontsize=17, tellwidth=false)
    for (row, (p, u, U, _, _, what)) in enumerate(DYN), (c, pan) in enumerate(panels)
        name, title = pan(p, u)
        unit = endswith(name, "_corr") || endswith(name, "_p") ? "" : endswith(name, "_per_s") ? " ($U/s)" :
               endswith(name, "_hz") ? " (cycles/s)" : " ($U)"
        ax = noxlabels!(Axis(fig[row, c]; title="$what: $title$unit", titlesize=15))
        nnan = 0
        for (ri, B) in enumerate(recbouts)
            v = [col(b, Symbol(name)) for b in B]
            fin = isfinite.(v)
            ok = v[fin]
            nnan += length(v) - length(ok)
            isempty(ok) && continue
            jit = 0.25 .* (((1:length(ok)) .* 0.618034) .% 1 .- 0.5)   # deterministic jitter
            # wave p and wave rate: red = significant sine wave, purple = significant zigzag
            kind = endswith(name, "_p") || endswith(name, "_hz") ?
                   [zigzag_flag(b, p) == 1 ? :zigzag : wave_flag(b, p) == 1 ? :sine : :none for b in B[fin]] :
                   fill(:none, length(ok))
            scatter!(ax, ri .+ jit, ok; color=(reccolor(ri), 0.8), markersize=9,
                     strokecolor=[k === :zigzag ? :purple : k === :sine ? :firebrick : :transparent for k in kind],
                     strokewidth=[k === :none ? 0.0 : 2.5 for k in kind])
            linesegments!(ax, [Point2f(ri - 0.3, median(ok)), Point2f(ri + 0.3, median(ok))];
                          color=:black, linewidth=2.5)
        end
        endswith(name, "_corr") && (hlines!(ax, [0.0]; color=:gray60); ylims!(ax, -1.05, 1.05))
        endswith(name, "_per_s") && hlines!(ax, [0.0]; color=:gray60)
        if endswith(name, "_hz")                       # from 0: small rate differences stay small
            hz = filter(isfinite, [col(b, Symbol(name)) for B in recbouts for b in B])
            isempty(hz) || ylims!(ax, 0, 1.15maximum(hz))
        end
        if endswith(name, "_p")
            hlines!(ax, [o[:wave_alpha]]; color=:red, linestyle=:dash)
            ylims!(ax, -0.02, 1.17)
            # share of bouts with a wave (red) / a zigzag (purple) above each column; with many
            # recordings the numbers would collide: recording_summary.png has them all
            for (ri, B) in enumerate(recbouts)
                length(recs) <= 8 || break
                local w = filter(isfinite, [wave_flag(b, p) for b in B])
                isempty(w) && continue
                local z = filter(isfinite, [zigzag_flag(b, p) for b in B])
                text!(ax, ri, 1.15; text=@sprintf("%.0f%%", 100mean(w)), align=(:center, :top), fontsize=13,
                      color=:firebrick, font=:bold)
                isempty(z) || text!(ax, ri, 1.07; text=@sprintf("%.0f%%", 100mean(z)), align=(:center, :top),
                                    fontsize=13, color=:purple, font=:bold)
            end

        end
        xlims!(ax, 0.4, length(recs) + 0.6)
        nnan > 0 && text!(ax, 0.98, 0.98; text="$nnan NaN", space=:relative, align=(:right, :top),
                          fontsize=11, color=:gray40)
    end
    rec_legend!(fig[3, 1:5])
    save(joinpath(outdir, "bout_dynamics.png"), fig)
    @info "wrote bout_dynamics.png"
end

"""
Trend (+ wave when `period` is finite) refitted on (t, y), as `sequence_features` fits it.
A zigzag (`pos` = each value's position in the bout, for the ±1 alternation) is drawn
through the syllables: line + amplitude × (−1)^position.
"""
function dyn_curve(t, y, period; zigzag::Bool=false, pos=eachindex(t))
    xc = t .- first(t)
    if zigzag && isfinite(period)
        alt = Float64.((-1) .^ pos)
        c = hcat(ones(length(t)), xc, alt) \ y
        return t, c[1] .+ c[2] .* xc .+ c[3] .* alt
    end
    X = isfinite(period) ? hcat(ones(length(t)), xc, sinpi.(2xc ./ period), cospi.(2xc ./ period)) :
        hcat(ones(length(t)), xc)
    c = X \ y
    tt = range(first(t), last(t); length=200)
    z = tt .- first(t)
    yy = c[1] .+ c[2] .* z
    isfinite(period) && (yy = yy .+ c[3] .* sinpi.(2z ./ period) .+ c[4] .* cospi.(2z ./ period))
    return tt, yy
end

fmt(x; d=2) = isfinite(x) ? string(round(x; digits=d)) : "–"

if has_dyn
    for (rec, B) in zip(recs, recbouts)
        S = [s for s in syls if recording_key(s) == recording_key(rec) && s.bout != 0]
        isempty(B) && continue
        pages = collect(Iterators.partition(sort(B; by=b -> b.onset), o[:seq_rows]))
        # one y range per measure for every bout of this recording (all rows and pages)
        inb = Set(b.bout for b in B)
        ylim = map(DYN) do (p, u, U, sc, rc, what)
            v = [col(s, sc) for s in S if s.bout in inb]
            v = filter(x -> isfinite(x) && (p != "f" || x > 0), v)
            m = col(rec, rc)
            isfinite(m) && push!(v, m)
            isempty(v) && return nothing
            lo, hi = extrema(v)
            pad = max(0.05 * (hi - lo), 0.5)
            (lo - pad, hi + pad)
        end
        for (pi, page) in enumerate(pages)
            if o[:max_pages] > 0 && pi > o[:max_pages]
                @info "$(rec.file): $(length(pages) - o[:max_pages]) more sequence page(s) not drawn (--max-pages)"
                break
            end
            local fig = Figure(size=(1500, 260 * length(page) + 60))
            Label(fig[0, 1:2], "$(rec.file) — syllable sequences per bout (dashed = recording median, dotted green = median " *
                  "of its bout-length band, " *
                  "line = trend, red = wave or zigzag with p ≤ $(o[:wave_alpha]))"; fontsize=16, tellwidth=false)
            for (ri, b) in enumerate(page), (ci, (p, u, U, sc, rc, what)) in enumerate(DYN)
                ss = sort([s for s in S if s.bout == b.bout]; by=s -> s.onset_s)
                t = [num(s.onset_s) for s in ss]
                y = [col(s, sc) for s in ss]
                keep = [isfinite(y[i]) && (p != "f" || y[i] > 0) for i in eachindex(y)]
                order = findall(keep)                # position in the bout, for a zigzag's sign
                t, y = t[keep], y[keep]
                g(n) = col(b, Symbol(n))
                wp = g("$(p)_wave_p")
                per = wave_period(b, p)
                wave = isfinite(per)
                zig = wave && hasproperty(b, Symbol(p, "_wave_shape")) &&
                      string(coalesce(getproperty(b, Symbol(p, "_wave_shape")), "")) == "zigzag"
                ttl = @sprintf("bout %d, %s: SD %s %s · neighbour r %s · trend %s %s/s · wave p %s%s",
                               b.bout, what, fmt(g("$(p)_within_sd_$u")), U, fmt(g("$(p)_neighbour_corr")),
                               fmt(g("$(p)_trend_$(u)_per_s")), U, fmt(wp; d=3),
                               wave ? @sprintf(" (%s%s %s, %s cycles/s)", zig ? "zigzag, " : "",
                                               fmt(g("$(p)_wave_amp_$u")), U, fmt(1 / per)) : "")
                ax = Axis(fig[ri, ci]; title=ttl, titlesize=12, titlealign=:left, ylabel=U,
                          xlabel=ri == length(page) ? "onset (s)" : "")
                ylim[ci] === nothing || ylims!(ax, ylim[ci]...)
                m = col(rec, rc)
                isfinite(m) && hlines!(ax, [m]; color=:gray50, linestyle=:dash)
                bm = isempty(ss) ? NaN : col(first(ss), Symbol(p == "f" ? "f_band_median_khz" : "level_band_median_db"))
                isfinite(bm) && hlines!(ax, [bm]; color=:seagreen, linestyle=:dot, linewidth=2)
                isempty(t) && continue
                scatterlines!(ax, t, y; color=ci == 1 ? :steelblue : :darkorange, markersize=8, linewidth=1)
                if length(t) >= 3 && all(>(0), diff(t))
                    tt, yy = dyn_curve(t, y, per; zigzag=zig, pos=order)
                    lines!(ax, tt, yy; color=wave ? :firebrick : :black, linewidth=2)
                end
            end
            out = joinpath(outdir, @sprintf("%s_seq_p%02d.png", stem_of(rec), pi))
            save(out, fig)
            @info "wrote $out"
        end
    end
end

# ── cartography: where the syllables / bouts lie, with real examples of each type ──
# Each syllable (bout) is a point in a 2-D map of all its compared features: z-scored over all
# syllables (bouts: within their length band, as compared), PCA. k-means on the first PCs gives
# 5 types; for each type and each batch (or recording, without batches) the real call nearest
# the type's centre is shown as a spectrogram, with the share of that batch's calls of that type.
# Descriptive: calls of one animal are not independent (the animal-level joint test is
# batch_multivariate.csv from compare_batches).
const N_TYPES = 5
batch_col = hasproperty(first(recs), :batch) && length(unique(string(r.batch) for r in recs)) >= 2
group_of = Dict(recording_key(r) => (batch_col ? string(r.batch) : stem_of(r)) for r in recs)
cgroups = unique(group_of[recording_key(r)] for r in recs)
gcolor(g) = batch_col ? (length(cgroups) == 2 ? (g == cgroups[1] ? :steelblue : :darkorange) :
                         Makie.wong_colors()[mod1(findfirst(==(g), cgroups), 7)]) :
            reccolor(findfirst(r -> stem_of(r) == g, recs))

"""Robust z-scores (median / MAD, clamped at ±5) per feature, within `band`; columns covered
by < 50 % of rows and rows with < 50 % of the features dropped; missing → 0."""
function zprofile(rows, feats; band=r -> 1)
    X = [col(r, f) for r in rows, f in feats]
    Z = fill(NaN, size(X))
    bands = band.(rows)
    for j in eachindex(feats), b in unique(bands)
        ii = findall(==(b), bands)
        v = X[ii, j]; ok = isfinite.(v)
        count(ok) >= 5 || continue
        m = median(v[ok]); sd = 1.4826 * median(abs.(v[ok] .- m))
        sd > 0 || (sd = std(v[ok]))
        sd > 0 || continue
        Z[ii[ok], j] = clamp.((v[ok] .- m) ./ sd, -5, 5)
    end
    fj = findall(>=(0.5), vec(mean(isfinite.(Z); dims=1)))
    Z = Z[:, fj]
    keep = findall(vec(mean(isfinite.(Z); dims=2)) .>= 0.5)
    Z = Z[keep, :]
    Z[.!isfinite.(Z)] .= 0.0
    return keep, Z, collect(feats[fj])
end

"""k-means++ (fixed seed): cluster index per row and the centres."""
function kmeans_pp(X, k; seed=1, iters=100)
    rng = Xoshiro(seed); n = size(X, 1); k = min(k, n)
    C = reshape(X[rand(rng, 1:n), :], 1, :)
    while size(C, 1) < k
        d2 = [minimum(sum(abs2, X[i, :] .- C[c, :]) for c in 1:size(C, 1)) for i in 1:n]
        sum(d2) > 0 || break
        r = rand(rng) * sum(d2); i = findfirst(>=(r), cumsum(d2))
        C = vcat(C, X[i:i, :])
    end
    lab = zeros(Int, n)
    for _ in 1:iters
        new = [argmin([sum(abs2, X[i, :] .- C[c, :]) for c in 1:size(C, 1)]) for i in 1:n]
        new == lab && break
        lab = new
        for c in 1:size(C, 1)
            any(==(c), lab) && (C[c, :] = vec(mean(X[lab .== c, :]; dims=1)))
        end
    end
    return lab, C
end

const CARTO_AUDIO = Dict{Any,Any}()
const csp = FeatureParams().spec
function carto_audio(rec)
    get!(CARTO_AUDIO, recording_key(rec)) do
        a = rec.audio === missing ? "" : string(rec.audio)
        (isempty(a) || !isfile(a)) && return nothing
        x, fs = load_audio(a; channel=max(1, rec.channel))
        x = Float64.(x)
        (x, Float64(fs), reshape(noise_floor(x, fs, csp), :, 1))
    end
end
recof = Dict(recording_key(r) => r for r in recs)

"""dB-above-floor spectrogram of t0 … t0 + T s (zeros outside the recording)."""
function carto_spec(x, fs, fl, t0, T)
    n0 = round(Int, t0 * fs); n = round(Int, T * fs)
    seg = [1 <= n0 + i - csp.nfft ÷ 2 <= length(x) ? x[n0+i-csp.nfft÷2] : 0.0 for i in 1:n+csp.nfft]
    S = spec_frames(seg, fs, csp, 1:USVPipeline.nframes(length(seg), csp))
    return clamp.(10 .* log10.(S ./ fl .+ 1e-12), 0, o[:db_max])
end

function draw_cartography(file, rows, feats, what; band=r -> 1, onset, offset)
    length(rows) >= 2N_TYPES || return
    keep, Z, F = zprofile(rows, feats; band)
    (length(keep) >= 2N_TYPES && length(F) >= 2) || return
    R = rows[keep]
    coords, load, ex = latent_map(Z; k=min(5, length(F)))
    lab, C = kmeans_pp(coords, N_TYPES; seed=1)
    K = size(C, 1)
    order_ = sortperm([count(==(c), lab) for c in 1:K]; rev=true)          # biggest type first
    grp = [group_of[recording_key(r)] for r in R]
    G = length(cgroups) <= 4 ? cgroups : ["all"]                            # example columns
    ingroup(i, g) = g == "all" || grp[i] == g
    # the real call of each group nearest each type's centre
    ex_idx = [begin
                  cand = findall(i -> ingroup(i, g) && lab[i] == c, eachindex(R))
                  isempty(cand) && (cand = findall(i -> ingroup(i, g), eachindex(R)))
                  isempty(cand) ? 0 : cand[argmin([sum(abs2, coords[i, :] .- C[c, :]) for i in cand])]
              end for c in order_, g in G]
    share(c, g) = (m = count(i -> ingroup(i, g), eachindex(R)); m == 0 ? NaN : 100 * count(i -> ingroup(i, g) && lab[i] == c, eachindex(R)) / m)
    # common thumbnail duration
    durs = [offset(R[i]) - onset(R[i]) for i in ex_idx if i > 0]
    T = min(what == "syllables" ? 0.2 : 2.0, maximum(durs; init=0.02)) + (what == "syllables" ? 0.01 : 0.06)
    has_audio = any(i -> i > 0 && carto_audio(recof[recording_key(R[i])]) !== nothing, ex_idx)

    tw = what == "syllables" ? 230 : 420
    fig = Figure(size=(950 + (has_audio ? length(G) * tw + 170 : 0), 1000))
    Label(fig[0, 1:(has_audio ? length(G) + 2 : 1)],
          "$(uppercasefirst(what)) cartography — PCA of all compared features (z-scores$(what == "bouts" ? " within length bands" : "")); " *
          "× = centres of $K types (k-means), rings = the real $(what == "bouts" ? "bout" : "syllable") nearest each centre" *
          (G == ["all"] ? "" : " in each $(batch_col ? "batch" : "recording")") *
          "\n% = share of the $(batch_col ? "batch" : "recording")'s $what of that type. Descriptive: $what of one animal are not independent.";
          fontsize=17, tellwidth=false)
    ax = Axis(fig[1:K, 1]; xlabel=@sprintf("PC1 (%.0f%%)", 100ex[1]), ylabel=@sprintf("PC2 (%.0f%%)", 100ex[2]),
              width=820, height=820, title="$(length(R)) $what, $(length(F)) features", titlesize=16)
    rng = Xoshiro(2)
    for g in cgroups
        ii = findall(==(g), grp)
        isempty(ii) && continue
        jj = length(ii) > 3000 ? ii[randperm(rng, length(ii))[1:3000]] : ii
        scatter!(ax, coords[jj, 1], coords[jj, 2]; color=(gcolor(g), 0.25), markersize=5)
    end
    for g in cgroups                                                     # group centroids
        ii = findall(==(g), grp)
        isempty(ii) && continue
        scatter!(ax, [mean(coords[ii, 1])], [mean(coords[ii, 2])]; color=gcolor(g), marker=:diamond,
                 markersize=24, strokecolor=:black, strokewidth=2)
    end
    # axes limits from the bulk, so a few outliers do not shrink the map
    qx = quantile(coords[:, 1], (0.005, 0.995)); qy = quantile(coords[:, 2], (0.005, 0.995))
    padx, pady = 0.08 * (qx[2] - qx[1]), 0.08 * (qy[2] - qy[1])
    limits!(ax, qx[1] - padx, qx[2] + padx, qy[1] - pady, qy[2] + pady)
    # loading arrows: the features that shape the two axes most
    L = load[:, 1:2]
    sc = 0.45 * min(qx[2] - qx[1], qy[2] - qy[1]) / max(maximum(sqrt.(sum(abs2, L; dims=2))), 1e-9)
    len = vec(sqrt.(sum(abs2, L; dims=2)))
    # only the arrows that shape the map: short ones would pile their labels up at the centre
    for j in filter(j -> len[j] >= 0.4 * maximum(len), sortperm(len; rev=true)[1:min(6, end)])
        arrows2d!(ax, [0.0], [0.0], [sc * L[j, 1]], [sc * L[j, 2]]; color=(:gray20, 0.8), shaftwidth=2,
                  tipwidth=10, tiplength=10)
        # label inside the map from the tip (never cut by the axis edge), with a white halo
        textlabel!(ax, Point2f(sc * L[j, 1], sc * L[j, 2]); text=string(F[j]), fontsize=14, font=:bold,
                        text_align=(L[j, 1] >= 0 ? :right : :left, L[j, 2] >= 0 ? :bottom : :top),
                        offset=(0, L[j, 2] >= 0 ? 8 : -8), background_color=(:white, 0.8), strokewidth=0,
                        padding=2)
    end
    # type centres and the chosen examples
    # examples first (rings), then the type centres (cross) with their number beside, haloed
    for (t, c) in enumerate(order_), (gi, g) in enumerate(G)
        i = ex_idx[t, gi]
        i > 0 || continue
        scatter!(ax, [coords[i, 1]], [coords[i, 2]]; color=:transparent, markersize=18,
                 strokecolor=g == "all" ? :black : gcolor(g), strokewidth=3)
    end
    for (t, c) in enumerate(order_)
        scatter!(ax, [C[c, 1]], [C[c, 2]]; color=:black, marker=:xcross, markersize=16)
        # number on the side away from the map centre (where the batch centroids sit)
        right, up = C[c, 1] >= 0, C[c, 2] >= 0
        textlabel!(ax, Point2f(C[c, 1], C[c, 2]); text=string(t), text_align=(right ? :left : :right, up ? :bottom : :top),
                   offset=(right ? 9 : -9, up ? 7 : -7),
                   fontsize=20, font=:bold, background_color=(:white, 0.85), strokecolor=:black, strokewidth=1.5,
                   padding=3)
    end
    Legend(fig[K+1, 1], [MarkerElement(color=gcolor(g), marker=:circle, markersize=14) for g in cgroups], cgroups;
           orientation=:horizontal, nbanks=cld(length(cgroups), 6), tellwidth=false)
    if has_audio
        for (t, c) in enumerate(order_)
            Label(fig[t, 2], "type $t\n" * join((g == "all" ? @sprintf("%.0f%%", share(c, g)) :
                                                 @sprintf("%s %.0f%%", g, share(c, g)) for g in G), "\n");
                  fontsize=14, font=:bold, tellheight=false, halign=:right, justification=:right)
            for (gi, g) in enumerate(G)
                i = ex_idx[t, gi]
                i > 0 || continue
                rec = recof[recording_key(R[i])]
                a = carto_audio(rec)
                axs = Axis(fig[t, gi+2]; width=tw, height=150, titlesize=13,
                           title=t == 1 ? (g == "all" ? "examples" : g) : "",
                           titlecolor=g == "all" ? :black : gcolor(g))
                hidedecorations!(axs)
                axs.spinewidth = 3
                axs.leftspinecolor = axs.rightspinecolor = axs.topspinecolor = axs.bottomspinecolor = g == "all" ? :black : gcolor(g)
                a === nothing && continue
                x, fs, fl = a
                t0 = onset(R[i]) - (what == "syllables" ? 0.005 : 0.03)
                Zs = carto_spec(x, fs, fl, t0, T)
                _, freqs = band_bins(fs, csp)
                heatmap!(axs, range(0, T; length=size(Zs, 2)), freqs ./ 1000, permutedims(Zs); colormap=:grays,
                         colorrange=(0, o[:db_max]))
                ylims!(axs, 30, min(110, fs / 2000))
            end
        end
        Label(fig[K+1, 3:length(G)+2], @sprintf("each tile: %.0f ms, 30–110 kHz", 1000T); fontsize=13,
              tellwidth=false, color=:gray30)
    end
    resize_to_layout!(fig)
    save(joinpath(outdir, file), fig)
    @info "wrote $file"
end

if !isempty(syls)
    sfeats = [c for c in USVPipeline.COMPARE_SYLLABLE_FEATURES if hasproperty(first(syls), c)]
    # deviations: the band version when present (as compared within length bands)
    hasproperty(first(syls), :f_abs_dev_band_pct) &&
        (sfeats = [c === :f_abs_dev_pct ? :f_abs_dev_band_pct : c === :level_abs_dev_db ? :level_abs_dev_band_db : c for c in sfeats])
    srows = [s for g in recsyls for s in g if isfinite(col(s, :center_khz))]
    draw_cartography("cartography_syllables.png", srows, sfeats, "syllables";
                     onset=s -> num(s.onset_s), offset=s -> num(s.offset_s))
end
if !isempty(bouts) && hasproperty(first(bouts), :n_syllables)
    bfeats = [c for c in USVPipeline.COMPARE_BOUT_FEATURES if !(c in USVPipeline.LENGTH_FEATURES) && hasproperty(first(bouts), c)]
    brows = [b for B in recbouts for b in B]
    edges_ = collect(USVPipeline.BOUT_LENGTH_BINS)
    draw_cartography("cartography_bouts.png", brows, bfeats, "bouts"; band=b -> length_bin(col(b, :n_syllables), edges_),
                     onset=b -> num(b.onset), offset=b -> num(b.offset))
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
        out = joinpath(outdir, @sprintf("%s_p%02d.png", stem_of(rec), pi))
        save(out, fig)
        @info "wrote $out"
    end
end
println("Plots written to $outdir")
