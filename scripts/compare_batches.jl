# Compare two batches of recordings (several files each), plot, and list the significant changes.
#
# Interactive (file selector windows):
#   julia --project=. scripts/compare_batches.jl          (or double-click run_compare_batches.bat)
#   1. select all recordings of batch A (.h5 / .wav; Ctrl/Shift-click for several)
#   2. select all recordings of batch B
#   3. type the mic channel (Enter = 1)
#   Descriptive results only. Use a manifest with mouse IDs for animal inference.
#   Results go to a folder next to the first A file: compare_batches_out
#
# Command line:
#   julia --project=. scripts/compare_batches.jl manifest.csv [outdir] [--fdr=0.05] [--channel=1]
#   julia --project=. scripts/compare_batches.jl --a=a1.h5,a2.h5 --b=b1.h5,b2.h5 [outdir] [...]
#
# manifest.csv: one row per recording, columns
#   path      recording (any of X.h5 / X.wav / X.jld; annotations are found next to it)
#   batch     two labels, e.g. control / treated; the first label in the file is A
#   mouse_id  (optional) the animal. Required for inference. When the same
#             mice are in both batches, the comparison is paired (each mouse against itself).
#   technical_batch  (optional) day or equipment batch, independent of group
#   channel   (optional) mic channel of that recording
#
# The unit of comparison is the animal, not the syllable (see src/batches.jl and docs/reference.md):
# animal medians within bout-length bands → B − A → permutation p → Benjamini–Hochberg q.
# Writes syllables.csv, bouts.csv, files.csv (+ batch, unit), batch_compare.csv, batch_units.csv,
# batch_multivariate.csv, batch_map.csv, batch_map_features.csv (all features at once),
# and plots/batch_effects.png, plots/batch_significant.png, plots/batch_map.png.
# plot_bouts.jl also works on the folder.

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline, CSV, CairoMakie, Statistics, Printf

pos, opt = String[], Dict{String,String}()
for a in ARGS
    if startswith(a, "--")
        k, v = occursin('=', a) ? split(a[3:end], "="; limit=2) : (a[3:end], "")
        k in ("a", "b", "fdr", "channel", "label-a", "label-b", "design", "seed", "adjust-quality", "wave-band") || error("unknown option --$k")
        k == "adjust-quality" && !isempty(v) && error("use --adjust-quality without a value")
        opt[k] = v
    else
        push!(pos, a)
    end
end
design = Symbol(get(opt, "design", "auto"))
seed = parse(Int, get(opt, "seed", "1"))
band = haskey(opt, "wave-band") ? Tuple(parse.(Float64, split(opt["wave-band"], ","))) : nothing
if band !== nothing
    length(band) == 2 && 0 < band[1] < band[2] && isfinite(band[2]) || error("use --wave-band=low,high (Hz)")
end
pp = PipelineParams(adjust_quality=haskey(opt, "adjust-quality"), wave_band_hz=band)
fdr = parse(Float64, get(opt, "fdr", "0.05"))
channel = parse(Int, get(opt, "channel", "1"))
label_a, label_b = get(opt, "label-a", "A"), get(opt, "label-b", "B")

if haskey(opt, "a") || haskey(opt, "b")
    (haskey(opt, "a") && haskey(opt, "b")) || error("give both --a=… and --b=…")
    files_a, files_b = String.(split(opt["a"], ",")), String.(split(opt["b"], ","))
    outdir = isempty(pos) ? joinpath(pwd(), "compare_batches_out") : pos[1]
elseif !isempty(pos) && endswith(lowercase(pos[1]), ".csv")
    files_a, files_b, label_a, label_b = read_batch_manifest(pos[1])
    base = dirname(abspath(pos[1]))
    outdir = length(pos) >= 2 ? pos[2] : joinpath(base, "compare_batches_out")
elseif isempty(pos)
    using NativeFileDialog
    pick(prompt, d) = begin
        println(prompt, " — select the files in the window that just opened (Ctrl/Shift-click)")
        p = pick_multi_file(d; filterlist="h5,hdf5,wav")
        isempty(p) && (println("Cancelled."); exit(1))
        foreach(x -> println("  ", x), p)
        p
    end
    files_a = pick("Batch A recordings", "")
    files_b = pick("Batch B recordings", dirname(first(files_a)))
    print("Microphone channel [Enter = 1]: ")
    s = strip(readline())
    channel = isempty(s) ? 1 : parse(Int, s)
    outdir = joinpath(dirname(first(files_a)), "compare_batches_out")
else
    error("usage: compare_batches.jl [manifest.csv [outdir]] | --a=… --b=… [outdir]")
end

println("\nBatch A ($label_a): $(length(files_a)) recording(s); batch B ($label_b): $(length(files_b))")
println("Running…")
table, units, results, syl, bts, info = compare_batches(files_a, files_b; channel, label_a, label_b,
                                                        fdr, outdir, design, seed, pp)

# ── printout ─────────────────────────────────────────────────────────
ua, ub = info.enrolled_a, info.enrolled_b
@printf("\n%s design, %d vs %d enrolled units; bout threshold %s\n", info.design, ua, ub,
        isnan(info.threshold_s) ? "— (annotated)" : @sprintf("%.0f ms", 1000info.threshold_s))
pmin = minimum((r.p_min for r in table if isfinite(r.p_min)); init=Inf)
ntest = count(r -> isfinite(r.p), table)
if ntest > 0
    @printf("Smallest attainable p %.4f. %d features tested. BH threshold for one change %.4f\n",
            pmin, ntest, fdr / ntest)
    pmin > fdr && println("Too few contributors for significance at this FDR.")
elseif info.design == "recording"
    println("Descriptive comparison only. Supply mouse_id for animal-level inference.")
else
    println("No feature had enough contributing animals for inference.")
end
sig = significant_changes(table)
row(r) = @printf("  %-9s %-24s %10.3f %10.3f %+10.3f  [%+.3f, %+.3f]  g %+5.2f  p %.4f  q %.4f  (%d/%d)\n",
                 r.level, r.feature * (isempty(r.matched) ? "" : " ≈"), r.mean_a, r.mean_b, r.diff,
                 r.ci_lo, r.ci_hi, r.hedges_g, r.p, r.q, r.units_a, r.units_b)
println("\nColumns: level, feature, mean $(label_a), mean $(label_b), $(label_b) − $(label_a), 95% CI, Hedges' g, p, q, contributing units.")
descriptive = filter(r -> isfinite(r.diff), table)
if ntest == 0
    foreach(row, descriptive[1:min(6, end)])
elseif isempty(sig)
    println("No significant change at q ≤ $fdr. Smallest p:")
    foreach(row, sort(filter(r -> isfinite(r.p), table); by=r -> r.p)[1:min(5, end)])
else
    println("Significant changes (q ≤ $fdr):")
    foreach(row, sig)
end
println("\n≈ = within bout-length bands. g = Hedges' g (paired: dz). (n/n) = contributing units per group.")
println("All features: batch_compare.csv; per-unit values: batch_units.csv.")

# ── all features at once (cartography.jl) ───────────────────────────
println("\nAll features at once (joint test over each animal's profile; not part of the FDR family):")
for c in info.cartography
    top = sortperm(abs.(c.shift); rev=true)[1:min(3, end)]
    drivers = join([@sprintf("%s %+.2f", c.features[j], c.shift[j]) for j in top if isfinite(c.shift[j])], ", ")
    @printf("  %-17s %2d features  shift %.2f SD per feature  p %s  (p_min %s)  spread %s %.2f / %s %.2f%s\n",
            c.name, length(c.features), c.rms_shift_sd, isfinite(c.p) ? @sprintf("%.4f", c.p) : "–",
            isfinite(c.p_min) ? @sprintf("%.4f", c.p_min) : "–", label_a, c.spread_a, label_b, c.spread_b,
            isfinite(c.spread_p) && c.spread_p <= 0.05 ? @sprintf(" (spread differs, p %.3f: read the shift with care)", c.spread_p) : "")
    isempty(drivers) || println("                    largest shifts (SD): ", drivers)
end
println("Profiles, map coordinates and loadings: batch_multivariate.csv, batch_map.csv, batch_map_features.csv.")

# ── plots ────────────────────────────────────────────────────────────
pdir = joinpath(outdir, "plots"); mkpath(pdir)
ok = filter(r -> isfinite(r.hedges_g), table)
if !isempty(ok)
    order = sort(ok; by=r -> (r.level, r.hedges_g))
    fig = Figure(size=(900, 22length(order) + 160))
    axf = Axis(fig[1, 1]; yticks=(1:length(order), ["$(r.level): $(r.feature)" for r in order]),
              xlabel="Hedges' g, $label_b − $label_a ($(info.design); paired: dz)",
              title="Effect per feature — red = significant (q ≤ $fdr), hollow = untestable here (p_min > $fdr)")
    vlines!(axf, [0.0]; color=:gray50)
    for (i, r) in enumerate(order)
        col = r.significant ? :firebrick : :gray30
        isfinite(r.g_lo) && linesegments!(axf, [Point2f(r.g_lo, i), Point2f(r.g_hi, i)]; color=(col, 0.6), linewidth=2)
        scatter!(axf, [r.hedges_g], [i]; color=r.p_min > fdr ? :white : col, strokecolor=col, strokewidth=1.5,
                 markersize=10)
    end
    save(joinpath(pdir, "batch_effects.png"), fig)
end
show_rows = ntest == 0 ? descriptive[1:min(6, end)] : isempty(sig) ? sort(filter(r -> isfinite(r.p), table); by=r -> r.p)[1:min(6, end)] : sig[1:min(12, end)]
if !isempty(show_rows)
    ncol = min(3, length(show_rows))
    fig = Figure(size=(480ncol, 330cld(length(show_rows), ncol) + 70))
    Label(fig[0, 1:ncol], ntest == 0 ? "Descriptive comparison — contributing units" : isempty(sig) ? "No significant change (q ≤ $fdr) — the features with the smallest p" :
          "Significant changes (q ≤ $fdr) — one dot per animal and band; bar = mean; lines join the same mouse";
          fontsize=15, tellwidth=false)
    for (i, r) in enumerate(show_rows)
        U = [u for u in units if u.level == r.level && u.feature == r.feature && u.included]
        # Draw only observations used by this feature, including paired bars.
        lo(b) = (m = match(r"^\d+", b); m === nothing ? -1 : parse(Int, m.match))
        bands = sort(unique(u.band for u in U); by=lo)
        ticks = bands
        title = ntest == 0 ? r.feature : @sprintf("%s  (g %+.2f, q %.3g)", r.feature, r.hedges_g, r.q)
        ax = Axis(fig[cld(i, ncol), mod1(i, ncol)]; title,
                  titlesize=13, xticks=(1:length(bands), ticks), xlabel=r.matched == "" ? "" : "syllables in bout")
        for (bi, band) in enumerate(bands)
            for (side, lab, col) in ((-0.15, label_a, :steelblue), (0.15, label_b, :darkorange))
                v = [u.value for u in U if u.band == band && u.batch == lab]
                isempty(v) && continue
                scatter!(ax, fill(bi + side, length(v)), v; color=(col, 0.7), markersize=8)
                linesegments!(ax, [Point2f(bi + side - 0.1, mean(v)), Point2f(bi + side + 0.1, mean(v))];
                              color=col, linewidth=3)
            end
            if info.design == "paired"
                for m in unique(u.unit for u in U if u.band == band)
                    a = [u.value for u in U if u.band == band && u.unit == m && u.batch == label_a]
                    b = [u.value for u in U if u.band == band && u.unit == m && u.batch == label_b]
                    length(a) == 1 && length(b) == 1 &&
                        lines!(ax, [bi - 0.15, bi + 0.15], [only(a), only(b)]; color=(:gray40, 0.5))
                end
            end
        end
    end
    save(joinpath(pdir, "batch_significant.png"), fig)
end
# ── latent map: animals (top, with the joint test) and bouts (bottom, descriptive) ─────
let C = info.cartography, BM = info.bout_maps
    colour(side) = side == 1 ? :steelblue : :darkorange
    fig = Figure(size=(1300, 1150))
    Label(fig[0, 1:2], "Latent map — PCA of z-scored profiles (within bout-length bands); " *
          "big markers = batch centroids, arrows = the features loading most on the axes"; fontsize=15, tellwidth=false)
    for (ci, c) in enumerate(C)
        ax = Axis(fig[1, ci]; xlabel=@sprintf("PC1 (%.0f%%)", 100c.explained[1]),
                  ylabel=@sprintf("PC2 (%.0f%%)", 100c.explained[2]),
                  title=@sprintf("%s, animals: %d features, shift %.2f SD/feature, p %s%s", c.name, length(c.features),
                                 c.rms_shift_sd, isfinite(c.p) ? @sprintf("%.3g", c.p) : "– (descriptive)",
                                 isfinite(c.spread_p) && c.spread_p <= 0.05 ? ", spread differs" : ""),
                  titlesize=13)
        (isempty(c.points) || any(isnan, c.coords)) && continue
        X, Y = c.coords[:, 1], c.coords[:, 2]
        side = [pt[1] for pt in c.points]
        if info.design == "paired"
            for u in unique(pt[2] for pt in c.points)
                ia = findfirst(==((1, u)), c.points); ib = findfirst(==((2, u)), c.points)
                (ia === nothing || ib === nothing) && continue
                lines!(ax, [X[ia], X[ib]], [Y[ia], Y[ib]]; color=(:gray40, 0.5))
            end
        end
        for sd in 1:2
            ii = findall(==(sd), side)
            isempty(ii) && continue
            scatter!(ax, X[ii], Y[ii]; color=(colour(sd), 0.8), markersize=11, label=sd == 1 ? label_a : label_b)
            scatter!(ax, [mean(X[ii])], [mean(Y[ii])]; color=colour(sd), marker=:diamond, markersize=22,
                     strokecolor=:black, strokewidth=1.5)
        end
        # biplot arrows: top features by loading on the two shown components
        L = c.loadings
        sc = 0.8 * maximum(abs, vcat(X, Y)) / max(1e-9, maximum(sqrt.(L[:, 1] .^ 2 .+ L[:, 2] .^ 2)))
        for j in sortperm(L[:, 1] .^ 2 .+ L[:, 2] .^ 2; rev=true)[1:min(6, end)]
            arrows2d!(ax, [0.0], [0.0], [sc * L[j, 1]], [sc * L[j, 2]]; color=(:gray25, 0.8), shaftwidth=1.5,
                      tipwidth=8, tiplength=8)
            text!(ax, sc * L[j, 1], sc * L[j, 2]; text=c.features[j], fontsize=10, color=:gray20,
                  align=(L[j, 1] >= 0 ? :left : :right, :bottom))
        end
        axislegend(ax; position=:rb, framevisible=false)
    end
    for (ci, b) in enumerate(BM)
        ax = Axis(fig[2, ci]; xlabel=@sprintf("PC1 (%.0f%%)", 100b.explained[1]),
                  ylabel=@sprintf("PC2 (%.0f%%)", 100b.explained[2]),
                  title="$(C[ci].name), bouts: $(length(b.side)) bouts (descriptive — bouts of one animal are not independent)",
                  titlesize=13)
        (isempty(b.side) || any(isnan, b.coords)) && continue
        for sd in 1:2
            ii = findall(==(sd), b.side)
            isempty(ii) && continue
            scatter!(ax, b.coords[ii, 1], b.coords[ii, 2]; color=(colour(sd), 0.25), markersize=5)
            # one centroid per animal: where each animal's bouts sit
            for u in unique(b.unit[ii])
                jj = ii[b.unit[ii] .== u]
                scatter!(ax, [mean(b.coords[jj, 1])], [mean(b.coords[jj, 2])]; color=colour(sd), markersize=12,
                         strokecolor=:black, strokewidth=1)
            end
        end
    end
    save(joinpath(pdir, "batch_map.png"), fig)
end
println("Plot directory: $pdir")
