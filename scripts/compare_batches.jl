# Compare two batches of recordings (several files each), plot, and list the significant changes.
#
# Interactive (file selector windows):
#   julia --project=. scripts/compare_batches.jl          (or double-click run_compare_batches.bat)
#   1. select all recordings of batch A (.h5 / .wav; Ctrl/Shift-click for several)
#   2. select all recordings of batch B
#   3. type the mic channel (Enter = 1)
#   Every recording counts as its own animal. Use a manifest to give mouse IDs.
#   Results go to a folder next to the first A file: compare_batches_out
#
# Command line:
#   julia --project=. scripts/compare_batches.jl manifest.csv [outdir] [--fdr=0.05] [--channel=1]
#   julia --project=. scripts/compare_batches.jl --a=a1.h5,a2.h5 --b=b1.h5,b2.h5 [outdir] [...]
#
# manifest.csv: one row per recording, columns
#   path      recording (any of X.h5 / X.wav / X.jld; annotations are found next to it)
#   batch     two labels, e.g. control / treated; the first label in the file is A
#   mouse_id  (optional) the animal. Without it every recording is its own animal. When the same
#             mice are in both batches, the comparison is paired (each mouse against itself).
#   channel   (optional) mic channel of that recording
#
# The unit of comparison is the animal, not the syllable (see src/batches.jl and README):
# animal medians within bout-length bands → B − A → permutation p → Benjamini–Hochberg q.
# Writes syllables.csv, bouts.csv, files.csv (+ batch, unit), batch_compare.csv, batch_units.csv,
# and plots/batch_effects.png, plots/batch_significant.png. plot_bouts.jl also works on the folder.

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline, CSV, CairoMakie, Statistics, Printf

pos, opt = String[], Dict{String,String}()
for a in ARGS
    if startswith(a, "--")
        k, v = occursin('=', a) ? split(a[3:end], "="; limit=2) : (a[3:end], "")
        k in ("a", "b", "fdr", "channel", "label-a", "label-b") || error("unknown option --$k")
        opt[k] = v
    else
        push!(pos, a)
    end
end
fdr = parse(Float64, get(opt, "fdr", "0.05"))
channel = parse(Int, get(opt, "channel", "1"))
label_a, label_b = get(opt, "label-a", "A"), get(opt, "label-b", "B")

if haskey(opt, "a") || haskey(opt, "b")
    (haskey(opt, "a") && haskey(opt, "b")) || error("give both --a=… and --b=…")
    files_a, files_b = String.(split(opt["a"], ",")), String.(split(opt["b"], ","))
    outdir = isempty(pos) ? joinpath(pwd(), "compare_batches_out") : pos[1]
elseif !isempty(pos) && endswith(lowercase(pos[1]), ".csv")
    rows = collect(CSV.File(pos[1]; stringtype=String))
    isempty(rows) && error("$(pos[1]) is empty")
    for c in (:path, :batch)
        hasproperty(first(rows), c) || error("$(pos[1]) needs a `$c` column")
    end
    labels = unique(string(r.batch) for r in rows)
    length(labels) == 2 || error("$(pos[1]): batch must have exactly two labels, found $(labels)")
    label_a, label_b = labels
    base = dirname(abspath(pos[1]))
    entry(r) = begin
        p = isabspath(r.path) ? r.path : joinpath(base, r.path)
        e = (path=p,)
        hasproperty(r, :mouse_id) && r.mouse_id !== missing && (e = merge(e, (mouse_id=string(r.mouse_id),)))
        hasproperty(r, :channel) && r.channel !== missing && (e = merge(e, (channel=Int(r.channel),)))
        e
    end
    files_a = [entry(r) for r in rows if string(r.batch) == label_a]
    files_b = [entry(r) for r in rows if string(r.batch) == label_b]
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
                                                        fdr, outdir)

# ── printout ─────────────────────────────────────────────────────────
ua, ub = first(table).units_a, first(table).units_b
@printf("\n%s design, %d vs %d animals; bout threshold %s\n", info.design, ua, ub,
        isnan(info.threshold_s) ? "— (annotated)" : @sprintf("%.0f ms", 1000info.threshold_s))
pmin = minimum((r.p_min for r in table if isfinite(r.p_min)); init=Inf)
ntest = count(r -> isfinite(r.p), table)
@printf("Smallest p these animals can give: %.4f. %d features tested: a single change needs p ≤ %.4f\n",
        pmin, ntest, fdr / ntest)
println("  (k changes together pass at p ≤ $(fdr)·k/$(ntest): Benjamini–Hochberg).")
pmin > fdr && println("  → too few animals for any change to be significant: read effect sizes, not significance.")
pmin > fdr / ntest && pmin <= fdr &&
    println("  → a lone change cannot pass with these animals; only several changes together can.")
sig = significant_changes(table)
row(r) = @printf("  %-9s %-24s %10.3f %10.3f %+10.3f  [%+.3f, %+.3f]  g %+5.2f  p %.4f  q %.4f  (%d/%d)\n",
                 r.level, r.feature * (isempty(r.matched) ? "" : " ≈"), r.mean_a, r.mean_b, r.diff,
                 r.ci_lo, r.ci_hi, r.hedges_g, r.p, r.q, r.units_a, r.units_b)
println("\nColumns: level, feature, mean $(label_a), mean $(label_b), $(label_b) − $(label_a), 95% CI, Hedges' g, p, q, animals.")
if isempty(sig)
    println("No significant change at q ≤ $fdr. Smallest p:")
    foreach(row, sort(filter(r -> isfinite(r.p), table); by=r -> r.p)[1:min(5, end)])
else
    println("Significant changes (q ≤ $fdr):")
    foreach(row, sig)
end
println("\n≈ = within bout-length bands. g = Hedges' g (paired: dz). (n/n) = animals per batch.")
println("All features: batch_compare.csv; per-animal values: batch_units.csv.")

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
show_rows = isempty(sig) ? sort(filter(r -> isfinite(r.p), table); by=r -> r.p)[1:min(6, end)] : sig[1:min(12, end)]
if !isempty(show_rows)
    ncol = min(3, length(show_rows))
    fig = Figure(size=(480ncol, 330cld(length(show_rows), ncol) + 70))
    Label(fig[0, 1:ncol], isempty(sig) ? "No significant change (q ≤ $fdr) — the features with the smallest p" :
          "Significant changes (q ≤ $fdr) — one dot per animal and band; bar = mean; lines join the same mouse; " *
          "faded = band in one batch only (not compared)";
          fontsize=15, tellwidth=false)
    for (i, r) in enumerate(show_rows)
        U = [u for u in units if u.level == r.level && u.feature == r.feature]
        # bands in length order; a band with one batch only is not compared: drawn faded
        lo(b) = (m = match(r"^\d+", b); m === nothing ? -1 : parse(Int, m.match))
        bands = sort(unique(u.band for u in U); by=lo)
        has(band, lab) = any(u -> u.band == band && u.batch == lab, U)
        shared(band) = has(band, label_a) && has(band, label_b)
        ticks = [shared(b) ? b : b * "\n(" * (has(b, label_a) ? label_a : label_b) * " only)" for b in bands]
        ax = Axis(fig[cld(i, ncol), mod1(i, ncol)]; title=@sprintf("%s  (g %+.2f, q %.3g)", r.feature, r.hedges_g, r.q),
                  titlesize=13, xticks=(1:length(bands), ticks), xlabel=r.matched == "" ? "" : "syllables in bout")
        for (bi, band) in enumerate(bands)
            α = shared(band) ? 1.0 : 0.25
            for (side, lab, col) in ((-0.15, label_a, :steelblue), (0.15, label_b, :darkorange))
                v = [u.value for u in U if u.band == band && u.batch == lab]
                isempty(v) && continue
                scatter!(ax, fill(bi + side, length(v)), v; color=(col, 0.7α), markersize=8)
                linesegments!(ax, [Point2f(bi + side - 0.1, mean(v)), Point2f(bi + side + 0.1, mean(v))];
                              color=(col, α), linewidth=3)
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
println("Plots: $pdir (batch_effects.png, batch_significant.png)")
