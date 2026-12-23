# Example atlas: real syllables (or bouts) at the corners of a grid, synthetic ones in between.
#
#   julia --project=. scripts/plot_atlas.jl OUTDIR [--level syllable|bout|both] [--axes f1,f2[,f3]]
#                                                  [--dims 2|3] [--n N] [--seed S]
#
# OUTDIR is a pipeline or compare_batches output folder (syllables.csv, bouts.csv, files.csv;
# batch_compare.csv if present). The axes are the 2 (or 3) features of that level with the
# smallest p in batch_compare.csv (significant first), among those the synthesis can set;
# --axes names them yourself (needed when there is no batch_compare.csv).
#
# Corners are REAL calls: for each corner, the call nearest to the low / high end (10th / 90th
# percentile) of every axis feature that is also as typical as possible (near the median) on
# the other synthesis parameters, so the corners differ mainly along the axes. Tiles in between
# are SYNTHESIZED (src/synthesis.jl) from a weighted mix of the corners' measured parameters
# and amplitude envelopes (bilinear; trilinear with 3 axes), and re-measured: each tile's label is the value the
# pipeline measures on it, not the intended one. With 3 axes there are three grids side by
# side (third axis low, middle, high; the middle grid is all synthetic).
#
# Outputs in OUTDIR/atlas/:
#   <level>_atlas.png         the grid (spectrograms, dB above the noise floor)
#   <level>_atlas.csv         per tile: position, real/synthetic, source call, measured axes
#   <level>_wav/tile_*.wav    each tile's audio at the recording's sample rate (ultrasonic:
#                             slow it down to listen)
# Synthetic tiles illustrate a feature difference; they are not data. Never analyse them.

using Printf, Statistics, Random, CSV, CairoMakie, WAV
include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline

const SYL_SYNTH = ("duration_ms", "center_khz", "c0_khz", "sweep_khz", "c1_khz", "arch_khz", "c2_khz",
                   "slope_khz_per_s", "bandwidth_khz", "f_min_khz", "f_max_khz", "f_mean_khz", "snr_db",
                   "hnr_db", "harmonic_ratio_db", "jitter_rap_pct", "shimmer_apq3_pct")
const BOUT_SYNTH = ("n_syllables", "duration_s", "syllable_rate_hz", "mean_isi_ms", "cv_isi", "duty_cycle",
                    "f_within_sd_khz", "f_neighbour_corr", "f_trend_khz_per_s", "f_wave_hz", "f_is_wave",
                    "f_is_zigzag", "level_within_sd_db", "level_neighbour_corr", "level_trend_db_per_s",
                    "level_wave_hz", "level_is_wave", "level_is_zigzag")
# the parameters a corner should be typical on (besides the axes)
const SYL_CONTEXT = ("duration_ms", "c0_khz", "c1_khz", "c2_khz", "snr_db", "hnr_db")
const BOUT_CONTEXT = ("n_syllables", "mean_isi_ms", "f_within_sd_khz", "f_neighbour_corr", "f_trend_khz_per_s")

function parse_args(args)
    o = Dict{Symbol,Any}(:level => "both", :axes => String[], :dims => 2, :n => 0, :seed => 1)
    isempty(args) && error("usage: plot_atlas.jl OUTDIR [--level syllable|bout|both] [--axes f1,f2[,f3]] [--dims 2|3] [--n N] [--seed S]")
    o[:dir] = args[1]
    i = 2
    while i <= length(args)
        a = args[i]
        i < length(args) || error("$a needs a value")
        v = args[i+1]
        a == "--level" ? (o[:level] = v) : a == "--axes" ? (o[:axes] = String.(split(v, ","))) :
        a == "--dims" ? (o[:dims] = parse(Int, v)) : a == "--n" ? (o[:n] = parse(Int, v)) :
        a == "--seed" ? (o[:seed] = parse(Int, v)) :
        error("unknown option $a (valid: --level, --axes, --dims, --n, --seed)")
        i += 2
    end
    o[:level] in ("syllable", "bout", "both") || error("--level must be syllable, bout or both")
    return o
end

num(r, k) = (v = hasproperty(r, Symbol(k)) ? getproperty(r, Symbol(k)) : missing;
             v isa Real && isfinite(v) ? Float64(v) : NaN)

"""Axis features: --axes, or the smallest-p synthesizable features of this level in batch_compare.csv."""
function pick_axes(o, level, synth)
    if !isempty(o[:axes])
        ax = [a for a in o[:axes] if a in synth]
        length(ax) == length(o[:axes]) || @warn "$level: not synthesizable here, dropped: $(setdiff(o[:axes], ax))"
        return ax[1:min(end, 3)], nothing
    end
    f = joinpath(o[:dir], "batch_compare.csv")
    isfile(f) || error("no batch_compare.csv in $(o[:dir]): name the axes with --axes")
    rows = [r for r in CSV.File(f) if r.level == level && string(r.feature) in synth && r.p isa Real && isfinite(r.p)]
    sort!(rows; by=r -> (!(coalesce(r.significant, false) === true), r.p))
    length(rows) >= o[:dims] || return String[], nothing
    return [string(r.feature) for r in rows[1:o[:dims]]], rows
end

robust_z(v) = (ok = filter(isfinite, v); m = median(ok); s = 1.4826 * median(abs.(ok .- m));
               s = s > 0 ? s : (std(ok) > 0 ? std(ok) : 1.0); (v .- m) ./ s)

"""Indices of real corner calls (one per corner, 2^d corners in binary order)."""
function pick_corners(rows, axes, context)
    d = length(axes)
    A = [num(r, a) for r in rows, a in axes]
    ctx = [c for c in context if !(c in axes)]
    C = [num(r, c) for r in rows, c in ctx]
    ok = vec(all(isfinite, A; dims=2) .& all(isfinite, C; dims=2))
    count(ok) >= 2^d || error("too few complete calls for $(2^d) corners")
    Za = hcat((robust_z(A[:, j]) for j in 1:d)...)
    Zc = size(C, 2) == 0 ? zeros(size(A, 1), 0) : hcat((robust_z(C[:, j]) for j in 1:size(C, 2))...)
    lo = [quantile(filter(isfinite, Za[:, j]), 0.1) for j in 1:d]
    hi = [quantile(filter(isfinite, Za[:, j]), 0.9) for j in 1:d]
    used = Int[]
    picks = Int[]
    for c in 0:2^d-1
        target = [((c >> (j - 1)) & 1) == 1 ? hi[j] : lo[j] for j in 1:d]
        best, bi = Inf, 0
        for i in findall(ok)
            i in used && continue
            s = 4sum(abs2, Za[i, :] .- target) + 0.25sum(abs2, Zc[i, :])
            s < best && ((best, bi) = (s, i))
        end
        push!(picks, bi); push!(used, bi)
    end
    return picks
end

"""Multilinear weights of the 2^d corners at position u ∈ [0,1]^d."""
corner_weights(u) = [prod(((c >> (j - 1)) & 1) == 1 ? u[j] : 1 - u[j] for j in eachindex(u)) for c in 0:2^length(u)-1]

const AUDIO = Dict{Tuple{String,Int},Tuple{Vector{Float64},Float64,Matrix{Float64}}}()
function recording(audio, ch, sp)
    get!(AUDIO, (audio, ch)) do
        x, fs = load_audio(audio; channel=max(1, ch))
        (Float64.(x), Float64(fs), reshape(noise_floor(x, fs, sp), :, 1))
    end
end

"""dB-above-floor spectrogram of x[t0, t0 + T] (zero-padded outside x)."""
function tile_spec(x, fs, floor_, sp, t0, T)
    n0 = round(Int, t0 * fs); n = round(Int, T * fs)
    seg = zeros(n + sp.nfft)
    for i in 1:length(seg)
        j = n0 + i - sp.nfft ÷ 2
        1 <= j <= length(x) && (seg[i] = x[j])
    end
    fr = 1:USVPipeline.nframes(length(seg), sp)
    S = spec_frames(seg, fs, sp, fr)
    return clamp.(10 .* log10.(S ./ floor_ .+ 1e-12), 0, 50)
end

function draw_atlas(o, level)
    synth, context = level == "syllable" ? (SYL_SYNTH, SYL_CONTEXT) : (BOUT_SYNTH, BOUT_CONTEXT)
    axes, cmp = pick_axes(o, level, synth)
    if length(axes) < 2
        @warn "$level: fewer than 2 usable axis features; no atlas"
        return
    end
    d = length(axes)
    n = o[:n] > 0 ? o[:n] : d == 3 ? 4 : level == "syllable" ? 6 : 5
    files = Dict(string(r.file) => r for r in CSV.File(joinpath(o[:dir], "files.csv")))
    syls = collect(CSV.File(joinpath(o[:dir], "syllables.csv")))
    hasaudio(r) = (f = get(files, string(r.file), nothing); f !== nothing && f.audio isa AbstractString && isfile(f.audio))
    fp = FeatureParams()
    sp = fp.spec
    rows = level == "syllable" ? [s for s in syls if isfinite(num(s, :c0_khz)) && hasaudio(s)] :
           [b for b in CSV.File(joinpath(o[:dir], "bouts.csv")) if hasaudio(b) && num(b, :n_syllables) >= 3]
    bout_syls(b) = [s for s in syls if s.file == b.file && s.bout == b.bout]
    corners = pick_corners(rows, axes, context)
    C = rows[corners]
    # what the synthesis mixes
    # each call's amplitude envelope from its own audio (a bout: the median of its syllables')
    function envelope(s)
        f = files[string(s.file)]
        x, rfs, _ = recording(f.audio, f.channel, sp)
        return syllable_envelope(x, rfs, s.onset_s, s.offset_s)
    end
    function bout_envelope(b)
        E = reduce(hcat, [envelope(s) for s in bout_syls(b)])
        e = vec(median(E; dims=2))
        return e ./ max(maximum(e), eps())
    end
    params = level == "syllable" ? [syllable_params(r; envelope=envelope(r)) for r in C] :
             [bout_params(r, bout_syls(r); envelope=bout_envelope(r)) for r in C]
    fs = recording(files[string(C[1].file)].audio, files[string(C[1].file)].channel, sp)[2]
    noise = 1e-3
    # common tile duration: longest corner + margins
    dur(r) = level == "syllable" ? num(r, :duration_ms) / 1000 : num(r, :duration_s) + params[1].syllable.duration_ms / 1000
    T = maximum(dur, C) + (level == "syllable" ? 0.012 : 0.08)
    syn_floor = reshape(noise_floor(noise .* randn(Xoshiro(0), round(Int, fs)), fs, sp), :, 1)
    outdir = joinpath(o[:dir], "atlas"); wdir = joinpath(outdir, "$(level)_wav"); mkpath(wdir)

    # grid positions: panels along the third axis (lo, mid, hi), n × n inside each
    panels = d == 3 ? (0.0, 0.5, 1.0) : (nothing,)
    us = range(0, 1; length=n)
    tiles = NamedTuple[]
    for (pi, w3) in enumerate(panels), (iy, v) in enumerate(us), (ix, u) in enumerate(us)
        pos = w3 === nothing ? [u, v] : [u, v, w3]
        cidx = findfirst(c -> all(((c - 1) >> (j - 1)) & 1 == pos[j] for j in 1:d), 1:2^d)
        corner = all(p -> p == 0 || p == 1, pos) ? cidx : nothing
        if corner !== nothing
            r = C[corner]; f = files[string(r.file)]
            x, rfs, fl = recording(f.audio, f.channel, sp)
            t0 = level == "syllable" ? r.onset_s - 0.006 : r.onset - 0.04
            Z = tile_spec(x, rfs, fl, sp, t0, T)
            a, b = round(Int, t0 * rfs) + 1, round(Int, (t0 + T) * rfs)
            clip = x[max(1, a):min(end, b)]
            meas = [num(r, a_) for a_ in axes]
            src = level == "syllable" ? @sprintf("%s #%d", r.file, r.syllable) : @sprintf("%s bout %d", r.file, r.bout)
        else
            wts = corner_weights(pos)
            seed = o[:seed]
            if level == "syllable"
                p = mix_params(params, wts)
                clip, on, off, ft = synth_syllable(p; fs, pad_s=0.006, noise, seed, fp)
                clip = vcat(clip, noise .* randn(Xoshiro(seed), max(0, round(Int, T * fs) - length(clip))))
                meas = [a_ == "duration_ms" ? p.duration_ms : num(ft, a_) for a_ in axes]   # duration is set, not measured
            else
                p = mix_bout_params(params, wts)
                clip, ons = synth_bout(p; fs, pad_s=0.04, noise, seed)
                clip = vcat(clip, noise .* randn(Xoshiro(seed), max(0, round(Int, T * fs) - length(clip))))
                # re-measure as the pipeline does: syllable features, then sequence features
                fl0 = noise_floor(clip, fs, sp)
                L = p.syllable.duration_ms / 1000
                evs = [USVEvent(t, t + L, NaN, NaN) for t in ons]
                fts = [syllable_features(clip, fs, e; fp, floor=fl0) for e in evs]
                srow = [(onset_s=e.onset, offset_s=e.offset, f_mean_khz=ft.f_mean_khz, snr_db=ft.snr_db) for (e, ft) in zip(evs, fts)]
                meas = bout_measure(srow, axes)
            end
            Z = tile_spec(clip, fs, syn_floor, sp, 0.0, T)
            src = "synthetic"
        end
        k = length(tiles) + 1
        wavwrite(clamp.(clip ./ max(maximum(abs, clip), eps()) .* 0.9, -1, 1), joinpath(wdir, @sprintf("tile_%03d.wav", k));
                 Fs=round(Int, corner === nothing ? fs : recording(files[string(C[corner].file)].audio, files[string(C[corner].file)].channel, sp)[2]))
        push!(tiles, (tile=k, panel=pi, ix=ix, iy=iy, pos=pos, real=corner !== nothing, source=src, Z=Z, meas=meas))
    end

    # ── figure ──
    _, freqs = band_bins(fs, sp)
    tw, th = level == "syllable" ? (150, 130) : (330, 130)
    np = length(panels)
    fig = Figure(size=(np * n * tw + 260, n * th + 260))
    ttl = level == "syllable" ? "Syllable atlas" : "Bout atlas"
    Label(fig[0, 1:np], "$ttl — corners (framed) are real calls; tiles in between are synthesized from a mix of the corners'\n" *
          "measured parameters and envelopes; numbers = values re-measured on each tile"; fontsize=15, tellwidth=false)
    top = d == 3 ? 2 : 1                       # row of the grids (row 1 holds the third-axis labels)
    fmt(v) = isfinite(v) ? (abs(v) >= 100 ? @sprintf("%.0f", v) : abs(v) >= 1 ? @sprintf("%.2g", v) : @sprintf("%.2g", v)) : "–"
    effect(a) = (cmp === nothing ? "" : (r = cmp[findfirst(r -> string(r.feature) == a, cmp)];
                 @sprintf(" (%s − %s: g %+.2f, q %.3g)", "B", "A", r.hedges_g, r.q)))
    for (pi, w3) in enumerate(panels)
        d == 3 && Label(fig[1, pi], @sprintf("%s: %s", axes[3], ("low", "middle (all synthetic)", "high")[pi]) * (pi == 1 ? effect(axes[3]) : "");
                        fontsize=13, tellwidth=false)
        g = fig[top, pi] = GridLayout()
        for t in tiles
            t.panel == pi || continue
            ax = Axis(g[n - t.iy + 1, t.ix]; aspect=nothing, width=tw - 10, height=th - 22,
                      title=join((@sprintf("%s", fmt(m)) for m in t.meas), " | "), titlesize=10,
                      titlecolor=t.real ? :firebrick : :gray20)
            hidedecorations!(ax)
            tt = range(0, T; length=size(t.Z, 2))
            heatmap!(ax, tt, freqs ./ 1000, permutedims(t.Z); colormap=:grays, colorrange=(0, 50))
            ylims!(ax, 30, min(110, fs / 2000))
            t.real && (ax.spinewidth = 4; ax.leftspinecolor = ax.rightspinecolor = ax.topspinecolor = ax.bottomspinecolor = :firebrick)
        end
        Label(g[n + 1, 1:n], "→ $(axes[1]): low → high$(effect(axes[1]))"; fontsize=13, tellwidth=false)
        Label(g[1:n, 0], "→ $(axes[2]): low → high$(effect(axes[2]))"; rotation=π / 2, fontsize=13, tellheight=false)
        colgap!(g, 4); rowgap!(g, 2)
    end
    Label(fig[top+1, 1:np], "Tile titles: " * join(axes, " | ") * @sprintf(".  Each tile spans %.0f ms, 30–110 kHz.\n", 1000T) *
          "Corners: " * join(("$(tiles[i].source)" for i in findall(t -> t.real, tiles)), ", ") *
          ".  Synthetic tiles are illustrations, not data."; fontsize=11, tellwidth=false)
    resize_to_layout!(fig)
    save(joinpath(outdir, "$(level)_atlas.png"), fig)
    CSV.write(joinpath(outdir, "$(level)_atlas.csv"),
              [(; tile=t.tile, panel=t.panel, col=t.ix, row=t.iy, real=t.real, source=t.source,
                 (Symbol(a) => m for (a, m) in zip(axes, t.meas))...) for t in tiles])
    println("$level atlas: axes $(join(axes, ", ")); $(length(tiles)) tiles → $(joinpath(outdir, "$(level)_atlas.png"))")
end

"""Bout-level axis values re-measured from synthetic syllables, with the pipeline's own bout code."""
function bout_measure(srow, axes)
    on = [s.onset_s for s in srow]; off = [s.offset_s for s in srow]
    isi = diff(on)
    cols = merge(USVPipeline._dynamics_columns([s.f_mean_khz for s in srow], on; prefix="f", unit="khz"),
                 USVPipeline._dynamics_columns([s.snr_db for s in srow], on; prefix="level", unit="db", positive=false))
    base = (n_syllables=Float64(length(on)), duration_s=last(off) - first(on),
            syllable_rate_hz=(length(on) - 1) / (last(on) - first(on)), mean_isi_ms=1000mean(isi),
            cv_isi=std(isi) / mean(isi), duty_cycle=sum(off .- on) / (last(off) - first(on)))
    all_ = merge(base, cols)
    return [num(all_, a) for a in axes]
end

o = parse_args(ARGS)
for level in (o[:level] == "both" ? ("syllable", "bout") : (o[:level],))
    draw_atlas(o, level)
end
