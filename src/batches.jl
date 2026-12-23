# Comparing two batches of recordings (several files per batch).
#
# Animal-level inference requires mouse_id. Without IDs, report descriptive
# recording summaries. Syllables and bouts from the same mouse share a cluster.
#
#   1. per animal and bout-length band: median of its syllables' / bouts' values (all its
#      recordings in that batch pooled; for 0/1 columns such as `f_is_wave`: the % of positives
#      after balancing the tested bout counts); recording-level features: mean over its recordings
#   2. per band: mean over animals of batch B − mean over animals of batch A, weighted by nA·nB/(nA+nB)
#      Paired: first average over shared bands within animal, then average across animals
#   3. p: permutation test over animals (unpaired: batch labels shuffled across animals; paired:
#      each mouse's B − A sign flipped), exact when the number of relabelings is ≤ n_perm
#   4. CI of the difference and of Hedges' g: bootstrap of animals within each batch
#   5. q: Benjamini–Hochberg false discovery rate over all features; significant = q ≤ fdr

const BATCH_RECORDING_FEATURES = (:syllables_per_min, :bouts_per_min, BOUT_SHARE_FEATURES...)

"""
    read_batch_manifest(path) -> (files_a, files_b, label_a, label_b)

Read two groups in first-appearance order. Preserve numeric-looking identifiers
as text and resolve recordings relative to the CSV. An ID column must be complete.
"""
function read_batch_manifest(path::AbstractString)
    rows = collect(CSV.File(path; types=String, stringtype=String))
    isempty(rows) && throw(ArgumentError("$path is empty"))
    function required(r, name)
        hasproperty(r, name) || throw(ArgumentError("$path needs a $name column"))
        v = r[name]
        (ismissing(v) || isempty(strip(v))) && throw(ArgumentError("$path has an empty $name"))
        return String(strip(v))
    end
    groups = [required(r, :batch) for r in rows]
    labels = unique(groups)
    length(labels) == 2 || throw(ArgumentError("$path needs exactly two batch labels"))
    base = dirname(abspath(path))
    function entry(r)
        p = required(r, :path)
        e = (path=isabspath(p) ? p : joinpath(base, p),)
        hasproperty(r, :mouse_id) && (e = merge(e, (mouse_id=required(r, :mouse_id),)))
        hasproperty(r, :technical_batch) && (e = merge(e, (technical_batch=required(r, :technical_batch),)))
        if hasproperty(r, :channel) && !ismissing(r.channel)
            e = merge(e, (channel=parse(Int, strip(r.channel)),))
        end
        return e
    end
    files(label) = [entry(r) for (r, g) in zip(rows, groups) if g == label]
    return files(labels[1]), files(labels[2]), labels...
end

"""Benjamini–Hochberg q-values (NaN p-values stay NaN and are not counted)."""
function bh_qvalues(p::AbstractVector{<:Real})
    q = fill(NaN, length(p))
    idx = findall(isfinite, p)
    m = length(idx)
    m == 0 && return q
    order = idx[sortperm(p[idx])]
    run = 1.0
    for r in m:-1:1
        i = order[r]
        run = min(run, p[i] * m / r)
        q[i] = run
    end
    return q
end

# cells: Dict(band => Dict(unit => value)) for one batch
const _Cells = Dict{Int,Dict{Any,Float64}}

function _band_stats(A::_Cells, B::_Cells, ua, ub; paired::Bool)
    # ua / ub: the units of each batch to use (with multiplicity, for the bootstrap)
    D, G, W, WG = 0.0, 0.0, 0.0, 0.0
    ma, mb = 0.0, 0.0
    for k in intersect(keys(A), keys(B))
        if paired
            d = [B[k][u] - A[k][u] for u in ua if haskey(A[k], u) && haskey(B[k], u)]
            isempty(d) && continue
            w = length(d)
            D += w * mean(d); W += w
            ma += w * mean(A[k][u] for u in ua if haskey(A[k], u) && haskey(B[k], u))
            mb += w * mean(B[k][u] for u in ua if haskey(A[k], u) && haskey(B[k], u))
            if length(d) >= 2 && std(d) > 0
                G += w * mean(d) / std(d); WG += w       # Cohen's dz
            end
        else
            a = [A[k][u] for u in ua if haskey(A[k], u)]
            b = [B[k][u] for u in ub if haskey(B[k], u)]
            (isempty(a) || isempty(b)) && continue
            w = length(a) * length(b) / (length(a) + length(b))
            D += w * (mean(b) - mean(a)); W += w
            ma += w * mean(a); mb += w * mean(b)
            if length(a) >= 2 && length(b) >= 2
                sp = sqrt(((length(a) - 1) * var(a) + (length(b) - 1) * var(b)) / (length(a) + length(b) - 2))
                if sp > 0
                    J = 1 - 3 / (4 * (length(a) + length(b)) - 9)
                    G += w * J * (mean(b) - mean(a)) / sp; WG += w
                end
            end
        end
    end
    W == 0 && return (diff=NaN, g=NaN, mean_a=NaN, mean_b=NaN)
    return (diff=D / W, g=WG == W ? G / WG : NaN, mean_a=ma / W, mean_b=mb / W)
end

"""All sign vectors (exact) or `n` random ones."""
function _relabelings(n_units::Int, n_a::Int, paired::Bool, n_perm::Int, rng)
    if paired
        if 2^min(n_units, 30) <= n_perm
            return [[(i >> j) & 1 == 1 for j in 0:n_units-1] for i in 0:2^n_units-1], true
        end
        return [rand(rng, Bool, n_units) for _ in 1:n_perm], false
    end
    if binomial(BigInt(n_units), BigInt(n_a)) <= n_perm
        return [c for c in _combinations(n_units, n_a)], true
    end
    return [randperm(rng, n_units)[1:n_a] for _ in 1:n_perm], false
end

function _combinations(n::Int, k::Int)
    out = Vector{Vector{Int}}()
    c = collect(1:k)
    k == 0 && return [Int[]]
    while true
        push!(out, copy(c))
        i = k
        while i >= 1 && c[i] == n - k + i
            i -= 1
        end
        i == 0 && return out
        c[i] += 1
        for j in i+1:k
            c[j] = c[j-1] + 1
        end
    end
end

# Keep exactly the cells that can contribute to the observed contrast. In particular,
# occurring on both sides is not sufficient for pairing across disjoint length bands.
function _contributing(A, B, paired)
    a, b = _Cells(), _Cells()
    for k in intersect(keys(A), keys(B))
        va, vb = filter(p -> isfinite(last(p)), A[k]), filter(p -> isfinite(last(p)), B[k])
        if paired
            common = intersect(keys(va), keys(vb))
            filter!(p -> first(p) in common, va)
            filter!(p -> first(p) in common, vb)
        end
        (isempty(va) || isempty(vb)) && continue
        a[k], b[k] = va, vb
    end
    return a, b
end

# Each paired animal has one vote regardless of how many bands it covers.
function _pair_means(C, units)
    return _Cells(1 => Dict{Any,Float64}(u => mean(d[u] for d in values(C) if haskey(d, u))
                                         for u in units))
end

"""
    batch_difference(cells_a, cells_b; paired, n_perm=9999, nboot=2000, rng)

B − A over animals for one feature. `cells_a[band][unit] = value` (the unit's median in that
band). Returns `(mean_a, mean_b, diff, ci_lo, ci_hi, hedges_g, g_lo, g_hi, p, p_min, exact,
units_a, units_b)`. Counts are unique contributors in common bands. Paired differences
are averaged within animal before testing. `p_min` is the smallest p the design can reach (exact: share of the most
extreme relabelings; random:
1/(n_perm+1)): with few animals no difference can be significant.
"""
function batch_difference(A::_Cells, B::_Cells; paired::Bool, n_perm::Int=9999, nboot::Int=2000,
                          rng=Xoshiro(1), infer::Bool=true)
    n_perm > 0 && nboot >= 0 || throw(ArgumentError("require n_perm > 0 and nboot ≥ 0"))
    A, B = _contributing(A, B, paired)
    allu(C) = sort!(unique(u for d in values(C) for u in keys(d)); by=string)
    ua, ub = allu(A), allu(B)
    if paired && !isempty(ua)
        A, B = _pair_means(A, ua), _pair_means(B, ua)
    end
    obs = _band_stats(A, B, ua, ub; paired)
    nan = (mean_a=NaN, mean_b=NaN, diff=NaN, ci_lo=NaN, ci_hi=NaN, hedges_g=NaN, g_lo=NaN, g_hi=NaN,
           p=NaN, p_min=NaN, exact=false, bootstrap_valid_fraction=NaN, units_a=length(ua), units_b=length(ub))
    isfinite(obs.diff) || return nan
    if !infer || min(length(ua), length(ub)) < 2
        return merge(nan, (mean_a=obs.mean_a, mean_b=obs.mean_b, diff=obs.diff))
    end
    # permutation
    if paired
        signs, exact = _relabelings(length(ua), 0, true, n_perm, rng)
        differences = [B[1][u] - A[1][u] for u in ua]
        flip_stat(s) = mean(s[i] ? -d : d for (i,d) in enumerate(differences))
        null = [flip_stat(s) for s in signs]
    else
        pool = vcat([(u, 1) for u in ua], [(u, 2) for u in ub])
        # a unit keeps all its band values; only its batch label moves
        val(u, side, k) = (C = side == 1 ? A : B; haskey(C, k) ? get(C[k], u, nothing) : nothing)
        sets, exact = _relabelings(length(pool), length(ua), false, n_perm, rng)
        label_stat(set) = begin
            A2, B2 = _Cells(), _Cells()
            ina = falses(length(pool)); ina[set] .= true
            for k in union(keys(A), keys(B)), (i, (u, side)) in enumerate(pool)
                v = val(u, side, k)
                v === nothing && continue
                C = ina[i] ? A2 : B2
                haskey(C, k) || (C[k] = Dict{Any,Float64}())
                C[k][(u, side)] = v
            end
            na = [(u, s) for (i, (u, s)) in enumerate(pool) if ina[i]]
            nb = [(u, s) for (i, (u, s)) in enumerate(pool) if !ina[i]]
            _band_stats(A2, B2, na, nb; paired=false).diff
        end
        null = [label_stat(s) for s in sets]
    end
    null = filter(isfinite, null)
    isempty(null) && return merge(nan, (mean_a=obs.mean_a, mean_b=obs.mean_b, diff=obs.diff))
    tol = 1e-12 * max(1.0, abs(obs.diff))
    nge = count(d -> abs(d) >= abs(obs.diff) - tol, null)
    p = exact ? nge / length(null) : (1 + nge) / (1 + length(null))
    # Smallest attainable two-sided p for the observed data.
    big = maximum(abs, null)
    p_min = exact ? count(d -> abs(d) >= big - 1e-12 * max(1.0, big), null) / length(null) :
            1 / (1 + length(null))
    # bootstrap of animals within each batch
    bd, bg = Float64[], Float64[]
    for _ in 1:nboot
        ra = ua[rand(rng, 1:length(ua), length(ua))]
        rb = paired ? ra : ub[rand(rng, 1:length(ub), length(ub))]
        # _band_stats iterates the sampled indices, retaining repeated draws.
        s = _band_stats(A, B, ra, rb; paired)
        isfinite(s.diff) && push!(bd, s.diff)
        isfinite(s.g) && push!(bg, s.g)
    end
    q(v, x) = length(v) >= max(20, 0.95 * nboot) ? quantile(v, x) : NaN
    return (mean_a=obs.mean_a, mean_b=obs.mean_b, diff=obs.diff, ci_lo=q(bd, 0.025), ci_hi=q(bd, 0.975),
            hedges_g=obs.g, g_lo=isfinite(obs.g) ? q(bg, 0.025) : NaN,
            g_hi=isfinite(obs.g) ? q(bg, 0.975) : NaN, p=p, p_min=p_min, exact=exact,
            bootstrap_valid_fraction=nboot == 0 ? NaN : length(bd) / nboot,
            units_a=length(ua), units_b=length(ub))
end

# Match opportunity to detect a wave before exchanging mouse labels/signs. Draw
# without replacement, independently per cell, using a separate reproducible RNG.
# Keep original denominators and successes in the export for sensitivity analysis.
function _batch_cells(vals, level, proportion, paired, rng; balance=proportion)
    A, B = _Cells(), _Cells()
    limits = Dict{Int,Int}()
    if balance && !paired
        for ((_, k, _), v) in vals
            limits[k] = min(get(limits, k, length(v)), length(v))
        end
    end
    summaries = NamedTuple[]
    for key in sort!(collect(keys(vals)); by=x -> (x[2], string(x[3]), x[1]))
        side, k, u = key
        v = vals[key]
        n = length(v)
        if balance
            other = get(vals, (3-side, k, u), nothing)
            n = paired ? (other === nothing ? 0 : min(n, length(other))) : limits[k]
        end
        sample = n == length(v) ? v : v[randperm(rng, length(v))[1:n]]
        value = n == 0 ? NaN : proportion ? 100 * mean(sample) :
                level == "recording" ? mean(sample) : median(sample)
        C = side == 1 ? A : B
        get!(C, k, Dict{Any,Float64}())[u] = value
        push!(summaries, (; side, k, u, value, n, raw_n=length(v),
                          hits=proportion ? count(==(1), sample) : missing,
                          raw_hits=proportion ? count(==(1), v) : missing))
    end
    return A, B, summaries
end

"""
    compare_batches(files_a, files_b; channel=1, label_a="A", label_b="B", length_by=:n_syllables,
                    length_bins=BOUT_LENGTH_BINS, features, bout_features,
                    recording_features=BATCH_RECORDING_FEATURES, fdr=0.05, n_perm=9999,
                    nboot=2000, seed=1, design=:auto, outdir=nothing, pp=PipelineParams())
        -> (table, units, results, syllables, bouts, info)

Compare two batches of recordings. Each file is a path (any file of a recording, as in
`run_files`) or a NamedTuple `(path, channel=…, mouse_id=…)`. Without `mouse_id`, report descriptive differences between recordings only. If every mouse has recordings in both batches, the design is
**paired** (before / after): each mouse is compared with itself. If no mouse is in both, it is
**unpaired**. For partial overlap, request `design=:paired` explicitly to use only shared animals.

All recordings go through `run_files` together (one ISI threshold for all recordings without
`_bouts.jld`). Syllable and bout features are compared within bout-length bands, as in
`compare_files`, but with animals as the unit (see the top of `batches.jl`). Deviation
features use the band median (`f_abs_dev_band_pct`, `level_abs_dev_band_db`).

`table` has one row per feature: `level, feature, design, matched, mean_a, mean_b, diff,
ci_lo, ci_hi, hedges_g, g_lo, g_hi, p, p_min, exact, q, significant, units_a, units_b`.
`p_min` is the smallest p this number of animals can give, so a non-significant row with
`p_min > fdr` means "untestable here", not "no change". `units` holds the per-animal,
per-band values that were compared (for plotting). With `outdir`, writes `syllables.csv`,
`bouts.csv`, `files.csv` (with `batch` and `unit`), `batch_compare.csv` and `batch_units.csv`.
Use `significant_changes(table)` to select the significant rows.
"""
function compare_batches(files_a::AbstractVector, files_b::AbstractVector; channel::Int=1,
                         label_a::AbstractString="A", label_b::AbstractString="B",
                         length_by::Symbol=:n_syllables, length_bins=BOUT_LENGTH_BINS,
                         features=nothing, bout_features=COMPARE_BOUT_FEATURES,
                         recording_features=BATCH_RECORDING_FEATURES, fdr::Real=0.05,
                         n_perm::Int=9999, nboot::Int=2000, seed::Int=1, outdir=nothing,
                         design::Symbol=:auto, pp::PipelineParams=PipelineParams())
    (isempty(files_a) || isempty(files_b)) && throw(ArgumentError("each batch needs at least one recording"))
    label_a == label_b && throw(ArgumentError("the two batches need different labels"))
    0 < fdr <= 1 || throw(ArgumentError("require 0 < fdr ≤ 1"))
    design in (:auto, :paired, :unpaired) || throw(ArgumentError("unknown design"))
    features === nothing && (features = _default_features(pp))
    entry(f) = f isa AbstractString ? (path=String(f),) : f
    ea, eb = entry.(files_a), entry.(files_b)
    has_mouse = [haskey(e, :mouse_id) for e in vcat(ea, eb)]
    any(has_mouse) && !all(has_mouse) && throw(ArgumentError("give mouse_id for every recording or for none"))
    identified = all(has_mouse)
    entries = vcat(ea, eb)
    side_rec = vcat(fill(1, length(ea)), fill(2, length(eb)))
    function unit(i, e)
        identified || return "recording-$i"
        id = e.mouse_id
        (isnothing(id) || ismissing(id) || isempty(strip(string(id)))) &&
            throw(ArgumentError("empty mouse_id at $(e.path)"))
        return id isa AbstractString ? String(strip(id)) : id
    end
    units_rec = [unit(i, e) for (i, e) in enumerate(entries)]
    length(unique(units_rec)) == length(unique(string.(units_rec))) ||
        throw(ArgumentError("ambiguous mouse_id types; use consistent identifiers"))
    ma, mb = Set(units_rec[side_rec .== 1]), Set(units_rec[side_rec .== 2])
    shared = intersect(ma, mb)
    design == :paired && isempty(shared) && throw(ArgumentError("paired design requires shared mouse IDs"))
    design == :unpaired && !isempty(shared) && throw(ArgumentError("unpaired design has shared mouse IDs"))
    paired = !isempty(shared)
    if paired && ma != mb
        design == :auto && throw(ArgumentError("partial overlap in mouse IDs; specify design=:paired to use common animals"))
        @warn "paired design: excluded one-sided IDs" excluded=setdiff(union(ma, mb), shared)
    end
    identified || @warn "No mouse IDs: descriptive recording comparison only"
    design_label = !identified ? "recording" : paired ? "paired" : "unpaired"
    files = [(path=String(e.path), channel=get(e, :channel, channel), mouse_id=units_rec[i],
              batch_id=get(e, :technical_batch, get(e, :batch_id, 1)),
              group=side_rec[i] == 1 ? String(label_a) : String(label_b))
             for (i, e) in enumerate(entries)]
    results, syl, bts, info = run_files(files; outdir=nothing, pp, allow_multiple_channels=false)
    if length_bins !== nothing && (length_by !== :n_syllables || collect(length_bins) != collect(BOUT_LENGTH_BINS))
        syl = band_deviation(syl, bts; edges=length_bins, length_by)
    end
    boutlen = Dict((b.file_index, b.bout) => Float64(getproperty(b, length_by)) for b in bts)
    edges = length_bins === nothing ? (-Inf,) : length_bins
    bandof(x) = length_bins === nothing ? 1 : length_bin(x, edges)
    swap = Dict(:f_abs_dev_pct => :f_abs_dev_band_pct, :level_abs_dev_db => :level_abs_dev_band_db)
    rng = Xoshiro(seed)
    balance_seed = rand(rng, UInt64)
    table, units = NamedTuple[], NamedTuple[]
    val(r, f) = hasproperty(r, f) && getproperty(r, f) isa Real ? Float64(getproperty(r, f)) : NaN
    function add(level, f, rows, band_of_row; matched)
        vals = Dict{Tuple{Int,Int,Any},Vector{Float64}}()        # (side, band, unit) → values
        for r in rows
            v = val(r, f)
            isfinite(v) || continue
            k = band_of_row(r)
            k == 0 && continue
            fi = r.file_index
            push!(get!(vals, (side_rec[fi], k, units_rec[fi]), Float64[]), v)
        end
        prop = f in PROPORTION_FEATURES
        balance = prop && identified
        A, B, summaries = _batch_cells(vals, level, prop, paired, Xoshiro(balance_seed); balance)
        ca, cb = _contributing(A, B, paired)
        eligible(side) = length(unique(r.u for r in summaries if r.side == side))
        s = batch_difference(ca, cb; paired, n_perm, nboot, rng, infer=identified)
        # Per-side weights reproduce the contribution of each included value to the mean.
        w(k) = length(ca[k]) * length(cb[k]) / (length(ca[k]) + length(cb[k]))
        total = sum(w, keys(ca); init=0.0)
        for r in summaries
            side, k, u = r.side, r.k, r.u
            C = side == 1 ? ca : cb
            used = haskey(C, k) && haskey(C[k], u)
            weight = !used ? 0.0 : paired ? 1 / (s.units_a * count(d -> haskey(d, u), values(C))) :
                     w(k) / total / length(C[k])
            push!(units, (level=level, feature=String(f), batch=side == 1 ? String(label_a) : String(label_b),
                          unit=string(u), band=matched ? length_bin_label(k, edges; integer=length_by === :n_syllables) : "all",
                          value=r.value, included=used, weight=weight,
                          band_units_a=haskey(ca, k) ? length(ca[k]) : 0,
                          band_units_b=haskey(cb, k) ? length(cb[k]) : 0, n=used ? r.n : 0,
                          hits=prop && used ? r.hits : missing, raw_n=r.raw_n, raw_hits=r.raw_hits))
        end
        push!(table, merge((level=level, feature=String(f), design=design_label,
                            matched=matched ? "$(length_by) bands" : "", seed=seed,
                            enrolled_a=length(ma), enrolled_b=length(mb),
                            eligible_a=eligible(1), eligible_b=eligible(2),
                            balanced_bouts=balance, effect_type=paired ? "Cohen dz" : "Hedges g"), s))
    end
    match = length_bins !== nothing
    syl_band(r) = r.bout == 0 || !haskey(boutlen, (r.file_index, r.bout)) ? 0 : bandof(boutlen[(r.file_index, r.bout)])
    rec_rows = file_table(results, syl, bts; threshold_s=info.threshold_s, wave_alpha=pp.wave_alpha)
    for f in recording_features
        # a bout-length band that holds no bout in any recording has nothing to compare
        f in BOUT_SHARE_FEATURES && all(r -> !(getproperty(r, f) > 0), rec_rows) && continue
        add("recording", f, rec_rows, r -> 1; matched=false)
    end
    for f in features
        add("syllable", match ? get(swap, f, f) : f, syl, match ? syl_band : (r -> 1); matched=match)
    end
    for f in bout_features
        m = match && !(f in LENGTH_FEATURES)
        add("bout", f, bts, m ? (r -> bandof(Float64(getproperty(r, length_by)))) : (r -> 1); matched=m)
    end
    q = bh_qvalues([r.p for r in table])
    table = [merge(r, (q=q[i], significant=isfinite(q[i]) && q[i] <= fdr)) for (i, r) in enumerate(table)]
    # all features at once: joint test + latent map (cartography.jl); not part of the FDR family
    # "all" leaves out the bout-length shares: they sum to 100 (compositional) and bout length
    # is already in the profile through n_syllables / duration_s
    all_feats = Tuple(unique(Symbol(u.feature) for u in units if !(Symbol(u.feature) in BOUT_SHARE_FEATURES)))
    sets = (("all", all_feats), ("sequence pattern", RHYTHM_FEATURES))
    carto = [batch_cartography(units; label_a, label_b, paired, features=fs, name=nm, n_perm,
                               rng=Xoshiro(hash((seed, nm))), infer=identified) for (nm, fs) in sets]
    bout_sets = ([f for f in bout_features if !(f in LENGTH_FEATURES)], collect(RHYTHM_FEATURES))
    bmaps = [bout_map(bts, side_rec, units_rec; features=fs, bandof, length_by, rng=Xoshiro(hash((seed, i))))
             for (i, fs) in enumerate(bout_sets)]
    if outdir !== nothing
        mkpath(outdir)
        pp.adjust_quality && CSV.write(joinpath(outdir, "quality_fits.csv"), info.quality_fits)
        CSV.write(joinpath(outdir, "syllables.csv"), syl)
        CSV.write(joinpath(outdir, "bouts.csv"), bts)
        CSV.write(joinpath(outdir, "files.csv"),
                  [merge(r, (design=design_label, batch=side_rec[r.file_index] == 1 ? String(label_a) : String(label_b),
                             unit=string(units_rec[r.file_index]))) for r in rec_rows])
        CSV.write(joinpath(outdir, "batch_compare.csv"), table)
        CSV.write(joinpath(outdir, "batch_units.csv"), units)
        lab(s) = s == 1 ? String(label_a) : String(label_b)
        CSV.write(joinpath(outdir, "batch_multivariate.csv"),
                  [(set=c.name, design=design_label, n_features=length(c.features), p=c.p, p_min=c.p_min,
                    exact=c.exact, distance=c.distance, rms_shift_sd=c.rms_shift_sd, spread_a=c.spread_a,
                    spread_b=c.spread_b, spread_p=c.spread_p, units_a=c.units_a, units_b=c.units_b,
                    pc1_explained=c.explained[1], pc2_explained=c.explained[2]) for c in carto])
        CSV.write(joinpath(outdir, "batch_map.csv"),
                  [(set=c.name, batch=lab(pt[1]), unit=pt[2], pc1=c.coords[i, 1], pc2=c.coords[i, 2])
                   for c in carto for (i, pt) in enumerate(c.points)])
        tot(c) = sum(abs2, c.shift)
        CSV.write(joinpath(outdir, "batch_map_features.csv"),
                  [(set=c.name, feature=f, coverage=c.coverage[j], shift_sd=c.shift[j],
                    contribution_pct=tot(c) > 0 ? 100 * c.shift[j]^2 / tot(c) : NaN,
                    pc1_loading=c.loadings[j, 1], pc2_loading=c.loadings[j, 2])
                   for c in carto for (j, f) in enumerate(c.features)])
    end
    info = merge(info, (design=design_label, fdr=Float64(fdr), enrolled_a=length(ma), enrolled_b=length(mb),
                        cartography=carto, bout_maps=bmaps))
    return table, units, results, syl, bts, info
end

"""
    significant_changes(table; fdr=nothing) -> rows

The rows of `compare_batches`' table with q ≤ fdr (default: the fdr the table was made with,
i.e. its `significant` column), most significant first (by q, then |Hedges' g|).
"""
function significant_changes(table::AbstractVector; fdr=nothing)
    keep = [r for r in table if fdr === nothing ? r.significant : (isfinite(r.q) && r.q <= fdr)]
    return sort(keep; by=r -> (r.q, -abs(isfinite(r.hedges_g) ? r.hedges_g : 0.0)))
end
