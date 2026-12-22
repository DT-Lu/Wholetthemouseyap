# Comparing two batches of recordings (several files per batch).
#
# The unit of comparison is the ANIMAL (`mouse_id`; without it every recording is its own
# animal): syllables and bouts of one animal are not independent samples, so testing them as
# if they were makes almost any difference "significant".
#
#   1. per animal and bout-length band: median of its syllables' / bouts' values (all its
#      recordings in that batch pooled; for 0/1 columns such as `f_is_wave`: the % of its bouts
#      with 1); recording-level features: mean over its recordings
#   2. per band: mean over animals of batch B − mean over animals of batch A (paired: mean over
#      mice of their own B − A), bands averaged with weight nA·nB/(nA+nB) (paired: n mice)
#   3. p: permutation test over animals (unpaired: batch labels shuffled across animals; paired:
#      each mouse's B − A sign flipped), exact when the number of relabelings is ≤ n_perm
#   4. CI of the difference and of Hedges' g: bootstrap of animals within each batch
#   5. q: Benjamini–Hochberg false discovery rate over all features; significant = q ≤ fdr

const BATCH_RECORDING_FEATURES = (:syllables_per_min, :bouts_per_min)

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
    return (diff=D / W, g=WG > 0 ? G / WG : NaN, mean_a=ma / W, mean_b=mb / W)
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

"""
    batch_difference(cells_a, cells_b; paired, n_perm=9999, nboot=2000, rng)

B − A over animals for one feature. `cells_a[band][unit] = value` (the unit's median in that
band). Returns `(mean_a, mean_b, diff, ci_lo, ci_hi, hedges_g, g_lo, g_hi, p, p_min, exact,
units_a, units_b)`. `p_min` is the smallest p the design can reach (exact: share of the most
extreme relabelings, at least 2 / number of relabelings for a two-sided test; random:
1/(n_perm+1)): with few animals no difference can be significant.
"""
function batch_difference(A::_Cells, B::_Cells; paired::Bool, n_perm::Int=9999, nboot::Int=2000,
                          rng=Xoshiro(1))
    allu(C) = unique(u for (_, d) in C for u in keys(d))
    ua, ub = allu(A), allu(B)
    if paired
        ua = intersect(ua, ub); ub = ua
    end
    obs = _band_stats(A, B, ua, ub; paired)
    nan = (mean_a=NaN, mean_b=NaN, diff=NaN, ci_lo=NaN, ci_hi=NaN, hedges_g=NaN, g_lo=NaN, g_hi=NaN,
           p=NaN, p_min=NaN, exact=false, units_a=length(ua), units_b=length(ub))
    isfinite(obs.diff) || return nan
    # permutation
    if paired
        signs, exact = _relabelings(length(ua), 0, true, n_perm, rng)
        flip_stat(s) = begin
            # flipping a mouse = swapping its A and B values
            A2, B2 = _Cells(), _Cells()
            for k in intersect(keys(A), keys(B))          # a band in one batch has no pairs
                A2[k], B2[k] = Dict{Any,Float64}(), Dict{Any,Float64}()
                for (i, u) in enumerate(ua)
                    haskey(A[k], u) && haskey(B[k], u) || continue
                    a, b = s[i] ? (B[k][u], A[k][u]) : (A[k][u], B[k][u])
                    A2[k][u], B2[k][u] = a, b
                end
            end
            _band_stats(A2, B2, ua, ua; paired=true).diff
        end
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
    tol = 1e-12 * max(1.0, abs(obs.diff))
    nge = count(d -> abs(d) >= abs(obs.diff) - tol, null)
    p = exact ? nge / length(null) : (1 + nge) / (1 + length(null))
    # the smallest p reachable: the most extreme relabelings (two-sided, so at least the
    # observed one and its mirror image) over all of them
    big = maximum(abs, null)
    p_min = exact ? count(d -> abs(d) >= big - 1e-12 * max(1.0, big), null) / length(null) :
            1 / (1 + length(null))
    # bootstrap of animals within each batch
    bd, bg = Float64[], Float64[]
    for _ in 1:nboot
        ra = ua[rand(rng, 1:length(ua), length(ua))]
        rb = paired ? ra : ub[rand(rng, 1:length(ub), length(ub))]
        # duplicated units need distinct keys: rebuild cells with an index per draw
        A2, B2 = _Cells(), _Cells()
        for (C, C2, r) in ((A, A2, ra), (B, B2, rb)), k in keys(C)
            C2[k] = Dict{Any,Float64}()
            for (i, u) in enumerate(r)
                haskey(C[k], u) && (C2[k][(i, u)] = C[k][u])
            end
        end
        s = _band_stats(A2, B2, [(i, u) for (i, u) in enumerate(ra)], [(i, u) for (i, u) in enumerate(rb)]; paired)
        isfinite(s.diff) && push!(bd, s.diff)
        isfinite(s.g) && push!(bg, s.g)
    end
    q(v, x) = length(v) >= 20 ? quantile(v, x) : NaN
    return (mean_a=obs.mean_a, mean_b=obs.mean_b, diff=obs.diff, ci_lo=q(bd, 0.025), ci_hi=q(bd, 0.975),
            hedges_g=obs.g, g_lo=q(bg, 0.025), g_hi=q(bg, 0.975), p=p, p_min=p_min, exact=exact,
            units_a=length(ua), units_b=length(ub))
end

"""
    compare_batches(files_a, files_b; channel=1, label_a="A", label_b="B", length_by=:n_syllables,
                    length_bins=BOUT_LENGTH_BINS, features, bout_features,
                    recording_features=BATCH_RECORDING_FEATURES, fdr=0.05, n_perm=9999,
                    nboot=2000, seed=1, outdir=nothing, pp=PipelineParams())
        -> (table, units, results, syllables, bouts, info)

Compare two batches of recordings. Each file is a path (any file of a recording, as in
`run_files`) or a NamedTuple `(path, channel=…, mouse_id=…)`. **Without `mouse_id`, every
recording is its own animal.** If every mouse has recordings in both batches, the design is
**paired** (before / after): each mouse is compared with itself. If no mouse is in both, it is
**unpaired**. With partial overlap, the paired design is used on the mice in both batches; the
other mice are left out, with a warning.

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
                         features=COMPARE_SYLLABLE_FEATURES, bout_features=COMPARE_BOUT_FEATURES,
                         recording_features=BATCH_RECORDING_FEATURES, fdr::Real=0.05,
                         n_perm::Int=9999, nboot::Int=2000, seed::Int=1, outdir=nothing,
                         pp::PipelineParams=PipelineParams())
    (isempty(files_a) || isempty(files_b)) && throw(ArgumentError("each batch needs at least one recording"))
    label_a == label_b && throw(ArgumentError("the two batches need different labels"))
    entry(f) = f isa AbstractString ? (path=String(f),) : f
    ea, eb = entry.(files_a), entry.(files_b)
    has_mouse = [haskey(e, :mouse_id) for e in vcat(ea, eb)]
    any(has_mouse) && !all(has_mouse) && throw(ArgumentError("give mouse_id for every recording or for none"))
    # unit of each recording: its mouse, or the recording itself
    unit(e, side, i) = all(has_mouse) ? e.mouse_id : "$(side == 1 ? label_a : label_b):$i"
    units_rec = vcat([unit(e, 1, i) for (i, e) in enumerate(ea)], [unit(e, 2, i) for (i, e) in enumerate(eb)])
    side_rec = vcat(fill(1, length(ea)), fill(2, length(eb)))
    ma, mb = Set(units_rec[side_rec .== 1]), Set(units_rec[side_rec .== 2])
    shared = intersect(ma, mb)
    paired = !isempty(shared)
    if paired && (length(shared) < length(ma) || length(shared) < length(mb))
        @warn "paired design: mice only in one batch are left out: $(sort(collect(setdiff(union(ma, mb), shared)); by=string))"
    end
    design = paired ? "paired" : "unpaired"
    files = [merge((path=String(e.path), channel=get(e, :channel, channel),
                    mouse_id=i, batch_id=side_rec[i], group=side_rec[i] == 1 ? String(label_a) : String(label_b)),
                   (;)) for (i, e) in enumerate(vcat(ea, eb))]
    results, syl, bts, info = run_files(files; outdir=nothing, pp)
    if length_bins !== nothing && (length_by !== :n_syllables || collect(length_bins) != collect(BOUT_LENGTH_BINS))
        syl = band_deviation(syl, bts; edges=length_bins, length_by)
    end
    side_of = Dict(fi => side_rec[fi] for fi in eachindex(side_rec))
    unit_of = Dict(fi => units_rec[fi] for fi in eachindex(units_rec))
    boutlen = Dict((b.file_index, b.bout) => Float64(getproperty(b, length_by)) for b in bts)
    edges = length_bins === nothing ? (-Inf,) : length_bins
    bandof(x) = length_bins === nothing ? 1 : length_bin(x, edges)
    swap = Dict(:f_abs_dev_pct => :f_abs_dev_band_pct, :level_abs_dev_db => :level_abs_dev_band_db)
    rng = Xoshiro(seed)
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
            push!(get!(vals, (side_of[fi], k, unit_of[fi]), Float64[]), v)
        end
        A, B = _Cells(), _Cells()
        for ((side, k, u), v) in vals
            C = side == 1 ? A : B
            haskey(C, k) || (C[k] = Dict{Any,Float64}())
            C[k][u] = level == "recording" ? mean(v) : f in PROPORTION_FEATURES ? 100 * mean(v) : median(v)
            push!(units, (level=level, feature=String(f), batch=side == 1 ? String(label_a) : String(label_b),
                          unit=string(u), band=matched ? length_bin_label(k, edges; integer=length_by === :n_syllables) : "all",
                          value=C[k][u], n=length(v)))
        end
        s = batch_difference(A, B; paired, n_perm, nboot, rng)
        push!(table, merge((level=level, feature=String(f), design=design,
                            matched=matched ? "$(length_by) bands" : ""), s))
    end
    match = length_bins !== nothing
    syl_band(r) = r.bout == 0 || !haskey(boutlen, (r.file_index, r.bout)) ? 0 : bandof(boutlen[(r.file_index, r.bout)])
    rec_rows = file_table(results, syl, bts; threshold_s=info.threshold_s, wave_alpha=pp.wave_alpha)
    for f in recording_features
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
    if outdir !== nothing
        mkpath(outdir)
        CSV.write(joinpath(outdir, "syllables.csv"), syl)
        CSV.write(joinpath(outdir, "bouts.csv"), bts)
        CSV.write(joinpath(outdir, "files.csv"),
                  [merge(r, (batch=side_rec[r.file_index] == 1 ? String(label_a) : String(label_b),
                             unit=string(units_rec[r.file_index]))) for r in rec_rows])
        CSV.write(joinpath(outdir, "batch_compare.csv"), table)
        CSV.write(joinpath(outdir, "batch_units.csv"), units)
    end
    return table, units, results, syl, bts, merge(info, (design=design, fdr=Float64(fdr)))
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
