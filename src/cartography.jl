# Cartography: all compared features at once, per animal ("transversal" test + latent map).
#
#   profile   one point per animal and batch (paired: the same mouse appears once per batch).
#             Each feature is z-scored WITHIN each bout-length band over all points, then averaged
#             over the bands the point has: band (length) differences cancel, as in the
#             length-matched single-feature tests. Features present for < min_coverage of the
#             points are left out; a missing value elsewhere is 0 (= the band mean).
#   test      statistic: squared distance between the batch centroids, ‖Δ‖². Unpaired: batch
#             labels permuted across animals (for two groups this gives PERMANOVA's p on
#             Euclidean distances); paired: each mouse's B − A profile sign-flipped. The
#             standardisation never looks at the labels, so permutations stay valid.
#   spread    mean distance of a batch's points to their own centroid; unpaired, a permutation
#             test of the difference. A spread difference alone can make centroids look apart.
#   map       PCA of the profiles (unsupervised: the axes are not chosen to separate batches).
#
# Correlated features (f_min / center / f_max) count several times in ‖Δ‖²: the test asks
# "does the profile move", weighting each column equally, not "how many independent changes".

"""Sequence-pattern metrics (bout level): alternation, wave and zigzag shares, wave rate."""
const RHYTHM_FEATURES = (:f_neighbour_corr, :f_is_wave, :f_is_zigzag, :f_wave_hz,
                         :level_neighbour_corr, :level_is_wave, :level_is_zigzag, :level_wave_hz)

"""
    batch_profiles(units; label_a, label_b, features=nothing, min_coverage=0.5)
        -> (points, features, Z, coverage)

Animal profiles from `compare_batches`' `units` rows (only `included` values). `points` are
`(side, unit)` with side 1 = A, 2 = B; `Z[i, j]` is point i's band-averaged z-score of feature j.
"""
function batch_profiles(units; label_a::AbstractString, label_b::AbstractString, features=nothing,
                        min_coverage::Real=0.5)
    keep(r) = (!hasproperty(r, :included) || r.included === true) && r.value isa Real && isfinite(r.value) &&
              (features === nothing || Symbol(r.feature) in features)
    rows = [r for r in units if keep(r)]
    side(b) = String(b) == label_a ? 1 : String(b) == label_b ? 2 : 0
    pts = sort!(unique((side(r.batch), string(r.unit)) for r in rows if side(r.batch) > 0); by=p -> (p[1], p[2]))
    pix = Dict(p => i for (i, p) in enumerate(pts))
    feats = sort!(unique(String(r.feature) for r in rows))
    # z within (feature, band), then mean over bands per point
    zs = Dict{Tuple{Int,String},Vector{Float64}}()
    for f in feats, b in unique(r.band for r in rows if r.feature == f)
        cell = [r for r in rows if r.feature == f && r.band == b && side(r.batch) > 0]
        v = Float64[r.value for r in cell]
        length(v) >= 3 || continue
        s = std(v)
        s > 1e-12 * max(1.0, abs(mean(v))) || continue
        for (r, x) in zip(cell, v)
            push!(get!(zs, (pix[(side(r.batch), string(r.unit))], f), Float64[]), (x - mean(v)) / s)
        end
    end
    cov = [count(i -> haskey(zs, (i, f)), eachindex(pts)) / max(1, length(pts)) for f in feats]
    use = findall(c -> c >= min_coverage, cov)
    feats, cov = feats[use], cov[use]
    Z = [haskey(zs, (i, f)) ? mean(zs[(i, f)]) : 0.0 for i in eachindex(pts), f in feats]
    return pts, feats, Z, cov
end

_centroid_gap(Z, ina) = (d = vec(mean(Z[.!ina, :]; dims=1) .- mean(Z[ina, :]; dims=1)); d)
function _spread(Z, rows)
    c = mean(Z[rows, :]; dims=1)
    return mean(sqrt(sum(abs2, Z[i, :] .- vec(c))) for i in findall(rows))
end

"""
    multivariate_difference(points, Z; paired, n_perm=9999, rng, infer=true)

Joint test over all profile columns (see the top of `cartography.jl`). Returns
`(p, p_min, exact, distance, rms_shift_sd, shift, spread_a, spread_b, spread_p, units_a, units_b)`:
`distance` = ‖Δ‖ (pooled-SD units summed over columns), `rms_shift_sd` = ‖Δ‖/√columns (the
typical per-feature shift in SD), `shift` = Δ per column (B − A).
"""
function multivariate_difference(points, Z::AbstractMatrix; paired::Bool, n_perm::Int=9999,
                                 rng=Xoshiro(1), infer::Bool=true)
    m = size(Z, 2)
    side = [p[1] for p in points]
    na, nb = count(==(1), side), count(==(2), side)
    nanres = (p=NaN, p_min=NaN, exact=false, distance=NaN, rms_shift_sd=NaN, shift=fill(NaN, m),
              spread_a=NaN, spread_b=NaN, spread_p=NaN, units_a=na, units_b=nb)
    (m == 0 || na == 0 || nb == 0) && return nanres
    if paired
        ids = sort!(intersect([p[2] for p in points if p[1] == 1], [p[2] for p in points if p[1] == 2]))
        row(s, u) = findfirst(p -> p == (s, u), points)
        D = isempty(ids) ? zeros(0, m) : reduce(vcat, [(Z[row(2, u), :] .- Z[row(1, u), :])' for u in ids])
        isempty(ids) && return nanres
        shift = vec(mean(D; dims=1))
        ina = side .== 1
        res = (distance=sqrt(sum(abs2, shift)), rms_shift_sd=sqrt(sum(abs2, shift) / m), shift=shift,
               spread_a=_spread(Z, ina), spread_b=_spread(Z, .!ina), units_a=length(ids), units_b=length(ids))
        (infer && length(ids) >= 2) || return merge(nanres, res)
        signs, exact = _relabelings(length(ids), 0, true, n_perm, rng)
        stat(s) = sum(abs2, vec(mean([s[i] ? -D[i, :] : D[i, :] for i in eachindex(ids)])))
        null = [stat(s) for s in signs]
        obs = sum(abs2, shift)
        spread_p = NaN
    else
        ina = side .== 1
        shift = _centroid_gap(Z, ina)
        res = (distance=sqrt(sum(abs2, shift)), rms_shift_sd=sqrt(sum(abs2, shift) / m), shift=shift,
               spread_a=_spread(Z, ina), spread_b=_spread(Z, .!ina), units_a=na, units_b=nb)
        (infer && min(na, nb) >= 2) || return merge(nanres, res)
        sets, exact = _relabelings(length(points), na, false, n_perm, rng)
        mask(set) = (x = falses(length(points)); x[set] .= true; x)
        null = [sum(abs2, _centroid_gap(Z, mask(s))) for s in sets]
        obs = sum(abs2, shift)
        # spread: |spread_B − spread_A| under the same relabelings
        sobs = abs(res.spread_b - res.spread_a)
        snull = [(x = mask(s); abs(_spread(Z, .!x) - _spread(Z, x))) for s in sets]
        tol = 1e-12 * max(1.0, sobs)
        sge = count(>=(sobs - tol), snull)
        spread_p = exact ? sge / length(snull) : (1 + sge) / (1 + length(snull))
    end
    tol = 1e-12 * max(1.0, obs)
    nge = count(>=(obs - tol), null)
    p = exact ? nge / length(null) : (1 + nge) / (1 + length(null))
    big = maximum(null)
    p_min = exact ? count(>=(big - 1e-12 * max(1.0, big)), null) / length(null) : 1 / (1 + length(null))
    return merge(res, (p=p, p_min=p_min, exact=exact, spread_p=spread_p))
end

"""
    latent_map(Z; k=2) -> (coords, loadings, explained)

PCA of the profile matrix (columns centred): `coords` n × k, `loadings` columns × k (unit
vectors), `explained` share of the total variance per component.
"""
function latent_map(Z::AbstractMatrix; k::Int=2)
    n, m = size(Z)
    (n < 2 || m == 0) && return fill(NaN, n, k), fill(NaN, m, k), fill(NaN, k)
    X = Z .- mean(Z; dims=1)
    F = svd(X)
    r = min(k, length(F.S))
    tot = sum(abs2, F.S)
    coords = fill(0.0, n, k); load = fill(0.0, m, k); ex = fill(0.0, k)
    coords[:, 1:r] = F.U[:, 1:r] .* F.S[1:r]'
    load[:, 1:r] = F.V[:, 1:r]
    tot > 0 && (ex[1:r] = F.S[1:r] .^ 2 ./ tot)
    # sign convention: the largest |loading| of each component is positive (stable maps)
    for j in 1:r
        i = argmax(abs.(load[:, j]))
        if load[i, j] < 0
            load[:, j] .*= -1; coords[:, j] .*= -1
        end
    end
    return coords, load, ex
end

"""
    bout_map(bouts, side_of_file, unit_of_file; features, bandof, length_by, max_points=4000, rng)

Descriptive bout-level map: each bout a point, features z-scored within its length band over
all bouts (missing → 0), PCA. Bouts of one animal are not independent: no test here.
Returns `(coords, side, unit, features, loadings, explained)`.
"""
function bout_map(bouts, side_of_file, unit_of_file; features, bandof, length_by::Symbol=:n_syllables,
                  max_points::Int=4000, rng=Xoshiro(1))
    feats = [f for f in features if any(b -> hasproperty(b, f) && getproperty(b, f) isa Real &&
                                            isfinite(getproperty(b, f)), bouts)]
    val(b, f) = hasproperty(b, f) && getproperty(b, f) isa Real ? Float64(getproperty(b, f)) : NaN
    rows = [b for b in bouts if bandof(Float64(getproperty(b, length_by))) > 0 &&
                                any(f -> isfinite(val(b, f)), feats)]
    length(rows) > max_points && (rows = rows[sort(randperm(rng, length(rows))[1:max_points])])
    n, m = length(rows), length(feats)
    Z = zeros(n, m)
    bands = [bandof(Float64(getproperty(b, length_by))) for b in rows]
    for (j, f) in enumerate(feats), k in unique(bands)
        ii = findall(==(k), bands)
        v = [val(rows[i], f) for i in ii]
        ok = isfinite.(v)
        count(ok) >= 3 || continue
        mu, s = mean(v[ok]), std(v[ok])
        s > 1e-12 * max(1.0, abs(mu)) || continue
        for (i, x, o) in zip(ii, v, ok)
            o && (Z[i, j] = (x - mu) / s)
        end
    end
    coords, load, ex = latent_map(Z)
    return (coords=coords, side=[side_of_file[b.file_index] for b in rows],
            unit=[string(unit_of_file[b.file_index]) for b in rows], features=String.(feats),
            loadings=load, explained=ex)
end

"""
    batch_cartography(units; label_a, label_b, paired, features=nothing, name="all",
                      min_coverage=0.5, n_perm=9999, rng, infer=true)

Profiles, joint test and map for one feature set. Returns a NamedTuple with the test fields of
`multivariate_difference`, plus `name`, `features`, `coverage`, `points`, `coords`,
`loadings`, `explained`.
"""
function batch_cartography(units; label_a::AbstractString, label_b::AbstractString, paired::Bool,
                           features=nothing, name::AbstractString="all", min_coverage::Real=0.5,
                           n_perm::Int=9999, rng=Xoshiro(1), infer::Bool=true)
    pts, feats, Z, cov = batch_profiles(units; label_a, label_b, features, min_coverage)
    t = multivariate_difference(pts, Z; paired, n_perm, rng, infer)
    coords, load, ex = latent_map(Z)
    return merge(t, (name=String(name), features=feats, coverage=cov, points=pts, profiles=Z,
                     coords=coords, loadings=load, explained=ex))
end
