using Test, Random, Statistics

# units rows as compare_batches makes them; band "all" unless given
function _carto_units(VA, VB; paired=false, bands=nothing)
    rows = NamedTuple[]
    for (s, V) in ((1, VA), (2, VB)), i in 1:size(V, 1), j in 1:size(V, 2)
        u = paired ? "m$i" : (s == 1 ? "a$i" : "b$i")
        push!(rows, (level="bout", feature="f$j", batch=s == 1 ? "A" : "B", unit=u,
                     band=bands === nothing ? "all" : bands[s][i], value=V[i, j], included=true))
    end
    return rows
end
_carto(VA, VB; paired=false, bands=nothing, kw...) =
    batch_cartography(_carto_units(VA, VB; paired, bands); label_a="A", label_b="B", paired, kw...)

@testset "cartography: profiles and joint test" begin
    rng = Xoshiro(2)
    # exact enumeration and p_min, as in the single-feature test
    VA, VB = randn(rng, 4, 6), randn(rng, 4, 6) .+ 3
    c = _carto(VA, VB)
    @test c.exact && c.p_min ≈ 2 / 70 && c.p ≈ 2 / 70
    @test length(c.features) == 6 && c.units_a == 4 && c.units_b == 4
    @test c.distance ≈ sqrt(sum(abs2, c.shift)) && c.rms_shift_sd ≈ c.distance / sqrt(6)
    @test all(>(0), c.shift)                                   # B higher on every column
    # null: about 5 % false positives
    hits = count(_carto(randn(rng, 6, 10), randn(rng, 6, 10); n_perm=199, rng=Xoshiro(rand(rng, UInt))).p <= 0.05
                 for _ in 1:150)
    @test hits / 150 < 0.11
    # paired removes mouse offsets
    off = 3 .* randn(rng, 7, 8)
    a, b = off .+ 0.2randn(rng, 7, 8), off .+ 0.2randn(rng, 7, 8) .+ 0.5
    @test _carto(a, b; paired=true).p <= 2 / 128 + 1e-12
    @test _carto(a, b).p > 0.2
    # a spread difference alone is flagged by spread_p
    s = _carto(randn(rng, 8, 10), 3 .* randn(rng, 8, 10); n_perm=499)
    @test s.spread_p <= 0.05 && s.spread_b > s.spread_a
    # without inference (no mouse IDs): descriptive only
    d = _carto(VA, VB; infer=false)
    @test isnan(d.p) && isfinite(d.distance)
end

@testset "cartography: band z-scores cancel bout length" begin
    # the feature depends on the band only; B's animals sit in the long band more often,
    # but within each band A and B are alike → no shift
    rng = Xoshiro(4)
    na = 8
    bands = (["short", "short", "short", "short", "short", "short", "long", "long"],
             ["short", "short", "long", "long", "long", "long", "long", "long"])
    val(b) = b == "long" ? 10.0 : 0.0
    VA = [val(bands[1][i]) + 0.3randn(rng) for i in 1:na, j in 1:3]
    VB = [val(bands[2][i]) + 0.3randn(rng) for i in 1:na, j in 1:3]
    c = _carto(VA, VB; bands)
    @test c.rms_shift_sd < 0.8 && c.p > 0.05
    # pooling the bands instead (one band for all) shows a large spurious shift
    pooled = _carto(VA, VB)
    @test pooled.rms_shift_sd > 0.9 && pooled.rms_shift_sd > 1.5 * c.rms_shift_sd
    # coverage: a column present for too few points is left out
    rows = _carto_units(VA, VB)
    rows = [r for r in rows if !(r.feature == "f3" && r.unit in ("a1", "a2", "a3", "a4", "a5", "b1", "b2", "b3", "b4"))]
    pts, feats, Z, cov = batch_profiles(rows; label_a="A", label_b="B")
    @test feats == ["f1", "f2"]
    pts, feats, Z, cov = batch_profiles(rows; label_a="A", label_b="B", min_coverage=0.4)
    @test feats == ["f1", "f2", "f3"] && cov[3] ≈ 7 / 16
end

@testset "latent map" begin
    rng = Xoshiro(8)
    t = randn(rng, 30)
    Z = hcat(t, 2t, -t, 0.01randn(rng, 30))          # one dominant direction
    coords, load, ex = latent_map(Z)
    @test ex[1] > 0.99
    @test abs(cor(coords[:, 1], t)) > 0.999
    @test maximum(abs.(load[:, 1])) == load[2, 1]     # sign convention: largest loading positive
    @test abs(load[2, 1]) ≈ 2 / sqrt(6) atol = 0.01
    c1, _, _ = latent_map(zeros(1, 3))
    @test all(isnan, c1)
end
