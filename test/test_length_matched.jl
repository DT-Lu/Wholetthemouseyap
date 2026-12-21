using Test, Random, Statistics

@testset "length bands" begin
    e = BOUT_LENGTH_BINS
    @test length_bin.([0, 1, 3, 4, 7, 8, 63, 64, 500], Ref(e)) == [0, 1, 1, 2, 2, 3, 5, 6, 6]
    @test length_bin(NaN, e) == 0
    @test [length_bin_label(k, e) for k in 1:6] == ["1–3", "4–7", "8–15", "16–31", "32–63", "64+"]
    @test length_bin_label(1, (0.5, 1.0); integer=false) == "[0.5, 1.0)"
end

@testset "length-matched difference" begin
    rng = Xoshiro(4)
    # the same length → feature relation in both recordings, but B's bouts are longer
    la = Float64.(rand(rng, 4:15, 300)); lb = Float64.(rand(rng, 8:40, 300))
    feat(l) = log(l) + 0.1randn(rng)
    va, vb = feat.(la), feat.(lb)
    pooled = median(vb) - median(va)
    m = length_matched_difference(va, la, vb, lb; rng=Xoshiro(1), nboot=500)
    @test pooled > 0.5                              # whole-bout comparison: a spurious effect
    @test abs(m.diff) < 0.12 && m.ci_lo < 0 < m.ci_hi  # within bands: none (bands are coarse)
    @test m.diff ≈ m.median_b - m.median_a
    @test [b.band for b in m.bands] == ["8–15"]     # 4–7 has no B bouts, 16+ no A bouts
    inband(l) = 8 <= l < 16
    @test m.n_a == count(inband, la) && m.n_b == count(inband, lb)
    # a real shift within every band is recovered
    m2 = length_matched_difference(va, la, vb .+ 1, lb; rng=Xoshiro(1), nboot=500)
    @test m2.diff ≈ m.diff + 1 atol=1e-9
    @test m2.cliffs_delta > 0.9
    # no shared band → NaN
    m3 = length_matched_difference([1.0, 2.0], [2.0, 3.0], [1.0], [50.0]; nboot=10)
    @test isnan(m3.diff) && m3.n_a == 0 && isempty(m3.bands)
end
