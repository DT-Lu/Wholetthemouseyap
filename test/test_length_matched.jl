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

@testset "syllables within length-matched bouts" begin
    rng = Xoshiro(9)
    # 20 bouts of 10 syllables per side; each bout has its own offset (syllables of one bout
    # are alike), so the bout, not the syllable, is the unit of resampling
    mk(shift) = (ids = repeat(1:20, inner=10); off = randn(rng, 20);
                 (v = shift .+ off[ids] .+ 0.1randn(rng, 200), l = fill(10.0, 200), ids = ids))
    A, B = mk(0.0), mk(0.0)
    syl = length_matched_difference(A.v, A.l, B.v, B.l; ca=A.ids, cb=B.ids, rng=Xoshiro(1), nboot=800)
    naive = length_matched_difference(A.v, A.l, B.v, B.l; rng=Xoshiro(1), nboot=800)
    @test syl.diff ≈ naive.diff                       # same point estimate
    @test syl.n_a == 200 && syl.bouts_a == 20 && naive.bouts_a == 200
    @test (syl.ci_hi - syl.ci_lo) > 2 * (naive.ci_hi - naive.ci_lo)   # honest (wider) CI
    @test only(syl.bands).weight ≈ 20 * 20 / 40       # weights count bouts
    @test_throws ArgumentError length_matched_difference(A.v, A.l, B.v, B.l; ca=A.ids)
end

@testset "deviation from the band median" begin
    # one recording: bout 1 (short, 3 syllables) around 60 kHz, bout 2 (long, 10) around 80
    rows = NamedTuple[]
    for (b, n, f0) in ((1, 3, 60.0), (2, 10, 80.0)), i in 1:n
        push!(rows, (file_index=1, mouse_id=1, bout=b, f_mean_khz=f0 + (i % 2 == 0 ? 1.0 : -1.0), snr_db=50.0 + i))
    end
    push!(rows, (file_index=1, mouse_id=1, bout=0, f_mean_khz=70.0, snr_db=40.0))   # outside every bout
    bts = [(file_index=1, mouse_id=1, bout=1, n_syllables=3), (file_index=1, mouse_id=1, bout=2, n_syllables=10)]
    out = band_deviation(rows, bts)
    # each bout is measured against its own band (60 / 80 kHz), not the recording's ~79 kHz
    @test [r.f_dev_from_band_khz for r in out[1:3]] ≈ [0, 2, 0]   # 59, 61, 59 → median 59
    @test all(r -> abs(r.f_dev_from_band_khz) == 1.0, out[4:13])   # 79/81 around 80
    @test out[4].f_abs_dev_band_pct ≈ 100 * 1 / 80
    @test out[4].level_dev_from_band_db ≈ 51 - median(51:60)
    @test isnan(out[end].f_dev_from_band_khz)                 # stray syllable: no band
    @test out[4].f_band_median_khz == 80 && out[1].level_band_median_db == 52
    one = band_deviation(rows[1:1], bts[1:1])                 # < 2 values in the band
    @test isnan(only(one).f_abs_dev_band_pct)
    # two recordings of the same mouse keep separate references (file_index, not mouse_id)
    r2 = [merge(r, (file_index=2, f_mean_khz=r.f_mean_khz + 10)) for r in rows]
    b2 = [merge(b, (file_index=2,)) for b in bts]
    both = band_deviation(vcat(rows, r2), vcat(bts, b2))
    @test both[4].f_band_median_khz == 80 && both[length(rows) + 4].f_band_median_khz == 90
end

@testset "0/1 columns compared as % within bands" begin
    # A: 20 % of bouts sinusoidal in each band, B: 60 %; B's bouts are longer
    va = Float64[i % 5 == 0 for i in 1:100]; la = [i <= 50 ? 10.0 : 20.0 for i in 1:100]
    vb = Float64[i % 5 < 3 for i in 1:100];  lb = [i <= 20 ? 10.0 : 20.0 for i in 1:100]
    m = length_matched_difference(va, la, vb, lb; percent=true, nboot=300)
    @test m.median_a ≈ 20 && m.median_b ≈ 60 && m.diff ≈ 40
    @test all(bd -> bd.diff ≈ 40, m.bands)
    @test m.ci_lo < 40 < m.ci_hi && m.ci_lo > 0
    @test m.cliffs_delta ≈ 0.4                           # share_B − share_A
    @test length_matched_difference(va, la, vb, lb; nboot=10).diff == 1   # medians of 0/1: useless
end
