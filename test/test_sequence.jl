using Test, Random, Statistics

@testset "Sequence dynamics: each column answers its question" begin
    # flat: no spread, no trend, no wave
    flat = sequence_features(fill(60.0, 24))
    @test flat.within_sd == 0 && flat.wave_amplitude == 0
    @test flat.trend_per_t ≈ 0 atol = 1e-12
    @test isnan(flat.wave_period) && isnan(flat.neighbour_corr)
    @test isnan(sequence_features(Float64[]).within_sd)
    # too short for pattern / fits, spread still available
    short = sequence_features([50.0, 70, 60])
    @test short.within_sd ≈ 10 && isnan(short.neighbour_corr) && isnan(short.wave_r2)
    @test short.trend_per_t ≈ 5

    # pattern: gradual (random walk) → +, random order → ≈ 0, alternating → −
    rng = MersenneTwister(7)
    walk = 60 .+ cumsum(randn(rng, 40))                 # its straight-line trend is removed inside
    @test sequence_features(walk).neighbour_corr > 0.4
    noise = [sequence_features(60 .+ randn(rng, 40)).neighbour_corr for _ in 1:200]
    @test abs(mean(noise)) < 0.06
    alt = sequence_features(repeat([55.0, 65], 20))
    @test alt.neighbour_corr ≈ -1 atol = 0.01
    # a pure linear drift is trend, not "gradual pattern"
    drift = sequence_features(60 .+ 0.5 .* (0:39) .+ 0.3 .* randn(rng, 40))
    @test drift.trend_per_t ≈ 0.5 atol = 0.02
    @test abs(drift.neighbour_corr) < 0.4
    # gaps: no pair spans a NaN; fewer than min_pairs → NaN
    @test isnan(sequence_features([50.0, NaN, 60, NaN, 55, NaN, 58]).neighbour_corr)
    @test sequence_features([50.0, NaN, 60, 60]).n_valid == 3

    # rhythm: a real wave has a high R² and a small p; the same values shuffled do not
    f = repeat([60.0, 65, 60, 55], 12)
    wave = sequence_features(f)
    @test wave.wave_period ≈ 4 atol = 0.02
    @test wave.wave_amplitude ≈ 5 atol = 0.05
    @test wave.wave_r2 > 0.99 && wave.wave_p <= 0.01
    sh = sequence_features(shuffle(MersenneTwister(42), f))
    @test sh.within_sd ≈ wave.within_sd                  # same spread, different pattern
    @test sh.wave_p > 0.05
    # noise gets high R² by search alone, but p stays honest
    ps = [sequence_features(60 .+ randn(rng, 14); n_perm=99, seed=i).wave_p for i in 1:400]
    @test 0.025 < mean(ps .<= 0.05) < 0.085              # ≈ 5 % false positives
    @test isnan(sequence_features(f; t=zeros(48)).wave_period)   # times must increase
    @test sequence_features(f; seed=3).wave_p == sequence_features(f; seed=3).wave_p
    # dB values may be ≤ 0
    neg = [-3.0, 1, -1, 2]
    @test sequence_features(neg; positive=false).n_valid == 4 && sequence_features(neg).n_valid == 2
end

@testset "Bout tables and irregular onsets" begin
    t = [0.1i + 0.02sin(i) for i in 0:47]
    f = @. 60 + 2t + 5sin(2π * t / 0.6)
    events = [USVEvent(x, x + 0.02, 10, 1) for x in t]
    push!(events, USVEvent(6, 6.01, 10, 1))
    features = NamedTuple[(f_mean_khz=y,) for y in [f; 100]]
    r = FileResult((file="test",), 300000.0, events, features, (;), nothing)
    _, rows, _ = assemble_tables([r]; threshold=0.3)
    @test length(rows) == 2
    b = first(rows)
    @test b.f_wave_hz ≈ 1 / 0.6 atol = 0.015
    @test b.f_is_wave == 1
    @test !hasproperty(b, :f_wave_period_s)            # replaced by f_wave_hz
    @test b.f_wave_amp_khz ≈ 5 atol = 0.1
    @test b.f_wave_r2 > 0.99 && b.f_wave_p <= 0.01
    @test b.f_trend_khz_per_s ≈ 2 atol = 0.05            # drift, not tilted by the wave
    @test b.f_within_sd_khz ≈ std(f)
    @test b.f_dev_pct ≈ freq_deviation([f; 100], [ones(Int, 48); 2]).bout[1].f_dev_pct
    @test isnan(last(rows).f_within_sd_khz)                # one-syllable bout
    for k in (:seq_local_jitter_pct, :seq_roughness_khz, :seq_wave_period_syll, :lvl_seq_local_step_db)
        @test !hasproperty(b, k)                           # redundant columns are gone
    end
end

@testset "Level (intensity) deviation and dynamics" begin
    # same rules as frequency, in dB, no %-columns
    L = [20.0, 22.0, 30.0, NaN, 40.0, 50.0, 15.0]
    ids = [1, 1, 1, 1, 2, 2, 0]
    st = level_deviation(L, ids)
    @test st.ref == 26.0                                   # median of the 6 valid, stray included
    @test st.dev[[1, 2, 3, 5, 6, 7]] ≈ [-6, -4, 4, 14, 24, -11]
    @test st.bout[1].level_bout_median_db == 22.0 && st.bout[1].level_bout_offset_db == -4.0
    @test st.bout[1].level_dev_mad_db ≈ 14 / 3 && st.bout[1].n_level_valid == 3
    @test st.rec.level_rec_median_db == 26.0 && st.rec.level_dev_mad_db ≈ 63 / 6
    @test !haskey(st.bout, 0) && !hasproperty(st.rec, :level_dev_pct)
    fs = freq_deviation(L .+ 40, ids)
    @test fs.ref == 66.0 && fs.bout[1].f_dev_pct ≈ 100 * (14 / 3) / 66

    # bout table: level wave by onset time, frequency flat
    t = [0.1i + 0.02sin(i) for i in 0:47]
    lev = @. 25 - 4t + 3sin(2π * t / 0.8)
    events = [USVEvent(x, x + 0.02, 10, 1) for x in t]
    features = NamedTuple[(f_mean_khz=60.0, snr_db=y) for y in lev]
    r = FileResult((file="lvl",), 300000.0, events, features, (;), nothing)
    _, rows, _ = assemble_tables([r]; threshold=0.3)
    b = only(rows)
    @test b.level_wave_hz ≈ 1 / 0.8 atol = 0.02
    @test b.level_is_wave == 1
    @test b.level_wave_amp_db ≈ 3 atol = 0.1
    @test b.level_trend_db_per_s ≈ -4 atol = 0.1
    @test b.level_wave_r2 > 0.99 && b.level_wave_p <= 0.01
    @test b.level_within_sd_db ≈ std(lev)
    @test b.level_dev_mad_db ≈ level_deviation(lev, ones(Int, 48)).bout[1].level_dev_mad_db
    @test b.f_within_sd_khz == 0 && b.f_wave_amp_khz == 0  # flat frequency
    @test b.f_is_wave == 0 && isnan(b.f_wave_hz)           # a straight line is not a wave
    # features without snr_db (timestamps-only rows) give NaN, not an error
    r0 = FileResult((file="nolvl",), 300000.0, events[1:3], NamedTuple[(f_mean_khz=60.0,) for _ in 1:3], (;), nothing)
    _, rows0, _ = assemble_tables([r0]; threshold=0.3)
    @test isnan(only(rows0).level_dev_mad_db) && isnan(only(rows0).level_within_sd_db)
end

@testset "Trend: plain line unless the wave is significant" begin
    rng = Xoshiro(21)
    t = collect(0:0.07:0.07 * 29)                       # 30 syllables, 2 s
    y = 70 .+ 3 .* t .+ randn(rng, 30)                  # drift + noise, no rhythm
    s = sequence_features(y; t)
    plain = hcat(ones(30), t .- t[1]) \ y
    @test s.wave_p > 0.05                               # the best noise wave is not significant…
    @test s.trend_per_t == plain[2]                     # …so it does not change the trend
    # the same values with α = 1 accept any wave: the trend becomes the joint fit's
    s1 = sequence_features(y; t, wave_alpha=1.0)
    @test s1.trend_per_t != plain[2]
    @test s1.wave_p == s.wave_p && s1.wave_amplitude == s.wave_amplitude
end

@testset "Wave rate and share of sinusoidal bouts" begin
    # bout 1: wave of 2 cycles/s; bout 2: noise; bout 3: too short to test
    rng = Xoshiro(5)
    t1 = collect(0:0.05:1.6); t2 = collect(3:0.05:4.6); t3 = collect(7:0.05:7.3)
    f1 = @. 70 + 4sin(2π * 2 * t1)
    f2 = 70 .+ randn(rng, length(t2))
    f3 = fill(70.0, length(t3))
    t = [t1; t2; t3]
    events = [USVEvent(x, x + 0.02, 10, 1) for x in t]
    features = NamedTuple[(f_mean_khz=y, snr_db=30.0) for y in [f1; f2; f3]]
    r = FileResult((file="w",), 300000.0, events, features, (;), nothing)
    _, rows, _ = assemble_tables([r]; threshold=0.5)
    @test length(rows) == 3
    @test rows[1].f_is_wave == 1
    @test rows[1].f_wave_hz ≈ 2 atol = 0.03
    @test rows[2].f_wave_p > 0.05 && rows[2].f_is_wave == 0 && isnan(rows[2].f_wave_hz)
    @test isnan(rows[3].f_is_wave) && isnan(rows[3].f_wave_hz)   # 7 syllables: untested
    # files.csv: 1 of the 2 tested bouts
    bts = [merge(b, (file_index=1,)) for b in rows]
    sh = USVPipeline._wave_share(bts, 1)
    @test sh.f_wave_bouts_pct == 50 && sh.f_wave_tested_bouts == 2
    # α decides: with α = 1 every tested bout counts
    _, rows1, _ = assemble_tables([r]; threshold=0.5, pp=PipelineParams(wave_alpha=1.0))
    @test rows1[2].f_is_wave == 1 && isfinite(rows1[2].f_wave_hz)
end

@testset "Zigzag: a regular alternation counts as a wave" begin
    rng = Xoshiro(21)
    n = 24
    zz = [70 + 5(-1)^k for k in 0:n-1] .+ 0.3randn(rng, n)
    t = cumsum([0; 0.075 .* (1 .+ 0.3randn(rng, n - 1))])      # uneven gaps (30 % jitter)
    s = sequence_features(zz; t)
    @test s.wave_p <= 0.01 && s.wave_shape == "zigzag"
    @test s.wave_amplitude ≈ 5 atol = 0.3
    @test s.wave_period ≈ 2 * median(diff(t))
    @test s.search_max ≈ 1 / (2 * median(diff(t)))
    # the previous search (sinusoids only, up to 1 cycle per 3 intervals) missed it
    @test sequence_features(zz; t, zigzag=false).wave_p > 0.05
    # an irregular alternation (20 % of the steps break the pattern) is not a wave
    sgn = 1; v = Float64[]
    for _ in 1:n
        push!(v, 70 + 5sgn + 0.3randn(rng)); rand(rng) < 0.8 && (sgn = -sgn)
    end
    @test sequence_features(v; t).wave_p > 0.05
    # evenly spaced: the sine at 2 intervals per cycle is all zeros; no spurious direction
    te = (0:n-1) .* 0.075
    noise = 70 .+ randn(Xoshiro(3), n)
    @test sequence_features(noise; t=te).wave_r2 < 0.6
    # a gap (invalid syllable) keeps the parity of the original positions
    zg = copy(zz); zg[7] = NaN
    @test sequence_features(zg; t).wave_shape == "zigzag"
    # smooth waves are still "sine"; bout columns carry the shape only when significant
    w = sequence_features(70 .+ 4sinpi.(2te ./ 0.5); t=te)
    @test w.wave_shape == "sine"
    @test w.wave_period ≈ 0.5 atol = 0.01
    c = USVPipeline._dynamics_columns(zz, t; prefix="f", unit="khz")
    @test c.f_wave_shape == "zigzag" && c.f_is_wave == 1
    @test c.f_wave_hz ≈ 1 / (2 * median(diff(t)))
    cn = USVPipeline._dynamics_columns(noise, te; prefix="f", unit="khz", wave_alpha=0.001)  # p ≥ 1/200
    @test cn.f_is_wave == 0 && cn.f_wave_shape == "" && isnan(cn.f_wave_hz)
    # a fixed band in Hz is searched as given: no zigzag candidate
    @test sequence_features(zz; t, wave_band=(1.0, 3.0)).wave_shape != "zigzag"
end
