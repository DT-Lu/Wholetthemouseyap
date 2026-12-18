using Test, Random

@testset "Sequence order and gaps" begin
    stable = sequence_features(fill(60.0, 24))
    @test stable.local_jitter_pct == stable.wave_amplitude_khz == 0
    @test isnan(stable.wave_period) && isnan(stable.wave_r2)
    @test isnan(sequence_features(Float64[]).local_jitter_pct)
    short = sequence_features([50, 70, 60])
    @test short.local_jitter_pct ≈ 25
    @test short.rap_jitter_pct ≈ 100 / 6
    @test short.roughness_khz == 30
    @test isnan(short.wave_period)
    gap = sequence_features([50, NaN, 60, 60])
    @test gap.local_jitter_pct == 0 && isnan(gap.roughness_khz)
    alternating = sequence_features(repeat([55, 65], 24))
    @test alternating.autocorr_lag1 ≈ -1
    @test alternating.roughness_khz ≈ 20
    f = repeat([60, 65, 60, 55], 12)
    wave = sequence_features(f)
    jitter = sequence_features(shuffle(MersenneTwister(42), f))
    @test wave.global_sd_khz ≈ jitter.global_sd_khz
    @test wave.wave_period ≈ 4 atol=0.02
    @test wave.wave_amplitude_khz ≈ 5 atol=0.05
    @test wave.wave_r2 > 0.99 > jitter.wave_r2
    @test wave.residual_jitter_pct < jitter.residual_jitter_pct
    @test isnan(sequence_features(f; t=zeros(48)).wave_period)
end

@testset "Bout tables and irregular onsets" begin
    t = [0.1i + 0.02sin(i) for i in 0:47]
    f = @. 60 + 2t + 5sin(2π*t/0.6)
    events = [USVEvent(x, x+0.02, 10, 1) for x in t]
    push!(events, USVEvent(6, 6.01, 10, 1))
    features = NamedTuple[(f_mean_khz=y,) for y in [f; 100]]
    r = FileResult((file="test",), 300000.0, events, features, (;), nothing)
    _, rows, _ = assemble_tables([r]; threshold=0.3)
    @test length(rows) == 2
    b = first(rows)
    @test b.seq_wave_period_s ≈ 0.6 atol=0.005
    @test b.seq_time_wave_r2 > 0.99
    @test b.seq_trend_khz_per_s ≈ 2 atol=0.05
    @test b.seq_wave_period_syll ≈ 6 atol=0.1
    @test b.seq_local_jitter_pct ≈ sequence_features(f).local_jitter_pct
    @test b.f_dev_pct ≈ freq_deviation([f; 100], [ones(Int, 48); 2]).bout[1].f_dev_pct
    @test isnan(last(rows).seq_local_jitter_pct)
end

@testset "Level (intensity) deviation and sequence" begin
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
    # freq_deviation still gives the same numbers through the shared code
    fs = freq_deviation(L .+ 40, ids)
    @test fs.ref == 66.0 && fs.bout[1].f_dev_pct ≈ 100 * (14 / 3) / 66

    # dB values may be ≤ 0: kept with positive=false, gaps by default
    neg = [-3.0, 1.0, -1.0, 2.0]
    @test sequence_features(neg; positive=false).local_step ≈ mean(abs, diff(neg))
    @test sequence_features(neg).n_syllables == 2
    step = sequence_features([10.0, 13.0, 11.0])
    @test step.local_step ≈ 2.5 && step.rap_step ≈ 5 / 3

    # bout table: level wave by onset time, frequency flat
    t = [0.1i + 0.02sin(i) for i in 0:47]
    lev = @. 25 - 4t + 3sin(2π * t / 0.8)
    events = [USVEvent(x, x + 0.02, 10, 1) for x in t]
    features = NamedTuple[(f_mean_khz=60.0, snr_db=y) for y in lev]
    r = FileResult((file="lvl",), 300000.0, events, features, (;), nothing)
    _, rows, _ = assemble_tables([r]; threshold=0.3)
    b = only(rows)
    @test b.lvl_seq_wave_period_s ≈ 0.8 atol = 0.01
    @test b.lvl_seq_time_wave_amplitude_db ≈ 3 atol = 0.1
    @test b.lvl_seq_trend_db_per_s ≈ -4 atol = 0.1
    @test b.lvl_seq_time_wave_r2 > 0.99
    @test b.lvl_seq_local_step_db ≈ mean(abs, diff(lev))
    @test b.level_dev_mad_db ≈ level_deviation(lev, ones(Int, 48)).bout[1].level_dev_mad_db
    @test b.seq_wave_amplitude_khz == 0                     # flat frequency: no wave
    # features without snr_db (e.g. timestamps-only rows) give NaN, not an error
    r0 = FileResult((file="nolvl",), 300000.0, events[1:3], NamedTuple[(f_mean_khz=60.0,) for _ in 1:3], (;), nothing)
    _, rows0, _ = assemble_tables([r0]; threshold=0.3)
    @test isnan(only(rows0).level_dev_mad_db) && isnan(only(rows0).lvl_seq_local_step_db)
end
