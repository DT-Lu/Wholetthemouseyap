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
