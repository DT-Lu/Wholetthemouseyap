using Random, Statistics

@testset "zigzag share columns" begin
    t = collect(0.0:0.075:0.075 * 19)
    zig = 70 .+ 4.0 .* (-1) .^ (0:19) .+ 0.3 .* randn(Xoshiro(1), 20)
    sine = 70 .+ 4.0 .* sinpi.(2 .* t ./ 0.6) .+ 0.3 .* randn(Xoshiro(2), 20)
    cz = USVPipeline._dynamics_columns(zig, t; prefix="f", unit="khz")
    cs = USVPipeline._dynamics_columns(sine, t; prefix="f", unit="khz")
    cn = USVPipeline._dynamics_columns(70 .+ randn(Xoshiro(3), 4), t[1:4]; prefix="f", unit="khz")
    @test cz.f_is_wave == 1.0
    @test cz.f_is_zigzag == 1.0
    @test cs.f_is_wave == 1.0
    @test cs.f_is_zigzag == 0.0
    @test isnan(cn.f_is_zigzag)
    bts = [(file_index=1, f_is_wave=w, f_is_zigzag=z, level_is_wave=NaN, level_is_zigzag=NaN)
           for (w, z) in ((1.0, 1.0), (1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (NaN, NaN))]
    s = USVPipeline._wave_share(bts, 1)
    @test s.f_wave_bouts_pct ≈ 50
    @test s.f_zigzag_bouts_pct ≈ 25
    @test s.f_wave_tested_bouts == 4
    @test isnan(s.level_zigzag_bouts_pct)
    @test :f_is_zigzag in USVPipeline.PROPORTION_FEATURES
end

@testset "synthesis: re-measured syllable matches its parameters" begin
    fs = 250e3
    p = (duration_ms=20.0, c0_khz=72.0, c1_khz=3.0, c2_khz=-1.0, snr_db=45.0, hnr_db=30.0,
         harmonic_ratio_db=-60.0, jitter_rap_pct=0.005, shimmer_apq3_pct=0.3)
    x, on, off, ft = synth_syllable(p; fs, seed=3)
    @test ft.qc_pass
    @test abs(ft.c0_khz - 72) < 0.3
    @test abs(ft.c1_khz - 3) < 0.3
    @test abs(ft.c2_khz + 1) < 0.4
    @test abs(ft.snr_db - 45) < 1.5
    @test abs(ft.hnr_db - 30) < 3
    @test abs((off - on) * 1000 - 20) < 0.1
    # same seed → same audio; a mix of identical corners is that corner
    @test synth_syllable(p; fs, seed=3)[1] == x
    q = mix_params([p, p], [0.3, 0.7])
    @test q.c0_khz ≈ p.c0_khz
    @test q.duration_ms ≈ p.duration_ms
    # midpoint of two corners lands between them on what the synthesis sets
    p2 = merge(p, (c0_khz=62.0, duration_ms=40.0))
    m = mix_params([p, p2], [0.5, 0.5])
    @test m.c0_khz ≈ 67
    @test m.duration_ms ≈ sqrt(20 * 40)          # log scale
    fm = synth_syllable(m; fs, seed=3)[4]
    @test 63 < fm.c0_khz < 71
end

@testset "synthesis: bouts keep their sequence pattern" begin
    fs = 250e3
    syl = (duration_ms=15.0, c0_khz=70.0, c1_khz=2.0, c2_khz=0.0, snr_db=40.0, hnr_db=30.0,
           harmonic_ratio_db=-60.0, jitter_rap_pct=0.005, shimmer_apq3_pct=0.3)
    flat = (base=70.0, trend=0.0, period=NaN, a_sin=0.0, a_cos=0.0, a_zig=0.0, sd=0.3, rho=0.0)
    lvl = (base=40.0, trend=0.0, period=NaN, a_sin=0.0, a_cos=0.0, a_zig=0.0, sd=0.5, rho=0.0)
    zb = (n=18, isi_s=0.075, cv_isi=0.05, syllable=syl, f=merge(flat, (a_zig=4.0,)), level=lvl)
    pb = (n=18, isi_s=0.075, cv_isi=0.05, syllable=syl, f=flat, level=lvl)
    function measure(bp)
        x, ons = synth_bout(bp; fs, seed=5)
        @test length(ons) == bp.n
        fl = noise_floor(x, fs, FeatureParams().spec)
        f = [syllable_features(x, fs, USVEvent(t, t + 0.015, NaN, NaN); floor=fl).f_mean_khz for t in ons]
        USVPipeline._dynamics_columns(f, ons; prefix="f", unit="khz")
    end
    @test measure(zb).f_is_zigzag == 1.0
    @test measure(pb).f_is_wave == 0.0
    mb = mix_bout_params([zb, pb], [0.5, 0.5])
    @test mb.f.a_zig ≈ 2.0
    @test mb.n == 18
end

@testset "synthesis: envelope from the audio" begin
    fs = 250e3
    # a call with a half-sine envelope, detected with loose margins
    x = 1e-3 .* randn(Xoshiro(7), round(Int, 0.06fs))
    i0, L = round(Int, 0.02fs), round(Int, 0.02fs)
    for i in 0:L-1
        s = i / fs
        x[i0+i] += 0.2 * sinpi(i / L) * sin(2π * (70e3 + 1e5 * s) * s)
    end
    e = syllable_envelope(x, fs, i0 / fs, (i0 + L) / fs)
    truth = sinpi.(range(0, 1; length=length(e)))
    @test length(e) == USVPipeline.ENVELOPE_POINTS
    @test maximum(e) ≈ 1
    @test sqrt(mean(abs2, e .- truth)) < 0.05
    # the synthetic call carries that envelope, and its contour is still right
    p = (duration_ms=20.0, c0_khz=71.0, c1_khz=1.0, c2_khz=0.0, snr_db=45.0, hnr_db=30.0,
         harmonic_ratio_db=-60.0, jitter_rap_pct=0.005, shimmer_apq3_pct=0.1, envelope=e)
    y, on, off, ft = synth_syllable(p; fs)
    @test sqrt(mean(abs2, syllable_envelope(y, fs, on, off) .- e)) < 0.05
    @test abs(ft.c0_khz - 71) < 0.3
    @test abs(ft.c1_khz - 1) < 0.3
    # envelopes mix point by point; a missing one is the default
    m = mix_params([p, merge(p, (envelope=USVPipeline.DEFAULT_ENVELOPE,))], [0.5, 0.5])
    @test maximum(m.envelope) ≈ 1
    @test syllable_params((c0_khz=70.0,)).envelope == USVPipeline.DEFAULT_ENVELOPE
    @test syllable_envelope(x, fs, 0.0, 1e-5) == USVPipeline.DEFAULT_ENVELOPE    # unreadable → default
end

@testset "bout-length mix as % of each recording's bouts" begin
    bts = [(file_index=1, n_syllables=n) for n in (2, 5, 6, 20)]
    s = USVPipeline._bout_shares(bts, 1)
    @test s.bouts_pct_1_3 ≈ 25
    @test s.bouts_pct_4_7 ≈ 50
    @test s.bouts_pct_16_31 ≈ 25
    @test sum(values(s)) ≈ 100
    @test all(isnan, values(USVPipeline._bout_shares(bts, 2)))     # no bouts: undefined, not 0 %
    @test all(f -> f in USVPipeline.BATCH_RECORDING_FEATURES, BOUT_SHARE_FEATURES)
end
