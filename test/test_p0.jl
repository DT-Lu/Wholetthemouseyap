using Test, Random, Statistics, WAV, CSV

@testset "manifest preserves identifiers" begin
    mktempdir() do d
        p = joinpath(d, "manifest.csv")
        write(p, "path,batch,mouse_id,channel,technical_batch\na.wav,01, 01 ,1,007\nb.wav,1,1,2,007\n")
        a, b, la, lb = read_batch_manifest(p)
        @test (la, lb) == ("01", "1")
        @test only(a) == (path=joinpath(d, "a.wav"), mouse_id="01", technical_batch="007", channel=1)
        @test only(b).mouse_id == "1" && only(b).channel == 2
        write(p, "path,batch,mouse_id\na.wav,A,m1\nb.wav,B,\n")
        @test_throws ArgumentError read_batch_manifest(p)
    end
end

@testset "actual contributors and equal per-mouse weights" begin
    d(ids, v) = Dict{Any,Float64}("m$i" => v for i in ids)
    a = Dict(1=>d(1:6, 60))
    b = Dict(1=>d(1:1, 65), 2=>d(2:6, 65))
    r = batch_difference(a, b; paired=true)
    @test r.units_a == r.units_b == 1 && r.diff == 5
    @test all(isnan, (r.ci_lo, r.ci_hi, r.p, r.p_min, r.hedges_g))
    u = batch_difference(a, b; paired=false)
    @test (u.units_a, u.units_b) == (6, 1) && isnan(u.p)
    a = Dict(k=>d(1:(k==1 ? 2 : 1), 60) for k in 1:6)
    b = Dict(k=>d(1:(k==1 ? 2 : 1), 62) for k in 1:6)
    b[1]["m2"] = 56
    r = batch_difference(a, b; paired=true, nboot=100)
    @test r.diff ≈ -1
    @test r.hedges_g ≈ -1/std([2,-4])
    @test r.bootstrap_valid_fraction == 1
    @test isnan(batch_difference(a, b; paired=false, nboot=50).hedges_g)
end

@testset "wave denominators and common search interval" begin
    vals = Dict((1,1,"a")=>[1.0], (2,1,"a")=>[ones(3); zeros(37)],
                (1,1,"b")=>zeros(4), (2,1,"b")=>ones(5))
    draw(paired) = USVPipeline._batch_cells(vals, "bout", true, paired, Xoshiro(17))
    A, B, summary = draw(true)
    @test summary == last(draw(true))
    @test [r.n for r in summary] == [1, 1, 4, 4]
    @test summary[2].raw_hits == 3 && summary[2].raw_n == 40
    @test B[1]["a"] == 100 * summary[2].hits
    @test all(r -> r.n == 1, last(draw(false)))
    # Every A has 0/1 and every B has 1/40. Treating all 12 differences
    # as equally exchangeable signs previously gave p < 0.001.
    skew = Dict((side, 1, m) => (side == 1 ? [0.0] : [1.0; zeros(39)])
                for side in 1:2 for m in 1:12)
    a, b, matched = USVPipeline._batch_cells(skew, "bout", true, true, Xoshiro(1))
    @test sum(r.raw_n for r in matched) == 492 && sum(r.n for r in matched) == 24
    @test batch_difference(a, b; paired=true, nboot=0).p > 0.05
    t = (0:31) .* 0.1
    v = 60 .+ 4sin.(2π .* 2 .* t)
    q = sequence_features(v; t, wave_band=(1.1, 3.0))
    @test q.wave_period ≈ 0.5 atol=0.005
    @test q.search_min ≈ 2/3.1 && q.search_max ≈ 1/0.3
    s = USVPipeline._dynamics_columns(v, t; prefix="f", unit="khz", wave_band=(1.1, 4.0))
    @test isnan(s.f_is_wave) && isnan(s.f_wave_hz) && isfinite(s.f_wave_search_max_hz)
    @test_throws ArgumentError sequence_features(v; t, wave_band=(3, 1))
end

@testset "quality sensitivity analysis preserves recording offsets" begin
    rng = Xoshiro(73)
    rows = NamedTuple[]
    for fi in 1:2, i in 1:30
        snr = 5fi + randn(rng)
        sweep, arch, dur = randn(rng), randn(rng), 10 + rand(rng)
        y = 3fi + 0.2snr - 0.4abs(sweep) + 0.1abs(arch) + log(dur)
        push!(rows, (file_index=fi, snr_db=snr, sweep_khz=sweep, arch_khz=arch, duration_ms=dur,
                     qc_pass=i != 1, jitter_rap_pct=exp(y-11), shimmer_apq3_pct=exp(y-10), hnr_db=y-1))
    end
    adj, fits = adjust_quality(rows)
    @test all(r -> r.fitted && r.n == 58 && r.snr_slope ≈ 0.2 && r.abs_sweep_slope ≈ -0.4, fits)
    @test isnan(first(adj).hnr_db_adj)
    @test adj[2].jitter_rap_pct == rows[2].jitter_rap_pct
    @test adj[2].jitter_rap_pct_adj ≈ adj[30].jitter_rap_pct_adj
    @test adj[32].hnr_db_adj - adj[2].hnr_db_adj ≈ 3
    @test adj[32].jitter_rap_pct_adj / adj[2].jitter_rap_pct_adj ≈ exp(3)
    flat = [merge(r, (duration_ms=30 + 1e-11randn(rng),)) for r in rows]
    @test all(r -> r.status == "no_within_recording_variation", last(adjust_quality(flat)))
    dependent = [merge(r, (sweep_khz=abs(r.arch_khz),)) for r in rows]
    @test all(r -> r.status == "collinear_predictors", last(adjust_quality(dependent)))
    rows[2] = merge(rows[2], (jitter_rap_pct=0.0,))
    zero = first(adjust_quality(rows))[2]
    @test zero.jitter_rap_pct == 0 && isnan(zero.jitter_rap_pct_adj) && isfinite(zero.hnr_db_adj)
    @test !hasproperty(rows[2], :hnr_db_adj)
    bad, fits = adjust_quality(fill(rows[2], 10))
    @test all(r -> !r.fitted, fits) && all(r -> isnan(r.hnr_db_adj), bad)
    @test USVPipeline._cents(120, 60) == 1200
    @test isnan(USVPipeline._cents(0, 60))
    confounded = [(group="A",batch_id=1,x=60.0), (group="B",batch_id=2,x=65.0)]
    @test_throws ArgumentError batch_center(confounded, (:x,))
    crossed = [merge(r, (batch_id=1,)) for r in confounded]
    @test getproperty.(batch_center(crossed, (:x,)), :x) == [-2.5, 2.5]
end

@testset "acoustic QC, multichannel WAV and overlap" begin
    fs = 250000
    x = 0.001 .* randn(Xoshiro(209), 5fs)
    fl = noise_floor(x, fs, FeatureParams().spec)
    evs = [USVEvent(i/20+0.005, i/20+0.035, NaN, NaN) for i in 0:99]
    noise = [syllable_features(x, fs, e; floor=fl) for e in evs]
    @test all(r -> !r.qc_pass && isnan(r.f_mean_khz) && r.n_total_frames > 0, noise)
    for slope in (0, 200000)
        z = copy(x)
        for j in 1251:8750
            t = (j-1)/fs - 0.005
            z[j] += 0.1sinpi(2 * (60000 + slope*t) * t)
        end
        r = syllable_features(z, fs, first(evs); floor=fl)
        @test r.qc_pass && r.n_valid_triplets > 0 && r.longest_ridge_run_ms > 1
        @test r.f_mean_khz ≈ 60 + 0.03slope/1000 atol=1
    end
    ev = [USVEvent(a,b,NaN,NaN) for (a,b) in [(0.0,0.125),(0.0625,0.1875),(0.25,0.3125)]]
    @test isnan(only(bout_table(ev, ones(Int, 3))).cv_isi)
    mktempdir() do d
        path = joinpath(d, "stereo.wav")
        wavwrite(hcat(x[1:1000], -x[1:1000]), path; Fs=fs, nbits=16, compression=WAV.WAVE_FORMAT_PCM)
        l = first(load_audio(path))
        r = first(load_audio(path; channel=2))
        @test maximum(abs, l) > 0.001 && maximum(abs, l .+ r) < 0.0001
        @test_throws ArgumentError load_audio(path; channel=3)
    end
end

@testset "zero-call sessions retain rates and skip acoustic inference" begin
    mktempdir() do d
        fs = 250000
        paths = [joinpath(d, "rec$i.wav") for i in 1:3]
        for (i, path) in enumerate(paths)
            x = 1e-3 .* randn(Xoshiro(i), fs)
            if i == 3
                for j in 25001:33000
                    x[j] += 0.1sinpi(2 * 60000 * (j-1) / fs)
                end
            end
            wavwrite(x, path; Fs=fs, nbits=16, compression=WAV.WAVE_FORMAT_PCM)
        end
        table, _, _, syl, bts, info = compare_batches(paths[1:1], paths[2:2]; outdir=d, nboot=40)
        @test isempty(syl) && isempty(bts) && info.design == "recording"
        @test all(r -> isnan(r.p) && isnan(r.q) && !r.significant, table)
        @test all(r -> r.mean_a == r.mean_b == 0, filter(r -> r.level == "recording", table))
        @test all(==(0), CSV.File(joinpath(d, "files.csv")).n_syllables)
        tab, _, syl, _, _ = compare_files(paths[1], paths[3]; nboot=40)
        @test length(syl) == 1
        rate = only(r for r in tab if r.feature == "syllables_per_min")
        @test rate.median_a == 0 && rate.median_b == 60
        @test isnan(only(r for r in tab if r.feature == "center_khz").diff)
    end
end
