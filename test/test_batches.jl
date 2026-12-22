using Test, Random, Statistics, WAV, JLD, CSV

# the GUI's box type (also defined by test_loader_bouts.jl when run from runtests.jl)
@isdefined(USVBox) || @eval struct USVBox; x1::Float64; y1::Float64; x2::Float64; y2::Float64; end

@testset "BH q-values" begin
    p = [0.01, 0.04, 0.03, 0.20, NaN]
    q = bh_qvalues(p)
    # by hand, m = 4 finite p: sorted 0.01 0.03 0.04 0.20 → 0.04 0.0533 0.0533 0.20
    @test q[1:4] ≈ [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.20]
    @test isnan(q[5])
    @test all(q[1:4] .>= p[1:4])
end

# one band, units u => value
cells(vals; band=1, prefix="m") = Dict(band => Dict{Any,Float64}("$prefix$i" => v for (i, v) in enumerate(vals)))

@testset "batch_difference: smallest reachable p" begin
    a, b = cells(1.0:4.0; prefix="a"), cells(11.0:14.0; prefix="b")
    r = batch_difference(a, b; paired=false, nboot=100)
    @test r.exact && r.p_min ≈ 2 / 70                  # 4 vs 4: C(8,4) = 70 relabelings
    @test r.p ≈ r.p_min                                # complete separation reaches it
    @test r.diff ≈ 10 && r.units_a == 4 && r.units_b == 4
    # paired: 6 mice → 2^6 sign flips
    a6, b6 = cells(1.0:6.0), cells((1.0:6.0) .+ 1 .+ 0.01 .* (1:6))
    rp = batch_difference(a6, b6; paired=true, nboot=100)
    @test rp.exact && rp.p_min ≈ 2 / 64 && rp.p ≈ 2 / 64
end

@testset "batch_difference: null and paired offsets" begin
    rng = Xoshiro(11)
    hits = 0
    for _ in 1:150
        r = batch_difference(cells(randn(rng, 6); prefix="a"), cells(randn(rng, 6); prefix="b");
                             paired=false, n_perm=499, nboot=10, rng=Xoshiro(rand(rng, UInt)))
        hits += r.p <= 0.05
    end
    @test hits / 150 < 0.11                             # nominal 5 %, generous margin
    # big mouse offsets, small consistent within-mouse shift: only the paired test sees it
    off = 10 .* randn(Xoshiro(2), 7)
    a, b = cells(off), cells(off .+ 0.5 .+ 0.05 .* randn(Xoshiro(3), 7))
    @test batch_difference(a, b; paired=true, nboot=100).p <= 2 / 128 + 1e-12
    @test batch_difference(a, b; paired=false, nboot=100).p > 0.3
end

@testset "batch_difference: band in one batch only" begin
    a = Dict(1 => Dict{Any,Float64}("m$i" => i for i in 1:5),
             2 => Dict{Any,Float64}("m$i" => 3i for i in 1:5))     # band 2: control only
    b = Dict(1 => Dict{Any,Float64}("m$i" => i + 2 for i in 1:5),
             3 => Dict{Any,Float64}("m$i" => 100.0 for i in 1:5))  # band 3: treated only
    for paired in (true, false)
        r = batch_difference(a, b; paired, nboot=100)
        @test r.diff ≈ 2                                # only band 1 is compared
        @test isfinite(r.p)
    end
    # no shared band at all → NaN row, no error
    r = batch_difference(Dict(2 => a[2]), Dict(3 => b[3]); paired=false, nboot=10)
    @test isnan(r.diff) && isnan(r.p)
end

@testset "compare_batches end to end" begin
    fs = 250e3
    d = mktempdir()
    # 3 mice, each recorded in both batches; treated calls sit 8 kHz higher
    function rec(name, f0, seed)
        rng = Xoshiro(seed)
        calls = [(0.05 + 0.06k, 0.03) for k in 0:4]
        append!(calls, [(0.70 + 0.06k, 0.03) for k in 0:5])
        t = 0:1/fs:1.2
        x = 1e-3 .* randn(rng, length(t))
        for (on, dd) in calls, (i, τ) in enumerate(t)
            on <= τ <= on + dd && (x[i] += 0.3sin(2π * (f0 + 10e3 * (τ - on) / dd) * (τ - on)))
        end
        wavwrite(x, joinpath(d, name * ".wav"); Fs=fs, nbits=16, compression=WAV.WAVE_FORMAT_PCM)
        JLD.save(joinpath(d, name * ".jld"), "liness", [USVBox(c[1], 0, c[1] + c[2], 1) for c in calls])
        return joinpath(d, name * ".wav")
    end
    fa = [(path=rec("c$m", 60e3 + 1e3m, m), mouse_id="m$m") for m in 1:3]
    fb = [(path=rec("t$m", 68e3 + 1e3m, 10 + m), mouse_id="m$m") for m in 1:3]
    out = joinpath(d, "out")
    table, units, results, syl, bts, info = compare_batches(fa, fb; label_a="control", label_b="treated",
                                                            nboot=100, outdir=out, pp=PipelineParams(adjust_quality=true))
    @test info.design == "paired"
    @test all(isfile(joinpath(out, f)) for f in ("batch_compare.csv", "batch_units.csv", "files.csv"))
    ft = CSV.File(joinpath(out, "files.csv"))
    @test sort(unique(string.(ft.batch))) == ["control", "treated"]
    @test Set(string.(ft.unit)) == Set(["m1", "m2", "m3"])
    @test ft.mouse_id == ft.unit == [r.meta.mouse_id for r in results]
    @test all(r -> r.mouse_id == ft.unit[r.file_index], vcat(syl, bts))
    @test all(==(1), ft.batch_id)
    @test all(>(0), ft.n_qc_pass)
    @test all(r -> r.qc_pass && isfinite(r.f_dev_rec_cents) && isfinite(r.f_dev_band_cents), syl)
    @test isfile(joinpath(out, "quality_fits.csv"))
    @test length(info.quality_fits) == 3
    @test any(r -> r.feature == "jitter_rap_pct_adj", table)
    @test all(==(0.05), ft.wave_alpha)
    @test_throws ArgumentError compare_groups(syl, :center_khz; a="control", b="treated")
    @test_throws ArgumentError compare_batches(fa[1:1], fb)
    @test_throws ArgumentError compare_batches(fa, fb; design=:unpaired)
    @test_throws ArgumentError compare_batches([fa[1].path], [replace(fa[1].path, ".wav"=>".jld")])
    @test_throws ArgumentError compare_batches([fa[1].path], [fa[1].path])
    @test_throws ArgumentError compare_batches([fa[1]], [(path=fa[1].path, mouse_id="other", channel=2)])
    for group in ("control", "treated")
        u = filter(r -> r.feature == "center_khz" && r.batch == group, units)
        @test sum(r.weight for r in u) ≈ 1.0
        @test all(r -> r.included && r.band_units_a == r.band_units_b == 3, u)
    end
    c = only(r for r in table if r.feature == "center_khz")
    @test c.diff ≈ 8 atol = 1.5
    raw, = compare_files(fa[1].path, fb[1].path; length_bins=nothing, nboot=50,
                         features=(:center_khz,), bout_features=(:n_syllables,))
    @test isfinite(only(r for r in raw if r.feature == "center_khz").ci_lo)
    @test c.units_a == 3 && c.p_min ≈ 2 / 8
    @test all(r -> isfinite(r.q) || isnan(r.p), table)
    @test significant_changes(table) == [r for r in table if r.significant]   # none: 3 mice can't
    @test !isempty(significant_changes(table; fdr=1.0))
    # mixing entries with and without mouse_id is an error
    @test_throws ArgumentError compare_batches([fa[1]], [fb[1].path])
end
