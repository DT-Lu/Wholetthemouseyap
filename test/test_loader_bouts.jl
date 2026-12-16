# WaveSurfer loader, overlapping-box bouts, inter-bout interval and slope.
#   julia --project=. test/test_loader_bouts.jl
# Optional: WAVESURFER_TESTDATA=<path to wavesurfer/+ws/+test> also checks real WaveSurfer files.
using Test, HDF5, JLD, Statistics, WAV
include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline

const TMP = mktempdir()
fake(f, name) = (p = joinpath(TMP, name); h5open(f, p, "w"); p)

@testset "WaveSurfer loader" begin
    n = 25_000
    a, b, c = (Int16.(rand(-1000:1000, n)) for _ in 1:3)
    coef = [-0.005, 10 / 32768, 0.0, 0.0]
    volts(v, s=1.0) = evalpoly.(Float64.(v), Ref(coef)) ./ s

    # 3 AI channels, the middle one inactive → analogScans holds 2 columns
    p = fake("inactive.h5") do f
        f["header/VersionString"] = ["0.97"]
        f["header/AcquisitionSampleRate"] = reshape([250000.0], 1, 1)
        f["header/AIChannelScales"] = reshape([1.0, 5.0, 2.0], 1, 3)
        f["header/IsAIChannelActive"] = reshape([1.0, 0.0, 1.0], 1, 3)
        f["header/AIScalingCoefficients"] = repeat(coef, 1, 3)
        f["sweep_0001/analogScans"] = hcat(a, c)
        f["sweep_0002/analogScans"] = hcat(b, b)
    end
    @test wavesurfer_nchannels(p) == 2
    x1, fs = load_audio(p; channel=1)
    x2, _ = load_audio(p; channel=2)
    @test fs == 250e3
    @test length(x1) == 2n                       # both sweeps joined
    @test x1[1:n] ≈ volts(a)
    @test x2[1:n] ≈ volts(c, 2.0)                # scale of AI2, not of inactive AI1
    @test x1[n+1:end] ≈ volts(b)
    @test length(load_wavesurfer(p; channel=1, sweeps=1)[1]) == n
    @test_throws ErrorException load_audio(p; channel=3)

    # old header layout, version < 0.9125 (timebase correction applies), no scaling coefficients, 300 kHz nominal
    q = fake("old.h5") do f
        f["header/VersionString"] = ["0.912"]
        f["header/Acquisition/SampleRate"] = reshape([300000.0], 1, 1)
        f["header/Acquisition/AnalogChannelScales"] = reshape([2.0], 1, 1)
        f["header/Acquisition/IsAnalogChannelActive"] = reshape([1.0], 1, 1)
        f["sweep_0001/analogScans"] = reshape(a, :, 1)
    end
    y, fsq = @test_logs (:warn, r"no scaling coefficients") match_mode=:any load_audio(q)
    @test fsq ≈ 100e6 / floor(100e6 / 300e3)     # 300 300.3 Hz
    @test y ≈ Float64.(a) ./ 2
end

if haskey(ENV, "WAVESURFER_TESTDATA")
    @testset "real WaveSurfer test files" begin
        T = ENV["WAVESURFER_TESTDATA"]
        find(nm) = first(joinpath(r, f) for (r, _, fs) in walkdir(T) for f in fs if f == nm)
        p = find("multiple_sweeps_multiple_channels_0001-0009.h5")
        x, fs = load_audio(p; channel=2)
        ref = h5open(p) do f
            c = read(f["header/AIScalingCoefficients"]); s = vec(read(f["header/AIChannelScales"]))
            reduce(vcat, [evalpoly.(Float64.(read(f["sweep_000$k/analogScans"])[:, 2]), Ref(c[:, 2])) ./ s[2] for k in 1:9])
        end
        @test x ≈ ref
        y, _ = load_audio(find("acquired_without_scaling_coeffs_0001.h5"))
        @test !isempty(y)
    end
end

struct USVBox; x1::Float64; y1::Float64; x2::Float64; y2::Float64; end

@testset "bouts: overlapping boxes, inter-bout interval" begin
    # long box with a short box inside it, then a box 20 ms after the long one ends
    boxes = [USVBox(0.10, 0, 0.30, 1), USVBox(0.12, 0, 0.15, 1), USVBox(0.32, 0, 0.35, 1),
             USVBox(1.50, 0, 1.55, 1), USVBox(1.60, 0, 1.65, 1)]
    j = joinpath(TMP, "rec.jld")
    JLD.save(j, "liness", boxes)
    syl, bts, _, _ = @test_logs (:warn, r"overlapping") (:info,) bouts_from_jld([j]; threshold=0.1)
    @test [r.bout for r in syl] == [1, 1, 1, 2, 2]
    @test isnan(syl[1].isi_before_ms)
    @test [r.isi_before_ms for r in syl[2:end]] ≈ [-180, 20, 1150, 50]   # gap from latest offset
    @test [r.offset for r in bts] ≈ [0.35, 1.65]
    @test isnan(bts[1].ibi_before_s) && bts[2].ibi_before_s ≈ 1.15
    @test bts[1].ibi_after_s ≈ 1.15 && isnan(bts[2].ibi_after_s)
    @test all(r.duty_cycle <= 1 for r in bts)
end

@testset "slope_khz_per_s" begin
    fs = 300e3
    for (dur, f0, f1) in ((0.02, 60e3, 80e3), (0.05, 60e3, 80e3), (0.03, 90e3, 50e3))
        t = 0:1/fs:0.2
        on = 0.05
        inst(τ) = f0 + (f1 - f0) * (τ - on) / dur
        ϕ = cumsum([on <= τ <= on + dur ? 2π * inst(τ) / fs : 0.0 for τ in t])
        x = [on <= τ <= on + dur ? sin(ϕ[i]) : 0.0 for (i, τ) in enumerate(t)] .+ 1e-3 .* randn(length(t))
        ft = syllable_features(x, fs, USVEvent(on, on + dur, NaN, NaN))
        @test ft.slope_khz_per_s ≈ (f1 - f0) / 1000 / dur rtol = 0.1
    end
end

@testset "sources: annotated syllables / bouts win over detection" begin
    fs = 250e3
    calls = [(0.10, 0.03), (0.16, 0.03), (0.22, 0.03), (0.80, 0.03), (0.86, 0.03)]   # 2 bouts
    t = 0:1/fs:1.2
    x = 1e-3 .* randn(length(t))
    for (on, d) in calls
        for (i, τ) in enumerate(t)
            on <= τ <= on + d && (x[i] += 0.3sin(2π * (60e3 + 20e3 * (τ - on) / d) * (τ - on)))
        end
    end
    d = mktempdir()
    for n in ("A", "B", "C")
        wavwrite(x, joinpath(d, n * ".wav"); Fs=fs, nbits=16, compression=WAV.WAVE_FORMAT_PCM)
    end
    # A: 3 annotated syllables (detection would find 5) → must use the annotation
    JLD.save(joinpath(d, "A.jld"), "liness", [USVBox(c[1], 0, c[1] + c[2], 1) for c in calls[1:3]])
    # C: annotated syllables + one annotated bout covering the first three; the 4th/5th are strays
    JLD.save(joinpath(d, "C.jld"), "liness", [USVBox(c[1], 0, c[1] + c[2], 1) for c in calls])
    JLD.save(joinpath(d, "C_bouts.jld"), "liness", [USVBox(0.09, 0, 0.26, 1)])
    # D: annotation only, no audio
    JLD.save(joinpath(d, "D.jld"), "liness", [USVBox(c[1], 0, c[1] + c[2], 1) for c in calls])

    srcs = recording_sources(joinpath.(d, ["A.wav", "A.jld", "B.wav", "C_bouts.jld", "D.jld"]))
    @test [s.name for s in srcs] == ["A", "B", "C", "D"]
    @test srcs[3].audio == joinpath(d, "C.wav") && srcs[3].jld !== nothing && srcs[3].bouts !== nothing
    @test srcs[4].audio === nothing

    out = joinpath(d, "out")
    results, syl, bts, info = run_files([s.audio === nothing ? s.jld : s.audio for s in srcs];
                                        threshold=0.2, outdir=out)
    src_of(n) = only(r for r in results if r.meta.file == n)
    @test length(src_of("A").events) == 3 && src_of("A").meta.syllable_source == "annotated"
    @test src_of("B").meta.syllable_source == "detected" && length(src_of("B").events) == 5
    @test src_of("C").meta.bout_source == "annotated"
    @test [r.bout for r in syl if r.file == "C"] == [1, 1, 1, 0, 0]
    cb = [r for r in bts if r.file == "C"]
    @test length(cb) == 1 && cb[1].onset == 0.09 && cb[1].offset == 0.26 && cb[1].n_syllables == 3
    @test [r.bout for r in syl if r.file == "B"] == [1, 1, 1, 2, 2]
    @test count(r -> r.file == "B", bts) == 2
    @test [r.ibi_before_s for r in bts if r.file == "B"][2] ≈ 0.55 atol = 0.01
    @test all(isnan(r.center_khz) for r in syl if r.file == "D")       # no audio → no features
    @test all(!isnan(r.center_khz) for r in syl if r.file == "A")
    @test isfile(joinpath(out, "files.csv"))
    ft = file_table(results, syl, bts)
    @test only(r.n_outside_bouts for r in ft if r.file == "C") == 2

    # compare: annotated A vs detected B, through any file of each recording
    table, = compare_files(joinpath(d, "A.jld"), joinpath(d, "B.wav"); nboot=200)
    row(f) = only(r for r in table if r.feature == f && r.level == "recording")
    @test row("n_syllables").median_a == 3 && row("n_syllables").median_b == 5
    @test any(r -> r.feature == "slope_khz_per_s", table) && any(r -> r.feature == "ibi_before_s", table)
end

@testset "syllable frequency vs recording median" begin
    f = [60.0, 62.0, 70.0, NaN, 80.0, 90.0, 55.0]
    ids = [1, 1, 1, 1, 2, 2, 0]                     # last syllable outside every bout
    st = freq_deviation(f, ids)
    @test st.ref == 66.0                            # median of all 6 valid, stray included
    @test st.dev[[1, 2, 3, 5, 6, 7]] ≈ [-6, -4, 4, 14, 24, -11]
    @test isnan(st.dev[4])
    @test st.abs_pct[1] ≈ 100 * 6 / 66
    @test st.bout[1].f_bout_median_khz == 62.0 && st.bout[1].f_bout_offset_khz == -4.0
    @test st.bout[1].f_dev_mad_khz ≈ 14 / 3 && st.bout[1].n_f_valid == 3
    @test st.bout[2].f_dev_mad_khz ≈ 19.0 && st.bout[2].f_dev_pct ≈ 100 * 19 / 66
    @test !haskey(st.bout, 0)
    @test st.rec.f_rec_median_khz == 66.0 && st.rec.f_dev_mad_khz ≈ 63 / 6 && st.rec.n_f_valid == 6
    one = freq_deviation([70.0, NaN], [1, 1])
    @test isnan(one.ref) && isnan(one.dev[1]) && isnan(one.bout[1].f_dev_mad_khz)
end

@testset "annotation lookup from the audio file alone" begin
    d = mktempdir()
    touch(f) = write(joinpath(d, f), "")
    box = [USVBox(0.1, 0, 0.2, 1)]
    for f in ("m01.h5", "m01_d2.h5", "m02.h5", "m03.WAV", "m04.h5", "m05.h5")
        touch(f)
    end
    for f in ("m01.jld", "m01_bouts.jld",                 # canonical
              "m01_d2.jld", "m01_d2_Bout.jld",            # prefix of m01 + other spelling
              "M02.JLD", "m02-bouts.jld",                 # case, dash
              "m03_syllables.jld", "m03 bouts v2.jld",    # suffixes
              "m04.jld", "m04_bouts_a.jld", "m04_bouts_b.jld",   # two bout files → error
              "m05.jld", "m5_bouts.jld")                  # typo → warning, not used
        JLD.jldopen(io -> write(io, "liness", box), joinpath(d, f), "w")
    end
    @test length(read_jld_syllables(joinpath(d, "M02.JLD"))) == 1
    src(f) = only(recording_sources([joinpath(d, f)]))
    s = src("m01.h5");    @test basename(s.jld) == "m01.jld" && basename(s.bouts) == "m01_bouts.jld"
    s = src("m01_d2.h5"); @test basename(s.jld) == "m01_d2.jld" && basename(s.bouts) == "m01_d2_Bout.jld"
    s = src("m02.h5");    @test basename(s.jld) == "M02.JLD" && basename(s.bouts) == "m02-bouts.jld"
    s = src("m03.WAV");   @test basename(s.jld) == "m03_syllables.jld" && basename(s.bouts) == "m03 bouts v2.jld"
    @test_throws ErrorException src("m04.h5")
    s = @test_logs (:warn, r"m5_bouts.jld") src("m05.h5")
    @test basename(s.jld) == "m05.jld" && s.bouts === nothing
    # selecting the annotation file still finds the audio, and both selections give one recording
    s = src("m01_d2_Bout.jld"); @test basename(s.audio) == "m01_d2.h5"
    @test length(recording_sources(joinpath.(d, ["m01.h5", "m01.jld", "m01_bouts.jld"]))) == 1
end
