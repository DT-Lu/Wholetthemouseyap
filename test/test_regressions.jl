using Random, LinearAlgebra, Flux

@testset "EER uses attainable thresholds and interpolates ties" begin
    @test eer([0.5, 0.5], [true, false]) == 0.5
    @test eer([0.5, 0.5], [false, true]) == 0.5
    @test eer([0.9, 0.1], [true, false]) == 0.0
    @test eer([0.1, 0.9], [true, false]) == 1.0
    @test eer([5., 4., 3., 2., 1.], [true, false, true, false, false]) ≈ 1 / 3
    scores = [0.9, 0.9, 0.5, 0.5, 0.1, 0.1]
    labels = [true, false, true, false, true, false]
    @test eer(scores, labels) ≈ 0.5
    for _ in 1:20
        p = randperm(length(scores))
        @test eer(scores[p], labels[p]) ≈ eer(scores, labels)
    end
    @test isnan(eer(Float64[], Bool[]))
    @test_throws DimensionMismatch eer([1.0], [true, false])
end

@testset "ISI fallback requires a visible valley" begin
    rng = Xoshiro(17)
    single = 10 .^ (-1.3 .+ 0.12 .* randn(rng, 10_000))
    thr, info = isi_threshold(single)
    @test thr == 0.25 && info.method == :default
    # Both populations have many observations, separated by a clear valley.
    two = vcat(10 .^ (-1.7 .+ 0.08 .* randn(rng, 5000)),
               10 .^ (-0.1 .+ 0.08 .* randn(rng, 5000)))
    thr, info = isi_threshold(two)
    @test info.method == :otsu
    @test 0.04 < thr < 0.5
    @test first(isi_threshold(fill(0.02, 100))) == 0.25
    @test first(isi_threshold([0.01, 0.5])) == 0.25
end

@testset "Duty cycle measures clipped interval union" begin
    ev = [USVEvent(a, b, NaN, NaN) for (a, b) in [(0., .4), (.1, .3), (.8, 1.)]]
    row = only(bout_table(ev, [1, 1, 1]; bounds=[(0., 1.)]))
    @test row.duty_cycle ≈ 0.6
    @test only(bout_table(ev, [1, 1, 1])).duty_cycle ≈ 0.6
    row = only(bout_table(ev, [1, 1, 1]; bounds=[(.2, .9)]))
    @test row.duty_cycle ≈ 0.3 / 0.7
    @test only(bout_table(USVEvent[], Int[]; bounds=[(0., 1.)])).duty_cycle == 0.0
end

@testset "Unicode annotations and recording identity" begin
    d = mktempdir()
    box(a, b) = USVBox(a, 0, b, 1)
    for (day, boxes, bboxes) in (("day1", [box(.1, .2), box(.8, .9)], [box(0., .3)]),
                                 ("day2", [box(.1, .2), box(.8, .9)], [box(0., .3), box(.7, 1.)]))
        dir = joinpath(d, day); mkpath(dir)
        wavwrite(1e-3 .* randn(Xoshiro(3), 300_000), joinpath(dir, "마우스.wav"); Fs=250_000, nbits=16, compression=WAV.WAVE_FORMAT_PCM)
        JLD.save(joinpath(dir, "마우스.jld"), "liness", boxes)
        JLD.save(joinpath(dir, "마우스_bouts.jld"), "liness", bboxes)
    end
    paths = [joinpath(d, day, "마우스.jld") for day in ("day1", "day2")]
    srcs = recording_sources(paths)
    @test length(srcs) == 2
    @test all(s -> s.bouts !== nothing, srcs)
    out = joinpath(d, "out")
    # Keep display labels ASCII so the plot smoke test needs no CJK fonts;
    # the audio and annotation paths themselves remain Unicode.
    results, syl, bts, _ = run_files([(path=p, file="rec") for p in paths]; outdir=out)
    rows = file_table(results, syl, bts)
    @test [r.file_index for r in rows] == [1, 2]
    @test [r.n_bouts for r in rows] == [1, 2]
    @test [r.n_outside_bouts for r in rows] == [1, 0]
    project = dirname(@__DIR__)
    script = joinpath(project, "scripts", "plot_bouts.jl")
    run(`$(Base.julia_cmd()) --project=$project $script $out --max-pages=1 --rows=1 --row-s=1.2`)
    @test all(s -> !s.qc_pass && isnan(s.f_mean_khz), syl)
    @test !isfile(joinpath(out, "plots", "syllable_scatter.png"))
    @test !isfile(joinpath(out, "plots", "band_deviation.png"))
    for fi in 1:2
        @test isfile(joinpath(out, "plots", "rec_file$(fi)_p01.png"))
    end
end

@testset "NAP removes only nonzero nuisance directions" begin
    E = [1. 1. 0. 0.; 0. 0. 1. 1.; 2. 2. 3. 3.]
    mouse = [1, 1, 2, 2]; batch = [1, 2, 1, 2]
    U = nap_fit(E, mouse, batch)
    @test size(U) == (3, 0)
    @test nap_apply(U, E) == E
    shifted = E .+ [0. 0. 0. 0.; 0. 0. 0. 0.; -1. 1. -1. 1.]
    U = nap_fit(shifted, mouse, batch; k=2)
    @test size(U) == (3, 1)
    corrected = nap_apply(U, shifted)
    @test corrected[:, 1] ≈ corrected[:, 2]
    @test corrected[:, 3] ≈ corrected[:, 4]
end

@testset "Training seed covers initialization and sampling" begin
    rng = Xoshiro(42)
    samples = [BoutSample(randn(rng, Float32, 4, 32), m, b) for m in 1:2 for b in 1:2]
    tp = TrainParams(seed=8, steps=2, C=8, E=8, crop=16, batchsize=4, log_every=0)
    model1, info1 = train_embedder(samples; tp)
    rand(100)  # unrelated default-RNG draws must not affect repeatability
    model2, info2 = train_embedder(samples; tp)
    @test info1.loss ≈ info2.loss
    @test all(a ≈ b for (a, b) in zip(Flux.trainables(model1), Flux.trainables(model2)))
end
