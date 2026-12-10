# Tests for H5Wav on synthetic HDF5 layouts a recording GUI might produce.
#   julia --project=. test/test_h5wav.jl

include(joinpath(@__DIR__, "..", "src", "H5Wav.jl"))
using .H5Wav, HDF5, WAV, Test

dir = mktempdir()
out = joinpath(dir, "wav")
n = 300_000                                   # 1 s at 300 kHz
t = (0:n-1) ./ 300e3
tone(f, a) = a .* sin.(2π * f .* t)

@testset "H5Wav" begin
    # A: one 2-D float dataset, fs as root attribute. Julia (2, n) == h5py (n, 2).
    pa = joinpath(dir, "gui_a.h5")
    h5open(pa, "w") do f
        f["data"] = permutedims(hcat(tone(60e3, 0.8), tone(70e3, 0.5)))
        attrs(f)["fs"] = 300_000
        f["meta/gains"] = [1.0, 2.0, 3.0]                       # small dataset, not audio
    end
    @test H5Wav.find_audio_datasets(h5open(pa)) == ["/data"]
    log = h5_to_wav(pa, out; verbose=false)[1]
    y, fs = wavread(joinpath(out, "gui_a.wav"))
    @test fs == 300_000 && size(y) == (n, 2) && log.format == "float32"
    @test maximum(abs, y[:, 1] .- tone(60e3, 0.8)) < 1e-6
    @test log.fs_source == "attr /@fs"

    # B: Int16 1-D in a group, fs as scalar dataset next to it → bit-exact PCM16 passthrough
    pb = joinpath(dir, "gui_b.h5")
    raw = Int16.(round.(tone(55e3, 0.3) .* 32767))
    h5open(pb, "w") do f
        f["recording/audio"] = raw
        f["recording/sample_rate"] = 300000.0
    end
    log = h5_to_wav(pb, out; verbose=false)[1]
    y, fs = wavread(joinpath(out, "gui_b.wav"); format="native")
    @test fs == 300_000 && vec(y) == raw && log.format == "pcm16" && log.gain == 1.0

    # C: per-channel datasets in volts (±5 V), rate in kHz on the group → stacked, peak-scaled
    pc = joinpath(dir, "gui_c.h5")
    h5open(pc, "w") do f
        f["acq/ch0"] = Float32.(tone(65e3, 5.0))
        f["acq/ch1"] = Float32.(tone(75e3, 2.5))
        attrs(f["acq"])["SampleRate_kHz"] = 300.0
    end
    log = h5_to_wav(pc, out; dataset=["/acq/ch0", "/acq/ch1"], format=:pcm16, verbose=false)[1]
    y, fs = wavread(joinpath(out, "gui_c.wav"))
    @test fs == 300_000 && size(y, 2) == 2 && log.n_clipped == 0
    @test isapprox(log.gain, 1 / 5; rtol=1e-3)
    @test isapprox(maximum(abs, y[:, 1]), 1.0; atol=1e-3)
    @test isapprox(maximum(abs, y[:, 2]), 0.5; atol=1e-3)       # relative level preserved

    # D: (n, 1) dataset (channel dim 2) + time vector, no fs anywhere → fs from Δt
    pd = joinpath(dir, "gui_d.h5")
    td = (0:199_999) ./ 200e3
    h5open(pd, "w") do f
        f["signal"] = reshape(0.1 .* sin.(2π * 40e3 .* td), :, 1)
        f["time"] = collect(td)
    end
    log = h5_to_wav(pd, out; verbose=false)[1]
    @test log.fs == 200_000 && log.n_channels == 1 && occursin("time vector", log.fs_source)

    # E: no sample rate → clear error; works when fs is given
    pe = joinpath(dir, "gui_e.h5")
    h5open(pe, "w") do f
        f["x"] = tone(60e3, 0.2)
    end
    @test_throws ErrorException h5_to_wav(pe, out; verbose=false)
    @test h5_to_wav(pe, out; fs=300_000, verbose=false)[1].fs == 300_000

    # F: segment splitting and small chunks (streaming path) give identical samples
    log = h5_to_wav(pa, joinpath(dir, "split"); segment_s=0.3, chunk_samples=4096, verbose=false)[1]
    parts = split(log.outputs, ";")
    @test length(parts) == 4
    @test vcat((wavread(p)[1] for p in parts)...) ≈ wavread(joinpath(out, "gui_a.wav"))[1]

    # G: channel selection
    log = h5_to_wav(pa, joinpath(dir, "ch2"); channels=[2], verbose=false)[1]
    @test log.n_channels == 1
    @test maximum(abs, wavread(log.outputs)[1][:, 1] .- tone(70e3, 0.5)) < 1e-6

    # H: batch over a folder, one bad file reported, CSV log written
    rows, failed = convert_dir(dir, joinpath(dir, "batch"); recursive=false)
    @test length(rows) == 4                    # a, b, c (largest of ch0/ch1), d; e fails (no fs)
    @test length(failed) == 1 && endswith(failed[1].first, "gui_e.h5")
    @test isfile(joinpath(dir, "batch", "conversion_log.csv"))

    # h5_tree prints without error
    @test occursin("SampleRate_kHz", sprint(io -> h5_tree(pc; io)))
end
