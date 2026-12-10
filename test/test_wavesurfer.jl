# Tests for WaveSurfer (.h5) export.
#   julia --project=. test/test_wavesurfer.jl
# Optional: also run against WaveSurfer's own test files
#   WAVESURFER_TESTDATA=/path/to/Wavesurfer/+ws/+test julia --project=. test/test_wavesurfer.jl

include(joinpath(@__DIR__, "..", "src", "H5Wav.jl"))
using .H5Wav, HDF5, WAV, Test

nativeref(counts, coef, scale) = evalpoly.(Float64.(counts), Ref(coef)) ./ scale

@testset "WaveSurfer synthetic" begin
    dir = mktempdir()
    coef = [-0.005, 10 / 32768, -1e-14, 7e-19]              # typical ADC polynomial (V)
    # new-style header, 3 AI channels, 2 active, 2 sweeps, 250 kHz
    pn = joinpath(dir, "new_0001-0002.h5")
    n = 25_000
    raw = [Int16.(round.(12000 .* sin.(2π * f .* (0:n-1) ./ 250e3))) for f in (60e3, 70e3)]
    h5open(pn, "w") do f
        f["header/VersionString"] = ["0.97"]
        f["header/AcquisitionSampleRate"] = reshape([250000.0], 1, 1)
        f["header/AIChannelNames"] = ["AI0", "AI1", "AI2"]
        f["header/AIChannelUnits"] = ["V", "Pa", "V"]
        f["header/AIChannelScales"] = reshape([1.0, 0.5, 1.0], 1, 3)
        f["header/IsAIChannelActive"] = reshape([1.0, 1.0, 0.0], 1, 3)
        f["header/AIScalingCoefficients"] = hcat(coef, coef, coef)       # stored for all 3
        for s in 1:2
            f["sweep_000$s/analogScans"] = hcat(raw[1] .+ Int16(s), raw[2])   # (nScans, nCh)
            f["sweep_000$s/timestamp"] = reshape([Float64(s)], 1, 1)
            f["sweep_000$s/digitalScans"] = zeros(UInt8, n)              # must not be exported
        end
    end
    h5open(f -> @test(is_wavesurfer(f)), pn)
    rows = h5_to_wav(pn, joinpath(dir, "out"); verbose=false)         # auto-dispatch
    @test length(rows) == 2 && rows[1].fs == 250_000 && rows[1].channel_names == "AI0|AI1"
    y, fs = wavread(split(rows[2].outputs, ";")[1]; format="native")
    @test fs == 250_000 && y[:, 1] == raw[1] .+ Int16(2) && y[:, 2] == raw[2]   # bit-exact counts

    rows = wavesurfer_to_wav(pn, joinpath(dir, "nat"); units=:native, channels=["AI1"], verbose=false)
    y, _ = wavread(split(rows[1].outputs, ";")[1])
    @test rows[1].units == "Pa"
    @test maximum(abs, y[:, 1] .- nativeref(raw[2], coef, 0.5)) < 1e-6      # Float32 precision

    rows = wavesurfer_to_wav(pn, joinpath(dir, "join"); join_sweeps=true, segment_s=0.03, verbose=false)
    parts = split(rows[1].outputs, ";")
    @test length(rows) == 1 && rows[1].n_samples == 2n && length(parts) == 7   # 0.2 s / 0.03 s
    allc = vcat((wavread(p; format="native")[1] for p in parts)...)
    @test allc[:, 2] == vcat(raw[2], raw[2]) && allc[n+1:end, 1] == raw[1] .+ Int16(2)

    @test length(wavesurfer_to_wav(pn, joinpath(dir, "sel"); sweeps=[2], verbose=false)) == 1

    # old-style header, nominal 300 kHz with v0.912 → real rate 100 MHz / 333
    po = joinpath(dir, "old_0001.h5")
    h5open(po, "w") do f
        f["header/VersionString"] = ["0.912"]
        f["header/Acquisition/SampleRate"] = reshape([300000.0], 1, 1)
        f["header/Acquisition/AnalogChannelNames"] = ["AI0"]
        f["header/Acquisition/AnalogChannelScales"] = reshape([1.0], 1, 1)
        f["header/Acquisition/IsAnalogChannelActive"] = reshape([1.0], 1, 1)
        f["sweep_0001/analogScans"] = reshape(raw[1], :, 1)
    end
    info = h5open(wavesurfer_info, po)
    @test info.fs ≈ 100e6 / 333 && info.coef === nothing
    rows = h5_to_wav(po, joinpath(dir, "old"); verbose=false)
    @test rows[1].fs == 300_300 && rows[1].fs_exact ≈ 100e6 / 333
    @test_throws ErrorException wavesurfer_to_wav(po, dir; units=:native, verbose=false)

    # mixed folder: generic + WaveSurfer rows share one CSV log
    h5open(joinpath(dir, "generic.h5"), "w") do f
        f["data"] = rand(Float32, 20_000); attrs(f)["fs"] = 250_000
    end
    rows, failed = convert_dir(dir, joinpath(dir, "batch"); recursive=false)
    @test isempty(failed) && length(rows) == 4 && isfile(joinpath(dir, "batch", "conversion_log.csv"))
end

testdata = get(ENV, "WAVESURFER_TESTDATA", "")
if !isempty(testdata) && isdir(testdata)
    @testset "WaveSurfer real test files" begin
        find(name) = first(p for (r, _, fs) in walkdir(testdata) for fn in fs
                           for p in (joinpath(r, fn),) if fn == name)
        out = mktempdir()
        # sample-rate rules, as asserted in WaveSurfer's LoadDataFileTestCase.m
        for (name, ticks) in (("30_kHz_sampling_rate_0p912_0001.h5", 3333),
                              ("30_kHz_sampling_rate_0p913_0001.h5", 3333),
                              ("29997_Hz_sampling_rate_0p912_0001.h5", 3333),
                              ("29997_Hz_sampling_rate_0p913_0001.h5", 3333))
            info = h5open(wavesurfer_info, find(name))
            @test 100e6 / info.fs ≈ ticks
        end
        p = find("multiple_sweeps_0001-0010.h5")
        rows = h5_to_wav(p, out; verbose=false)
        @test length(rows) == 10 && all(r.fs == 20_000 && r.n_samples == 20_000 for r in rows)
        @test length(h5_to_wav(p, out; sweeps=2:7, verbose=false)) == 6
        raw = h5read(p, "sweep_0003/analogScans")
        @test vec(wavread(rows[3].outputs; format="native")[1]) == vec(raw)
        # native units vs the polynomial in the header
        p2 = find("multiple_sweeps_multiple_channels_0001-0009.h5")
        coef = h5read(p2, "header/AIScalingCoefficients")
        raw2 = h5read(p2, "sweep_0001/analogScans")
        r2 = wavesurfer_to_wav(p2, out; units=:native, sweeps=[1], verbose=false)[1]
        y2 = wavread(r2.outputs)[1]
        @test r2.n_channels == 2 && r2.fs == 1000
        @test maximum(abs, y2[:, 2] .- nativeref(raw2[:, 2], coef[:, 2], 1.0)) < 1e-6
        # old file: 7 AI channels, 5 active, coefficients stored for all 7
        p3 = find("this_one_already_has_scaling_coeffs.h5")
        info = h5open(wavesurfer_info, p3)
        @test info.names == ["AI0", "AI2", "AI3", "AI5", "AI6"] && size(info.coef) == (4, 5)
        @test h5_to_wav(p3, out; units=:native, verbose=false)[1].n_channels == 5
        # old file without coefficients: counts work, native refuses
        p4 = find("acquired_without_scaling_coeffs_0001.h5")
        @test h5_to_wav(p4, out; verbose=false)[1].n_channels == 5
        @test_throws ErrorException h5_to_wav(p4, out; units=:native, verbose=false)
    end
else
    @info "set WAVESURFER_TESTDATA to also test against WaveSurfer's own files"
end
