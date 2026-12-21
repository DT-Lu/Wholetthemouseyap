using Test, Random, WAV, CSV
root = dirname(@__DIR__)
out = mktempdir()
mkpath(out)
# Four short pages reproduce the former three-page truncation cheaply. The
# last page contains tones below 30 kHz and above 110 kHz.
fs = 250_000
x = 1e-3 .* randn(Xoshiro(11), 300_000)
for i in eachindex(x)
    t = (i-1) / fs
    if 0.98 < t < 1.12
        x[i] += .04 * sin(2pi*10e3*t) + .04 * sin(2pi*120e3*t)
    end
end
wav = joinpath(out,"range.wav")
wavwrite(x,wav; Fs=fs, nbits=16, compression=WAV.WAVE_FORMAT_PCM)
CSV.write(joinpath(out,"files.csv"), [(file="range", file_index=1, audio=wav, channel=1,
    bout_source="annotated", syllable_source="annotated", bout_threshold_s=NaN)])
CSV.write(joinpath(out,"syllables.csv"), [(file="range",file_index=1,bout=1,onset_s=.98,offset_s=1.12,isi_before_ms=NaN,
    f_mean_khz=10.0, snr_db=20.0, duration_ms=140.0, center_khz=10.0,
    f_band_median_khz=10.0, f_abs_dev_band_pct=0.0, level_band_median_db=20.0, level_abs_dev_band_db=0.0)])
dyn = (f_within_sd_khz=NaN, f_neighbour_corr=NaN, f_trend_khz_per_s=NaN, f_wave_amp_khz=NaN,
       f_wave_r2=NaN, f_wave_p=NaN, f_is_wave=NaN, f_wave_hz=NaN, level_within_sd_db=NaN,
       level_neighbour_corr=NaN, level_trend_db_per_s=NaN, level_wave_amp_db=NaN,
       level_wave_r2=NaN, level_wave_p=NaN, level_is_wave=NaN, level_wave_hz=NaN)
CSV.write(joinpath(out,"bouts.csv"), [merge((file="range",file_index=1,bout=1,onset=.98,offset=1.12,n_syllables=1), dyn)])
script = joinpath(root,"scripts/plot_bouts.jl")
run(`$(Base.julia_cmd()) --project=$root $script $out --row-s=0.3 --rows=1`)
@testset "All recording pages by default" begin
    @test all(isfile(joinpath(out,"plots","range_p$(lpad(i,2,'0')).png")) for i in 1:4)
    @test !isfile(joinpath(out,"plots","range_p05.png"))
end
@testset "Bout dynamics plots" begin
    @test isfile(joinpath(out,"plots","bout_dynamics.png"))
    @test isfile(joinpath(out,"plots","range_seq_p01.png"))
end
@testset "Syllable and bout-length plots" begin
    @test isfile(joinpath(out,"plots","syllable_features.png"))
    @test isfile(joinpath(out,"plots","syllable_scatter.png"))
    @test isfile(joinpath(out,"plots","bout_length.png"))
    @test isfile(joinpath(out,"plots","band_deviation.png"))
end
limited = joinpath(out,"limited")
run(`$(Base.julia_cmd()) --project=$root $script $out $limited --row-s=0.3 --rows=1 --max-pages=1`)
@testset "Explicit page cap" begin
    @test isfile(joinpath(limited,"range_p01.png"))
    @test !isfile(joinpath(limited,"range_p02.png"))
end

@testset "plot_bouts options: clear errors, no crash" begin
    # load only parse_cli from the script (no plotting stack)
    ex = Meta.parseall(read(joinpath(@__DIR__, "..", "scripts", "plot_bouts.jl"), String))
    def = only(e for e in ex.args if e isa Expr && e.head === :function && e.args[1].args[1] === :parse_cli)
    M = Module(); Core.eval(M, def)
    pc(a...) = Base.invokelatest(M.parse_cli, collect(String, a))
    msg(a...) = try pc(a...); "" catch e; sprint(showerror, e) end
    pos, o = pc("out", "--rows=3", "--t1=12.5", "--files=m01,m03")
    @test pos == ["out"] && o[:rows] == 3 && o[:t1] == 12.5 && o[:files] == ["m01", "m03"]
    @test occursin("unknown option --no-spec", msg("--no-spec"))         # used to be a BoundsError
    @test occursin("--seq-rows=", msg("--no-spec"))                      # lists the options
    @test occursin("needs a value", msg("--rows"))
    @test occursin("needs a value", msg("--rows="))
    @test occursin("not a whole number", msg("--rows=2.5"))
    @test occursin("not a number", msg("--t0=abc"))
    @test occursin("--wave-alpha is gone", msg("--wave-alpha"))
end
