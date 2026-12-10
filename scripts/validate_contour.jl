# Validate the contour features on the controlled pseudodata (pseudodata_261030):
# do the Legendre coefficients recover the generator's center / sweep / arch?
#
#   julia --project=. scripts/validate_contour.jl <pseudodata_dir>
# (pseudodata_dir = axis_project/pseudodata_261030: metadata.csv + wav/)
#
# Two modes per noisy wav:
#   oracle   : event timing from metadata (feature accuracy alone)
#   detected : longest event from detect_usv (detection + features)

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline, CSV, Statistics, Printf

length(ARGS) >= 1 || error("usage: julia --project=. scripts/validate_contour.jl <pseudodata_dir>")
dir = ARGS[1]
meta = CSV.File(joinpath(dir, "metadata.csv"))
fp = FeatureParams()

rows = NamedTuple[]
for r in meta
    x, fs = load_audio(joinpath(dir, r.noisy_wav))
    floor = noise_floor(x, fs, fp.spec)
    oracle = USVEvent(r.onset_ms / 1000, (r.onset_ms + r.duration_ms) / 1000, NaN, NaN)
    fo = syllable_features(x, fs, oracle; fp, floor)
    evs, _ = detect_usv(x, fs)
    fd = isempty(evs) ? nothing :
         syllable_features(x, fs, evs[argmax([e.offset - e.onset for e in evs])]; fp, floor)
    push!(rows, (snr=r.snr_db, axis=r.axis, traj=r.trajectory_id,
                 true_center=r.center_khz, true_sweep=r.sweep_khz, true_arch=r.arch_khz,
                 o_center=fo.center_khz, o_sweep=fo.sweep_khz, o_arch=fo.arch_khz,
                 found=fd !== nothing,
                 d_center=fd === nothing ? NaN : fd.center_khz,
                 d_sweep=fd === nothing ? NaN : fd.sweep_khz,
                 d_arch=fd === nothing ? NaN : fd.arch_khz))
end

mae(a, b) = (m = .!isnan.(b); mean(abs.(a[m] .- b[m])))
println("\nAbsolute error [kHz], mean over all clips (true ranges: center ±12, sweep ±30, arch ±18 around base)")
@printf("%-6s %-9s %8s %8s %8s %8s\n", "SNR", "mode", "center", "sweep", "arch", "found")
for snr in sort(unique(getfield.(rows, :snr)); rev=true)
    R = filter(r -> r.snr == snr, rows)
    g(f) = getfield.(R, f)
    @printf("%-6.0f %-9s %8.3f %8.3f %8.3f %8s\n", snr, "oracle",
            mae(g(:true_center), g(:o_center)), mae(g(:true_sweep), g(:o_sweep)), mae(g(:true_arch), g(:o_arch)), "-")
    @printf("%-6.0f %-9s %8.3f %8.3f %8.3f %5d/%d\n", snr, "detected",
            mae(g(:true_center), g(:d_center)), mae(g(:true_sweep), g(:d_sweep)), mae(g(:true_arch), g(:d_arch)),
            count(g(:found)), length(R))
end

# Signed direction: along each trajectory only one parameter moves. Regress recovered on
# true values of the moving parameter (slope ≈ 1 → correct sign and scale), and check the
# two parameters that should stay fixed.
println("\nPer-axis slope of recovered vs true (oracle timing). Diagonal ≈ 1, off-diagonal ≈ 0:")
slope(x, y) = (m = .!isnan.(y); cov(x[m], y[m]) / var(x[m]))
@printf("%-6s %-10s %8s %8s %8s\n", "SNR", "moved", "→center", "→sweep", "→arch")
for snr in sort(unique(getfield.(rows, :snr)); rev=true), (ax, tf) in (("offset", :true_center), ("sweep", :true_sweep), ("curvature", :true_arch))
    R = filter(r -> r.snr == snr && r.axis == ax, rows)
    # remove per-base offsets so only the within-trajectory variation counts
    x = Float64[]; yc = Float64[]; ys = Float64[]; ya = Float64[]
    for t in unique(getfield.(R, :traj))
        Rt = filter(r -> r.traj == t, R)
        c(v) = v .- mean(filter(!isnan, v))
        append!(x, c(getfield.(Rt, tf)))
        append!(yc, c(getfield.(Rt, :o_center))); append!(ys, c(getfield.(Rt, :o_sweep))); append!(ya, c(getfield.(Rt, :o_arch)))
    end
    @printf("%-6.0f %-10s %8.3f %8.3f %8.3f\n", snr, ax, slope(x, yc), slope(x, ys), slope(x, ya))
end
