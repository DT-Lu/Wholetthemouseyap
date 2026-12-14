# Compare two recordings directly (no manifest file).
#
#   julia --project=. scripts/compare_h5.jl A.h5 B.h5 [channel] [outdir]
#
# A and B are WaveSurfer .h5 files (.wav also works). `channel` is the analog input that
# carries the microphone (1-based, default 1; use the same index as in the GUI).
# Prints B − A per feature and writes syllables.csv, bouts.csv, compare.csv to `outdir`
# (default: ./compare_out).

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
using .USVPipeline, Printf

length(ARGS) >= 2 || error("usage: julia --project=. scripts/compare_h5.jl A.h5 B.h5 [channel] [outdir]")
file_a, file_b = ARGS[1], ARGS[2]
channel = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
outdir = length(ARGS) >= 4 ? ARGS[4] : joinpath(pwd(), "compare_out")

table, results, syl, bts, info = compare_files(file_a, file_b; channel, outdir)

@printf("\nA = %s\nB = %s\nchannel %d, bout threshold %.0f ms (%s)\n\n",
        file_a, file_b, channel, 1000info.threshold_s, info.method)
@printf("%-10s %-20s %10s %10s %10s  %-23s %7s %6s %6s\n",
        "level", "feature", "A", "B", "B − A", "95% CI", "Cliff δ", "n_A", "n_B")
for r in table
    ci = isnan(r.ci_lo) ? "" : @sprintf("[%+.3f, %+.3f]", r.ci_lo, r.ci_hi)
    δ = isnan(r.cliffs_delta) ? "" : @sprintf("%+.2f", r.cliffs_delta)
    @printf("%-10s %-20s %10.3f %10.3f %+10.3f  %-23s %7s %6d %6d\n",
            r.level, r.feature, r.median_a, r.median_b, r.diff, ci, δ, r.n_a, r.n_b)
end
println("\nCIs resample syllables/bouts within each recording: they describe these two files,")
println("not the animals. Results written to $outdir")
