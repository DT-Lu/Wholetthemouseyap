# Preserve absolute pitch. Cents describe ratios to the same recording or length band.
_cents(f, ref) = isfinite(f) && isfinite(ref) && f > 0 && ref > 0 ? 1200 * log2(f / ref) : NaN

const QUALITY_TARGETS = (:jitter_rap_pct, :shimmer_apq3_pct, :hnr_db)
const ADJUSTED_QUALITY = Tuple(Symbol(f, "_adj") for f in QUALITY_TARGETS)

"""
    adjust_quality(rows) -> (rows, fits)

Standardize voice-quality measures to common covariate medians. Estimate nuisance
slopes from within-recording variation (recording fixed effects). Only subtract
the covariate contribution, keeping recording offsets and all raw columns.
Fit positive jitter and shimmer on the log scale, then return percentages.
HNR is already in dB and stays on that scale.
Returns NaN for excluded rows or an unidentified model. Fits are descriptive
sensitivity analyses, conditional on the estimated coefficients.
"""
function adjust_quality(rows::AbstractVector)
    out = NamedTuple[r for r in rows]
    fits = NamedTuple[]
    for (target, adjusted) in zip(QUALITY_TARGETS, ADJUSTED_QUALITY)
        log_response = target != :hnr_db
        valid(r) = r.qc_pass && r.duration_ms > 0 && (!log_response || r[target] > 0) &&
            all(isfinite, (r.snr_db, r.sweep_khz, r.arch_khz, r.duration_ms, r[target]))
        idx = findall(valid, rows)
        standardized = fill(NaN, length(rows))
        ref = fill(NaN, 4)
        slopes = fill(NaN, 4)
        groups = Dict{Int,Vector{Int}}()
        for (j, i) in enumerate(idx)
            push!(get!(groups, rows[i].file_index, Int[]), j)
        end
        status = "insufficient_data"
        # Require at least one residual degree of freedom after file intercepts.
        if length(idx) > length(groups) + 4
            rs = rows[idx]
            X = hcat([r.snr_db for r in rs], [abs(r.sweep_khz) for r in rs],
                     [abs(r.arch_khz) for r in rs], [log(r.duration_ms) for r in rs])
            y = Float64[r[target] for r in rs]
            log_response && (y = log.(y))
            Xw, yw = copy(X), copy(y)
            for g in values(groups)
                Xw[g, :] .-= mean(X[g, :]; dims=1)
                yw[g] .-= mean(y[g])
            end
            # Subtracting two floating-point timestamps can create artificial
            # duration variation even when every syllable has the same length.
            tol = sqrt(eps(Float64))
            scale = maximum(abs, Xw; dims=1)
            if any(scale .<= tol .* max.(1.0, maximum(abs, X; dims=1)))
                status = "no_within_recording_variation"
            elseif rank(Xw ./ scale; rtol=tol) < 4
                status = "collinear_predictors"
            else
                ref = vec(median(X; dims=1))
                slopes = ((Xw ./ scale) \ yw) ./ vec(scale)
                z = y - (X .- ref') * slopes
                log_response && (z = exp.(z))
                if all(isfinite, z)
                    standardized[idx] = z
                    status = "ok"
                else
                    status = "nonfinite_predictions"
                end
            end
        end
        push!(fits, (feature=String(target), response_scale=log_response ? "log_pct" : "dB",
                     n=length(idx), recordings=length(groups),
                     fitted=status == "ok", status=status, snr_ref=ref[1], abs_sweep_ref=ref[2],
                     abs_arch_ref=ref[3], log_duration_ref=ref[4], snr_slope=slopes[1],
                     abs_sweep_slope=slopes[2], abs_arch_slope=slopes[3], log_duration_slope=slopes[4]))
        for i in eachindex(out)
            out[i] = merge(out[i], NamedTuple{(adjusted,)}((standardized[i],)))
        end
    end
    return out, fits
end
