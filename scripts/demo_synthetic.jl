# End-to-end demo on synthetic recordings with known ground truth.
#
#   julia --project=. -t 4 scripts/demo_synthetic.jl [outdir]
#
# 10 mice × 5 days (each day = one batch with its own mic response, noise, clicks).
# Mice 1–5 = group A, 6–10 = group B; B has a planted effect: +5 kHz centre frequency
# and a noisier voice (noise_frac +0.2 → lower HNR). Checks, in order:
#   1. detection precision/recall vs truth, ISI threshold, bout agreement
#   2. features track the planted per-mouse traits (Spearman ρ over mice)
#   3. signed group comparison recovers the planted effects with the right sign
#   4. individual discrimination across days, with/without batch-effect correction

include(joinpath(@__DIR__, "..", "src", "USVPipeline.jl"))
include(joinpath(@__DIR__, "simulate.jl"))
using .USVPipeline, Random, Statistics, Printf, WAV

outdir = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "demo_out")
wavdir = joinpath(outdir, "wav"); mkpath(wavdir)
rng = Xoshiro(7)
fs = 300e3
nmice, ndays, dur_s = 10, 5, 8.0

mice = [rand_mouse(rng) for _ in 1:nmice]
for i in 6:10   # planted group effect
    m = mice[i]
    mice[i] = MouseTraits(m.f_center + 5, m.sweep, m.arch, m.fm_jitter, m.am_shimmer,
                          min(m.noise_frac + 0.2, 0.8), m.harmonic, m.dur_ms, m.isi_ms)
end
days = [rand_day(rng) for _ in 1:ndays]

manifest = NamedTuple[]
truths = Dict{String,Vector{NamedTuple}}()
for d in 1:ndays, m in 1:nmice
    x, truth = simulate_recording(rng, mice[m], days[d]; dur_s, fs)
    path = joinpath(wavdir, "m$(lpad(m, 2, '0'))_d$(d).wav")
    wavwrite(x ./ (1.05 * maximum(abs, x)), path; Fs=fs, nbits=16, compression=WAV.WAVE_FORMAT_PCM)   # per-file gain, as in real life
    push!(manifest, (path=path, mouse_id=m, batch_id=d, group=m <= 5 ? "A" : "B"))
    truths[path] = truth
end
@info "simulated $(length(manifest)) recordings"

results, syl, bts, info = run_manifest(manifest; outdir)

# ── 1. detection & bouts ─────────────────────────────────────────────
overlap(a1, b1, a2, b2) = min(b1, b2) - max(a1, a2) > 0
tp_t = 0; n_t = 0; tp_d = 0; n_d = 0; onset_err = Float64[]; agree = 0; npairs = 0
for r in results
    tr = truths[r.meta.path]
    ids = segment_bouts(r.events, info.threshold_s)
    match = [findfirst(e -> overlap(t.onset, t.offset, e.onset, e.offset), r.events) for t in tr]
    global n_t += length(tr); global tp_t += count(!isnothing, match)
    global n_d += length(r.events)
    global tp_d += count(e -> any(t -> overlap(t.onset, t.offset, e.onset, e.offset), tr), r.events)
    for (t, j) in zip(tr, match)
        j === nothing || push!(onset_err, abs(r.events[j].onset - t.onset) * 1000)
    end
    for i in 1:length(tr)-1   # consecutive true syllables: same-bout decision agrees?
        (match[i] === nothing || match[i+1] === nothing) && continue
        global npairs += 1
        global agree += (tr[i].bout == tr[i+1].bout) == (ids[match[i]] == ids[match[i+1]])
    end
end
println("\n── 1. Detection & bouts ──")
@printf("recall %.3f  precision %.3f  median |onset error| %.2f ms\n", tp_t / n_t, tp_d / n_d, median(onset_err))
@printf("ISI threshold %.0f ms (%s, η=%.2f); consecutive-pair bout agreement %.3f\n",
        1000info.threshold_s, info.method, info.eta, agree / npairs)
println("clicks rejected: ", sum(r.diag.n_clicks_rejected for r in results))

# ── 2. features vs planted traits ─────────────────────────────────────
ranks(v) = invperm(sortperm(v))
spearman(a, b) = cor(ranks(a), ranks(b))
med_by_mouse(f) = [median(filter(!isnan, [getproperty(s, f) for s in syl if s.mouse_id == m])) for m in 1:nmice]
println("\n── 2. Features vs planted per-mouse traits (Spearman ρ over 10 mice) ──")
for (feat, trait, sign) in ((:center_khz, :f_center, "+"), (:sweep_khz, :sweep, "+"), (:arch_khz, :arch, "+"),
                            (:jitter_rap_pct, :fm_jitter, "+"), (:shimmer_apq3_pct, :am_shimmer, "+"),
                            (:hnr_db, :noise_frac, "−"), (:ridge_spread_khz, :noise_frac, "+"),
                            (:harmonic_ratio_db, :harmonic, "+"), (:duration_ms, :dur_ms, "+"))
    fm = med_by_mouse(feat)
    ok = .!isnan.(fm)
    @printf("%-18s ↔ %-11s expected %s   ρ = %+.2f  (n=%d)\n", feat, trait, sign,
            spearman(fm[ok], getproperty.(mice, trait)[ok]), count(ok))
end
println("bout timing: mean ISI vs isi_ms ρ = ",
        round(spearman([median(filter(!isnan, [b.mean_isi_ms for b in bts if b.mouse_id == m])) for m in 1:nmice],
                       getproperty.(mice, :isi_ms)); digits=2))

# ── 3. signed group comparison ───────────────────────────────────────
println("\n── 3. Group B − A (animal-level, cluster bootstrap 95% CI) ──")
println("planted: center +5 kHz on top of random traits; noise_frac +0.2 (→ HNR down, spread up)")
for f in (:center_khz, :hnr_db, :ridge_spread_khz, :jitter_rap_pct, :shimmer_apq3_pct, :sweep_khz)
    c = compare_groups(syl, f; a="A", b="B")
    @printf("%-18s %+8.3f  [%+8.3f, %+8.3f]  g=%+.2f\n", f, c.diff, c.ci_lo, c.ci_hi, c.hedges_g)
end
true_center = mean(getproperty.(mice[6:10], :f_center)) - mean(getproperty.(mice[1:5], :f_center))
@printf("(true center difference incl. random draws: %+.3f kHz)\n", true_center)

# ── 4. individual discrimination ─────────────────────────────────────
samples, refs = bout_samples(results, info.threshold_s)
train_days, test_days = 1:3, 4:5
println("\n── 4. Individual discrimination: train days $train_days, test days $test_days ──")
println("bouts: ", length(samples), "  (train ", count(s -> s.batch in train_days, samples),
        ", test ", count(s -> s.batch in test_days, samples), ")")

function run_variant(name, samples; mode, nap_k, λ, steps=1200)
    S = channel_correct(samples; mode, refs)
    tr = [s for s in S if s.batch in train_days]
    te = [s for s in S if s.batch in test_days]
    st = fit_standardizer(tr)
    tr, te = standardize(tr, st), standardize(te, st)
    t0 = time()
    model, _ = train_embedder(tr; tp=TrainParams(steps=steps, λ_adv=λ, log_every=0))
    Etr, Ete = embed(model, tr), embed(model, te)
    μ = vec(mean(Etr; dims=2))
    U = nap_k > 0 ? nap_fit(Etr .- μ, [s.mouse for s in tr], [s.batch for s in tr]; k=nap_k) : zeros(size(Etr, 1), 0)
    Ptr, Pte = postprocess(Etr, μ, U), postprocess(Ete, μ, U)
    mte, bte = [s.mouse for s in te], [s.batch for s in te]
    v = verification_eval(Pte, mte, bte)
    leak = batch_leak(Pte, mte, bte)
    acc = closed_set_accuracy(Ptr, [s.mouse for s in tr], Pte, mte)
    @printf("%-28s EER cross-day %5.1f%%  same-day %5.1f%%  | ID acc %5.1f%% (chance 10%%) | day leak %4.0f%% (chance %2.0f%%) | %3.0f s\n",
            name, 100v.eer_cross_batch, 100v.eer_same_batch, 100acc, 100leak.accuracy, 100leak.chance, time() - t0)
end

run_variant("no correction", samples; mode=:none, nap_k=0, λ=0.0)
run_variant("batch CMN + NAP", samples; mode=:batch_mean, nap_k=2, λ=0.0)
run_variant("batch CMN + NAP + adversary", samples; mode=:batch_mean, nap_k=2, λ=0.3)
run_variant("noise-floor ref + NAP", samples; mode=:noise_floor, nap_k=2, λ=0.0)
