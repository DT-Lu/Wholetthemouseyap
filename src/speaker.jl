# Part 2 — Individual ("speaker") discrimination from bouts.
#
#   bout → active-frame log spectrogram (30–110 kHz, pooled to `nbins`, silence dropped)
#        → channel correction (batch effect, input level)
#        → ECAPA-lite embedder trained with AAM-softmax on mouse ID
#          (+ optional adversarial batch head with gradient reversal)
#        → embedding post-processing: centering, NAP (batch subspace removal), length norm
#        → cosine scoring, evaluated on cross-batch trials only
#
# Terminology: `batch` = whatever recording condition you want the embedding to ignore
# (day, rig, microphone, cage …). Every correction below assumes batches are CROSSED with
# mice (several mice per batch, each mouse in several batches). If each batch holds one
# mouse, batch and identity are confounded and no method can separate them; use
# `mode=:noise_floor` for the input correction and skip the adversary/NAP in that case.

# ───────────────────────────── features ─────────────────────────────

struct BoutSample
    X::Matrix{Float32}   # nbins × T log10 power, active frames only
    mouse::Int
    batch::Int
end

"""Average adjacent band bins into `nbins` groups (rows of S)."""
function pool_bins(S::AbstractMatrix, nbins::Int)
    nb = size(S, 1)
    edges = round.(Int, range(0, nb; length=nbins + 1))
    P = similar(S, nbins, size(S, 2))
    for i in 1:nbins
        P[i, :] .= vec(mean(@view(S[edges[i]+1:edges[i+1], :]); dims=1))
    end
    return P
end

"""
    bout_logspec(x, fs, events; sp, nbins=64, pad_ms=2.0) -> Matrix{Float32}

Log power of the frames inside the bout's syllables (± `pad_ms`), concatenated:
the USV equivalent of dropping non-speech frames before a speaker embedding.
"""
function bout_logspec(x, fs, events::AbstractVector{USVEvent};
                      sp::SpecParams=SpecParams(), nbins::Int=64, pad_ms::Float64=2.0)
    pad = pad_ms / 1000
    nf = nframes(length(x), sp)
    frames = Int[]
    for e in events
        a = max(1, time_to_frame(e.onset - pad, fs, sp))
        b = min(nf, time_to_frame(e.offset + pad, fs, sp))
        append!(frames, a:b)
    end
    frames = unique(frames)
    S = pool_bins(spec_frames(x, fs, sp, frames), nbins)
    return Float32.(log10.(S .+ 1e-20))
end

"""Pooled log10 noise floor of a file, for `channel_correct(...; mode=:noise_floor)`."""
log_floor(x, fs; sp::SpecParams=SpecParams(), nbins::Int=64) =
    Float32.(log10.(vec(pool_bins(reshape(noise_floor(x, fs, sp), :, 1), nbins)) .+ 1e-20))

"""
    channel_correct(samples; mode=:batch_mean, refs=nothing) -> Vector{BoutSample}

Input-level batch-effect correction. A microphone/room frequency response multiplies the
power spectrum, i.e. it is an additive offset in log power, so subtracting a reference
log spectrum removes it (cepstral-mean-normalization logic).
  :batch_mean  subtract the mean log spectrum of all active frames in the sample's batch
               (valid only if batches contain several mice; else it removes identity too)
  :noise_floor subtract `refs[i]`, the log noise floor of the file the bout came from
               (assumes roughly white background noise; usable when batch == mouse)
  :none
"""
function channel_correct(samples::Vector{BoutSample}; mode::Symbol=:batch_mean, refs=nothing)
    mode === :none && return samples
    if mode === :batch_mean
        ref = Dict{Int,Vector{Float32}}()
        for b in unique(s.batch for s in samples)
            frames = reduce(hcat, (s.X for s in samples if s.batch == b))
            ref[b] = vec(mean(frames; dims=2))
        end
        return [BoutSample(s.X .- ref[s.batch], s.mouse, s.batch) for s in samples]
    elseif mode === :noise_floor
        refs === nothing && throw(ArgumentError("mode=:noise_floor needs refs"))
        return [BoutSample(s.X .- refs[i], s.mouse, s.batch) for (i, s) in enumerate(samples)]
    end
    throw(ArgumentError("unknown mode $mode"))
end

"""Per-bin standardization statistics from the training set; apply with `standardize`."""
function fit_standardizer(samples::Vector{BoutSample})
    allX = reduce(hcat, (s.X for s in samples))
    return vec(mean(allX; dims=2)), vec(std(allX; dims=2)) .+ 1f-3
end
standardize(samples, (μ, σ)) = [BoutSample((s.X .- μ) ./ σ, s.mouse, s.batch) for s in samples]

# ───────────────────────────── model ─────────────────────────────

se_block(C; r=4) = SkipConnection(
    Chain(x -> mean(x; dims=1), Conv((1,), C => C ÷ r, relu), Conv((1,), C ÷ r => C, sigmoid)),
    (g, x) -> x .* g)

res_block(C, d) = SkipConnection(Chain(
        Conv((3,), C => C; pad=d, dilation=d), BatchNorm(C, relu),
        Conv((1,), C => C), BatchNorm(C, relu),
        se_block(C)), +)

"""Attentive statistics pooling: attention-weighted mean and std over time."""
struct AttentiveStatsPool
    att::Chain
end
Flux.@layer AttentiveStatsPool
AttentiveStatsPool(C::Int, A::Int=64) =
    AttentiveStatsPool(Chain(Conv((1,), C => A, tanh), Conv((1,), A => C)))
function (m::AttentiveStatsPool)(h)          # h: (T, C, B)
    w = softmax(m.att(h); dims=1)
    μ = sum(w .* h; dims=1)
    σ = sqrt.(max.(sum(w .* h .^ 2; dims=1) .- μ .^ 2, 1f-5))
    return vcat(dropdims(μ; dims=1), dropdims(σ; dims=1))   # (2C, B)
end

"""ECAPA-TDNN-lite: conv stem, 3 dilated SE-residual blocks, attentive stats pooling."""
ecapa_lite(F::Int; C::Int=128, E::Int=128) = Chain(
    Conv((5,), F => C; pad=2), BatchNorm(C, relu),
    res_block(C, 2), res_block(C, 3), res_block(C, 4),
    Conv((1,), C => 2C, relu),
    AttentiveStatsPool(2C),
    Dense(4C => E), BatchNorm(E))

"""Additive angular margin softmax head (ArcFace / AAM-softmax)."""
struct AAMHead
    W::Matrix{Float32}   # E × K class centres
    s::Float32
    m::Float32
end
Flux.@layer AAMHead trainable = (W,)
AAMHead(E::Int, K::Int; s=30f0, m=0.2f0) = AAMHead(Flux.glorot_uniform(E, K), s, m)

l2cols(x) = x ./ sqrt.(sum(abs2, x; dims=1) .+ 1f-8)

function aam_loss(head::AAMHead, e, y::Flux.OneHotMatrix)
    cosθ = l2cols(head.W)' * l2cols(e)                     # K × B
    sinθ = sqrt.(clamp.(1 .- cosθ .^ 2, 1f-6, 1f0))
    ϕ = cosθ .* cos(head.m) .- sinθ .* sin(head.m)         # cos(θ + m)
    logits = head.s .* (cosθ .+ Float32.(y) .* (ϕ .- cosθ))
    return Flux.logitcrossentropy(logits, y)
end

"""Identity forward, gradient × (−λ) backward (domain-adversarial training)."""
grad_reverse(x, λ) = x
function ChainRulesCore.rrule(::typeof(grad_reverse), x, λ)
    grad_reverse_pullback(Δ) = (NoTangent(), -λ .* unthunk(Δ), NoTangent())
    return x, grad_reverse_pullback
end

# ───────────────────────────── training ─────────────────────────────

Base.@kwdef struct TrainParams
    crop::Int = 128           # frames per training crop (×hop → ≈55 ms of active audio)
    batchsize::Int = 32
    steps::Int = 1500
    lr::Float64 = 2e-3
    C::Int = 96
    E::Int = 128
    λ_adv::Float64 = 0.0      # >0 enables the adversarial batch head
    seed::Int = 1
    log_every::Int = 250
end

function random_crop(rng, X::Matrix{Float32}, L::Int)
    T = size(X, 2)
    Xr = T >= L ? X : repeat(X, 1, cld(L, T))       # tile short bouts
    s = rand(rng, 0:size(Xr, 2)-L)
    return permutedims(Xr[:, s+1:s+L])               # L × F
end

"""
    train_embedder(train; tp=TrainParams()) -> (model, info)

Mouse-balanced sampling (pick a mouse, then one of its bouts). `info` holds the label
maps and the loss trace.
"""
function train_embedder(train::Vector{BoutSample}; tp::TrainParams=TrainParams())
    rng = Xoshiro(tp.seed)
    # Flux layer constructors use the task-local default RNG. Seed that too;
    # crop/sampling draws remain isolated in rng above.
    Random.seed!(tp.seed)
    mice = sort(unique(s.mouse for s in train)); mmap = Dict(m => i for (i, m) in enumerate(mice))
    bats = sort(unique(s.batch for s in train)); bmap = Dict(b => i for (i, b) in enumerate(bats))
    by_mouse = [findall(s -> s.mouse == m, train) for m in mice]
    F = size(train[1].X, 1)
    model = ecapa_lite(F; C=tp.C, E=tp.E)
    head = AAMHead(tp.E, length(mice))
    adv = Chain(Dense(tp.E => 64, relu), Dense(64 => length(bats)))
    params = (model, head, adv)
    opt = Flux.setup(Optimisers.Adam(tp.lr), params)
    trace = Float64[]
    for step in 1:tp.steps
        Optimisers.adjust!(opt, tp.lr * 0.5 * (1 + cos(π * (step - 1) / tp.steps)))  # cosine decay
        idx = [rand(rng, by_mouse[rand(rng, eachindex(by_mouse))]) for _ in 1:tp.batchsize]
        X = cat((random_crop(rng, train[i].X, tp.crop) for i in idx)...; dims=3)   # L × F × B
        y = Flux.onehotbatch([mmap[train[i].mouse] for i in idx], 1:length(mice))
        yb = Flux.onehotbatch([bmap[train[i].batch] for i in idx], 1:length(bats))
        λ = Float32(tp.λ_adv)
        l, gs = Flux.withgradient(params) do (m, h, a)
            e = m(X)
            loss = aam_loss(h, e, y)
            if λ > 0
                loss += Flux.logitcrossentropy(a(grad_reverse(e, λ)), yb)
            end
            loss
        end
        Flux.update!(opt, params, gs[1])
        push!(trace, l)
        if tp.log_every > 0 && step % tp.log_every == 0
            @info "step $step / $(tp.steps)  loss $(round(mean(trace[end-tp.log_every+1:end]); digits=3))"
        end
    end
    return model, (mice=mice, batches=bats, loss=trace)
end

"""Embeddings (E × N) for whole bouts (no cropping), model in test mode."""
function embed(model, samples::Vector{BoutSample}; min_len::Int=32)
    Flux.testmode!(model)
    E = reduce(hcat, map(samples) do s
        X = size(s.X, 2) >= min_len ? s.X : repeat(s.X, 1, cld(min_len, size(s.X, 2)))
        vec(model(reshape(permutedims(X), size(X, 2), size(X, 1), 1)))
    end)
    Flux.trainmode!(model)
    return E
end

# ───────────────────── embedding-level batch correction ─────────────────────

"""
    nap_fit(E, mouse, batch; k=2) -> U

Nuisance Attribute Projection: the top-k directions of (mouse×batch cell mean − mouse mean),
i.e. how the same animal moves in embedding space when the batch changes. Fit on training
embeddings only; remove with `nap_apply`.
"""
function nap_fit(E::AbstractMatrix, mouse::AbstractVector, batch::AbstractVector; k::Int=2)
    R = Vector{Float64}[]
    for m in unique(mouse)
        im = mouse .== m
        μm = vec(mean(E[:, im]; dims=2))
        for b in unique(batch[im])
            ib = im .& (batch .== b)
            push!(R, vec(mean(E[:, ib]; dims=2)) .- μm)
        end
    end
    isempty(R) && return zeros(size(E, 1), 0)
    F = svd(reduce(hcat, R))
    # Ignore null singular directions: SVD still returns arbitrary basis vectors
    # for a zero or rank-deficient residual matrix.
    tol = max(size(E)...) * eps(float(eltype(E))) * max(norm(E), 1.0)
    rank = count(>(tol), F.S)
    return F.U[:, 1:min(k, rank)]
end
nap_apply(U, E) = E .- U * (U' * E)

"""Full post-processing: subtract training mean, NAP, length-normalize."""
postprocess(E, μ, U) = l2cols(nap_apply(U, E .- μ))

# ───────────────────────────── evaluation ─────────────────────────────

"""Equal error rate of `scores` for binary `target` labels."""
function eer(scores::AbstractVector, target::AbstractVector{Bool})
    length(scores) == length(target) || throw(DimensionMismatch("scores and target lengths differ"))
    all(isfinite, scores) || throw(ArgumentError("scores must be finite"))
    P, N = count(target), count(!, target)
    (P == 0 || N == 0) && return NaN
    o = sortperm(scores; rev=true)
    tp = fp = 0
    prev_far, prev_frr = 0.0, 1.0  # reject-all endpoint
    i = 1
    while i <= length(o)
        j = i
        # A threshold must accept or reject all trials with the same score.
        while j <= length(o) && scores[o[j]] == scores[o[i]]
            tp += target[o[j]]
            fp += !target[o[j]]
            j += 1
        end
        far, frr = fp / N, 1 - tp / P
        if far >= frr
            # Linear interpolation across the ROC segment containing FAR = FRR.
            weight = (prev_frr - prev_far) / ((far - prev_far) - (frr - prev_frr))
            return prev_far + weight * (far - prev_far)
        end
        prev_far, prev_frr = far, frr
        i = j
    end
    return 1.0
end

"""
    verification_eval(E, mouse, batch) -> NamedTuple

All test pairs scored by cosine. Cross-batch trials (different recording conditions) are
the honest number; same-batch trials are reported to show how much batch leaks in.
"""
function verification_eval(E::AbstractMatrix, mouse::AbstractVector, batch::AbstractVector)
    En = l2cols(E)
    Sc = En' * En
    sc_x, t_x, sc_s, t_s = Float64[], Bool[], Float64[], Bool[]
    n = size(E, 2)
    for i in 1:n, j in i+1:n
        if batch[i] != batch[j]
            push!(sc_x, Sc[i, j]); push!(t_x, mouse[i] == mouse[j])
        else
            push!(sc_s, Sc[i, j]); push!(t_s, mouse[i] == mouse[j])
        end
    end
    return (eer_cross_batch=eer(sc_x, t_x), eer_same_batch=eer(sc_s, t_s),
            n_cross=length(sc_x), n_same=length(sc_s))
end

"""
    batch_leak(E, mouse, batch) -> (accuracy, chance)

Within each mouse, leave-one-out nearest-centroid prediction of the batch from the
embedding. Accuracy ≫ chance means the embedding still encodes the recording condition.
"""
function batch_leak(E::AbstractMatrix, mouse::AbstractVector, batch::AbstractVector)
    En = l2cols(E)
    hits = 0; total = 0; chance = 0.0
    for m in unique(mouse)
        im = findall(==(m), mouse)
        bs = unique(batch[im])
        length(bs) < 2 && continue
        for i in im
            best, bestb = -Inf, nothing
            for b in bs
                members = [j for j in im if batch[j] == b && j != i]
                isempty(members) && continue
                c = l2cols(sum(En[:, members]; dims=2))
                s = dot(vec(c), En[:, i])
                if s > best
                    best, bestb = s, b
                end
            end
            hits += bestb == batch[i]; total += 1; chance += 1 / length(bs)
        end
    end
    return (accuracy=hits / max(total, 1), chance=chance / max(total, 1))
end

"""Closed-set identification: enrol mouse centroids on `Etr`, classify `Ete`."""
function closed_set_accuracy(Etr, mtr, Ete, mte)
    mice = unique(mtr)
    Cn = l2cols(reduce(hcat, [vec(mean(l2cols(Etr[:, mtr .== m]); dims=2)) for m in mice]))
    pred = mice[[argmax(vec(Cn' * c)) for c in eachcol(l2cols(Ete))]]
    return mean(pred .== mte)
end
