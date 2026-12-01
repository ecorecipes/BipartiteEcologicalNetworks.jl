# Barber's (2007) bipartite modularity Q_B and Beckett's (2016) LPAb+ / DIRTLPAwb+
# multi-start label-propagation + agglomeration algorithm.

function _bipartite_modularity_matrix(W::Matrix{Float64},
                                      row_modules::AbstractVector{<:Integer},
                                      col_modules::AbstractVector{<:Integer})
    R, C = size(W)
    length(row_modules) == R ||
        throw(NetworkDomainError(:row_modules, length(row_modules),
                                 "expected $R row module labels, got $(length(row_modules))"))
    length(col_modules) == C ||
        throw(NetworkDomainError(:col_modules, length(col_modules),
                                 "expected $C col module labels, got $(length(col_modules))"))
    m = sum(W)
    m <= 0.0 && return 0.0
    rs = vec(sum(W; dims=2))
    cs = vec(sum(W; dims=1))
    inv_m = 1.0 / m
    acc = 0.0
    @inbounds for j in 1:C
        cj = cs[j]
        gj = col_modules[j]
        for i in 1:R
            if row_modules[i] == gj
                acc += W[i, j] - rs[i] * cj * inv_m
            end
        end
    end
    return acc * inv_m
end

"""
    bipartite_modularity(net::AbstractBipartiteNetwork, row_modules, col_modules) -> Float64
    bipartite_modularity(W::AbstractMatrix{<:Real}, row_modules, col_modules) -> Float64

Compute Barber's (2007, *Physical Review E* 76:066102) bipartite modularity ``Q_B`` (and
its Beckett 2016 quantitative generalisation for weighted networks):

```math
Q_B = \\frac{1}{m} \\sum_{i=1}^R \\sum_{j=1}^C \\left(W_{ij} - \\frac{r_i c_j}{m}\\right)
\\delta(g_i^R, g_j^C)
```
"""
function bipartite_modularity(W::AbstractMatrix{<:Real},
                              row_modules::AbstractVector{<:Integer},
                              col_modules::AbstractVector{<:Integer})
    M = _validate_nonneg_matrix(W, :W)
    return _bipartite_modularity_matrix(M, row_modules, col_modules)
end

function bipartite_modularity(net::AbstractBipartiteNetwork,
                              row_modules::AbstractVector{<:Integer},
                              col_modules::AbstractVector{<:Integer})
    return _bipartite_modularity_matrix(weight_matrix(net), row_modules, col_modules)
end

function _relabel_canonical!(rm::Vector{Int}, cm::Vector{Int})
    mapping = Dict{Int,Int}()
    next_id = 0
    @inbounds for i in eachindex(rm)
        lbl = rm[i]
        new_lbl = get(mapping, lbl, 0)
        if new_lbl == 0
            next_id += 1
            mapping[lbl] = next_id
            new_lbl = next_id
        end
        rm[i] = new_lbl
    end
    @inbounds for j in eachindex(cm)
        lbl = cm[j]
        new_lbl = get(mapping, lbl, 0)
        if new_lbl == 0
            next_id += 1
            mapping[lbl] = next_id
            new_lbl = next_id
        end
        cm[j] = new_lbl
    end
    return next_id
end

# Phase 1: Bipartite label propagation monotonically maximising Q_B
function _lpa_stage!(B::Matrix{Float64}, rm::Vector{Int}, cm::Vector{Int},
                     max_iter::Int, rng::AbstractRNG)
    R, C = size(B)
    r_order = collect(1:R)
    c_order = collect(1:C)
    scores = Dict{Int,Float64}()

    for _ in 1:max_iter
        changed = false

        # Update column labels given current row labels
        shuffle!(rng, c_order)
        for j in c_order
            empty!(scores)
            @inbounds for i in 1:R
                lbl = rm[i]
                scores[lbl] = get(scores, lbl, 0.0) + B[i, j]
            end
            cur_lbl = cm[j]
            best_lbl = cur_lbl
            best_val = get(scores, cur_lbl, 0.0)
            for (lbl, val) in pairs(scores)
                if val > best_val + 1e-13
                    best_val = val
                    best_lbl = lbl
                end
            end
            if best_lbl != cur_lbl
                cm[j] = best_lbl
                changed = true
            end
        end

        # Update row labels given current column labels
        shuffle!(rng, r_order)
        for i in r_order
            empty!(scores)
            @inbounds for j in 1:C
                lbl = cm[j]
                scores[lbl] = get(scores, lbl, 0.0) + B[i, j]
            end
            cur_lbl = rm[i]
            best_lbl = cur_lbl
            best_val = get(scores, cur_lbl, 0.0)
            for (lbl, val) in pairs(scores)
                if val > best_val + 1e-13
                    best_val = val
                    best_lbl = lbl
                end
            end
            if best_lbl != cur_lbl
                rm[i] = best_lbl
                changed = true
            end
        end

        changed || break
    end
    return nothing
end

# Phase 2: Greedy module agglomeration (merging pairs with positive Delta Q_B)
function _agglomerate_stage!(B::Matrix{Float64}, rm::Vector{Int}, cm::Vector{Int},
                             max_iter::Int, rng::AbstractRNG)
    R, C = size(B)
    while true
        K = _relabel_canonical!(rm, cm)
        K <= 1 && break

        # Aggregate B into K x K block sum matrix G[a, b] = sum_{i in Ra, j in Cb} B[i, j]
        G = zeros(Float64, K, K)
        @inbounds for j in 1:C
            b = cm[j]
            for i in 1:R
                G[rm[i], b] += B[i, j]
            end
        end

        best_gain = 1e-12
        best_a = 0
        best_b = 0
        @inbounds for a in 1:(K - 1), b in (a + 1):K
            gain = G[a, b] + G[b, a]
            if gain > best_gain
                best_gain = gain
                best_a = a
                best_b = b
            end
        end
        best_a == 0 && break

        # Merge module best_b into best_a
        @inbounds for i in 1:R
            rm[i] == best_b && (rm[i] = best_a)
        end
        @inbounds for j in 1:C
            cm[j] == best_b && (cm[j] = best_a)
        end
        # Polish with LPA after each merge (Beckett 2016 LPAwb+)
        _lpa_stage!(B, rm, cm, max_iter, rng)
    end
    _relabel_canonical!(rm, cm)
    return nothing
end

function _eval_Q_from_B(B::Matrix{Float64}, m::Float64, rm::Vector{Int}, cm::Vector{Int})
    R, C = size(B)
    acc = 0.0
    @inbounds for j in 1:C
        gj = cm[j]
        for i in 1:R
            rm[i] == gj && (acc += B[i, j])
        end
    end
    return acc / m
end

"""
    detect_bipartite_modules(net::AbstractBipartiteNetwork; method=:dirtlpawb,
                             n_starts=10, max_iter=200, rng=Xoshiro(1)) -> NamedTuple
    detect_bipartite_modules(W::AbstractMatrix{<:Real}; method=:dirtlpawb,
                             n_starts=10, max_iter=200, rng=Xoshiro(1)) -> NamedTuple

Detect modular community structure in a binary or weighted bipartite network by maximising
Barber's (2007) bipartite modularity ``Q_B`` via Beckett's (2016, *Royal Society Open
Science* 3:140536) LPAb+ (`method=:lpab`) or multi-start DIRTLPAwb+ (`method=:dirtlpawb`,
default) label propagation with module agglomeration.

Returns `(Q=..., row_modules=..., col_modules=...)` with canonical module indices
`1:K`.
"""
function detect_bipartite_modules(W::AbstractMatrix{<:Real}; method::Symbol=:dirtlpawb,
                                  n_starts::Integer=10, max_iter::Integer=200,
                                  rng::AbstractRNG=Xoshiro(1))
    M = _validate_nonneg_matrix(W, :W)
    method in (:lpab, :dirtlpawb) ||
        throw(NetworkDomainError(:method, method, "method must be :lpab or :dirtlpawb"))
    starts = method === :lpab ? 1 : Int(n_starts)
    starts >= 1 || throw(NetworkDomainError(:n_starts, n_starts, "n_starts must be >= 1"))
    mi = Int(max_iter)
    mi >= 1 || throw(NetworkDomainError(:max_iter, max_iter, "max_iter must be >= 1"))

    R, C = size(M)
    m = sum(M)
    if m <= 0.0
        return (; Q=0.0, row_modules=ones(Int, R), col_modules=ones(Int, C))
    end

    rs = vec(sum(M; dims=2))
    cs = vec(sum(M; dims=1))
    inv_m = 1.0 / m
    B = Matrix{Float64}(undef, R, C)
    @inbounds for j in 1:C, i in 1:R
        B[i, j] = M[i, j] - rs[i] * cs[j] * inv_m
    end

    best_Q = -Inf
    best_rm = ones(Int, R)
    best_cm = ones(Int, C)

    for s in 1:starts
        rm = collect(1:R)
        cm = collect((R + 1):(R + C))
        if s > 1
            # Randomise initial partitions (DIRTLPAwb+: vary number of initial labels)
            k_init = rand(rng, 2:max(2, min(R + C, max(R, C))))
            for i in 1:R
                rm[i] = rand(rng, 1:k_init)
            end
            for j in 1:C
                cm[j] = rand(rng, 1:k_init)
            end
        end
        _lpa_stage!(B, rm, cm, mi, rng)
        _agglomerate_stage!(B, rm, cm, mi, rng)
        Q = _eval_Q_from_B(B, m, rm, cm)
        if Q > best_Q
            best_Q = Q
            best_rm = copy(rm)
            best_cm = copy(cm)
        end
    end

    # Never return worse than the trivial 1-module partition (Q = 0)
    if best_Q < 0.0
        best_Q = 0.0
        fill!(best_rm, 1)
        fill!(best_cm, 1)
    end
    _relabel_canonical!(best_rm, best_cm)
    return (; Q=best_Q, row_modules=best_rm, col_modules=best_cm)
end

function detect_bipartite_modules(net::AbstractBipartiteNetwork; method::Symbol=:dirtlpawb,
                                  n_starts::Integer=10, max_iter::Integer=200,
                                  rng::AbstractRNG=Xoshiro(1))
    return detect_bipartite_modules(weight_matrix(net); method, n_starts, max_iter, rng)
end
