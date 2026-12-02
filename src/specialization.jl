# Blüthgen, Menzel & Blüthgen (2006) species-level specialization d' and
# network-level specialization H2'.

@inline function _xlogx(x::Float64)
    return x > 0.0 ? x * log(x) : 0.0
end

function _matrix_h2(W::AbstractMatrix{Float64}, m::Float64)
    m <= 0.0 && return 0.0
    acc = 0.0
    @inbounds for x in W
        if x > 0.0
            p = x / m
            acc -= p * log(p)
        end
    end
    return acc
end

# Exact minimum d_i for integer species total r_i under column totals c_j (separable convex
# integer minimization of sum_j (x_j/r_i) * log((x_j/r_i) / q_j) subject to 0 <= x_j <= c_j,
# sum_j x_j = r_i).
function _d_min_integer(r_i::Int, c_int::Vector{Int}, q::Vector{Float64})
    C = length(c_int)
    r_i <= 0 && return 0.0
    x = zeros(Int, C)
    rem = r_i
    @inbounds for j in 1:C
        if c_int[j] > 0 && q[j] > 0.0
            xj = min(c_int[j], floor(Int, r_i * q[j]))
            x[j] = xj
            rem -= xj
        end
    end
    # Greedy marginal convex increments (globally optimal by Gross's theorem)
    while rem > 0
        best_j = 0
        best_delta = Inf
        @inbounds for j in 1:C
            (x[j] < c_int[j] && q[j] > 0.0) || continue
            xj = Float64(x[j])
            delta = _xlogx(xj + 1.0) - _xlogx(xj) - log(q[j])
            if delta < best_delta
                best_delta = delta
                best_j = j
            end
        end
        best_j == 0 && break
        x[best_j] += 1
        rem -= 1
    end
    # Verify optimality with single-unit transfers
    improved = true
    while improved
        improved = false
        best_dec = 0
        best_inc = 0
        best_change = -1.0e-13
        @inbounds for j1 in 1:C
            (x[j1] > 0 && q[j1] > 0.0) || continue
            x1 = Float64(x[j1])
            dec_cost = _xlogx(x1 - 1.0) - _xlogx(x1) + log(q[j1])
            for j2 in 1:C
                (j1 != j2 && x[j2] < c_int[j2] && q[j2] > 0.0) || continue
                x2 = Float64(x[j2])
                inc_cost = _xlogx(x2 + 1.0) - _xlogx(x2) - log(q[j2])
                change = dec_cost + inc_cost
                if change < best_change
                    best_change = change
                    best_dec = j1
                    best_inc = j2
                end
            end
        end
        if best_dec > 0
            x[best_dec] -= 1
            x[best_inc] += 1
            improved = true
        end
    end
    inv_r = 1.0 / r_i
    d_min = 0.0
    @inbounds for j in 1:C
        if x[j] > 0
            p = x[j] * inv_r
            d_min += p * log(p / q[j])
        end
    end
    return max(0.0, d_min)
end

function _d_prime_rows(W::Matrix{Float64}, integer_bounds::Bool)
    R, C = size(W)
    m = sum(W)
    d_raw = zeros(Float64, R)
    d_norm = zeros(Float64, R)
    m <= 0.0 && return (; d_prime = d_norm, d_raw)

    rs = vec(sum(W; dims = 2))
    cs = vec(sum(W; dims = 1))
    q = cs ./ m
    c_int = integer_bounds ? Int[round(Int, cs[j]) for j in 1:C] : Int[]

    @inbounds for i in 1:R
        ri = rs[i]
        ri <= 0.0 && continue
        di = 0.0
        for j in 1:C
            wij = W[i, j]
            if wij > 0.0
                pij = wij / ri
                di += pij * log(pij / q[j])
            end
        end
        di = max(0.0, di)
        d_raw[i] = di
        d_max = log(m / ri)
        d_min = integer_bounds ? _d_min_integer(round(Int, ri), c_int, q) : 0.0
        denom = d_max - d_min
        d_norm[i] = denom > 1.0e-14 ? clamp((di - d_min) / denom, 0.0, 1.0) : 0.0
    end
    return (; d_prime = d_norm, d_raw)
end

"""
    species_specialization(net::AbstractBipartiteNetwork; side=:both, integer_bounds=nothing)
    species_specialization(W::AbstractMatrix{<:Real}; side=:both, integer_bounds=nothing)

Compute Blüthgen, Menzel & Blüthgen (2006, *BMC Ecology* 6:9) species-level interaction
specialisation ``d' \\in [0, 1]`` for every species in the network.

- `side=:both` (default) returns `(rows=..., cols=..., d_raw_rows=..., d_raw_cols=...)`.
- `side=:rows` or `side=:cols` returns the `Vector{Float64}` of ``d'`` values for that guild.
- `integer_bounds`: when `nothing` (default), integer-valued matrices automatically use
  exact discrete convex minimisation for ``d_{i,\\min}`` (matching R `bipartite::dfun`),
  whereas non-integer continuous matrices use the continuous lower bound ``d_{i,\\min} = 0``.
"""
function species_specialization(
        W::AbstractMatrix{<:Real}; side::Symbol = :both,
        integer_bounds::Union{Nothing, Bool} = nothing
    )
    M = _validate_nonneg_matrix(W, :W)
    int_b = integer_bounds === nothing ? _is_integer_matrix(M) : integer_bounds
    if side === :rows
        return _d_prime_rows(M, int_b).d_prime
    elseif side === :cols
        return _d_prime_rows(Matrix{Float64}(transpose(M)), int_b).d_prime
    elseif side === :both
        rr = _d_prime_rows(M, int_b)
        cc = _d_prime_rows(Matrix{Float64}(transpose(M)), int_b)
        return (;
            rows = rr.d_prime, cols = cc.d_prime, d_raw_rows = rr.d_raw,
            d_raw_cols = cc.d_raw,
        )
    else
        throw(NetworkDomainError(:side, side, "side must be :both, :rows, or :cols"))
    end
end

function species_specialization(
        net::AbstractBipartiteNetwork; side::Symbol = :both,
        integer_bounds::Union{Nothing, Bool} = nothing
    )
    return species_specialization(weight_matrix(net); side, integer_bounds)
end

"""
    d_prime(net; side=:both, integer_bounds=nothing)

Alias for [`species_specialization`](@ref) computing Blüthgen et al. (2006) species-level
specialisation ``d'``.
"""
const d_prime = species_specialization

# ------------------------------------------------------------------------------
# H2' network-level specialization (Blüthgen et al. 2006)
# ------------------------------------------------------------------------------

# Construct integer table with exact marginals r, c maximising H2 (minimising sum x log x)
function _h2_max_integer(r::Vector{Int}, c::Vector{Int})
    R = length(r)
    C = length(c)
    m = sum(r)
    m == 0 && return 0.0
    m_f = Float64(m)

    # Start with feasible integer rounding close to r_i * c_j / m
    B = zeros(Int, R, C)
    r_rem = copy(r)
    c_rem = copy(c)
    @inbounds for j in 1:C, i in 1:R
        val = floor(Int, (r[i] * c[j]) / m_f)
        B[i, j] = val
        r_rem[i] -= val
        c_rem[j] -= val
    end
    # Fill residual marginals greedily choosing smallest fractional deficit / lowest convex increment
    while sum(r_rem) > 0
        best_i = 0
        best_j = 0
        best_cost = Inf
        @inbounds for j in 1:C
            c_rem[j] > 0 || continue
            for i in 1:R
                r_rem[i] > 0 || continue
                bij = Float64(B[i, j])
                cost = _xlogx(bij + 1.0) - _xlogx(bij)
                if cost < best_cost
                    best_cost = cost
                    best_i = i
                    best_j = j
                end
            end
        end
        best_i == 0 && break
        B[best_i, best_j] += 1
        r_rem[best_i] -= 1
        c_rem[best_j] -= 1
    end

    # Hill-climb H2 (equivalently minimise sum B_ij log B_ij) via 2x2 unit swaps
    improved = true
    iter = 0
    max_iter = 20 * R * C + 500
    while improved && iter < max_iter
        improved = false
        iter += 1
        @inbounds for i1 in 1:(R - 1), i2 in (i1 + 1):R
            for j1 in 1:(C - 1), j2 in (j1 + 1):C
                a = B[i1, j1]
                b = B[i1, j2]
                cc = B[i2, j1]
                d = B[i2, j2]
                # Try (+1, -1, -1, +1)
                if b > 0 && cc > 0
                    cur = _xlogx(Float64(a)) + _xlogx(Float64(b)) +
                        _xlogx(Float64(cc)) + _xlogx(Float64(d))
                    nxt = _xlogx(Float64(a + 1)) + _xlogx(Float64(b - 1)) +
                        _xlogx(Float64(cc - 1)) + _xlogx(Float64(d + 1))
                    if nxt < cur - 1.0e-13
                        B[i1, j1] = a + 1
                        B[i1, j2] = b - 1
                        B[i2, j1] = cc - 1
                        B[i2, j2] = d + 1
                        improved = true
                        continue
                    end
                end
                # Try (-1, +1, +1, -1)
                if a > 0 && d > 0
                    cur = _xlogx(Float64(a)) + _xlogx(Float64(b)) +
                        _xlogx(Float64(cc)) + _xlogx(Float64(d))
                    nxt = _xlogx(Float64(a - 1)) + _xlogx(Float64(b + 1)) +
                        _xlogx(Float64(cc + 1)) + _xlogx(Float64(d - 1))
                    if nxt < cur - 1.0e-13
                        B[i1, j1] = a - 1
                        B[i1, j2] = b + 1
                        B[i2, j1] = cc + 1
                        B[i2, j2] = d - 1
                        improved = true
                    end
                end
            end
        end
    end
    return _matrix_h2(Matrix{Float64}(B), m_f)
end

# Greedy extreme-point vertex of the transportation polytope (minimising concave H2)
function _h2_vertex_greedy(
        r_orig::Vector{Float64}, c_orig::Vector{Float64},
        r_order::Vector{Int}, c_order::Vector{Int}
    )
    r = copy(r_orig)
    c = copy(c_orig)
    m = sum(r)
    m <= 0.0 && return 0.0
    h2 = 0.0
    ri = 1
    ci = 1
    R = length(r_order)
    C = length(c_order)
    @inbounds while ri <= R && ci <= C
        i = r_order[ri]
        j = c_order[ci]
        if r[i] <= 1.0e-14
            ri += 1
            continue
        end
        if c[j] <= 1.0e-14
            ci += 1
            continue
        end
        v = min(r[i], c[j])
        if v > 0.0
            p = v / m
            h2 -= p * log(p)
        end
        r[i] -= v
        c[j] -= v
        r[i] <= 1.0e-14 && (ri += 1)
        c[j] <= 1.0e-14 && (ci += 1)
    end
    return h2
end

# Exact largest-remaining-pair matching (Blüthgen et al. 2006 / bipartite::H2fun heuristic)
function _h2_vertex_largest_pair(r_orig::Vector{Float64}, c_orig::Vector{Float64})
    r = copy(r_orig)
    c = copy(c_orig)
    m = sum(r)
    m <= 0.0 && return 0.0
    h2 = 0.0
    R = length(r)
    C = length(c)
    while true
        bi = 0
        max_r = 1.0e-14
        @inbounds for i in 1:R
            if r[i] > max_r
                max_r = r[i]
                bi = i
            end
        end
        bj = 0
        max_c = 1.0e-14
        @inbounds for j in 1:C
            if c[j] > max_c
                max_c = c[j]
                bj = j
            end
        end
        (bi == 0 || bj == 0) && break
        v = min(r[bi], c[bj])
        p = v / m
        h2 -= p * log(p)
        r[bi] -= v
        c[bj] -= v
    end
    return h2
end

# Exact-equal marginal matching first, then largest-remaining-pair (recovers block-diagonal
# vertices even when sorted order differs)
function _h2_vertex_exact_match(r_orig::Vector{Float64}, c_orig::Vector{Float64})
    r = copy(r_orig)
    c = copy(c_orig)
    m = sum(r)
    m <= 0.0 && return 0.0
    h2 = 0.0
    R = length(r)
    C = length(c)
    @inbounds for i in 1:R
        r[i] > 1.0e-14 || continue
        for j in 1:C
            if c[j] > 1.0e-14 && abs(r[i] - c[j]) <= 1.0e-12
                v = r[i]
                p = v / m
                h2 -= p * log(p)
                r[i] = 0.0
                c[j] = 0.0
                break
            end
        end
    end
    # Finish remainder with largest-pair matching
    while true
        bi = 0
        max_r = 1.0e-14
        @inbounds for i in 1:R
            if r[i] > max_r
                max_r = r[i]
                bi = i
            end
        end
        bj = 0
        max_c = 1.0e-14
        @inbounds for j in 1:C
            if c[j] > max_c
                max_c = c[j]
                bj = j
            end
        end
        (bi == 0 || bj == 0) && break
        v = min(r[bi], c[bj])
        p = v / m
        h2 -= p * log(p)
        r[bi] -= v
        c[bj] -= v
    end
    return h2
end

function _h2_min_search(
        r::Vector{Float64}, c::Vector{Float64}, h2_obs::Float64,
        n_restarts::Int, rng::AbstractRNG
    )
    R = length(r)
    C = length(c)
    best = min(h2_obs, _h2_vertex_largest_pair(r, c), _h2_vertex_exact_match(r, c))

    r_desc = sortperm(r; rev = true)
    c_desc = sortperm(c; rev = true)
    r_asc = sortperm(r)
    c_asc = sortperm(c)
    best = min(best, _h2_vertex_greedy(r, c, r_desc, c_desc))
    best = min(best, _h2_vertex_greedy(r, c, r_asc, c_asc))
    best = min(best, _h2_vertex_greedy(r, c, r_desc, c_asc))
    best = min(best, _h2_vertex_greedy(r, c, r_asc, c_desc))

    r_perm = collect(1:R)
    c_perm = collect(1:C)
    for _ in 1:n_restarts
        shuffle!(rng, r_perm)
        shuffle!(rng, c_perm)
        cand = _h2_vertex_greedy(r, c, r_perm, c_perm)
        cand < best && (best = cand)
    end
    return best
end

"""
    network_specialization(net::AbstractBipartiteNetwork; integer_bounds=nothing,
                           n_restarts=64, rng=Xoshiro(1)) -> NamedTuple
    network_specialization(W::AbstractMatrix{<:Real}; integer_bounds=nothing,
                           n_restarts=64, rng=Xoshiro(1)) -> NamedTuple

Compute Blüthgen, Menzel & Blüthgen (2006, *BMC Ecology* 6:9) network-level complementary
specialisation ``H_2' \\in [0, 1]``:

```math
H_2' = \\frac{H_{2,\\max} - H_2}{H_{2,\\max} - H_{2,\\min}}
```

Handles both integer interaction counts (using exact discrete convex maximisation for
``H_{2,\\max}``) and continuous weighted matrices (using exact independence entropy
``H_{2,\\max} = H(R) + H(C)``), together with deterministic and multi-start extreme-point
search for ``H_{2,\\min}``.

Returns `(H2_prime=..., h2_prime=..., H2=..., H2_min=..., H2_max=..., mutual_information=...)`,
where `h2_prime` is a lowercase alias equal to `H2_prime`.
"""
function network_specialization(
        W::AbstractMatrix{<:Real};
        integer_bounds::Union{Nothing, Bool} = nothing,
        n_restarts::Integer = 64, rng::AbstractRNG = Xoshiro(1)
    )
    M = _validate_nonneg_matrix(W, :W)
    nr = Int(n_restarts)
    nr >= 0 || throw(NetworkDomainError(:n_restarts, n_restarts, "n_restarts must be >= 0"))
    m = sum(M)
    if m <= 0.0
        return (;
            H2_prime = 0.0, h2_prime = 0.0, H2 = 0.0, H2_min = 0.0, H2_max = 0.0,
            mutual_information = 0.0,
        )
    end

    rs = vec(sum(M; dims = 2))
    cs = vec(sum(M; dims = 1))
    h2_obs = _matrix_h2(M, m)

    # Marginal entropies H(R), H(C) and mutual information I(R; C) = H(R) + H(C) - H2
    h_r = 0.0
    for ri in rs
        ri > 0.0 && (h_r -= (ri / m) * log(ri / m))
    end
    h_c = 0.0
    for cj in cs
        cj > 0.0 && (h_c -= (cj / m) * log(cj / m))
    end
    h2_cont_max = h_r + h_c
    mi = max(0.0, h2_cont_max - h2_obs)

    int_b = integer_bounds === nothing ? _is_integer_matrix(M) : integer_bounds
    h2_max = if int_b
        r_int = Int[round(Int, x) for x in rs]
        c_int = Int[round(Int, x) for x in cs]
        max(h2_obs, _h2_max_integer(r_int, c_int))
    else
        max(h2_obs, h2_cont_max)
    end
    h2_min = _h2_min_search(rs, cs, h2_obs, nr, rng)

    denom = h2_max - h2_min
    h2p = denom > 1.0e-14 ? clamp((h2_max - h2_obs) / denom, 0.0, 1.0) : 0.0
    return (;
        H2_prime = h2p, h2_prime = h2p, H2 = h2_obs, H2_min = h2_min, H2_max = h2_max,
        mutual_information = mi,
    )
end

function network_specialization(
        net::AbstractBipartiteNetwork;
        integer_bounds::Union{Nothing, Bool} = nothing,
        n_restarts::Integer = 64, rng::AbstractRNG = Xoshiro(1)
    )
    return network_specialization(weight_matrix(net); integer_bounds, n_restarts, rng)
end

"""
    h2_prime(net; integer_bounds=nothing, n_restarts=64, rng=Xoshiro(1)) -> NamedTuple

Alias for [`network_specialization`](@ref) computing Blüthgen et al. (2006) network-level
specialisation ``H_2'``.
"""
const h2_prime = network_specialization
