# Null models for binary and quantitative bipartite networks, and z-score significance tests.

function _is_integer_matrix(W::AbstractMatrix{Float64}; tol::Float64 = 1.0e-9)
    @inbounds for x in W
        abs(x - round(x)) <= tol || return false
    end
    return true
end

function _logfactorial_table(n::Int)
    tbl = Vector{Float64}(undef, n + 1)
    tbl[1] = 0.0
    acc = 0.0
    @inbounds for k in 1:n
        acc += log(Float64(k))
        tbl[k + 1] = acc
    end
    return tbl
end

# Exact univariate Hypergeometric sampler:
# K successes in population N_pop, drawing n items without replacement.
function _rand_hypergeometric(
        rng::AbstractRNG, K::Int, N_pop::Int, n::Int,
        lfact::Vector{Float64}
    )
    lo = max(0, n - (N_pop - K))
    hi = min(n, K)
    lo == hi && return lo
    # Mode of Hypergeometric(K, N_pop, n)
    mode = clamp(floor(Int, ((n + 1) * (K + 1)) / (N_pop + 2)), lo, hi)
    log_denom = lfact[N_pop + 1] - lfact[n + 1] - lfact[N_pop - n + 1]
    log_pmf_mode = (lfact[K + 1] - lfact[mode + 1] - lfact[K - mode + 1]) +
        (
        lfact[N_pop - K + 1] - lfact[n - mode + 1] -
            lfact[N_pop - K - n + mode + 1]
    ) - log_denom
    p_mode = exp(log_pmf_mode)

    u = rand(rng)
    u -= p_mode
    u <= 0.0 && return mode

    # Expand left and right from mode using exact ratio recurrences
    k_left = mode
    k_right = mode
    p_left = p_mode
    p_right = p_mode
    while k_left > lo || k_right < hi
        if k_left > lo
            # P(k-1) / P(k) = k * (N_pop - K - n + k) / ((K - k + 1) * (n - k + 1))
            num = Float64(k_left) * Float64(N_pop - K - n + k_left)
            den = Float64(K - k_left + 1) * Float64(n - k_left + 1)
            p_left *= num / den
            k_left -= 1
            u -= p_left
            u <= 0.0 && return k_left
        end
        if k_right < hi
            # P(k+1) / P(k) = (K - k) * (n - k) / ((k + 1) * (N_pop - K - n + k + 1))
            num = Float64(K - k_right) * Float64(n - k_right)
            den = Float64(k_right + 1) * Float64(N_pop - K - n + k_right + 1)
            p_right *= num / den
            k_right += 1
            u -= p_right
            u <= 0.0 && return k_right
        end
    end
    return mode
end

# Exact Patefield (1981) AS 159 contingency-table sampler for integer marginals
function _patefield_integer(rng::AbstractRNG, r::Vector{Int}, c::Vector{Int})
    R = length(r)
    C = length(c)
    total = sum(r)
    out = zeros(Float64, R, C)
    total == 0 && return out
    lfact = _logfactorial_table(total)
    c_rem = copy(c)
    N_rem = total
    @inbounds for i in 1:(R - 1)
        ri_rem = r[i]
        S_rem = N_rem
        for j in 1:(C - 1)
            cj = c_rem[j]
            if ri_rem == 0 || cj == 0
                x = 0
            elseif cj == S_rem
                x = ri_rem
            else
                x = _rand_hypergeometric(rng, cj, S_rem, ri_rem, lfact)
            end
            out[i, j] = Float64(x)
            ri_rem -= x
            c_rem[j] -= x
            S_rem -= cj
        end
        out[i, C] = Float64(ri_rem)
        c_rem[C] -= ri_rem
        N_rem -= r[i]
    end
    @inbounds for j in 1:C
        out[R, j] = Float64(c_rem[j])
    end
    return out
end

# Strona et al. (2014) Curveball algorithm preserving exact binary row & column degrees
function _curveball_binary(rng::AbstractRNG, B::BitMatrix, n_swaps::Int)
    R, C = size(B)
    (R < 2 || C < 2) && return copy(B)
    adj = [findall(@view B[i, :]) for i in 1:R]
    in_b = falses(C)
    excl_a = Int[]
    excl_b = Int[]
    shared = Int[]
    pool = Int[]

    for _ in 1:n_swaps
        i = rand(rng, 1:R)
        j = rand(rng, 1:(R - 1))
        j >= i && (j += 1)
        ai = adj[i]
        aj = adj[j]
        (isempty(ai) || isempty(aj)) && continue

        for col in aj
            in_b[col] = true
        end
        empty!(excl_a)
        empty!(shared)
        for col in ai
            if in_b[col]
                push!(shared, col)
                in_b[col] = false
            else
                push!(excl_a, col)
            end
        end
        empty!(excl_b)
        for col in aj
            if in_b[col]
                push!(excl_b, col)
                in_b[col] = false
            end
        end

        na = length(excl_a)
        nb = length(excl_b)
        (na == 0 || nb == 0) && continue

        empty!(pool)
        append!(pool, excl_a)
        append!(pool, excl_b)
        shuffle!(rng, pool)

        new_i = Vector{Int}(undef, length(shared) + na)
        copyto!(new_i, 1, shared, 1, length(shared))
        copyto!(new_i, length(shared) + 1, pool, 1, na)

        new_j = Vector{Int}(undef, length(shared) + nb)
        copyto!(new_j, 1, shared, 1, length(shared))
        copyto!(new_j, length(shared) + 1, pool, na + 1, nb)

        adj[i] = new_i
        adj[j] = new_j
    end

    out = falses(R, C)
    @inbounds for i in 1:R
        for col in adj[i]
            out[i, col] = true
        end
    end
    return out
end

# Quantitative checkerboard trading preserving exact row & column sums and non-negativity
function _quantitative_swap(
        rng::AbstractRNG, W::Matrix{Float64}, n_swaps::Int,
        integer_mode::Bool
    )
    R, C = size(W)
    out = copy(W)
    (R < 2 || C < 2) && return out
    @inbounds for _ in 1:n_swaps
        r1 = rand(rng, 1:R)
        r2 = rand(rng, 1:(R - 1))
        r2 >= r1 && (r2 += 1)
        c1 = rand(rng, 1:C)
        c2 = rand(rng, 1:(C - 1))
        c2 >= c1 && (c2 += 1)

        a = out[r1, c1]
        b = out[r1, c2]
        c = out[r2, c1]
        d = out[r2, c2]
        d_max = min(b, c)
        d_min = -min(a, d)
        d_max - d_min <= 0.0 && continue

        delta = if integer_mode
            lo = -floor(Int, min(a, d) + 1.0e-9)
            hi = floor(Int, min(b, c) + 1.0e-9)
            lo >= hi && continue
            Float64(rand(rng, lo:hi))
        else
            d_min + rand(rng) * (d_max - d_min)
        end
        out[r1, c1] = max(0.0, a + delta)
        out[r1, c2] = max(0.0, b - delta)
        out[r2, c1] = max(0.0, c - delta)
        out[r2, c2] = max(0.0, d + delta)
    end
    return out
end

function _sample_weighted_index(rng::AbstractRNG, weights::AbstractVector{Float64})
    tot = sum(weights)
    if tot <= 0.0
        return rand(rng, 1:length(weights))
    end
    u = rand(rng) * tot
    acc = 0.0
    @inbounds for k in eachindex(weights)
        acc += weights[k]
        acc >= u && return k
    end
    return length(weights)
end

# Vázquez et al. (2007) quantitative null model preserving exact link count & non-empty margins
function _vazquez_weighted(rng::AbstractRNG, W::Matrix{Float64})
    R, C = size(W)
    L = count(>(0.0), W)
    out = zeros(Float64, R, C)
    L == 0 && return out
    tot_w = sum(W)
    rs = vec(sum(W; dims = 2))
    cs = vec(sum(W; dims = 1))
    active_r = findall(>(0.0), rs)
    active_c = findall(>(0.0), cs)

    # Outer product probability weights p_{ij} proportional to r_i * c_j
    P = Matrix{Float64}(undef, R, C)
    @inbounds for j in 1:C, i in 1:R
        P[i, j] = rs[i] * cs[j]
    end

    chosen = falses(R, C)
    chosen_count = 0
    row_covered = falses(R)
    col_covered = falses(C)

    # Step 1: ensure every originally active row and column gets at least one link (if L permits)
    r_order = shuffle(rng, active_r)
    for i in r_order
        chosen_count >= L && break
        row_covered[i] && continue
        # Prefer uncovered active columns first
        uncov_cols = Int[j for j in active_c if !col_covered[j]]
        cand_cols = isempty(uncov_cols) ? active_c : uncov_cols
        w_cols = Float64[P[i, j] for j in cand_cols]
        j = cand_cols[_sample_weighted_index(rng, w_cols)]
        chosen[i, j] = true
        row_covered[i] = true
        col_covered[j] = true
        chosen_count += 1
    end

    c_order = shuffle(rng, active_c)
    for j in c_order
        chosen_count >= L && break
        col_covered[j] && continue
        w_rows = Float64[P[i, j] for i in active_r]
        i = active_r[_sample_weighted_index(rng, w_rows)]
        if !chosen[i, j]
            chosen[i, j] = true
            row_covered[i] = true
            col_covered[j] = true
            chosen_count += 1
        end
    end

    # Step 2: fill remaining links up to exact L without replacement proportional to P[i, j]
    if chosen_count < L
        cand_i = Int[]
        cand_j = Int[]
        cand_w = Float64[]
        @inbounds for j in active_c, i in active_r
            if !chosen[i, j]
                push!(cand_i, i)
                push!(cand_j, j)
                push!(cand_w, P[i, j])
            end
        end
        # If all active_r x active_c cells are filled, allow remaining matrix cells
        if length(cand_i) < (L - chosen_count)
            @inbounds for j in 1:C, i in 1:R
                if !chosen[i, j] && !(rs[i] > 0.0 && cs[j] > 0.0)
                    push!(cand_i, i)
                    push!(cand_j, j)
                    push!(cand_w, 1.0)
                end
            end
        end
        while chosen_count < L && !isempty(cand_i)
            idx = _sample_weighted_index(rng, cand_w)
            chosen[cand_i[idx], cand_j[idx]] = true
            chosen_count += 1
            # Swap-remove O(1)
            last_idx = length(cand_i)
            if idx != last_idx
                cand_i[idx] = cand_i[last_idx]
                cand_j[idx] = cand_j[last_idx]
                cand_w[idx] = cand_w[last_idx]
            end
            pop!(cand_i)
            pop!(cand_j)
            pop!(cand_w)
        end
    end

    # Step 3: distribute interaction weight across chosen links
    active_cells = Tuple{Int, Int}[]
    cell_probs = Float64[]
    @inbounds for j in 1:C, i in 1:R
        if chosen[i, j]
            push!(active_cells, (i, j))
            push!(cell_probs, max(P[i, j], 1.0e-12))
        end
    end

    int_mode = _is_integer_matrix(W)
    tot_int = round(Int, tot_w)
    if int_mode && tot_int >= length(active_cells)
        for (i, j) in active_cells
            out[i, j] = 1.0
        end
        remaining = tot_int - length(active_cells)
        # Multinomial allocation using prefix-sum binary search
        cdf = cumsum(cell_probs)
        cdf ./= cdf[end]
        for _ in 1:remaining
            k = clamp(searchsortedfirst(cdf, rand(rng)), 1, length(active_cells))
            i, j = active_cells[k]
            out[i, j] += 1.0
        end
    else
        # Continuous weights: allocate positive mass proportional to P[i,j] with exponential jitter
        raw = Float64[
            cell_probs[k] * (-log(max(rand(rng), 1.0e-15)))
                for k in eachindex(active_cells)
        ]
        s = sum(raw)
        scale = s > 0.0 ? tot_w / s : tot_w / length(active_cells)
        for (k, (i, j)) in enumerate(active_cells)
            out[i, j] = s > 0.0 ? raw[k] * scale : scale
        end
    end
    return out
end

"""
    null_network(net::BipartiteNetwork; method=:fixed_fixed, rng=Xoshiro(1), n_swaps=nothing)
    null_network(net::WeightedBipartiteNetwork; method=:patefield, rng=Xoshiro(1), n_swaps=nothing)

Generate a randomised null bipartite network preserving specified structural constraints:

- `:equiprobable` (EE): preserves matrix dimensions and total link count (binary) or weight
  multiset (weighted) uniformly at random.
- `:proportional` (Bascompte et al. 2003 / CE): independent link probabilities
  ``p_{ij} = \\tfrac{1}{2}(k_i/C + k_j/R)`` (binary), or multinomial/proportional weight
  allocation matching expected row and column totals (weighted).
- `:fixed_fixed` (FF): Strona et al. (2014) Curveball algorithm preserving exact row and
  column degrees (binary), or quantitative checkerboard trading preserving exact row and
  column weight sums (weighted).
- `:patefield`: Patefield (1981) exact contingency-table sampling preserving exact integer
  row and column sums (falling back to exact-marginal quantitative swaps for non-integer
  continuous weights).
- `:vazquez`: Vázquez et al. (2007) quantitative null model preserving exact connectance
  (number of non-zero links), total interaction weight, and non-empty active margins.
"""
function null_network(
        net::BipartiteNetwork; method::Symbol = :fixed_fixed,
        rng::AbstractRNG = Xoshiro(1), n_swaps::Union{Nothing, Integer} = nothing
    )
    R, C = size(net.incidence)
    if method === :equiprobable
        L = n_links(net)
        idx = collect(1:(R * C))
        B = falses(R, C)
        # Partial Fisher-Yates for L distinct cells
        @inbounds for k in 1:L
            pick = rand(rng, k:(R * C))
            idx[k], idx[pick] = idx[pick], idx[k]
            B[idx[k]] = true
        end
        return BipartiteNetwork(
            B, copy(net.row_species), copy(net.col_species),
            net.row_guild, net.col_guild, copy(net.metadata)
        )
    elseif method === :proportional
        rdeg = row_degrees(net)
        cdeg = col_degrees(net)
        B = falses(R, C)
        @inbounds for j in 1:C, i in 1:R
            pij = 0.5 * (rdeg[i] / C + cdeg[j] / R)
            B[i, j] = rand(rng) < pij
        end
        return BipartiteNetwork(
            B, copy(net.row_species), copy(net.col_species),
            net.row_guild, net.col_guild, copy(net.metadata)
        )
    elseif method === :fixed_fixed
        sw = n_swaps === nothing ? max(5 * R, 500) : Int(n_swaps)
        sw >= 0 || throw(NetworkDomainError(:n_swaps, sw, "n_swaps must be >= 0"))
        B = _curveball_binary(rng, net.incidence, sw)
        return BipartiteNetwork(
            B, copy(net.row_species), copy(net.col_species),
            net.row_guild, net.col_guild, copy(net.metadata)
        )
    elseif method === :vazquez
        W_null = _vazquez_weighted(rng, Matrix{Float64}(net.incidence))
        return BipartiteNetwork(
            BitMatrix(W_null .> 0.0), copy(net.row_species),
            copy(net.col_species), net.row_guild, net.col_guild,
            copy(net.metadata)
        )
    elseif method === :patefield
        # Patefield (AS 159) samples integer contingency tables whose entries may exceed 1;
        # binarising them breaks degree preservation. For binary networks, delegate to the
        # exact fixed-margin binary Curveball sampler so row and column degrees are preserved.
        sw = n_swaps === nothing ? max(5 * R, 500) : Int(n_swaps)
        sw >= 0 || throw(NetworkDomainError(:n_swaps, sw, "n_swaps must be >= 0"))
        B = _curveball_binary(rng, net.incidence, sw)
        return BipartiteNetwork(
            B, copy(net.row_species), copy(net.col_species),
            net.row_guild, net.col_guild, copy(net.metadata)
        )
    else
        throw(
            NetworkDomainError(
                :method, method,
                "method must be :equiprobable, :proportional, :fixed_fixed, :patefield, or :vazquez"
            )
        )
    end
end

function null_network(
        net::WeightedBipartiteNetwork; method::Symbol = :patefield,
        rng::AbstractRNG = Xoshiro(1), n_swaps::Union{Nothing, Integer} = nothing
    )
    R, C = size(net.weights)
    W = net.weights
    if method === :equiprobable
        vals = collect(vec(W))
        shuffle!(rng, vals)
        return WeightedBipartiteNetwork(
            reshape(vals, R, C), copy(net.row_species),
            copy(net.col_species), net.row_guild, net.col_guild,
            copy(net.metadata)
        )
    elseif method === :proportional
        tot = sum(W)
        out = zeros(Float64, R, C)
        if tot > 0.0
            rs = vec(sum(W; dims = 2))
            cs = vec(sum(W; dims = 1))
            probs = Vector{Float64}(undef, R * C)
            k = 0
            @inbounds for j in 1:C, i in 1:R
                k += 1
                probs[k] = (rs[i] / tot) * (cs[j] / tot)
            end
            if _is_integer_matrix(W)
                cdf = cumsum(probs)
                cdf ./= cdf[end]
                m_int = round(Int, tot)
                @inbounds for _ in 1:m_int
                    idx = clamp(searchsortedfirst(cdf, rand(rng)), 1, R * C)
                    out[idx] += 1.0
                end
            else
                raw = Float64[
                    probs[idx] * (-log(max(rand(rng), 1.0e-15)))
                        for idx in 1:(R * C)
                ]
                s = sum(raw)
                if s > 0.0
                    @inbounds for idx in 1:(R * C)
                        out[idx] = tot * raw[idx] / s
                    end
                end
            end
        end
        return WeightedBipartiteNetwork(
            out, copy(net.row_species), copy(net.col_species),
            net.row_guild, net.col_guild, copy(net.metadata)
        )
    elseif method === :fixed_fixed
        sw = n_swaps === nothing ? max(10 * R * C, 1000) : Int(n_swaps)
        sw >= 0 || throw(NetworkDomainError(:n_swaps, sw, "n_swaps must be >= 0"))
        out = _quantitative_swap(rng, W, sw, _is_integer_matrix(W))
        return WeightedBipartiteNetwork(
            out, copy(net.row_species), copy(net.col_species),
            net.row_guild, net.col_guild, copy(net.metadata)
        )
    elseif method === :patefield
        out = if _is_integer_matrix(W)
            r = Int[round(Int, sum(@view W[i, :])) for i in 1:R]
            c = Int[round(Int, sum(@view W[:, j])) for j in 1:C]
            _patefield_integer(rng, r, c)
        else
            sw = n_swaps === nothing ? max(10 * R * C, 1000) : Int(n_swaps)
            _quantitative_swap(rng, W, sw, false)
        end
        return WeightedBipartiteNetwork(
            out, copy(net.row_species), copy(net.col_species),
            net.row_guild, net.col_guild, copy(net.metadata)
        )
    elseif method === :vazquez
        out = _vazquez_weighted(rng, W)
        return WeightedBipartiteNetwork(
            out, copy(net.row_species), copy(net.col_species),
            net.row_guild, net.col_guild, copy(net.metadata)
        )
    else
        throw(
            NetworkDomainError(
                :method, method,
                "method must be :equiprobable, :proportional, :fixed_fixed, :patefield, or :vazquez"
            )
        )
    end
end

"""
    NullModelZScore

Summary of a null-model significance test returned by [`metric_zscore`](@ref) and
[`nestedness_zscore`](@ref), containing `observed`, `null_mean`, `null_sd`, `z_score`,
empirical p-values (`p_upper`, `p_lower`, `p_two_sided`), raw `null_values`, `method`, and
`n_null`.
"""
struct NullModelZScore
    observed::Float64
    null_mean::Float64
    null_sd::Float64
    z_score::Float64
    p_upper::Float64
    p_lower::Float64
    p_two_sided::Float64
    null_values::Vector{Float64}
    method::Symbol
    n_null::Int
end

"""
    metric_zscore(f, net::AbstractBipartiteNetwork; n_null=99, method=..., rng=Xoshiro(1),
                  n_swaps=nothing) -> NullModelZScore

Evaluate any scalar network metric `f(net)` against an ensemble of `n_null` randomised
null networks drawn with [`null_network`](@ref), returning a [`NullModelZScore`](@ref)
with standardised effect size ``z = (x_{\\text{obs}} - \\mu_{\\text{null}}) / \\sigma_{\\text{null}}``
and empirical one-sided and two-sided p-values.
"""
function metric_zscore(
        f, net::AbstractBipartiteNetwork; n_null::Integer = 99,
        method::Symbol = (
            net isa WeightedBipartiteNetwork ? :patefield :
                :fixed_fixed
        ), rng::AbstractRNG = Xoshiro(1),
        n_swaps::Union{Nothing, Integer} = nothing
    )
    nn = Int(n_null)
    nn >= 2 || throw(NetworkDomainError(:n_null, n_null, "n_null must be >= 2"))
    obs = Float64(f(net))
    vals = Vector{Float64}(undef, nn)
    for k in 1:nn
        null_net = null_network(net; method, rng, n_swaps)
        vals[k] = Float64(f(null_net))
    end
    mu = mean(vals)
    sd = std(vals; corrected = true)
    z = sd > 0.0 ? (obs - mu) / sd : NaN
    p_up = (1 + count(>=(obs), vals)) / (nn + 1)
    p_lo = (1 + count(<=(obs), vals)) / (nn + 1)
    p_two = min(1.0, 2.0 * min(p_up, p_lo))
    return NullModelZScore(obs, mu, sd, z, p_up, p_lo, p_two, vals, method, nn)
end

"""
    nestedness_zscore(net::AbstractBipartiteNetwork; weighted=isa(net, WeightedBipartiteNetwork),
                      n_null=99, method=..., rng=Xoshiro(1), n_swaps=nothing) -> NullModelZScore

Compute the null-model z-score and empirical p-values for nestedness ([`nodf`](@ref) when
`weighted=false`, or [`wnodf`](@ref) when `weighted=true`).
"""
function nestedness_zscore(
        net::AbstractBipartiteNetwork;
        weighted::Bool = (net isa WeightedBipartiteNetwork),
        n_null::Integer = 99,
        method::Symbol = (weighted ? :patefield : :fixed_fixed),
        rng::AbstractRNG = Xoshiro(1),
        n_swaps::Union{Nothing, Integer} = nothing
    )
    fn = weighted ? (x -> wnodf(x).total) : (x -> nodf(x).total)
    return metric_zscore(fn, net; n_null, method, rng, n_swaps)
end
