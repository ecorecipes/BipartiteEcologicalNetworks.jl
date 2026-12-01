# Kéfi et al. (2015, 2016) multilayer ecological network analysis, coupled multilayer ODE
# dynamics, and structural/dynamical secondary extinction cascades.

# ------------------------------------------------------------------------------
# Multilayer structural metrics
# ------------------------------------------------------------------------------

"""
    layer_connectance(net::MultilayerEcologicalNetwork, layer::Symbol; allow_self=true) -> Float64
    layer_connectance(net::MultilayerEcologicalNetwork; allow_self=true) -> Dict{Symbol,Float64}

Directed connectance ``L_\\alpha / S^2`` (or ``L_\\alpha / (S(S-1))`` when
`allow_self=false`) of a single interaction layer, or a `Dict` mapping every layer name to
its connectance.
"""
function layer_connectance(net::MultilayerEcologicalNetwork, layer::Symbol;
                           allow_self::Bool=true)
    lyr = get_layer(net, layer)
    S = n_species(net)
    if allow_self
        return count(>(0.0), lyr.matrix) / (S * S)
    else
        S <= 1 && return 0.0
        links = 0
        @inbounds for j in 1:S, i in 1:S
            i != j && lyr.matrix[i, j] > 0.0 && (links += 1)
        end
        return links / (S * (S - 1))
    end
end

function layer_connectance(net::MultilayerEcologicalNetwork; allow_self::Bool=true)
    return Dict{Symbol,Float64}(l.name => layer_connectance(net, l.name; allow_self)
                                for l in net.layers)
end

"""
    multilayer_connectance(net::MultilayerEcologicalNetwork; mode=:aggregate,
                           allow_self=true) -> Float64

Overall connectance of a [`MultilayerEcologicalNetwork`](@ref):

- `:aggregate` (default): fraction of ordered species pairs connected in at least one layer.
- `:mean`: arithmetic mean of [`layer_connectance`](@ref) across all layers.
- `:supra`: total intralayer links plus active interlayer self-couplings divided by total
  possible supra-adjacency entries ``(S L)^2``.
"""
function multilayer_connectance(net::MultilayerEcologicalNetwork; mode::Symbol=:aggregate,
                                allow_self::Bool=true)
    S = n_species(net)
    L = n_layers(net)
    if mode === :aggregate
        agg = falses(S, S)
        for lyr in net.layers
            @inbounds for j in 1:S, i in 1:S
                lyr.matrix[i, j] > 0.0 && (agg[i, j] = true)
            end
        end
        if allow_self
            return count(agg) / (S * S)
        else
            S <= 1 && return 0.0
            links = 0
            @inbounds for j in 1:S, i in 1:S
                i != j && agg[i, j] && (links += 1)
            end
            return links / (S * (S - 1))
        end
    elseif mode === :mean
        return mean(layer_connectance(net, l.name; allow_self) for l in net.layers)
    elseif mode === :supra
        intra = sum(count(>(0.0), l.matrix) for l in net.layers)
        inter = 0
        @inbounds for b in 1:L, a in 1:L
            a != b && net.interlayer_coupling[a, b] > 0.0 && (inter += S)
        end
        return (intra + inter) / ((S * L)^2)
    else
        throw(NetworkDomainError(:mode, mode,
                                 "mode must be :aggregate, :mean, or :supra"))
    end
end

function network_connectance(net::MultilayerEcologicalNetwork; mode::Symbol=:aggregate)
    return multilayer_connectance(net; mode)
end

function _layer_degree_vec(M::Matrix{Float64}, direction::Symbol)
    S = size(M, 1)
    deg = zeros(Int, S)
    if direction === :in
        # Incoming links affecting species i (non-zero entries in row i)
        @inbounds for j in 1:S, i in 1:S
            M[i, j] > 0.0 && (deg[i] += 1)
        end
    elseif direction === :out
        # Outgoing links exerted by species j (non-zero entries in column j)
        @inbounds for j in 1:S, i in 1:S
            M[i, j] > 0.0 && (deg[j] += 1)
        end
    elseif direction === :total
        @inbounds for j in 1:S, i in 1:S
            if M[i, j] > 0.0
                deg[i] += 1
                i != j && (deg[j] += 1)
            end
        end
    else
        throw(NetworkDomainError(:direction, direction,
                                 "direction must be :in, :out, or :total"))
    end
    return deg
end

"""
    multiplex_degree(net::MultilayerEcologicalNetwork; direction=:total) -> NamedTuple

Compute species degrees across all layers of `net`:

- `by_layer`: `Dict{Symbol,Vector{Int}}` mapping each layer name to its species degree vector.
- `total`: summed multiplex degree ``o_i = \\sum_\\alpha k_i^{[\\alpha]}``.
- `overlapping`: degree in the flattened aggregate network (counting unique partners once).

`direction` may be `:total` (default), `:in` (row links), or `:out` (column links).
"""
function multiplex_degree(net::MultilayerEcologicalNetwork; direction::Symbol=:total)
    S = n_species(net)
    by_layer = Dict{Symbol,Vector{Int}}()
    tot = zeros(Int, S)
    agg = zeros(Float64, S, S)
    for lyr in net.layers
        dk = _layer_degree_vec(lyr.matrix, direction)
        by_layer[lyr.name] = dk
        tot .+= dk
        @inbounds for j in 1:S, i in 1:S
            lyr.matrix[i, j] > 0.0 && (agg[i, j] = 1.0)
        end
    end
    overlapping = _layer_degree_vec(agg, direction)
    return (; total=tot, by_layer, overlapping)
end

function degree_distribution(net::MultilayerEcologicalNetwork; direction::Symbol=:total)
    return _count_degrees(multiplex_degree(net; direction).total)
end

function _average_ranks(v::AbstractVector{Float64})
    n = length(v)
    ord = sortperm(v)
    ranks = Vector{Float64}(undef, n)
    i = 1
    while i <= n
        j = i
        while j < n && v[ord[j + 1]] == v[ord[i]]
            j += 1
        end
        avg_r = 0.5 * (i + j)
        for k in i:j
            ranks[ord[k]] = avg_r
        end
        i = j + 1
    end
    return ranks
end

function _pearson_corr(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    n = length(x)
    n < 2 && return NaN
    mx = mean(x)
    my = mean(y)
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    @inbounds for i in 1:n
        dx = x[i] - mx
        dy = y[i] - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    end
    denom = sqrt(sxx * syy)
    return denom > 0.0 ? clamp(sxy / denom, -1.0, 1.0) : NaN
end

"""
    interlayer_degree_correlation(net::MultilayerEcologicalNetwork, layer1, layer2;
                                  method=:spearman, direction=:total) -> Float64
    interlayer_degree_correlation(net::MultilayerEcologicalNetwork;
                                  method=:spearman, direction=:total) -> NamedTuple

Compute Pearson (`method=:pearson`) or Spearman rank (`method=:spearman`, default)
correlation between species degrees across two interaction layers (or the full
``L \\times L`` pairwise correlation matrix when layers are omitted).
"""
function interlayer_degree_correlation(net::MultilayerEcologicalNetwork, layer1::Symbol,
                                       layer2::Symbol; method::Symbol=:spearman,
                                       direction::Symbol=:total)
    method in (:spearman, :pearson) ||
        throw(NetworkDomainError(:method, method, "method must be :spearman or :pearson"))
    d1 = Float64.(_layer_degree_vec(get_layer(net, layer1).matrix, direction))
    d2 = Float64.(_layer_degree_vec(get_layer(net, layer2).matrix, direction))
    if method === :spearman
        return _pearson_corr(_average_ranks(d1), _average_ranks(d2))
    else
        return _pearson_corr(d1, d2)
    end
end

function interlayer_degree_correlation(net::MultilayerEcologicalNetwork;
                                       method::Symbol=:spearman, direction::Symbol=:total)
    names_l = layer_names(net)
    L = length(names_l)
    C = Matrix{Float64}(undef, L, L)
    for b in 1:L, a in 1:L
        C[a, b] = a == b ? 1.0 :
                  interlayer_degree_correlation(net, names_l[a], names_l[b]; method,
                                                direction)
    end
    return (; matrix=C, layers=names_l, method, direction)
end

function _layer_edge_overlap(M1::Matrix{Float64}, M2::Matrix{Float64}, undirected::Bool)
    S = size(M1, 1)
    inter = 0
    uni = 0
    if undirected
        @inbounds for j in 1:S, i in 1:j
            e1 = (M1[i, j] > 0.0) || (M1[j, i] > 0.0)
            e2 = (M2[i, j] > 0.0) || (M2[j, i] > 0.0)
            (e1 && e2) && (inter += 1)
            (e1 || e2) && (uni += 1)
        end
    else
        @inbounds for j in 1:S, i in 1:S
            e1 = M1[i, j] > 0.0
            e2 = M2[i, j] > 0.0
            (e1 && e2) && (inter += 1)
            (e1 || e2) && (uni += 1)
        end
    end
    return uni > 0 ? inter / uni : 0.0
end

"""
    multilayer_overlap(net::MultilayerEcologicalNetwork; layer1=nothing, layer2=nothing,
                       undirected=false)

Measure edge overlap across interaction layers.

- When `layer1` and `layer2` are given, returns the Jaccard overlap
  ``|E_1 \\cap E_2| / |E_1 \\cup E_2| \\in [0, 1]``.
- When omitted, returns `(global_overlap=..., pairwise_overlap=..., layer_names=...,
  multiplicity_counts=...)`, where `global_overlap` is the fraction of unique species pairs
  present in at least two layers.
"""
function multilayer_overlap(net::MultilayerEcologicalNetwork;
                            layer1::Union{Nothing,Symbol}=nothing,
                            layer2::Union{Nothing,Symbol}=nothing,
                            undirected::Bool=false)
    if layer1 !== nothing || layer2 !== nothing
        (layer1 !== nothing && layer2 !== nothing) ||
            throw(NetworkDomainError(:layer1, layer1,
                                     "provide both layer1 and layer2, or neither"))
        return _layer_edge_overlap(get_layer(net, layer1).matrix,
                                   get_layer(net, layer2).matrix, undirected)
    end
    L = n_layers(net)
    S = n_species(net)
    lnames = layer_names(net)
    pw = Matrix{Float64}(undef, L, L)
    for b in 1:L, a in 1:L
        pw[a, b] = a == b ? 1.0 :
                   _layer_edge_overlap(net.layers[a].matrix, net.layers[b].matrix,
                                       undirected)
    end
    # Count how many layers each species pair appears in
    mult = zeros(Int, S, S)
    for lyr in net.layers
        M = lyr.matrix
        if undirected
            @inbounds for j in 1:S, i in 1:j
                ((M[i, j] > 0.0) || (M[j, i] > 0.0)) && (mult[i, j] += 1)
            end
        else
            @inbounds for j in 1:S, i in 1:S
                M[i, j] > 0.0 && (mult[i, j] += 1)
            end
        end
    end
    counts = Dict{Int,Int}()
    active_edges = 0
    multi_edges = 0
    for c in mult
        c > 0 || continue
        active_edges += 1
        c >= 2 && (multi_edges += 1)
        counts[c] = get(counts, c, 0) + 1
    end
    glob = active_edges > 0 ? multi_edges / active_edges : 0.0
    return (; global_overlap=glob, pairwise_overlap=pw, layer_names=lnames,
            multiplicity_counts=counts)
end

"""
    layer_participation_coefficient(net::MultilayerEcologicalNetwork; direction=:total) -> Vector{Float64}

Battiston, Nicosia & Latora (2014, *Physical Review E* 89:032804) multiplex participation
coefficient for each species ``i``:

```math
P_i = \\frac{L}{L - 1} \\left(1 - \\sum_{\\alpha=1}^L \\left(\\frac{k_i^{[\\alpha]}}{o_i}\\right)^2\\right)
```

Ranges from `0.0` (species active in only one layer or isolated) to `1.0` (species equally
connected across all ``L`` layers). Returns zeros when ``L \\le 1``.
"""
function layer_participation_coefficient(net::MultilayerEcologicalNetwork;
                                         direction::Symbol=:total)
    S = n_species(net)
    L = n_layers(net)
    P = zeros(Float64, S)
    L <= 1 && return P
    md = multiplex_degree(net; direction)
    scale = L / (L - 1)
    @inbounds for i in 1:S
        oi = md.total[i]
        oi == 0 && continue
        sum_sq = 0.0
        for lyr in net.layers
            ki = md.by_layer[lyr.name][i]
            frac = ki / oi
            sum_sq += frac * frac
        end
        P[i] = clamp(scale * (1.0 - sum_sq), 0.0, 1.0)
    end
    return P
end

"""
    multilayer_centrality(net::MultilayerEcologicalNetwork; method=:versatility,
                          alpha=0.85, max_iter=500, tol=1e-10) -> Vector{Float64}

Compute species centrality across all layers of `net` (normalised to sum to `1.0`):

- `:versatility` (default): De Domenico et al. (2015, *Nature Communications* 6:6868)
  supra-adjacency PageRank / eigenvector versatility combining intralayer interaction
  matrices with `net.interlayer_coupling`.
- `:degree`: normalised total multiplex degree.
"""
function multilayer_centrality(net::MultilayerEcologicalNetwork;
                               method::Symbol=:versatility, alpha::Real=0.85,
                               max_iter::Integer=500, tol::Real=1e-10)
    S = n_species(net)
    L = n_layers(net)
    if method === :degree
        tot = Float64.(multiplex_degree(net; direction=:total).total)
        s = sum(tot)
        return s > 0.0 ? tot ./ s : fill(1.0 / S, S)
    elseif method === :versatility
        a = Float64(alpha)
        (0.0 < a < 1.0) ||
            throw(NetworkDomainError(:alpha, alpha, "damping alpha must lie in (0, 1)"))
        N = S * L
        # Build symmetrised / transition supra-matrix on N = S * L state-nodes
        A = zeros(Float64, N, N)
        for l in 1:L
            off = (l - 1) * S
            M = net.layers[l].matrix
            @inbounds for j in 1:S, i in 1:S
                # Undirected / bidirectional importance flow in ecological versatility
                w = M[i, j] + M[j, i]
                w > 0.0 && (A[off + i, off + j] += w)
            end
        end
        @inbounds for l2 in 1:L, l1 in 1:L
            l1 == l2 && continue
            c = net.interlayer_coupling[l1, l2]
            c > 0.0 || continue
            off1 = (l1 - 1) * S
            off2 = (l2 - 1) * S
            for i in 1:S
                A[off1 + i, off2 + i] += c
            end
        end
        # Column-stochastic PageRank transition matrix
        col_sums = vec(sum(A; dims=1))
        v = fill(1.0 / N, N)
        v_next = similar(v)
        base = (1.0 - a) / N
        for _ in 1:Int(max_iter)
            dangling = 0.0
            @inbounds for j in 1:N
                col_sums[j] == 0.0 && (dangling += v[j])
            end
            fill!(v_next, base + a * dangling / N)
            @inbounds for j in 1:N
                cs = col_sums[j]
                cs > 0.0 || continue
                scale = a * v[j] / cs
                for i in 1:N
                    aij = A[i, j]
                    aij > 0.0 && (v_next[i] += aij * scale)
                end
            end
            diff = maximum(abs(v_next[k] - v[k]) for k in 1:N)
            copyto!(v, v_next)
            diff <= Float64(tol) && break
        end
        # Collapse supra-node centrality across layers to species level
        cent = zeros(Float64, S)
        @inbounds for l in 1:L
            off = (l - 1) * S
            for i in 1:S
                cent[i] += v[off + i]
            end
        end
        s = sum(cent)
        return s > 0.0 ? cent ./ s : fill(1.0 / S, S)
    else
        throw(NetworkDomainError(:method, method,
                                 "method must be :versatility or :degree"))
    end
end

# ------------------------------------------------------------------------------
# Coupled multilayer ODE dynamics (trophic + mutualistic + facilitative + competitive)
# ------------------------------------------------------------------------------

"""
    MultilayerODEParams(r, self_regulation; trophic_efficiency=0.45,
                        trophic_handling=0.1, mutualism_handling=0.1,
                        facilitation_handling=0.2, layer_weights=Dict{Symbol,Float64}())
    MultilayerODEParams(net::MultilayerEcologicalNetwork; kwargs...)

Parameter container for coupled multilayer ODE dynamics ([`simulate_multilayer`](@ref)),
integrating Holling-II trophic consumption, saturating mutualism, saturating non-trophic
facilitation, and competitive/antagonistic inhibition over the shared species pool.

When constructed from a [`MultilayerEcologicalNetwork`](@ref), basal species (no trophic
resources) receive positive intrinsic growth `r_basal` while consumers receive metabolic
loss `-r_consumer`.
"""
struct MultilayerODEParams
    r::Vector{Float64}
    self_regulation::Vector{Float64}
    trophic_efficiency::Float64
    trophic_handling::Float64
    mutualism_handling::Float64
    facilitation_handling::Float64
    layer_weights::Dict{Symbol,Float64}
    function MultilayerODEParams(r::AbstractVector{<:Real},
                                 self_regulation::AbstractVector{<:Real};
                                 trophic_efficiency::Real=0.45,
                                 trophic_handling::Real=0.1,
                                 mutualism_handling::Real=0.1,
                                 facilitation_handling::Real=0.2,
                                 layer_weights::AbstractDict{Symbol,<:Real}=Dict{Symbol,
                                                                                 Float64}())
        S = length(r)
        S > 0 || throw(MutualismDynamicsError(:multilayer, "r must be non-empty"))
        length(self_regulation) == S ||
            throw(MutualismDynamicsError(:multilayer,
                                         "self_regulation must have length $S"))
        rv = Float64.(r)
        dv = Float64.(self_regulation)
        all(isfinite, rv) || throw(MutualismDynamicsError(:multilayer, "r must be finite"))
        all(x -> isfinite(x) && x >= 0.0, dv) ||
            throw(MutualismDynamicsError(:multilayer, "self_regulation must be >= 0"))
        te = Float64(trophic_efficiency)
        th = Float64(trophic_handling)
        mh = Float64(mutualism_handling)
        fh = Float64(facilitation_handling)
        (isfinite(te) && 0.0 < te <= 1.0) ||
            throw(MutualismDynamicsError(:multilayer,
                                         "trophic_efficiency must lie in (0, 1]"))
        (isfinite(th) && th >= 0.0 && isfinite(mh) && mh >= 0.0 && isfinite(fh) &&
         fh >= 0.0) ||
            throw(MutualismDynamicsError(:multilayer, "handling times must be >= 0"))
        lw = Dict{Symbol,Float64}()
        for (k, v) in pairs(layer_weights)
            fv = Float64(v)
            (isfinite(fv) && fv >= 0.0) ||
                throw(MutualismDynamicsError(:multilayer,
                                             "layer weight for :$k must be >= 0"))
            lw[k] = fv
        end
        return new(rv, dv, te, th, mh, fh, lw)
    end
end

function MultilayerODEParams(net::MultilayerEcologicalNetwork; r_basal::Real=1.0,
                             r_consumer::Real=-0.1, self_regulation::Real=1.0,
                             trophic_efficiency::Real=0.45, trophic_handling::Real=0.1,
                             mutualism_handling::Real=0.1, facilitation_handling::Real=0.2,
                             layer_weights::AbstractDict{Symbol,<:Real}=Dict{Symbol,
                                                                             Float64}())
    S = n_species(net)
    has_prey = falses(S)
    for lyr in net.layers
        lyr.kind === :trophic || continue
        @inbounds for i in 1:S
            for j in 1:S
                if lyr.matrix[i, j] > 0.0
                    has_prey[i] = true
                    break
                end
            end
        end
    end
    rv = Float64[has_prey[i] ? Float64(r_consumer) : Float64(r_basal) for i in 1:S]
    dv = fill(Float64(self_regulation), S)
    return MultilayerODEParams(rv, dv; trophic_efficiency, trophic_handling,
                               mutualism_handling, facilitation_handling, layer_weights)
end

struct _MultilayerRHSContext
    net::MultilayerEcologicalNetwork
    params::MultilayerODEParams
end

"""
    multilayer_rhs!(du, u, ctx_or_pair, t=0.0)
    multilayer_rhs!(du, u, net::MultilayerEcologicalNetwork, params::MultilayerODEParams, t=0.0)

In-place vector field combining trophic Holling-II predation, saturating mutualism,
saturating facilitation, and competitive/antagonistic inhibition across all layers of `net`.
"""
function multilayer_rhs!(du::AbstractVector{Float64}, u::AbstractVector{Float64},
                         net::MultilayerEcologicalNetwork, p::MultilayerODEParams,
                         t::Float64=0.0)
    S = n_species(net)
    # Accumulate per-capita growth rate g[i]
    g = Vector{Float64}(undef, S)
    @inbounds for i in 1:S
        g[i] = p.r[i] - p.self_regulation[i] * u[i]
    end

    denom_buf = Vector{Float64}(undef, S)
    for lyr in net.layers
        w = get(p.layer_weights, lyr.name, 1.0)
        w == 0.0 && continue
        M = lyr.matrix
        kind = lyr.kind
        if kind === :trophic
            hT = p.trophic_handling
            eT = p.trophic_efficiency
            @inbounds for i in 1:S
                prey_sum = 0.0
                for j in 1:S
                    prey_sum += M[i, j] * u[j]
                end
                di = 1.0 + hT * prey_sum
                denom_buf[i] = di
                g[i] += w * eT * prey_sum / di
            end
            # Predation mortality on resource j by consumer k
            @inbounds for k in 1:S
                uk = u[k]
                uk <= 0.0 && continue
                scale = w * uk / denom_buf[k]
                for j in 1:S
                    mkj = M[k, j]
                    mkj > 0.0 && (g[j] -= mkj * scale)
                end
            end
        elseif kind === :mutualistic
            hM = p.mutualism_handling
            @inbounds for i in 1:S
                s = 0.0
                for j in 1:S
                    s += M[i, j] * u[j]
                end
                g[i] += w * s / (1.0 + hM * s)
            end
        elseif kind === :facilitative
            hF = p.facilitation_handling
            @inbounds for i in 1:S
                s = 0.0
                for j in 1:S
                    s += M[i, j] * u[j]
                end
                g[i] += w * s / (1.0 + hF * s)
            end
        elseif kind === :competitive || kind === :antagonistic
            @inbounds for i in 1:S
                s = 0.0
                for j in 1:S
                    s += M[i, j] * u[j]
                end
                g[i] -= w * s
            end
        end
    end

    @inbounds for i in 1:S
        du[i] = u[i] > 0.0 ? u[i] * g[i] : 0.0
    end
    return du
end

function multilayer_rhs!(du::AbstractVector{Float64}, u::AbstractVector{Float64},
                         ctx::_MultilayerRHSContext, t::Float64=0.0)
    return multilayer_rhs!(du, u, ctx.net, ctx.params, t)
end

"""
    multilayer_jacobian(net::MultilayerEcologicalNetwork, params::MultilayerODEParams,
                        u::AbstractVector{<:Real}) -> Matrix{Float64}

Exact analytical ``S \\times S`` Jacobian matrix ``J_{ij} = \\partial \\dot{N}_i / \\partial N_j``
of the coupled multilayer ODE system at state `u`.
"""
function multilayer_jacobian(net::MultilayerEcologicalNetwork, p::MultilayerODEParams,
                             u_in::AbstractVector{<:Real})
    S = n_species(net)
    length(u_in) == S ||
        throw(MutualismDynamicsError(:multilayer,
                                     "state vector must have length $S, got $(length(u_in))"))
    u = Float64.(u_in)
    g = Vector{Float64}(undef, S)
    @inbounds for i in 1:S
        g[i] = p.r[i] - p.self_regulation[i] * u[i]
    end
    dg = zeros(Float64, S, S)
    @inbounds for i in 1:S
        dg[i, i] = -p.self_regulation[i]
    end

    denom_buf = Vector{Float64}(undef, S)
    for lyr in net.layers
        w = get(p.layer_weights, lyr.name, 1.0)
        w == 0.0 && continue
        M = lyr.matrix
        kind = lyr.kind
        if kind === :trophic
            hT = p.trophic_handling
            eT = p.trophic_efficiency
            @inbounds for i in 1:S
                prey_sum = 0.0
                for j in 1:S
                    prey_sum += M[i, j] * u[j]
                end
                di = 1.0 + hT * prey_sum
                denom_buf[i] = di
                g[i] += w * eT * prey_sum / di
                inv_d2 = w * eT / (di * di)
                for j in 1:S
                    mij = M[i, j]
                    mij > 0.0 && (dg[i, j] += mij * inv_d2)
                end
            end
            # Predation mortality derivatives: L_i = -w * sum_k (M[k,i] * u[k] / D_k)
            @inbounds for k in 1:S
                dk = denom_buf[k]
                inv_dk = w / dk
                uk = u[k]
                for i in 1:S
                    mki = M[k, i]
                    mki > 0.0 || continue
                    g[i] -= mki * uk * inv_dk
                    # Derivative wrt u[k] (numerator)
                    dg[i, k] -= mki * inv_dk
                    # Derivative wrt u[j] (denominator)
                    if uk > 0.0 && hT > 0.0
                        coeff = w * hT * mki * uk / (dk * dk)
                        for j in 1:S
                            mkj = M[k, j]
                            mkj > 0.0 && (dg[i, j] += coeff * mkj)
                        end
                    end
                end
            end
        elseif kind === :mutualistic
            hM = p.mutualism_handling
            @inbounds for i in 1:S
                s = 0.0
                for j in 1:S
                    s += M[i, j] * u[j]
                end
                di = 1.0 + hM * s
                g[i] += w * s / di
                inv_d2 = w / (di * di)
                for j in 1:S
                    mij = M[i, j]
                    mij > 0.0 && (dg[i, j] += mij * inv_d2)
                end
            end
        elseif kind === :facilitative
            hF = p.facilitation_handling
            @inbounds for i in 1:S
                s = 0.0
                for j in 1:S
                    s += M[i, j] * u[j]
                end
                di = 1.0 + hF * s
                g[i] += w * s / di
                inv_d2 = w / (di * di)
                for j in 1:S
                    mij = M[i, j]
                    mij > 0.0 && (dg[i, j] += mij * inv_d2)
                end
            end
        elseif kind === :competitive || kind === :antagonistic
            @inbounds for i in 1:S
                s = 0.0
                for j in 1:S
                    mij = M[i, j]
                    if mij > 0.0
                        s += mij * u[j]
                        dg[i, j] -= w * mij
                    end
                end
                g[i] -= w * s
            end
        end
    end

    J = Matrix{Float64}(undef, S, S)
    @inbounds for j in 1:S, i in 1:S
        J[i, j] = u[i] * dg[i, j] + (i == j ? g[i] : 0.0)
    end
    return J
end

"""
    MultilayerSimulation

Result returned by [`simulate_multilayer`](@ref), storing time points `t`, trajectories `u`
(``S \\times T``), `final_state`, `converged`, `max_rhs_norm`, and `species` labels.
"""
struct MultilayerSimulation
    t::Vector{Float64}
    u::Matrix{Float64}
    final_state::Vector{Float64}
    converged::Bool
    max_rhs_norm::Float64
    species::Vector{String}
end

"""
    simulate_multilayer(net::MultilayerEcologicalNetwork, params=MultilayerODEParams(net);
                        u0=ones(n_species(net)), tspan=(0.0, 200.0), method=:dopri5,
                        dt=0.05, reltol=1e-7, abstol=1e-9, extinction_threshold=1e-9,
                        max_steps=100_000, steady_tol=1e-6) -> MultilayerSimulation

Simulate coupled multilayer ecological ODE dynamics over all interaction layers of `net`
using the standalone Dormand–Prince 5(4) (`:dopri5`) or RK4 (`:rk4`) solver.
"""
function simulate_multilayer(net::MultilayerEcologicalNetwork,
                             params::MultilayerODEParams=MultilayerODEParams(net);
                             u0::AbstractVector{<:Real}=ones(Float64, n_species(net)),
                             tspan::Tuple{Real,Real}=(0.0, 200.0),
                             method::Symbol=:dopri5, dt::Real=0.05, reltol::Real=1e-7,
                             abstol::Real=1e-9, extinction_threshold::Real=1e-9,
                             max_steps::Integer=100_000, steady_tol::Real=1e-6)
    S = n_species(net)
    length(u0) == S ||
        throw(MutualismDynamicsError(:multilayer, "u0 must have length $S"))
    length(params.r) == S ||
        throw(MutualismDynamicsError(:multilayer, "params must match $S species"))
    u_init = Float64.(u0)
    ts_f = (Float64(tspan[1]), Float64(tspan[2]))
    ctx = _MultilayerRHSContext(net, params)
    ts, us = if method === :dopri5
        _integrate_dopri5(multilayer_rhs!, u_init, ts_f, ctx; reltol=Float64(reltol),
                          abstol=Float64(abstol), max_steps=Int(max_steps),
                          extinction_threshold=Float64(extinction_threshold),
                          dt_init=Float64(dt))
    elseif method === :rk4
        _integrate_rk4(multilayer_rhs!, u_init, ts_f, ctx; dt=Float64(dt),
                       extinction_threshold=Float64(extinction_threshold),
                       max_steps=Int(max_steps))
    else
        throw(MutualismDynamicsError(:multilayer,
                                     "method must be :dopri5 or :rk4, got :$method"))
    end
    final_u = vec(us[:, end])
    du = zeros(Float64, S)
    multilayer_rhs!(du, final_u, net, params, ts[end])
    rhs_norm = maximum(abs, du; init=0.0)
    return MultilayerSimulation(ts, us, final_u, rhs_norm <= Float64(steady_tol),
                                rhs_norm, copy(net.species))
end

# ------------------------------------------------------------------------------
# Secondary extinction cascades (structural & dynamical)
# ------------------------------------------------------------------------------

function _resolve_species_indices(labels::Vector{String}, targets)
    idx_map = Dict{String,Int}(labels[i] => i for i in eachindex(labels))
    out = Int[]
    for t in targets
        if t isa Integer
            ti = Int(t)
            (1 <= ti <= length(labels)) ||
                throw(NetworkDomainError(:removed, ti,
                                         "species index out of range 1:$(length(labels))"))
            push!(out, ti)
        else
            ts = String(t)
            haskey(idx_map, ts) ||
                throw(NetworkDomainError(:removed, ts, "unknown species label \"$ts\""))
            push!(out, idx_map[ts])
        end
    end
    return out
end

function _order_by_strategy(degs::Vector{Int}, strategy::Symbol, rng::AbstractRNG)
    n = length(degs)
    if strategy === :most_connected
        return sortperm(1:n; by=i -> (-degs[i], i))
    elseif strategy === :least_connected
        return sortperm(1:n; by=i -> (degs[i], i))
    elseif strategy === :random
        return shuffle(rng, collect(1:n))
    else
        throw(NetworkDomainError(:strategy, strategy,
                                 "strategy must be :most_connected, :least_connected, or :random"))
    end
end

"""
    secondary_extinctions(net::AbstractBipartiteNetwork; remove_guild=:rows,
                          removed=nothing, strategy=:most_connected, rng=Xoshiro(1))
    secondary_extinctions(net::MultilayerEcologicalNetwork; removed=nothing,
                          strategy=:most_connected, mode=:topological,
                          obligate_layers=[:trophic], params=nothing, u0=nothing,
                          tspan=(0.0, 150.0), extinction_threshold=1e-4, rng=Xoshiro(1))
    secondary_extinctions(model::MutualisticModel; removed=nothing,
                          strategy=:most_connected, tspan=(0.0, 150.0),
                          extinction_threshold=1e-4, rng=Xoshiro(1))

Simulate primary species removals and track secondary extinction cascades and network
robustness ``R`` (area under the secondary-extinction survival curve; Burgos et al. 2007).

- On bipartite networks, removing species from `remove_guild` (`:rows` or `:cols`) causes
  secondary extinction of any species in the partner guild whose degree drops to zero.
- On [`MultilayerEcologicalNetwork`](@ref), `mode=:topological` triggers iterative
  secondary extinctions whenever a non-basal species loses all partners in any layer in
  `obligate_layers`, while `mode=:dynamical` integrates the coupled ODEs after each removal.
- On [`MutualisticModel`](@ref), runs dynamical secondary extinction cascades via
  [`simulate_mutualism`](@ref).
"""
function secondary_extinctions(net::AbstractBipartiteNetwork; remove_guild::Symbol=:rows,
                               removed=nothing, strategy::Symbol=:most_connected,
                               rng::AbstractRNG=Xoshiro(1))
    remove_guild in (:rows, :cols) ||
        throw(NetworkDomainError(:remove_guild, remove_guild,
                                 "remove_guild must be :rows or :cols"))
    B = incidence_matrix(net)
    R, C = size(B)
    rdeg = row_degrees(net)
    cdeg = col_degrees(net)

    prim_labels = remove_guild === :rows ? net.row_species : net.col_species
    prim_degs = remove_guild === :rows ? rdeg : cdeg
    order = removed === nothing ? _order_by_strategy(prim_degs, strategy, rng) :
            _resolve_species_indices(prim_labels, removed)

    partner_n = remove_guild === :rows ? C : R
    partner_init_alive = remove_guild === :rows ? (cdeg .> 0) : (rdeg .> 0)
    n_init_partner = max(count(partner_init_alive), 1)

    alive_prim = trues(length(prim_labels))
    alive_partner = copy(partner_init_alive)
    cum_secondary = Int[]
    step_secondary = Int[]
    surviving_fraction = Float64[1.0]
    removed_names = String[]

    total_sec = 0
    for idx in order
        push!(removed_names, prim_labels[idx])
        alive_prim[idx] = false
        newly_extinct = 0
        @inbounds for p in 1:partner_n
            alive_partner[p] || continue
            still_has_partner = false
            if remove_guild === :rows
                for i in 1:R
                    if alive_prim[i] && B[i, p]
                        still_has_partner = true
                        break
                    end
                end
            else
                for j in 1:C
                    if alive_prim[j] && B[p, j]
                        still_has_partner = true
                        break
                    end
                end
            end
            if !still_has_partner
                alive_partner[p] = false
                newly_extinct += 1
            end
        end
        total_sec += newly_extinct
        push!(step_secondary, newly_extinct)
        push!(cum_secondary, total_sec)
        push!(surviving_fraction, count(alive_partner) / n_init_partner)
    end

    # Burgos et al. (2007) robustness R = area under surviving_fraction vs fraction removed
    K = length(order)
    robustness = if K == 0
        1.0
    else
        acc = 0.0
        for k in 1:K
            acc += 0.5 * (surviving_fraction[k] + surviving_fraction[k + 1]) / K
        end
        acc
    end
    return (; removed_species=removed_names, step_secondary,
            cumulative_secondary=cum_secondary,
            total_secondary=total_sec, surviving_fraction, robustness)
end

function _robustness_area(surv_frac::Vector{Float64}, K::Int)
    K <= 0 && return 1.0
    acc = 0.0
    @inbounds for k in 1:K
        acc += 0.5 * (surv_frac[k] + surv_frac[k + 1]) / K
    end
    return acc
end

function secondary_extinctions(net::MultilayerEcologicalNetwork; removed=nothing,
                               strategy::Symbol=:most_connected, mode::Symbol=:topological,
                               obligate_layers::AbstractVector{Symbol}=Symbol[:trophic],
                               params::Union{Nothing,MultilayerODEParams}=nothing,
                               u0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                               tspan::Tuple{Real,Real}=(0.0, 150.0),
                               extinction_threshold::Real=1e-4,
                               rng::AbstractRNG=Xoshiro(1))
    mode in (:topological, :dynamical) ||
        throw(NetworkDomainError(:mode, mode, "mode must be :topological or :dynamical"))
    S = n_species(net)
    degs = multiplex_degree(net; direction=:total).total
    order = removed === nothing ? _order_by_strategy(degs, strategy, rng) :
            _resolve_species_indices(net.species, removed)

    if mode === :topological
        # Identify which species initially depend on each obligate layer (have >= 1 outgoing/prey link)
        ob_mats = Matrix{Float64}[]
        ob_depend = BitVector[]
        for lyr in net.layers
            if lyr.name in obligate_layers || lyr.kind in obligate_layers
                push!(ob_mats, lyr.matrix)
                dep = BitVector([any(>(0.0), @view lyr.matrix[i, :]) for i in 1:S])
                push!(ob_depend, dep)
            end
        end
        alive = trues(S)
        step_sec = Int[]
        cum_sec = Int[]
        surv_frac_top = Float64[1.0]
        rem_names = String[]
        total_sec = 0

        for idx in order
            push!(rem_names, net.species[idx])
            newly = 0
            if alive[idx]
                alive[idx] = false
                # Propagate cascade until fixed point
                changed = true
                while changed
                    changed = false
                    for sp in 1:S
                        alive[sp] || continue
                        extinct = false
                        for (M, dep) in zip(ob_mats, ob_depend)
                            dep[sp] || continue
                            has_support = false
                            @inbounds for j in 1:S
                                if alive[j] && j != sp && M[sp, j] > 0.0
                                    has_support = true
                                    break
                                end
                            end
                            if !has_support
                                extinct = true
                                break
                            end
                        end
                        if extinct
                            alive[sp] = false
                            newly += 1
                            changed = true
                        end
                    end
                end
            end
            total_sec += newly
            push!(step_sec, newly)
            push!(cum_sec, total_sec)
            push!(surv_frac_top, count(alive) / S)
        end
        rob = _robustness_area(surv_frac_top, length(order))
        return (; removed_species=rem_names, step_secondary=step_sec,
                cumulative_secondary=cum_sec, total_secondary=total_sec,
                surviving_fraction=surv_frac_top, robustness=rob)
    else
        p = params === nothing ? MultilayerODEParams(net) : params
        u_start = u0 === nothing ? ones(Float64, S) : Float64.(u0)
        thr = Float64(extinction_threshold)
        base_sim = simulate_multilayer(net, p; u0=u_start, tspan,
                                       extinction_threshold=thr)
        u_cur = copy(base_sim.final_state)
        alive = BitVector(u_cur .> thr)
        n_init = max(count(alive), 1)
        step_sec = Int[]
        cum_sec = Int[]
        surv_frac_dyn = Float64[count(alive) / n_init]
        rem_names = String[]
        total_sec = 0

        for idx in order
            push!(rem_names, net.species[idx])
            alive[idx] = false
            u_cur[idx] = 0.0
            sim = simulate_multilayer(net, p; u0=u_cur, tspan, extinction_threshold=thr)
            u_cur = copy(sim.final_state)
            newly = 0
            for sp in 1:S
                if sp != idx && alive[sp] && u_cur[sp] <= thr
                    alive[sp] = false
                    u_cur[sp] = 0.0
                    newly += 1
                end
            end
            total_sec += newly
            push!(step_sec, newly)
            push!(cum_sec, total_sec)
            push!(surv_frac_dyn, count(alive) / n_init)
        end
        rob = _robustness_area(surv_frac_dyn, length(order))
        return (; removed_species=rem_names, step_secondary=step_sec,
                cumulative_secondary=cum_sec, total_secondary=total_sec,
                surviving_fraction=surv_frac_dyn, robustness=rob)
    end
end

function secondary_extinctions(model::MutualisticModel; removed=nothing,
                               strategy::Symbol=:most_connected,
                               tspan::Tuple{Real,Real}=(0.0, 150.0),
                               extinction_threshold::Real=1e-4,
                               rng::AbstractRNG=Xoshiro(1))
    all_labels = vcat(model.network.row_species, model.network.col_species)
    all_degs = vcat(row_degrees(model.network), col_degrees(model.network))
    S = length(all_labels)
    order = removed === nothing ? _order_by_strategy(all_degs, strategy, rng) :
            _resolve_species_indices(all_labels, removed)
    thr = Float64(extinction_threshold)

    base_sim = simulate_mutualism(model; u0=model.u0, tspan)
    u_cur = copy(base_sim.final_state)
    alive = BitVector(u_cur .> thr)
    n_init = max(count(alive), 1)
    step_sec = Int[]
    cum_sec = Int[]
    surv_frac = Float64[count(alive) / n_init]
    rem_names = String[]
    total_sec = 0

    for idx in order
        push!(rem_names, all_labels[idx])
        alive[idx] = false
        u_cur[idx] = 0.0
        sim = simulate_mutualism(model; u0=u_cur, tspan)
        u_cur = copy(sim.final_state)
        newly = 0
        for sp in 1:S
            if sp != idx && alive[sp] && u_cur[sp] <= thr
                alive[sp] = false
                u_cur[sp] = 0.0
                newly += 1
            end
        end
        total_sec += newly
        push!(step_sec, newly)
        push!(cum_sec, total_sec)
        push!(surv_frac, count(alive) / n_init)
    end
    K = length(order)
    rob = K == 0 ? 1.0 : sum(0.5 * (surv_frac[k] + surv_frac[k + 1]) / K for k in 1:K)
    return (; removed_species=rem_names, step_secondary=step_sec,
            cumulative_secondary=cum_sec, total_secondary=total_sec,
            surviving_fraction=surv_frac, robustness=rob)
end
