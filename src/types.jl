# Core data structures and structural helpers for bipartite and multilayer ecological networks.

const _VALID_LAYER_KINDS = (:trophic, :mutualistic, :facilitative, :antagonistic,
                            :competitive, :other)

"""
    AbstractBipartiteNetwork

Abstract supertype for bipartite ecological interaction networks ([`BipartiteNetwork`](@ref)
and [`WeightedBipartiteNetwork`](@ref)).
"""
abstract type AbstractBipartiteNetwork end

function _default_species_labels(n::Int, guild::Symbol)
    prefix = String(guild)
    return [string(prefix, "_", i) for i in 1:n]
end

function _validate_labels(labels, expected::Int, param::Symbol)
    vec_str = String[String(x) for x in labels]
    length(vec_str) == expected ||
        throw(NetworkDomainError(param, length(vec_str),
                                 "expected $expected labels, got $(length(vec_str))"))
    length(unique(vec_str)) == expected ||
        throw(NetworkDomainError(param, vec_str, "species labels must be unique"))
    return vec_str
end

function _validate_nonneg_matrix(W::AbstractMatrix{<:Real}, param::Symbol)
    R, C = size(W)
    (R > 0 && C > 0) ||
        throw(NetworkDomainError(param, size(W), "interaction matrix must be non-empty"))
    M = Matrix{Float64}(undef, R, C)
    @inbounds for j in 1:C, i in 1:R
        val = Float64(W[i, j])
        (isfinite(val) && val >= 0.0) ||
            throw(NetworkDomainError(param, val,
                                     "matrix entry ($i, $j) must be finite and >= 0"))
        M[i, j] = val
    end
    return M
end

function _copy_metadata(meta::AbstractDict)
    out = Dict{Symbol,Any}()
    for (k, v) in pairs(meta)
        out[Symbol(k)] = v
    end
    return out
end

"""
    BipartiteNetwork(incidence; row_species=..., col_species=...,
                     row_guild=:plants, col_guild=:pollinators,
                     metadata=Dict{Symbol,Any}())
    BipartiteNetwork(net::WeightedBipartiteNetwork; threshold=0.0)

Binary (presence/absence) bipartite ecological interaction network represented by an
``R \\times C`` incidence `BitMatrix` together with row and column species labels, guild
identifiers, and arbitrary metadata.

Numeric inputs are validated to be finite and non-negative, with entries strictly greater
than zero treated as present interactions.
"""
struct BipartiteNetwork <: AbstractBipartiteNetwork
    incidence::BitMatrix
    row_species::Vector{String}
    col_species::Vector{String}
    row_guild::Symbol
    col_guild::Symbol
    metadata::Dict{Symbol,Any}
    function BipartiteNetwork(incidence::BitMatrix, row_species::Vector{String},
                              col_species::Vector{String}, row_guild::Symbol,
                              col_guild::Symbol, metadata::Dict{Symbol,Any})
        R, C = size(incidence)
        (R > 0 && C > 0) ||
            throw(NetworkDomainError(:incidence, size(incidence),
                                     "incidence matrix must be non-empty"))
        rs = _validate_labels(row_species, R, :row_species)
        cs = _validate_labels(col_species, C, :col_species)
        return new(copy(incidence), rs, cs, row_guild, col_guild, copy(metadata))
    end
end

function BipartiteNetwork(M::AbstractMatrix{Bool}; row_species=nothing, col_species=nothing,
                          row_guild::Symbol=:plants, col_guild::Symbol=:pollinators,
                          metadata::AbstractDict=Dict{Symbol,Any}())
    R, C = size(M)
    (R > 0 && C > 0) ||
        throw(NetworkDomainError(:incidence, size(M), "incidence matrix must be non-empty"))
    rs = row_species === nothing ? _default_species_labels(R, row_guild) :
         _validate_labels(row_species, R, :row_species)
    cs = col_species === nothing ? _default_species_labels(C, col_guild) :
         _validate_labels(col_species, C, :col_species)
    return BipartiteNetwork(BitMatrix(M), rs, cs, row_guild, col_guild,
                            _copy_metadata(metadata))
end

function BipartiteNetwork(M::AbstractMatrix{<:Real}; row_species=nothing,
                          col_species=nothing,
                          row_guild::Symbol=:plants, col_guild::Symbol=:pollinators,
                          metadata::AbstractDict=Dict{Symbol,Any}())
    W = _validate_nonneg_matrix(M, :incidence)
    B = BitMatrix(W .> 0.0)
    return BipartiteNetwork(B; row_species, col_species, row_guild, col_guild, metadata)
end

"""
    WeightedBipartiteNetwork(weights; row_species=..., col_species=...,
                             row_guild=:plants, col_guild=:pollinators,
                             metadata=Dict{Symbol,Any}())
    WeightedBipartiteNetwork(net::BipartiteNetwork)

Quantitative bipartite ecological interaction network holding a non-negative
``R \\times C`` matrix `weights::Matrix{Float64}` (for example visitation counts, pollen
transport rates, or interaction frequencies) together with row and column species labels,
guild identifiers, and metadata.
"""
struct WeightedBipartiteNetwork <: AbstractBipartiteNetwork
    weights::Matrix{Float64}
    row_species::Vector{String}
    col_species::Vector{String}
    row_guild::Symbol
    col_guild::Symbol
    metadata::Dict{Symbol,Any}
    function WeightedBipartiteNetwork(weights::Matrix{Float64}, row_species::Vector{String},
                                      col_species::Vector{String}, row_guild::Symbol,
                                      col_guild::Symbol, metadata::Dict{Symbol,Any})
        W = _validate_nonneg_matrix(weights, :weights)
        R, C = size(W)
        rs = _validate_labels(row_species, R, :row_species)
        cs = _validate_labels(col_species, C, :col_species)
        return new(W, rs, cs, row_guild, col_guild, copy(metadata))
    end
end

function WeightedBipartiteNetwork(W::AbstractMatrix{<:Real}; row_species=nothing,
                                  col_species=nothing, row_guild::Symbol=:plants,
                                  col_guild::Symbol=:pollinators,
                                  metadata::AbstractDict=Dict{Symbol,Any}())
    M = _validate_nonneg_matrix(W, :weights)
    R, C = size(M)
    rs = row_species === nothing ? _default_species_labels(R, row_guild) :
         _validate_labels(row_species, R, :row_species)
    cs = col_species === nothing ? _default_species_labels(C, col_guild) :
         _validate_labels(col_species, C, :col_species)
    return WeightedBipartiteNetwork(M, rs, cs, row_guild, col_guild,
                                    _copy_metadata(metadata))
end

function BipartiteNetwork(net::WeightedBipartiteNetwork; threshold::Real=0.0)
    thr = Float64(threshold)
    (isfinite(thr) && thr >= 0.0) ||
        throw(NetworkDomainError(:threshold, threshold,
                                 "threshold must be finite and >= 0"))
    return BipartiteNetwork(BitMatrix(net.weights .> thr), copy(net.row_species),
                            copy(net.col_species), net.row_guild, net.col_guild,
                            copy(net.metadata))
end

function WeightedBipartiteNetwork(net::BipartiteNetwork)
    return WeightedBipartiteNetwork(Matrix{Float64}(net.incidence), copy(net.row_species),
                                    copy(net.col_species), net.row_guild, net.col_guild,
                                    copy(net.metadata))
end

"""
    as_binary(net::AbstractBipartiteNetwork; threshold=0.0) -> BipartiteNetwork

Convert any bipartite network into a binary [`BipartiteNetwork`](@ref) (preserving links
strictly above `threshold`).
"""
as_binary(net::BipartiteNetwork; threshold::Real=0.0) = net
function as_binary(net::WeightedBipartiteNetwork; threshold::Real=0.0)
    return BipartiteNetwork(net;
                            threshold)
end

"""
    as_weighted(net::AbstractBipartiteNetwork) -> WeightedBipartiteNetwork

Convert any bipartite network into a quantitative [`WeightedBipartiteNetwork`](@ref).
"""
as_weighted(net::WeightedBipartiteNetwork) = net
as_weighted(net::BipartiteNetwork) = WeightedBipartiteNetwork(net)

"""
    InteractionLayer(name, matrix; kind=name, directed=true, metadata=Dict{Symbol,Any}())

Single named ecological interaction layer over a shared species pool of size ``S``,
storing a non-negative ``S \\times S`` interaction matrix `matrix` where entry `(i, j)`
represents the effect of species `j` on species `i` (for `:trophic` layers, consumer `i`
feeds on resource `j`, matching `FoodWebDynamics.FoodWeb`).

Supported `kind` values are `:trophic`, `:mutualistic`, `:facilitative`, `:antagonistic`,
`:competitive`, and `:other`.
"""
struct InteractionLayer
    name::Symbol
    kind::Symbol
    matrix::Matrix{Float64}
    directed::Bool
    metadata::Dict{Symbol,Any}
    function InteractionLayer(name::Symbol, kind::Symbol, matrix::AbstractMatrix{<:Real},
                              directed::Bool, metadata::Dict{Symbol,Any})
        kind in _VALID_LAYER_KINDS ||
            throw(NetworkDomainError(:kind, kind,
                                     "layer kind must be one of $_VALID_LAYER_KINDS"))
        M = _validate_nonneg_matrix(matrix, :matrix)
        size(M, 1) == size(M, 2) ||
            throw(NetworkDomainError(:matrix, size(M), "layer matrix must be square"))
        return new(name, kind, M, directed, copy(metadata))
    end
end

function _infer_layer_kind(name::Symbol)
    name in _VALID_LAYER_KINDS && return name
    s = lowercase(String(name))
    occursin("troph", s) || occursin("pred", s) || occursin("feed", s) ||
        occursin("herb", s) && return :trophic
    occursin("mutu", s) || occursin("poll", s) || occursin("seed", s) && return :mutualistic
    occursin("facil", s) || occursin("posit", s) ||
        occursin("refug", s) &&
        return :facilitative
    occursin("comp", s) && return :competitive
    occursin("antag", s) || occursin("paras", s) ||
        occursin("neg", s) &&
        return :antagonistic
    return :other
end

function InteractionLayer(name::Symbol, matrix::AbstractMatrix{<:Real};
                          kind::Symbol=_infer_layer_kind(name), directed::Bool=true,
                          metadata::AbstractDict=Dict{Symbol,Any}())
    return InteractionLayer(name, kind, matrix, directed, _copy_metadata(metadata))
end

"""
    MultilayerEcologicalNetwork(species, layers; interlayer_coupling=..., metadata=...)

Multi-interaction ecological network (Kéfi et al. 2015, 2016) combining a shared pool of
``S`` species with multiple named [`InteractionLayer`](@ref)s (such as `:trophic`,
`:mutualistic`, `:facilitative`, `:antagonistic`, or `:competitive`), an ``L \\times L``
`interlayer_coupling` weight matrix, and metadata.

`layers` may be supplied as a `Vector{InteractionLayer}`, a `Vector{Pair{Symbol,<:AbstractMatrix}}`,
or an `AbstractDict{Symbol,<:AbstractMatrix}`.
"""
struct MultilayerEcologicalNetwork
    species::Vector{String}
    layers::Vector{InteractionLayer}
    layer_index::Dict{Symbol,Int}
    interlayer_coupling::Matrix{Float64}
    metadata::Dict{Symbol,Any}
    function MultilayerEcologicalNetwork(species::AbstractVector{<:AbstractString},
                                         layers::AbstractVector{InteractionLayer};
                                         interlayer_coupling::Union{Nothing,
                                                                    AbstractMatrix{<:Real}}=nothing,
                                         metadata::AbstractDict=Dict{Symbol,Any}())
        S = length(species)
        S > 0 ||
            throw(NetworkDomainError(:species, S,
                                     "multilayer network must have >= 1 species"))
        sp = _validate_labels(species, S, :species)
        L = length(layers)
        L > 0 ||
            throw(NetworkDomainError(:layers, L, "multilayer network must have >= 1 layer"))
        lvec = collect(InteractionLayer, layers)
        idx = Dict{Symbol,Int}()
        for (k, lyr) in enumerate(lvec)
            haskey(idx, lyr.name) &&
                throw(NetworkDomainError(:layers, lyr.name,
                                         "duplicate layer name :$(lyr.name)"))
            size(lyr.matrix) == (S, S) ||
                throw(NetworkDomainError(:layers, size(lyr.matrix),
                                         "layer :$(lyr.name) has size $(size(lyr.matrix)), expected ($S, $S)"))
            idx[lyr.name] = k
        end
        coupling = if interlayer_coupling === nothing
            Matrix{Float64}(I, L, L)
        else
            Cmat = _validate_nonneg_matrix(interlayer_coupling, :interlayer_coupling)
            size(Cmat) == (L, L) ||
                throw(NetworkDomainError(:interlayer_coupling, size(Cmat),
                                         "interlayer_coupling must have size ($L, $L)"))
            Cmat
        end
        return new(sp, lvec, idx, coupling, _copy_metadata(metadata))
    end
end

function MultilayerEcologicalNetwork(species::AbstractVector{<:AbstractString},
                                     layers::AbstractVector{<:Pair{Symbol,<:AbstractMatrix}};
                                     layer_kinds::AbstractDict{Symbol,Symbol}=Dict{Symbol,
                                                                                   Symbol}(),
                                     directed::Union{Bool,AbstractDict{Symbol,Bool}}=true,
                                     interlayer_coupling=nothing,
                                     metadata::AbstractDict=Dict{Symbol,Any}())
    lvec = InteractionLayer[]
    for (nm, mat) in layers
        k = get(layer_kinds, nm, _infer_layer_kind(nm))
        d = directed isa Bool ? directed : get(directed, nm, true)
        push!(lvec, InteractionLayer(nm, mat; kind=k, directed=d))
    end
    return MultilayerEcologicalNetwork(species, lvec; interlayer_coupling, metadata)
end

function MultilayerEcologicalNetwork(species::AbstractVector{<:AbstractString},
                                     layers::AbstractDict{Symbol,<:AbstractMatrix};
                                     layer_kinds::AbstractDict{Symbol,Symbol}=Dict{Symbol,
                                                                                   Symbol}(),
                                     directed::Union{Bool,AbstractDict{Symbol,Bool}}=true,
                                     interlayer_coupling=nothing,
                                     metadata::AbstractDict=Dict{Symbol,Any}())
    ordered_keys = sort(collect(keys(layers)))
    pairs_vec = Pair{Symbol,AbstractMatrix}[k => layers[k] for k in ordered_keys]
    return MultilayerEcologicalNetwork(species, pairs_vec; layer_kinds, directed,
                                       interlayer_coupling, metadata)
end

# ------------------------------------------------------------------------------
# Basic accessors, equality, and structural helpers
# ------------------------------------------------------------------------------

Base.size(net::BipartiteNetwork) = size(net.incidence)
Base.size(net::WeightedBipartiteNetwork) = size(net.weights)
Base.size(net::AbstractBipartiteNetwork, d::Integer) = size(net)[d]

function Base.:(==)(a::BipartiteNetwork, b::BipartiteNetwork)
    return a.incidence == b.incidence && a.row_species == b.row_species &&
           a.col_species == b.col_species && a.row_guild === b.row_guild &&
           a.col_guild === b.col_guild
end

function Base.:(==)(a::WeightedBipartiteNetwork, b::WeightedBipartiteNetwork)
    return a.weights == b.weights && a.row_species == b.row_species &&
           a.col_species == b.col_species && a.row_guild === b.row_guild &&
           a.col_guild === b.col_guild
end

"""
    n_rows(net::AbstractBipartiteNetwork) -> Int

Number of row-guild species in `net`.
"""
n_rows(net::AbstractBipartiteNetwork) = size(net, 1)

"""
    n_cols(net::AbstractBipartiteNetwork) -> Int

Number of column-guild species in `net`.
"""
n_cols(net::AbstractBipartiteNetwork) = size(net, 2)

"""
    n_links(net::AbstractBipartiteNetwork) -> Int
    n_links(net::MultilayerEcologicalNetwork) -> Int

Total number of realised non-zero links in `net` (summed across layers for a
[`MultilayerEcologicalNetwork`](@ref)).
"""
n_links(net::BipartiteNetwork) = count(net.incidence)
n_links(net::WeightedBipartiteNetwork) = count(>(0.0), net.weights)
n_links(net::MultilayerEcologicalNetwork) = sum(count(>(0.0), l.matrix) for l in net.layers)

"""
    n_species(net::AbstractBipartiteNetwork) -> Int
    n_species(net::MultilayerEcologicalNetwork) -> Int

Total number of species in `net` (`n_rows(net) + n_cols(net)` for bipartite networks, or
`length(net.species)` for a [`MultilayerEcologicalNetwork`](@ref)).
"""
n_species(net::AbstractBipartiteNetwork) = n_rows(net) + n_cols(net)
n_species(net::MultilayerEcologicalNetwork) = length(net.species)

"""
    n_layers(net::MultilayerEcologicalNetwork) -> Int

Number of interaction layers in `net`.
"""
n_layers(net::MultilayerEcologicalNetwork) = length(net.layers)

"""
    layer_names(net::MultilayerEcologicalNetwork) -> Vector{Symbol}

Ordered names of the interaction layers in `net`.
"""
layer_names(net::MultilayerEcologicalNetwork) = Symbol[l.name for l in net.layers]

"""
    get_layer(net::MultilayerEcologicalNetwork, name::Symbol) -> InteractionLayer

Retrieve the [`InteractionLayer`](@ref) named `name` from `net`.
"""
function get_layer(net::MultilayerEcologicalNetwork, name::Symbol)
    idx = get(net.layer_index, name, 0)
    idx == 0 &&
        throw(NetworkDomainError(:layer, name,
                                 "layer :$name not found (available: $(layer_names(net)))"))
    return net.layers[idx]
end

"""
    incidence_matrix(net::AbstractBipartiteNetwork) -> BitMatrix

Return the binary incidence matrix of `net` (`BitMatrix` of size ``R \\times C``).
"""
incidence_matrix(net::BipartiteNetwork) = copy(net.incidence)
incidence_matrix(net::WeightedBipartiteNetwork) = BitMatrix(net.weights .> 0.0)

"""
    weight_matrix(net::AbstractBipartiteNetwork) -> Matrix{Float64}

Return the quantitative interaction weight matrix of `net` (`Matrix{Float64}` of size
``R \\times C``; 0.0/1.0 for a binary [`BipartiteNetwork`](@ref)).
"""
weight_matrix(net::BipartiteNetwork) = Matrix{Float64}(net.incidence)
weight_matrix(net::WeightedBipartiteNetwork) = copy(net.weights)

"""
    bipartite_connectance(net::AbstractBipartiteNetwork) -> Float64

Bipartite connectance ``C = L / (R \\cdot C)``, the fraction of possible inter-guild links
that are realised in `net`.
"""
function bipartite_connectance(net::AbstractBipartiteNetwork)
    return n_links(net) / (n_rows(net) * n_cols(net))
end

"""
    network_connectance(net::AbstractBipartiteNetwork) -> Float64
    network_connectance(net::MultilayerEcologicalNetwork; mode=:aggregate) -> Float64

Connectance of an ecological network: ``L / (R \\cdot C)`` for bipartite networks, or
[`multilayer_connectance`](@ref) for multilayer networks.

Named `network_connectance` (and [`bipartite_connectance`](@ref)) to remain export
clash-free with `FoodWebDynamics.connectance`; when `FoodWebDynamics` is loaded,
`FoodWebDynamics.connectance` also dispatches cleanly to these functions.
"""
network_connectance(net::AbstractBipartiteNetwork) = bipartite_connectance(net)

# Unexported compatibility alias avoiding export clash with FoodWebDynamics.connectance
const connectance = network_connectance

"""
    row_degrees(net::AbstractBipartiteNetwork) -> Vector{Int}

Number of interaction partners (degree) for each row-guild species.
"""
function row_degrees(net::BipartiteNetwork)
    R, C = size(net.incidence)
    deg = zeros(Int, R)
    @inbounds for j in 1:C, i in 1:R
        net.incidence[i, j] && (deg[i] += 1)
    end
    return deg
end

function row_degrees(net::WeightedBipartiteNetwork)
    R, C = size(net.weights)
    deg = zeros(Int, R)
    @inbounds for j in 1:C, i in 1:R
        net.weights[i, j] > 0.0 && (deg[i] += 1)
    end
    return deg
end

"""
    col_degrees(net::AbstractBipartiteNetwork) -> Vector{Int}

Number of interaction partners (degree) for each column-guild species.
"""
function col_degrees(net::BipartiteNetwork)
    R, C = size(net.incidence)
    deg = zeros(Int, C)
    @inbounds for j in 1:C, i in 1:R
        net.incidence[i, j] && (deg[j] += 1)
    end
    return deg
end

function col_degrees(net::WeightedBipartiteNetwork)
    R, C = size(net.weights)
    deg = zeros(Int, C)
    @inbounds for j in 1:C, i in 1:R
        net.weights[i, j] > 0.0 && (deg[j] += 1)
    end
    return deg
end

"""
    row_strengths(net::AbstractBipartiteNetwork) -> Vector{Float64}

Marginal interaction weight sum (species strength / total visits) for each row-guild species.
"""
row_strengths(net::BipartiteNetwork) = Float64.(row_degrees(net))
row_strengths(net::WeightedBipartiteNetwork) = vec(sum(net.weights; dims=2))

"""
    col_strengths(net::AbstractBipartiteNetwork) -> Vector{Float64}

Marginal interaction weight sum (species strength / total visits) for each column-guild species.
"""
col_strengths(net::BipartiteNetwork) = Float64.(col_degrees(net))
col_strengths(net::WeightedBipartiteNetwork) = vec(sum(net.weights; dims=1))

function _count_degrees(degs::AbstractVector{Int})
    counts = Dict{Int,Int}()
    for k in degs
        counts[k] = get(counts, k, 0) + 1
    end
    return counts
end

"""
    degree_distribution(net::AbstractBipartiteNetwork; side=:both)
    degree_distribution(net::MultilayerEcologicalNetwork; direction=:total)

Compute the empirical degree frequency table(s) mapping degree `k => count`.

For bipartite networks, `side` may be `:both` (default, returning `(rows=..., cols=...)`),
`:rows`, or `:cols`. For [`MultilayerEcologicalNetwork`](@ref), returns the degree
distribution of aggregate multiplex degrees.
"""
function degree_distribution(net::AbstractBipartiteNetwork; side::Symbol=:both)
    if side === :both
        return (; rows=_count_degrees(row_degrees(net)),
                cols=_count_degrees(col_degrees(net)))
    elseif side === :rows
        return _count_degrees(row_degrees(net))
    elseif side === :cols
        return _count_degrees(col_degrees(net))
    else
        throw(NetworkDomainError(:side, side, "side must be :both, :rows, or :cols"))
    end
end

"""
    interaction_strengths(net::AbstractBipartiteNetwork; normalize=:none)

Return the interaction strength matrix of `net` under the chosen normalisation:

- `:none`: raw interaction weights (`Matrix{Float64}`).
- `:total`: relative interaction frequencies ``W_{ij} / \\sum_{u,v} W_{uv}``.
- `:row`: row-guild dependence matrix ``d_{ij}^R = W_{ij} / \\sum_v W_{iv}``.
- `:col`: column-guild dependence matrix ``d_{ij}^C = W_{ij} / \\sum_u W_{uj}``.
- `:dependence`: `NamedTuple` `(row_dependence=..., col_dependence=...)` (Bascompte et al. 2006).
"""
function interaction_strengths(net::AbstractBipartiteNetwork; normalize::Symbol=:none)
    W = weight_matrix(net)
    R, C = size(W)
    if normalize === :none
        return W
    elseif normalize === :total
        tot = sum(W)
        return tot > 0.0 ? W ./ tot : zeros(Float64, R, C)
    elseif normalize === :row
        rs = vec(sum(W; dims=2))
        out = zeros(Float64, R, C)
        @inbounds for j in 1:C, i in 1:R
            rs[i] > 0.0 && (out[i, j] = W[i, j] / rs[i])
        end
        return out
    elseif normalize === :col
        cs = vec(sum(W; dims=1))
        out = zeros(Float64, R, C)
        @inbounds for j in 1:C, i in 1:R
            cs[j] > 0.0 && (out[i, j] = W[i, j] / cs[j])
        end
        return out
    elseif normalize === :dependence
        return (; row_dependence=interaction_strengths(net; normalize=:row),
                col_dependence=interaction_strengths(net; normalize=:col))
    else
        throw(NetworkDomainError(:normalize, normalize,
                                 "normalize must be :none, :total, :row, :col, or :dependence"))
    end
end

"""
    projection(net::AbstractBipartiteNetwork; mode=:rows, method=:binary)

Construct a one-mode unipartite projection onto the row guild (`mode=:rows`) or column
guild (`mode=:cols`).

Supported `method` options:
- `:binary` (default): 1.0 if species share at least one partner, 0.0 otherwise (zero diagonal).
- `:count`: number of shared partners (zero diagonal).
- `:weighted`: weighted inner product ``W W^\\top`` or ``W^\\top W`` (zero diagonal).
- `:newman`: Newman (2001) hyperbolic weighting ``\\sum_k A_{ik} A_{jk} / (d_k - 1)`` for
  partners of degree ``d_k > 1`` (zero diagonal).
- `:jaccard`: Jaccard partner-set overlap in ``[0, 1]`` (zero diagonal).

Returns `(matrix=P, species=labels, guild=guild_sym, mode=mode, method=method)`.
"""
function projection(net::AbstractBipartiteNetwork; mode::Symbol=:rows,
                    method::Symbol=:binary)
    mode in (:rows, :cols) ||
        throw(NetworkDomainError(:mode, mode, "mode must be :rows or :cols"))
    method in (:binary, :count, :weighted, :newman, :jaccard) ||
        throw(NetworkDomainError(:method, method,
                                 "method must be :binary, :count, :weighted, :newman, or :jaccard"))
    B = incidence_matrix(net)
    W = weight_matrix(net)
    A_bin = mode === :rows ? Matrix{Float64}(B) : Matrix{Float64}(transpose(B))
    A_w = mode === :rows ? W : Matrix{Float64}(transpose(W))
    labels = mode === :rows ? copy(net.row_species) : copy(net.col_species)
    guild = mode === :rows ? net.row_guild : net.col_guild
    n, m = size(A_bin)
    P = zeros(Float64, n, n)
    if method === :binary || method === :count
        P = A_bin * transpose(A_bin)
        @inbounds for i in 1:n
            P[i, i] = 0.0
        end
        if method === :binary
            @inbounds for j in 1:n, i in 1:n
                P[i, j] = P[i, j] > 0.0 ? 1.0 : 0.0
            end
        end
    elseif method === :weighted
        P = A_w * transpose(A_w)
        @inbounds for i in 1:n
            P[i, i] = 0.0
        end
    elseif method === :newman
        partner_deg = vec(sum(A_bin; dims=1))
        @inbounds for k in 1:m
            dk = partner_deg[k]
            dk > 1.0 || continue
            inv_dk = 1.0 / (dk - 1.0)
            for j in 1:n
                A_bin[j, k] > 0.0 || continue
                for i in (j + 1):n
                    if A_bin[i, k] > 0.0
                        P[i, j] += inv_dk
                        P[j, i] += inv_dk
                    end
                end
            end
        end
    elseif method === :jaccard
        shared = A_bin * transpose(A_bin)
        degs = vec(sum(A_bin; dims=2))
        @inbounds for j in 1:n, i in (j + 1):n
            union_sz = degs[i] + degs[j] - shared[i, j]
            val = union_sz > 0.0 ? shared[i, j] / union_sz : 0.0
            P[i, j] = val
            P[j, i] = val
        end
    end
    return (; matrix=P, species=labels, guild, mode, method)
end

"""
    connected_components(net::AbstractBipartiteNetwork) -> Vector{NamedTuple}

Compute the connected components of the bipartite graph underlying `net`, returning a
vector of `(rows=Vector{Int}, cols=Vector{Int})` tuples ordered by decreasing component
size.
"""
function connected_components(net::AbstractBipartiteNetwork)
    B = incidence_matrix(net)
    R, C = size(B)
    visited_r = falses(R)
    visited_c = falses(C)
    comps = NamedTuple{(:rows, :cols),Tuple{Vector{Int},Vector{Int}}}[]
    queue_type = Vector{Bool}()   # true = row, false = col
    queue_idx = Vector{Int}()

    for start_r in 1:R
        visited_r[start_r] && continue
        visited_r[start_r] = true
        empty!(queue_type)
        empty!(queue_idx)
        push!(queue_type, true)
        push!(queue_idx, start_r)
        comp_r = Int[]
        comp_c = Int[]
        head = 1
        while head <= length(queue_idx)
            is_row = queue_type[head]
            idx = queue_idx[head]
            head += 1
            if is_row
                push!(comp_r, idx)
                @inbounds for j in 1:C
                    if B[idx, j] && !visited_c[j]
                        visited_c[j] = true
                        push!(queue_type, false)
                        push!(queue_idx, j)
                    end
                end
            else
                push!(comp_c, idx)
                @inbounds for i in 1:R
                    if B[i, idx] && !visited_r[i]
                        visited_r[i] = true
                        push!(queue_type, true)
                        push!(queue_idx, i)
                    end
                end
            end
        end
        sort!(comp_r)
        sort!(comp_c)
        push!(comps, (; rows=comp_r, cols=comp_c))
    end
    for start_c in 1:C
        visited_c[start_c] && continue
        visited_c[start_c] = true
        push!(comps, (; rows=Int[], cols=[start_c]))
    end
    sort!(comps; by=c -> -(length(c.rows) + length(c.cols)))
    return comps
end

"""
    is_connected(net::AbstractBipartiteNetwork) -> Bool
    is_connected(net::MultilayerEcologicalNetwork) -> Bool

Test whether all species in `net` form a single weakly connected component.
"""
function is_connected(net::AbstractBipartiteNetwork)
    return length(connected_components(net)) == 1
end

function is_connected(net::MultilayerEcologicalNetwork)
    S = n_species(net)
    S <= 1 && return true
    visited = falses(S)
    visited[1] = true
    queue = Int[1]
    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        for lyr in net.layers
            M = lyr.matrix
            @inbounds for v in 1:S
                if !visited[v] && (M[u, v] > 0.0 || M[v, u] > 0.0)
                    visited[v] = true
                    push!(queue, v)
                end
            end
        end
    end
    return all(visited)
end

"""
    prune_isolated(net::BipartiteNetwork) -> BipartiteNetwork
    prune_isolated(net::WeightedBipartiteNetwork) -> WeightedBipartiteNetwork

Remove all row-guild and column-guild species with degree zero, preserving labels, guild
names, and metadata. Throws [`NetworkDomainError`](@ref) if the network has zero links.
"""
function prune_isolated(net::BipartiteNetwork)
    rdeg = row_degrees(net)
    cdeg = col_degrees(net)
    keep_r = findall(>(0), rdeg)
    keep_c = findall(>(0), cdeg)
    (isempty(keep_r) || isempty(keep_c)) &&
        throw(NetworkDomainError(:incidence, 0,
                                 "cannot prune_isolated on an empty (zero-link) network"))
    return BipartiteNetwork(net.incidence[keep_r, keep_c], net.row_species[keep_r],
                            net.col_species[keep_c], net.row_guild, net.col_guild,
                            copy(net.metadata))
end

function prune_isolated(net::WeightedBipartiteNetwork)
    rdeg = row_degrees(net)
    cdeg = col_degrees(net)
    keep_r = findall(>(0), rdeg)
    keep_c = findall(>(0), cdeg)
    (isempty(keep_r) || isempty(keep_c)) &&
        throw(NetworkDomainError(:weights, 0,
                                 "cannot prune_isolated on an empty (zero-link) network"))
    return WeightedBipartiteNetwork(net.weights[keep_r, keep_c], net.row_species[keep_r],
                                    net.col_species[keep_c], net.row_guild, net.col_guild,
                                    copy(net.metadata))
end
