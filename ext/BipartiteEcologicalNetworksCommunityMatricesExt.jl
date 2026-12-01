"""
    BipartiteEcologicalNetworksCommunityMatricesExt

Weak-dependency extension bridging `BipartiteEcologicalNetworks.jl` and
`CommunityMatrices.jl`: converts linearised mutualistic and multilayer Jacobians into
typed `CommunityMatrices.Jacobian <: CommunityMatrices.InteractionMatrix`, and converts
bipartite/multilayer network topologies into `CommunityMatrices.SignedDigraph <:
CommunityMatrices.InteractionMatrix`.
"""
module BipartiteEcologicalNetworksCommunityMatricesExt

using BipartiteEcologicalNetworks: AbstractBipartiteNetwork, MultilayerEcologicalNetwork,
                                   MultilayerODEParams, MultilayerScenarioProblem,
                                   MutualisticModel, incidence_matrix, multilayer_jacobian,
                                   mutualistic_equilibrium, mutualistic_jacobian, n_cols,
                                   n_rows, n_species, simulate_multilayer
using CommunityMatrices: CommunityMatrices, Jacobian, MatrixMetadata, SignedDigraph

function _default_meta(taxa::Vector{String}, state_vars::String, units::String,
                       derivation::String)
    return MatrixMetadata(; taxa, state_variables=state_vars, units,
                          sign_convention="entry (i, j) is partial d(du_i/dt)/du_j (effect of j on i)",
                          derivation,
                          software="BipartiteEcologicalNetworks.jl + CommunityMatrices.jl")
end

function _to_community_jacobian(model::MutualisticModel,
                                eq::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                meta::Union{Nothing,MatrixMetadata}=nothing)
    u_eq = eq === nothing ? mutualistic_equilibrium(model).u : Float64.(eq)
    J = mutualistic_jacobian(model, u_eq)
    taxa = vcat(model.network.row_species, model.network.col_species)
    m = meta === nothing ?
        _default_meta(taxa, "plant and pollinator abundances [P; A]", "per time",
                      "analytical Jacobian of Holling-II MutualisticModel at equilibrium") :
        meta
    return Jacobian(J, u_eq; meta=m, time=:continuous)
end

function _to_community_jacobian(net::MultilayerEcologicalNetwork,
                                params::MultilayerODEParams,
                                eq::AbstractVector{<:Real};
                                meta::Union{Nothing,MatrixMetadata}=nothing)
    u_eq = Float64.(eq)
    J = multilayer_jacobian(net, params, u_eq)
    m = meta === nothing ?
        _default_meta(copy(net.species), "multilayer species abundances", "per time",
                      "analytical Jacobian of coupled MultilayerEcologicalNetwork ODEs") :
        meta
    return Jacobian(J, u_eq; meta=m, time=:continuous)
end

function _to_community_jacobian(prob::MultilayerScenarioProblem,
                                eq::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                meta::Union{Nothing,MatrixMetadata}=nothing)
    u_eq = if eq === nothing
        simulate_multilayer(prob.network, prob.params; u0=prob.u0, tspan=prob.tspan,
                            extinction_threshold=prob.extinction_threshold).final_state
    else
        Float64.(eq)
    end
    return _to_community_jacobian(prob.network, prob.params, u_eq; meta)
end

function _bipartite_signed_digraph(net::AbstractBipartiteNetwork;
                                   interaction::Symbol=:mutualistic,
                                   meta::Union{Nothing,MatrixMetadata}=nothing)
    R = n_rows(net)
    C = n_cols(net)
    S = R + C
    B = incidence_matrix(net)
    sgn = zeros(Int8, S, S)
    @inbounds for j in 1:C, i in 1:R
        B[i, j] || continue
        if interaction === :mutualistic
            sgn[i, R + j] = Int8(1)
            sgn[R + j, i] = Int8(1)
        elseif interaction === :antagonistic || interaction === :trophic
            # Column guild exploits row guild: (+ effect of row on col, - effect of col on row)
            sgn[i, R + j] = Int8(-1)
            sgn[R + j, i] = Int8(1)
        else
            sgn[i, R + j] = Int8(1)
            sgn[R + j, i] = Int8(1)
        end
    end
    taxa = vcat(net.row_species, net.col_species)
    m = meta === nothing ?
        MatrixMetadata(; taxa, state_variables="bipartite guild abundances",
                       derivation="structural sign pattern of bipartite network (:$interaction)",
                       software="BipartiteEcologicalNetworks.jl + CommunityMatrices.jl") :
        meta
    return SignedDigraph(sgn; meta=m)
end

function _multilayer_signed_digraph(net::MultilayerEcologicalNetwork;
                                    meta::Union{Nothing,MatrixMetadata}=nothing)
    S = n_species(net)
    pos = falses(S, S)
    neg = falses(S, S)
    for lyr in net.layers
        M = lyr.matrix
        kind = lyr.kind
        @inbounds for j in 1:S, i in 1:S
            M[i, j] > 0.0 || continue
            if kind === :trophic
                pos[i, j] = true
                neg[j, i] = true
            elseif kind === :mutualistic || kind === :facilitative
                pos[i, j] = true
            elseif kind === :competitive || kind === :antagonistic
                neg[i, j] = true
            end
        end
    end
    sgn = zeros(Int8, S, S)
    unk = falses(S, S)
    @inbounds for j in 1:S, i in 1:S
        if pos[i, j] && neg[i, j]
            unk[i, j] = true
        elseif pos[i, j]
            sgn[i, j] = Int8(1)
        elseif neg[i, j]
            sgn[i, j] = Int8(-1)
        end
    end
    m = meta === nothing ?
        MatrixMetadata(; taxa=copy(net.species),
                       state_variables="multilayer species community",
                       derivation="aggregated sign pattern across $(length(net.layers)) interaction layers",
                       software="BipartiteEcologicalNetworks.jl + CommunityMatrices.jl") :
        meta
    return SignedDigraph(sgn; unknown=unk, meta=m)
end

function _to_interaction_matrix(model::MutualisticModel,
                                eq::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                meta::Union{Nothing,MatrixMetadata}=nothing)
    return _to_community_jacobian(model, eq; meta)
end

function _to_interaction_matrix(prob::MultilayerScenarioProblem,
                                eq::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                meta::Union{Nothing,MatrixMetadata}=nothing)
    return _to_community_jacobian(prob, eq; meta)
end

function _to_interaction_matrix(net::MultilayerEcologicalNetwork;
                                params::Union{Nothing,MultilayerODEParams}=nothing,
                                eq::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                meta::Union{Nothing,MatrixMetadata}=nothing)
    if params !== nothing && eq !== nothing
        return _to_community_jacobian(net, params, eq; meta)
    end
    return _multilayer_signed_digraph(net; meta)
end

function _to_interaction_matrix(net::AbstractBipartiteNetwork;
                                interaction::Symbol=:mutualistic,
                                meta::Union{Nothing,MatrixMetadata}=nothing)
    return _bipartite_signed_digraph(net; interaction, meta)
end

# Direct CommunityMatrices constructors on BipartiteEcologicalNetworks-owned types
function CommunityMatrices.Jacobian(model::MutualisticModel,
                                    eq::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                    meta::Union{Nothing,MatrixMetadata}=nothing)
    return _to_community_jacobian(model, eq; meta)
end

function CommunityMatrices.Jacobian(prob::MultilayerScenarioProblem,
                                    eq::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                    meta::Union{Nothing,MatrixMetadata}=nothing)
    return _to_community_jacobian(prob, eq; meta)
end

function CommunityMatrices.SignedDigraph(net::AbstractBipartiteNetwork;
                                         interaction::Symbol=:mutualistic,
                                         meta::Union{Nothing,MatrixMetadata}=nothing)
    return _bipartite_signed_digraph(net; interaction, meta)
end

function CommunityMatrices.SignedDigraph(net::MultilayerEcologicalNetwork;
                                         meta::Union{Nothing,MatrixMetadata}=nothing)
    return _multilayer_signed_digraph(net; meta)
end

end # module BipartiteEcologicalNetworksCommunityMatricesExt
