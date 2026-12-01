"""
    BipartiteEcologicalNetworksFoodWebDynamicsExt

Weak-dependency extension bridging `BipartiteEcologicalNetworks.jl` and
`FoodWebDynamics.jl`: extracts trophic layers from `MultilayerEcologicalNetwork` into
`FoodWebDynamics.FoodWeb`, embeds `FoodWeb` / `ObservedWeb` objects into multilayer
ecological networks, and dispatches `FoodWebDynamics.connectance` cleanly onto bipartite
and multilayer networks with zero export clashes.
"""
module BipartiteEcologicalNetworksFoodWebDynamicsExt

using BipartiteEcologicalNetworks: AbstractBipartiteNetwork, InteractionLayer,
                                   MultilayerEcologicalNetwork, NetworkDomainError,
                                   get_layer, multilayer_connectance, network_connectance
using FoodWebDynamics: FoodWebDynamics, FoodWeb, ObservedWeb, richness

function _extract_foodweb(net::MultilayerEcologicalNetwork; layer::Symbol=:trophic)
    lyr = if haskey(net.layer_index, layer)
        get_layer(net, layer)
    else
        # Fallback: locate the first layer with kind === :trophic if caller kept default :trophic
        idx = findfirst(l -> l.kind === :trophic, net.layers)
        idx === nothing &&
            throw(NetworkDomainError(:layer, layer,
                                     "no trophic layer :$layer found in MultilayerEcologicalNetwork"))
        net.layers[idx]
    end
    A = BitMatrix(lyr.matrix .> 0.0)
    return FoodWeb(A)
end

function _embed_foodweb(web::FoodWeb; species=nothing, layer_name::Symbol=:trophic,
                        extra_layers::AbstractVector{InteractionLayer}=InteractionLayer[],
                        interlayer_coupling=nothing,
                        metadata::AbstractDict=Dict{Symbol,Any}())
    S = richness(web)
    sp = species === nothing ? ["sp_$i" for i in 1:S] : String[String(s) for s in species]
    trophic_layer = InteractionLayer(layer_name, Matrix{Float64}(web.A); kind=:trophic,
                                     directed=true,
                                     metadata=Dict{Symbol,Any}(:source => :FoodWebDynamics))
    all_layers = InteractionLayer[trophic_layer]
    append!(all_layers, extra_layers)
    return MultilayerEcologicalNetwork(sp, all_layers; interlayer_coupling, metadata)
end

function _embed_foodweb(obs::ObservedWeb; layer_name::Symbol=:trophic,
                        extra_layers::AbstractVector{InteractionLayer}=InteractionLayer[],
                        interlayer_coupling=nothing,
                        metadata::AbstractDict=Dict{Symbol,Any}())
    meta = Dict{Symbol,Any}(:name => obs.name, :ecosystem => obs.ecosystem,
                            :source => :FoodWebDynamics)
    for (k, v) in pairs(metadata)
        meta[Symbol(k)] = v
    end
    return _embed_foodweb(obs.web; species=obs.taxa, layer_name, extra_layers,
                          interlayer_coupling, metadata=meta)
end

# Zero-clash FoodWebDynamics constructor & connectance dispatch
function FoodWebDynamics.FoodWeb(net::MultilayerEcologicalNetwork; layer::Symbol=:trophic)
    return _extract_foodweb(net; layer)
end

FoodWebDynamics.connectance(net::AbstractBipartiteNetwork) = network_connectance(net)

function FoodWebDynamics.connectance(net::MultilayerEcologicalNetwork;
                                     mode::Symbol=:aggregate)
    return multilayer_connectance(net; mode)
end

end # module BipartiteEcologicalNetworksFoodWebDynamicsExt
