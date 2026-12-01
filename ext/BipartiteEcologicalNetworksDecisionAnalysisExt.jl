"""
    BipartiteEcologicalNetworksDecisionAnalysisExt

Weak-dependency extension bridging `BipartiteEcologicalNetworks.jl` and
`DecisionAnalysis.jl`: provides `NetworkConservationUtility <: EcologicalInterfaces.AbstractUtility`,
`_network_utility`, `_mutualistic_decision_problem`, and `_multilayer_decision_problem`
operating over the `EcologicalInterfaces` verbs (`with_parameters`, `apply_action`,
`simulate`, `outcome`) implemented for `MutualisticModel` and `MultilayerScenarioProblem`.
"""
module BipartiteEcologicalNetworksDecisionAnalysisExt

using BipartiteEcologicalNetworks: MultilayerEcologicalNetwork, MultilayerScenarioProblem,
                                   MutualisticModel, NetworkDomainError
using DecisionAnalysis: DecisionAnalysis, DecisionProblem, SampleBelief, outcomes,
                        payoff_table
using EcologicalInterfaces: AbstractUtility

"""
    NetworkConservationUtility <: EcologicalInterfaces.AbstractUtility

Typed ecological-network utility mapping a simulation outcome `NamedTuple` to a scalar
payoff for `DecisionAnalysis.jl`.

Construct via [`network_utility`](@ref). Supports single-metric objectives
(`:pollinator_biomass`, `:plant_biomass`, `:total_biomass`, `:persistence`,
`:pollinator_persistence`, `:plant_persistence`, `:richness`, `:min_abundance`), weighted
linear combinations (`metric = :weighted` with `weights`), or custom callables
(`metric = :custom` with `fn`).
"""
struct NetworkConservationUtility{F} <: AbstractUtility
    metric::Symbol
    weights::Union{Nothing,Vector{Pair{Symbol,Float64}}}
    fn::F
    scale::Float64
end

function (u::NetworkConservationUtility)(o::NamedTuple)
    if u.metric === :custom
        return u.scale * Float64(u.fn(o))
    elseif u.metric === :weighted
        acc = 0.0
        for (k, w) in u.weights
            haskey(o, k) ||
                throw(NetworkDomainError(:outcome, k,
                                         "outcome tuple missing required metric :$k (available: $(keys(o)))"))
            acc += w * Float64(o[k])
        end
        return u.scale * acc
    else
        haskey(o, u.metric) ||
            throw(NetworkDomainError(:outcome, u.metric,
                                     "outcome tuple missing metric :$(u.metric) (available: $(keys(o)))"))
        return u.scale * Float64(o[u.metric])
    end
end

function Base.show(io::IO, u::NetworkConservationUtility)
    print(io, "NetworkConservationUtility(:", u.metric)
    u.scale == 1.0 || print(io, ", scale=", u.scale)
    print(io, ")")
    return nothing
end

function _network_utility(metric::Symbol=:pollinator_biomass; weights=nothing, fn=nothing,
                          scale::Real=1.0)
    sc = Float64(scale)
    (isfinite(sc) && sc > 0.0) ||
        throw(NetworkDomainError(:scale, scale, "utility scale must be finite and > 0"))
    if metric === :custom
        fn === nothing &&
            throw(ArgumentError("metric = :custom requires keyword argument `fn`"))
        return NetworkConservationUtility(:custom, nothing, fn, sc)
    elseif metric === :weighted
        weights === nothing &&
            throw(ArgumentError("metric = :weighted requires keyword argument `weights`"))
        pairs_vec = Pair{Symbol,Float64}[]
        for (k, v) in pairs(weights)
            fv = Float64(v)
            isfinite(fv) ||
                throw(NetworkDomainError(:weights, v, "weights must be finite"))
            push!(pairs_vec, Symbol(k) => fv)
        end
        isempty(pairs_vec) &&
            throw(ArgumentError("weights must contain at least one metric => weight pair"))
        return NetworkConservationUtility(:weighted, pairs_vec, nothing, sc)
    else
        return NetworkConservationUtility(metric, nothing, nothing, sc)
    end
end

function _normalize_actions(actions)
    if actions isa AbstractVector{<:Pair}
        return [Symbol(first(p)) => last(p) for p in actions]
    elseif actions isa NamedTuple
        return [Symbol(k) => v for (k, v) in pairs(actions)]
    elseif actions isa AbstractDict
        return [Symbol(k) => v for (k, v) in pairs(actions)]
    else
        return [Symbol(a) => a for a in actions]
    end
end

function _build_belief(draws)
    if draws === nothing
        return SampleBelief([(;)])
    elseif draws isa SampleBelief
        return draws
    else
        return SampleBelief(draws)
    end
end

function _mutualistic_decision_problem(model::MutualisticModel, actions; draws=nothing,
                                       utility::AbstractUtility=_network_utility(:pollinator_biomass),
                                       replicates::Integer=1, seed::Integer=1,
                                       baseline=nothing, feasible=nothing)
    act_pairs = _normalize_actions(actions)
    belief = _build_belief(draws)
    tbl = outcomes(model, act_pairs, belief; replicates=Int(replicates), seed=Int(seed),
                   on_error=:throw)
    payoff = payoff_table(tbl, utility)
    base_sym = baseline === nothing ? first(payoff.actions) : Symbol(baseline)
    return DecisionProblem(payoff, SampleBelief(tbl); feasible, baseline=base_sym)
end

function _multilayer_decision_problem(prob_or_net::Union{MultilayerScenarioProblem,
                                                         MultilayerEcologicalNetwork},
                                      actions; draws=nothing,
                                      utility::AbstractUtility=_network_utility(:total_biomass),
                                      replicates::Integer=1, seed::Integer=1,
                                      baseline=nothing, feasible=nothing)
    prob = prob_or_net isa MultilayerScenarioProblem ? prob_or_net :
           MultilayerScenarioProblem(prob_or_net)
    act_pairs = _normalize_actions(actions)
    belief = _build_belief(draws)
    tbl = outcomes(prob, act_pairs, belief; replicates=Int(replicates), seed=Int(seed),
                   on_error=:throw)
    payoff = payoff_table(tbl, utility)
    base_sym = baseline === nothing ? first(payoff.actions) : Symbol(baseline)
    return DecisionProblem(payoff, SampleBelief(tbl); feasible, baseline=base_sym)
end

end # module BipartiteEcologicalNetworksDecisionAnalysisExt
