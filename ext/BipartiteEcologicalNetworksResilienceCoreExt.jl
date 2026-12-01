"""
    BipartiteEcologicalNetworksResilienceCoreExt

Weak-dependency extension bridging `BipartiteEcologicalNetworks.jl` and
`ResilienceCore.jl`: extends `ResilienceCore.linearise` to produce `ContinuousJacobian`
operators for `MutualisticModel` and `MultilayerEcologicalNetwork`, computes full
`ResilienceCore` resilience/reactivity/invariability profiles, and provides provenance
ledgers (`derivation_events`, `derivation_ledger`).
"""
module BipartiteEcologicalNetworksResilienceCoreExt

using BipartiteEcologicalNetworks: MultilayerEcologicalNetwork, MultilayerODEParams,
                                   MultilayerScenarioProblem, MultilayerSimulation,
                                   MutualisticModel, MutualisticSimulation,
                                   NullModelZScore, TippingAnalysisResult,
                                   multilayer_jacobian, mutualistic_equilibrium,
                                   mutualistic_jacobian, simulate_multilayer
using ResilienceCore: ResilienceCore, ContinuousJacobian, DerivationEvent, ModelLedger,
                      derivation_events, derivation_ledger, isstable, jacobian_profile,
                      linearise, max_amplification, reactivity, resilience,
                      stochastic_invariability

function ResilienceCore.linearise(model::MutualisticModel,
                                  eq::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                  living_only::Bool=false)
    u_eq = eq === nothing ? mutualistic_equilibrium(model).u : Float64.(eq)
    J = mutualistic_jacobian(model, u_eq)
    if living_only
        active = findall(>(model.extinction_threshold), u_eq)
        if !isempty(active)
            return ContinuousJacobian(J[active, active], u_eq[active])
        end
    end
    return ContinuousJacobian(J, u_eq)
end

function ResilienceCore.linearise(net::MultilayerEcologicalNetwork,
                                  params::MultilayerODEParams,
                                  eq::AbstractVector{<:Real}; living_only::Bool=false,
                                  extinction_threshold::Real=1e-9)
    u_eq = Float64.(eq)
    J = multilayer_jacobian(net, params, u_eq)
    if living_only
        active = findall(>(Float64(extinction_threshold)), u_eq)
        if !isempty(active)
            return ContinuousJacobian(J[active, active], u_eq[active])
        end
    end
    return ContinuousJacobian(J, u_eq)
end

function ResilienceCore.linearise(prob::MultilayerScenarioProblem,
                                  eq::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                  living_only::Bool=true)
    u_eq = if eq === nothing
        simulate_multilayer(prob.network, prob.params; u0=prob.u0, tspan=prob.tspan,
                            extinction_threshold=prob.extinction_threshold).final_state
    else
        Float64.(eq)
    end
    return ResilienceCore.linearise(prob.network, prob.params, u_eq; living_only,
                                    extinction_threshold=prob.extinction_threshold)
end

function _profile_from_op(op::ContinuousJacobian; dt::Real=0.1)
    stable = isstable(op)
    r_inf = resilience(op)
    r0 = reactivity(op)
    amax, tmax = max_amplification(op; dt=Float64(dt))
    inv_val = stable ? stochastic_invariability(op) : NaN
    full_prof = stable ? jacobian_profile(op; dt=Float64(dt)) : nothing
    return (; is_stable=stable, resilience=r_inf, reactivity=r0,
            stochastic_invariability=inv_val, max_amplification=amax, tmax,
            jacobian_profile=full_prof, continuous_jacobian=op)
end

function _network_resilience_profile(model::MutualisticModel;
                                     eq::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                     living_only::Bool=false, dt::Real=0.1)
    op = ResilienceCore.linearise(model, eq; living_only)
    return _profile_from_op(op; dt)
end

function _network_resilience_profile(prob::MultilayerScenarioProblem;
                                     eq::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                     living_only::Bool=true, dt::Real=0.1)
    op = ResilienceCore.linearise(prob, eq; living_only)
    return _profile_from_op(op; dt)
end

function _network_resilience_profile(net::MultilayerEcologicalNetwork,
                                     params::MultilayerODEParams=MultilayerODEParams(net);
                                     eq::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                     living_only::Bool=true, dt::Real=0.1)
    prob = MultilayerScenarioProblem(net, params)
    return _network_resilience_profile(prob; eq, living_only, dt)
end

# Provenance ledgers
function ResilienceCore.derivation_events(sim::MutualisticSimulation;
                                          model_name::Symbol=:mutualistic_simulation)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:mutualistic_ode_model],
                                           witness=Dict{Symbol,Any}(:n_steps =>
                                                                        length(sim.t),
                                                                    :t_end => sim.t[end],
                                                                    :converged =>
                                                                        sim.converged,
                                                                    :max_rhs_norm =>
                                                                        sim.max_rhs_norm),
                                           verification=:checked_runtime,
                                           error_bound=sim.max_rhs_norm,
                                           note="Holling-II mutualistic ODE integration ($(length(sim.t)) steps)")]
end

function ResilienceCore.derivation_events(sim::MultilayerSimulation;
                                          model_name::Symbol=:multilayer_simulation)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:multilayer_ecological_network],
                                           witness=Dict{Symbol,Any}(:n_species =>
                                                                        length(sim.species),
                                                                    :n_steps =>
                                                                        length(sim.t),
                                                                    :converged =>
                                                                        sim.converged,
                                                                    :max_rhs_norm =>
                                                                        sim.max_rhs_norm),
                                           verification=:checked_runtime,
                                           error_bound=sim.max_rhs_norm,
                                           note="Coupled multilayer ODE integration ($(length(sim.species)) species)")]
end

function ResilienceCore.derivation_events(tip::TippingAnalysisResult;
                                          model_name::Symbol=:pollinator_decline_tipping)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:mutualistic_ode_model],
                                           witness=Dict{Symbol,Any}(:n_driver_steps =>
                                                                        length(tip.driver_values),
                                                                    :has_hysteresis =>
                                                                        tip.has_hysteresis,
                                                                    :collapse_threshold =>
                                                                        tip.collapse_threshold,
                                                                    :recovery_threshold =>
                                                                        tip.recovery_threshold,
                                                                    :hysteresis_area =>
                                                                        tip.hysteresis_area),
                                           verification=:checked_runtime,
                                           note="Forward-backward continuation tipping sweep (hysteresis=$(tip.has_hysteresis))")]
end

function ResilienceCore.derivation_events(z::NullModelZScore;
                                          model_name::Symbol=:null_model_zscore)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:bipartite_network],
                                           witness=Dict{Symbol,Any}(:method => z.method,
                                                                    :n_null => z.n_null,
                                                                    :observed => z.observed,
                                                                    :null_mean =>
                                                                        z.null_mean,
                                                                    :z_score => z.z_score),
                                           verification=:checked_runtime,
                                           note="Bipartite null-model z-score (:$(z.method), n_null=$(z.n_null))")]
end

const _LEDGER_RESULT_TYPES = Union{MutualisticSimulation,MultilayerSimulation,
                                   TippingAnalysisResult,NullModelZScore}

function ResilienceCore.derivation_ledger(res::_LEDGER_RESULT_TYPES;
                                          model_name::Symbol=nameof(typeof(res)))
    evs = derivation_events(res; model_name)
    meta = Dict{Symbol,Any}(:result_type => nameof(typeof(res)),
                            :package => :BipartiteEcologicalNetworks)
    return ModelLedger(model_name, evs, meta)
end

end # module BipartiteEcologicalNetworksResilienceCoreExt
