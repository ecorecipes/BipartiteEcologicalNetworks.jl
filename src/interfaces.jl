# EcologicalInterfaces adapter verbs, pluggable AbstractResilienceDefinition dispatches,
# typed conservation actions, weak-dependency extension stubs (zero method overwrites),
# Tables.jl row access, and plain-text Base.show formatting.

# ==============================================================================
# 1. Typed conservation management actions (<: AbstractEcologicalAction)
# ==============================================================================

"""
    PollinatorHabitatRestoration(; alpha_P_boost=0.2, alpha_A_boost=0.25, gamma_scale=1.15)

Conservation intervention (`<: EcologicalInterfaces.AbstractEcologicalAction`) boosting
plant and pollinator intrinsic growth rates and scaling mutualistic interaction benefits
(for example via floral meadow restoration or nesting-habitat enhancement).
"""
struct PollinatorHabitatRestoration <: AbstractEcologicalAction
    alpha_P_boost::Float64
    alpha_A_boost::Float64
    gamma_scale::Float64
    function PollinatorHabitatRestoration(; alpha_P_boost::Real=0.2,
                                          alpha_A_boost::Real=0.25, gamma_scale::Real=1.15)
        ap = Float64(alpha_P_boost)
        aa = Float64(alpha_A_boost)
        gs = Float64(gamma_scale)
        (isfinite(ap) && isfinite(aa) && isfinite(gs) && gs > 0.0) ||
            throw(NetworkDomainError(:gamma_scale, gs,
                                     "habitat restoration boosts must be finite and gamma_scale > 0"))
        return new(ap, aa, gs)
    end
end

"""
    InvasiveSpeciesRemoval(species; removal_fraction=1.0, competition_reduction=0.15)

Conservation intervention (`<: EcologicalInterfaces.AbstractEcologicalAction`) removing or
suppressing target invasive species (specified by species index or species name) and
optionally reducing intraguild competition pressure on native species.
"""
struct InvasiveSpeciesRemoval <: AbstractEcologicalAction
    species::Vector{Union{Int,String}}
    removal_fraction::Float64
    competition_reduction::Float64
    function InvasiveSpeciesRemoval(species; removal_fraction::Real=1.0,
                                    competition_reduction::Real=0.15)
        sp_vec = Union{Int,String}[]
        if species isa Integer || species isa AbstractString
            push!(sp_vec, species isa Integer ? Int(species) : String(species))
        else
            for s in species
                push!(sp_vec, s isa Integer ? Int(s) : String(s))
            end
        end
        isempty(sp_vec) &&
            throw(NetworkDomainError(:species, sp_vec, "must specify at least one species"))
        rf = Float64(removal_fraction)
        cr = Float64(competition_reduction)
        (isfinite(rf) && 0.0 <= rf <= 1.0) ||
            throw(NetworkDomainError(:removal_fraction, removal_fraction,
                                     "removal_fraction must lie in [0, 1]"))
        (isfinite(cr) && 0.0 <= cr <= 1.0) ||
            throw(NetworkDomainError(:competition_reduction, competition_reduction,
                                     "competition_reduction must lie in [0, 1]"))
        return new(sp_vec, rf, cr)
    end
end

"""
    PesticideReduction(; decay_reduction=0.3, handling_scale=0.9)

Conservation intervention (`<: EcologicalInterfaces.AbstractEcologicalAction`) mitigating
pesticide exposure by reducing pollinator background mortality/decay (`alpha_A .+= decay_reduction`)
and improving foraging efficiency (`h_A .*= handling_scale`).
"""
struct PesticideReduction <: AbstractEcologicalAction
    decay_reduction::Float64
    handling_scale::Float64
    function PesticideReduction(; decay_reduction::Real=0.3, handling_scale::Real=0.9)
        dr = Float64(decay_reduction)
        hs = Float64(handling_scale)
        (isfinite(dr) && isfinite(hs) && hs > 0.0) ||
            throw(NetworkDomainError(:handling_scale, handling_scale,
                                     "decay_reduction must be finite and handling_scale > 0"))
        return new(dr, hs)
    end
end

"""
    NetworkManagementAction(name::Symbol, fn)

Custom management intervention (`<: EcologicalInterfaces.AbstractEcologicalAction`) applying
pure transformation `fn(model)` to a [`MutualisticModel`](@ref) or
[`MultilayerScenarioProblem`](@ref).
"""
struct NetworkManagementAction{F} <: AbstractEcologicalAction
    name::Symbol
    fn::F
end

# ==============================================================================
# 2. MultilayerScenarioProblem wrapper for EcologicalInterfaces verbs
# ==============================================================================

"""
    MultilayerScenarioProblem(network, params=MultilayerODEParams(network);
                              u0=ones(n_species(network)), tspan=(0.0, 200.0),
                              extinction_threshold=1e-9, metadata=Dict{Symbol,Any}())

Immutable scenario wrapper pairing a [`MultilayerEcologicalNetwork`](@ref) with its
[`MultilayerODEParams`](@ref), initial abundances `u0`, and integration horizon `tspan`,
implementing all `EcologicalInterfaces` verbs (`with_parameters`, `apply_action`,
`simulate`, `outcome`, `evaluate_resilience`).
"""
struct MultilayerScenarioProblem
    network::MultilayerEcologicalNetwork
    params::MultilayerODEParams
    u0::Vector{Float64}
    tspan::Tuple{Float64,Float64}
    extinction_threshold::Float64
    metadata::Dict{Symbol,Any}
    function MultilayerScenarioProblem(network::MultilayerEcologicalNetwork,
                                       params::MultilayerODEParams=MultilayerODEParams(network);
                                       u0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                       tspan::Tuple{Real,Real}=(0.0, 200.0),
                                       extinction_threshold::Real=1e-9,
                                       metadata::AbstractDict=Dict{Symbol,Any}())
        S = n_species(network)
        length(params.r) == S ||
            throw(MutualismDynamicsError(:multilayer,
                                         "params length $(length(params.r)) != $S species"))
        u_init = u0 === nothing ? ones(Float64, S) : Float64.(u0)
        length(u_init) == S ||
            throw(MutualismDynamicsError(:multilayer, "u0 must have length $S"))
        all(x -> isfinite(x) && x >= 0.0, u_init) ||
            throw(MutualismDynamicsError(:multilayer, "u0 entries must be finite and >= 0"))
        t0, tf = Float64(tspan[1]), Float64(tspan[2])
        (isfinite(t0) && isfinite(tf) && tf >= t0) ||
            throw(MutualismDynamicsError(:multilayer, "tspan must satisfy t0 <= tf"))
        thr = Float64(extinction_threshold)
        (isfinite(thr) && thr >= 0.0) ||
            throw(MutualismDynamicsError(:multilayer, "extinction_threshold must be >= 0"))
        return new(network, params, u_init, (t0, tf), thr, _copy_metadata(metadata))
    end
end

# ==============================================================================
# 3. EcologicalInterfaces adapter verbs: with_parameters, apply_action, simulate, outcome
# ==============================================================================

function _update_mutualistic_params(p::MutualisticODEParams, θ::NamedTuple)
    R = length(p.alpha_P)
    C = length(p.alpha_A)
    aP = copy(p.alpha_P)
    aA = copy(p.alpha_A)
    bP = copy(p.beta_P)
    bA = copy(p.beta_A)
    gP = copy(p.gamma_P)
    gA = copy(p.gamma_A)
    hP = copy(p.h_P)
    hA = copy(p.h_A)

    for (k, v) in pairs(θ)
        if k === :alpha_P
            aP = _expand_guild_vec(v, R, :alpha_P)
        elseif k === :alpha_A
            aA = _expand_guild_vec(v, C, :alpha_A)
        elseif k === :alpha_P_shift
            aP .+= Float64(v)
        elseif k === :alpha_A_shift
            aA .+= Float64(v)
        elseif k === :pollinator_decay || k === :decay
            aA .-= Float64(v)
        elseif k === :beta_P
            bP = Matrix{Float64}(v)
        elseif k === :beta_A
            bA = Matrix{Float64}(v)
        elseif k === :gamma_P
            gP = Matrix{Float64}(v)
        elseif k === :gamma_A
            gA = Matrix{Float64}(v)
        elseif k === :gamma_scale
            gs = Float64(v)
            gP .*= gs
            gA .*= gs
        elseif k === :h
            hP = _expand_guild_vec(v, R, :h_P)
            hA = _expand_guild_vec(v, C, :h_A)
        elseif k === :h_P
            hP = _expand_guild_vec(v, R, :h_P)
        elseif k === :h_A
            hA = _expand_guild_vec(v, C, :h_A)
        elseif k === :u0 || k === :tspan
            continue
        else
            throw(NetworkDomainError(:parameter, k,
                                     "unknown MutualisticModel parameter :$k"))
        end
    end
    return MutualisticODEParams(aP, aA, bP, bA, gP, gA, hP, hA)
end

EcologicalInterfaces.with_parameters(m::MutualisticModel, ::Nothing) = m

function EcologicalInterfaces.with_parameters(m::MutualisticModel, θ::NamedTuple)
    isempty(θ) && return m
    p_new = _update_mutualistic_params(m.params, θ)
    u0_new = haskey(θ, :u0) ? Float64.(θ.u0) : copy(m.u0)
    ts_new = haskey(θ, :tspan) ? (Float64(θ.tspan[1]), Float64(θ.tspan[2])) : m.tspan
    return MutualisticModel(m.network, p_new; u0=u0_new, tspan=ts_new,
                            extinction_threshold=m.extinction_threshold,
                            metadata=m.metadata)
end

EcologicalInterfaces.apply_action(m::MutualisticModel, ::Nothing) = m
EcologicalInterfaces.apply_action(m::MutualisticModel, ::NoIntervention) = m

function EcologicalInterfaces.apply_action(m::MutualisticModel,
                                           act::PollinatorHabitatRestoration)
    p = m.params
    p_new = MutualisticODEParams(p.alpha_P .+ act.alpha_P_boost,
                                 p.alpha_A .+ act.alpha_A_boost, copy(p.beta_P),
                                 copy(p.beta_A), p.gamma_P .* act.gamma_scale,
                                 p.gamma_A .* act.gamma_scale, copy(p.h_P), copy(p.h_A))
    return MutualisticModel(m.network, p_new; u0=copy(m.u0), tspan=m.tspan,
                            extinction_threshold=m.extinction_threshold,
                            metadata=m.metadata)
end

function EcologicalInterfaces.apply_action(m::MutualisticModel, act::PesticideReduction)
    p = m.params
    p_new = MutualisticODEParams(copy(p.alpha_P), p.alpha_A .+ act.decay_reduction,
                                 copy(p.beta_P), copy(p.beta_A), copy(p.gamma_P),
                                 copy(p.gamma_A), copy(p.h_P),
                                 p.h_A .* act.handling_scale)
    return MutualisticModel(m.network, p_new; u0=copy(m.u0), tspan=m.tspan,
                            extinction_threshold=m.extinction_threshold,
                            metadata=m.metadata)
end

function EcologicalInterfaces.apply_action(m::MutualisticModel, act::InvasiveSpeciesRemoval)
    all_labels = vcat(m.network.row_species, m.network.col_species)
    idxs = _resolve_species_indices(all_labels, act.species)
    R = length(m.params.alpha_P)
    C = length(m.params.alpha_A)
    u0_new = copy(m.u0)
    bP = copy(m.params.beta_P)
    bA = copy(m.params.beta_A)
    # Reduce off-diagonal interspecific competition after invasive removal
    scale_comp = 1.0 - act.competition_reduction
    for idx in idxs
        u0_new[idx] *= (1.0 - act.removal_fraction)
        if idx <= R
            @inbounds for i in 1:R
                i != idx && (bP[i, idx] *= scale_comp)
            end
        else
            j = idx - R
            @inbounds for l in 1:C
                l != j && (bA[l, j] *= scale_comp)
            end
        end
    end
    p_new = MutualisticODEParams(copy(m.params.alpha_P), copy(m.params.alpha_A), bP, bA,
                                 copy(m.params.gamma_P), copy(m.params.gamma_A),
                                 copy(m.params.h_P), copy(m.params.h_A))
    return MutualisticModel(m.network, p_new; u0=u0_new, tspan=m.tspan,
                            extinction_threshold=m.extinction_threshold,
                            metadata=m.metadata)
end

function EcologicalInterfaces.apply_action(m::MutualisticModel,
                                           act::BehaviouralRewiring)
    return rewire_mutualistic_model(m, act)
end

function EcologicalInterfaces.apply_action(m::MutualisticModel,
                                           act::NetworkManagementAction)
    return act.fn(m)
end

function EcologicalInterfaces.apply_action(m::MutualisticModel, action::NamedTuple)
    return EcologicalInterfaces.with_parameters(m, action)
end

EcologicalInterfaces.apply_action(m::MutualisticModel, action::Function) = action(m)

function EcologicalInterfaces.simulate(m::MutualisticModel; rng=nothing, kwargs...)
    return simulate_mutualism(m; kwargs...)
end

function EcologicalInterfaces.outcome(m::MutualisticModel, sim::MutualisticSimulation)
    R = length(m.params.alpha_P)
    C = length(m.params.alpha_A)
    thr = max(m.extinction_threshold, 1e-6)
    u = sim.final_state
    p_bio = sum(@view u[1:R])
    a_bio = sum(@view u[(R + 1):(R + C)])
    p_alive = count(>(thr), @view u[1:R])
    a_alive = count(>(thr), @view u[(R + 1):(R + C)])
    n_alive = p_alive + a_alive
    min_ab = n_alive > 0 ? minimum(x for x in u if x > thr) : 0.0
    return (; total_biomass=p_bio + a_bio, plant_biomass=p_bio, pollinator_biomass=a_bio,
            richness=Float64(n_alive), persistence=n_alive / (R + C),
            plant_persistence=p_alive / R, pollinator_persistence=a_alive / C,
            min_abundance=min_ab)
end

function EcologicalInterfaces.outcome(sim::MutualisticSimulation)
    R = size(sim.plants, 1)
    C = size(sim.animals, 1)
    thr = 1e-6
    u = sim.final_state
    p_bio = sum(@view u[1:R])
    a_bio = sum(@view u[(R + 1):(R + C)])
    p_alive = count(>(thr), @view u[1:R])
    a_alive = count(>(thr), @view u[(R + 1):(R + C)])
    n_alive = p_alive + a_alive
    min_ab = n_alive > 0 ? minimum(x for x in u if x > thr) : 0.0
    return (; total_biomass=p_bio + a_bio, plant_biomass=p_bio, pollinator_biomass=a_bio,
            richness=Float64(n_alive), persistence=n_alive / (R + C),
            plant_persistence=p_alive / R, pollinator_persistence=a_alive / C,
            min_abundance=min_ab)
end

function _resolve_mutualistic_species_idx(sim::MutualisticSimulation, idx::Integer)
    S = size(sim.u, 1)
    k = Int(idx)
    (1 <= k <= S) || throw(BoundsError(1:S, k))
    return k
end

function _resolve_mutualistic_species_idx(sim::MutualisticSimulation, name::AbstractString)
    R = length(sim.row_species)
    k_r = findfirst(==(name), sim.row_species)
    k_r !== nothing && return k_r
    k_c = findfirst(==(name), sim.col_species)
    k_c !== nothing && return R + k_c
    return throw(NetworkDomainError(:species, name,
                                    "species \"$name\" not found in simulation labels"))
end

function _resolve_mutualistic_species_idx(sim::MutualisticSimulation, name::Symbol)
    return _resolve_mutualistic_species_idx(sim, String(name))
end

function _resolve_mutualistic_species_idx(sim::MutualisticSimulation,
                                          sel::Tuple{Symbol,Integer})
    guild, idx_raw = sel
    idx = Int(idx_raw)
    R = length(sim.row_species)
    C = length(sim.col_species)
    if guild === :plants || guild === :plant || guild === :rows || guild === :row
        (1 <= idx <= R) || throw(BoundsError(sim.row_species, idx))
        return idx
    elseif guild === :animals || guild === :animal || guild === :pollinators ||
           guild === :pollinator || guild === :cols || guild === :col
        (1 <= idx <= C) || throw(BoundsError(sim.col_species, idx))
        return R + idx
    end
    return throw(NetworkDomainError(:guild, guild,
                                    "guild must be :plants/:rows or :animals/:pollinators/:cols"))
end

function EcologicalInterfaces.species_trajectory(sim::MutualisticSimulation,
                                                 species::Union{Integer,Symbol,
                                                                AbstractString,
                                                                Tuple{Symbol,Integer}})
    idx = _resolve_mutualistic_species_idx(sim, species)
    return Vector{Float64}(sim.u[idx, :])
end

function EcologicalInterfaces.final_abundance(sim::MutualisticSimulation,
                                              species::Union{Integer,Symbol,
                                                             AbstractString,
                                                             Tuple{Symbol,Integer}})
    idx = _resolve_mutualistic_species_idx(sim, species)
    return sim.final_state[idx]
end

function EcologicalInterfaces.final_abundance(sim::MutualisticSimulation)
    R = length(sim.row_species)
    C = length(sim.col_species)
    out = Dict{Symbol,Float64}()
    sizehint!(out, R + C)
    for i in 1:R
        out[Symbol(sim.row_species[i])] = sim.final_state[i]
    end
    for j in 1:C
        out[Symbol(sim.col_species[j])] = sim.final_state[R + j]
    end
    return out
end

# --- MultilayerScenarioProblem & MultilayerEcologicalNetwork verbs ---

function _update_multilayer_params(p::MultilayerODEParams, θ::NamedTuple)
    S = length(p.r)
    rv = copy(p.r)
    dv = copy(p.self_regulation)
    te = p.trophic_efficiency
    th = p.trophic_handling
    mh = p.mutualism_handling
    fh = p.facilitation_handling
    lw = copy(p.layer_weights)

    for (k, v) in pairs(θ)
        if k === :r
            rv = _expand_guild_vec(v, S, :r)
        elseif k === :r_shift
            rv .+= Float64(v)
        elseif k === :self_regulation
            dv = _expand_guild_vec(v, S, :self_regulation)
        elseif k === :trophic_efficiency
            te = Float64(v)
        elseif k === :trophic_handling
            th = Float64(v)
        elseif k === :mutualism_handling
            mh = Float64(v)
        elseif k === :facilitation_handling
            fh = Float64(v)
        elseif k === :layer_weights
            for (lk, lv) in pairs(v)
                lw[Symbol(lk)] = Float64(lv)
            end
        elseif k === :u0 || k === :tspan
            continue
        else
            throw(NetworkDomainError(:parameter, k,
                                     "unknown MultilayerScenarioProblem parameter :$k"))
        end
    end
    return MultilayerODEParams(rv, dv; trophic_efficiency=te, trophic_handling=th,
                               mutualism_handling=mh, facilitation_handling=fh,
                               layer_weights=lw)
end

EcologicalInterfaces.with_parameters(prob::MultilayerScenarioProblem, ::Nothing) = prob

function EcologicalInterfaces.with_parameters(prob::MultilayerScenarioProblem,
                                              θ::NamedTuple)
    isempty(θ) && return prob
    p_new = _update_multilayer_params(prob.params, θ)
    u0_new = haskey(θ, :u0) ? Float64.(θ.u0) : copy(prob.u0)
    ts_new = haskey(θ, :tspan) ? (Float64(θ.tspan[1]), Float64(θ.tspan[2])) : prob.tspan
    return MultilayerScenarioProblem(prob.network, p_new; u0=u0_new, tspan=ts_new,
                                     extinction_threshold=prob.extinction_threshold,
                                     metadata=prob.metadata)
end

function EcologicalInterfaces.with_parameters(net::MultilayerEcologicalNetwork,
                                              θ::NamedTuple)
    return EcologicalInterfaces.with_parameters(MultilayerScenarioProblem(net), θ)
end

EcologicalInterfaces.apply_action(prob::MultilayerScenarioProblem, ::Nothing) = prob
EcologicalInterfaces.apply_action(prob::MultilayerScenarioProblem, ::NoIntervention) = prob

function EcologicalInterfaces.apply_action(prob::MultilayerScenarioProblem,
                                           act::PollinatorHabitatRestoration)
    p = prob.params
    lw = copy(p.layer_weights)
    for lyr in prob.network.layers
        if lyr.kind === :mutualistic || lyr.kind === :facilitative
            lw[lyr.name] = get(lw, lyr.name, 1.0) * act.gamma_scale
        end
    end
    boost = 0.5 * (act.alpha_P_boost + act.alpha_A_boost)
    p_new = MultilayerODEParams(p.r .+ boost, copy(p.self_regulation);
                                trophic_efficiency=p.trophic_efficiency,
                                trophic_handling=p.trophic_handling,
                                mutualism_handling=p.mutualism_handling,
                                facilitation_handling=p.facilitation_handling,
                                layer_weights=lw)
    return MultilayerScenarioProblem(prob.network, p_new; u0=copy(prob.u0),
                                     tspan=prob.tspan,
                                     extinction_threshold=prob.extinction_threshold,
                                     metadata=prob.metadata)
end

function EcologicalInterfaces.apply_action(prob::MultilayerScenarioProblem,
                                           act::PesticideReduction)
    p = prob.params
    p_new = MultilayerODEParams(p.r .+ act.decay_reduction, copy(p.self_regulation);
                                trophic_efficiency=p.trophic_efficiency,
                                trophic_handling=p.trophic_handling,
                                mutualism_handling=p.mutualism_handling *
                                                   act.handling_scale,
                                facilitation_handling=p.facilitation_handling,
                                layer_weights=copy(p.layer_weights))
    return MultilayerScenarioProblem(prob.network, p_new; u0=copy(prob.u0),
                                     tspan=prob.tspan,
                                     extinction_threshold=prob.extinction_threshold,
                                     metadata=prob.metadata)
end

function EcologicalInterfaces.apply_action(prob::MultilayerScenarioProblem,
                                           act::InvasiveSpeciesRemoval)
    idxs = _resolve_species_indices(prob.network.species, act.species)
    u0_new = copy(prob.u0)
    for idx in idxs
        u0_new[idx] *= (1.0 - act.removal_fraction)
    end
    lw = copy(prob.params.layer_weights)
    for lyr in prob.network.layers
        if lyr.kind === :competitive
            lw[lyr.name] = get(lw, lyr.name, 1.0) * (1.0 - act.competition_reduction)
        end
    end
    p = prob.params
    p_new = MultilayerODEParams(copy(p.r), copy(p.self_regulation);
                                trophic_efficiency=p.trophic_efficiency,
                                trophic_handling=p.trophic_handling,
                                mutualism_handling=p.mutualism_handling,
                                facilitation_handling=p.facilitation_handling,
                                layer_weights=lw)
    return MultilayerScenarioProblem(prob.network, p_new; u0=u0_new, tspan=prob.tspan,
                                     extinction_threshold=prob.extinction_threshold,
                                     metadata=prob.metadata)
end

function EcologicalInterfaces.apply_action(prob::MultilayerScenarioProblem,
                                           act::NetworkManagementAction)
    return act.fn(prob)
end

function EcologicalInterfaces.apply_action(prob::MultilayerScenarioProblem,
                                           action::NamedTuple)
    return EcologicalInterfaces.with_parameters(prob, action)
end

function EcologicalInterfaces.apply_action(prob::MultilayerScenarioProblem,
                                           action::Function)
    return action(prob)
end

function EcologicalInterfaces.apply_action(net::MultilayerEcologicalNetwork, ::Nothing)
    return MultilayerScenarioProblem(net)
end
function EcologicalInterfaces.apply_action(net::MultilayerEcologicalNetwork,
                                           ::NoIntervention)
    return MultilayerScenarioProblem(net)
end

function EcologicalInterfaces.apply_action(net::MultilayerEcologicalNetwork, action)
    return EcologicalInterfaces.apply_action(MultilayerScenarioProblem(net), action)
end

function EcologicalInterfaces.simulate(prob::MultilayerScenarioProblem; rng=nothing,
                                       kwargs...)
    return simulate_multilayer(prob.network, prob.params; u0=prob.u0, tspan=prob.tspan,
                               extinction_threshold=prob.extinction_threshold, kwargs...)
end

function EcologicalInterfaces.simulate(net::MultilayerEcologicalNetwork; rng=nothing,
                                       kwargs...)
    return simulate_multilayer(net; kwargs...)
end

function EcologicalInterfaces.outcome(prob::MultilayerScenarioProblem,
                                      sim::MultilayerSimulation)
    S = n_species(prob.network)
    thr = max(prob.extinction_threshold, 1e-6)
    u = sim.final_state
    tot = sum(u)
    n_alive = count(>(thr), u)
    min_ab = n_alive > 0 ? minimum(x for x in u if x > thr) : 0.0
    return (; total_biomass=tot, richness=Float64(n_alive), persistence=n_alive / S,
            min_abundance=min_ab)
end

function EcologicalInterfaces.outcome(net::MultilayerEcologicalNetwork,
                                      sim::MultilayerSimulation)
    return EcologicalInterfaces.outcome(MultilayerScenarioProblem(net), sim)
end

function EcologicalInterfaces.outcome(sim::MultilayerSimulation)
    S = length(sim.final_state)
    thr = 1e-6
    u = sim.final_state
    tot = sum(u)
    n_alive = count(>(thr), u)
    min_ab = n_alive > 0 ? minimum(x for x in u if x > thr) : 0.0
    return (; total_biomass=tot, richness=Float64(n_alive), persistence=n_alive / S,
            min_abundance=min_ab)
end

# ==============================================================================
# 4. EcologicalInterfaces.evaluate_resilience (pluggable resilience definitions)
# ==============================================================================

function _integrated_recovery_debt(ts::Vector{Float64}, us::Matrix{Float64},
                                   baseline_biomass::Float64, horizon::Float64,
                                   normalized::Bool)
    T = length(ts)
    raw = 0.0
    @inbounds for k in 1:(T - 1)
        b1 = sum(@view us[:, k])
        b2 = sum(@view us[:, k + 1])
        d1 = max(0.0, baseline_biomass - b1)
        d2 = max(0.0, baseline_biomass - b2)
        raw += 0.5 * (d1 + d2) * (ts[k + 1] - ts[k])
    end
    val = normalized ?
          (baseline_biomass > 0.0 && horizon > 0.0 ?
           raw / (baseline_biomass * horizon) : NaN) : raw
    return val, raw
end

function _multilayer_equilibrium_state(net::MultilayerEcologicalNetwork,
                                       params::MultilayerODEParams, u0::Vector{Float64},
                                       tspan::Tuple{Float64,Float64}, thr::Float64)
    sim = simulate_multilayer(net, params; u0, tspan, extinction_threshold=thr)
    return sim.final_state
end

function _matrix_structural_feasibility(M::Matrix{Float64}, r::Vector{Float64},
                                        n_samples::Int, rng::AbstractRNG)
    S = size(M, 1)
    V = -M
    V_hat = similar(V)
    @inbounds for j in 1:S
        nj = norm(@view V[:, j])
        if nj <= 1e-15
            return (; Omega=0.0, omega=0.0, log_Omega=-Inf, angle_to_centroid=NaN,
                    is_dynamically_stable=false)
        end
        for i in 1:S
            V_hat[i, j] = V[i, j] / nj
        end
    end
    c_raw = vec(sum(V_hat; dims=2))
    cnorm = norm(c_raw)
    centroid = cnorm > 0.0 ? c_raw ./ cnorm : zeros(S)
    rnorm = norm(r)
    angle = (rnorm > 0.0 && cnorm > 0.0) ?
            acos(clamp(dot(r ./ rnorm, centroid), -1.0, 1.0)) : NaN
    dyn_stable = all(ev -> real(ev) < -1e-9, eigvals(M))

    G = Symmetric(transpose(V_hat) * V_hat)
    chol_G = cholesky(G; check=false)
    if !issuccess(chol_G)
        return (; Omega=0.0, omega=0.0, log_Omega=-Inf, angle_to_centroid=angle,
                is_dynamically_stable=dyn_stable)
    end
    log_Omega = if S == 1
        log(0.5)
    elseif S == 2
        rho = clamp(dot(@view(V_hat[:, 1]), @view(V_hat[:, 2])), -1.0, 1.0)
        log(max(acos(rho) / (2.0 * pi), 1e-300))
    else
        Sigma = Symmetric(inv(chol_G))
        chol_S = cholesky(Sigma; check=false)
        issuccess(chol_S) ?
        _genz_log_orthant(LowerTriangular(Matrix{Float64}(chol_S.L)), n_samples, rng) : -Inf
    end
    Omega = isfinite(log_Omega) ? exp(log_Omega) : 0.0
    omega = isfinite(log_Omega) ? exp(log_Omega / S) : 0.0
    return (; Omega, omega, log_Omega, angle_to_centroid=angle,
            is_dynamically_stable=dyn_stable)
end

# --- MutualisticModel resilience definitions ---

function EcologicalInterfaces.evaluate_resilience(def::StructuralStabilityResilience,
                                                  model::MutualisticModel;
                                                  u_ref::Union{Nothing,
                                                               AbstractVector{<:Real}}=nothing,
                                                  n_samples::Integer=4000,
                                                  rng::AbstractRNG=Xoshiro(1))
    fd = mutualistic_feasibility_domain(model; u_ref, n_samples, rng)
    return ResilienceEstimate(fd.omega, def, :structural_feasibility;
                              metadata=(; Omega=fd.Omega, log_Omega=fd.log_Omega,
                                        angle_to_centroid=fd.angle_to_centroid,
                                        is_feasible_linear=fd.is_feasible_linear,
                                        is_dynamically_stable=fd.is_dynamically_stable))
end

function EcologicalInterfaces.evaluate_resilience(def::AsymptoticResilience,
                                                  model::MutualisticModel;
                                                  eq::Union{Nothing,
                                                            AbstractVector{<:Real}}=nothing,
                                                  living_only::Bool=false)
    u_eq = eq === nothing ? mutualistic_equilibrium(model).u : Float64.(eq)
    J = mutualistic_jacobian(model, u_eq)
    J_eval = if living_only
        active = findall(>(model.extinction_threshold), u_eq)
        isempty(active) ? J : J[active, active]
    else
        J
    end
    max_re = maximum(real, eigvals(J_eval))
    ret_rate = -max_re
    return ResilienceEstimate(ret_rate, def, :asymptotic_return_rate;
                              metadata=(; max_real_eigval=max_re,
                                        is_stable=(ret_rate > 0.0), equilibrium=u_eq))
end

function EcologicalInterfaces.evaluate_resilience(def::TransientReactivity,
                                                  model::MutualisticModel;
                                                  eq::Union{Nothing,
                                                            AbstractVector{<:Real}}=nothing,
                                                  living_only::Bool=false)
    u_eq = eq === nothing ? mutualistic_equilibrium(model).u : Float64.(eq)
    J = mutualistic_jacobian(model, u_eq)
    J_eval = if living_only
        active = findall(>(model.extinction_threshold), u_eq)
        isempty(active) ? J : J[active, active]
    else
        J
    end
    H = Symmetric(0.5 .* (J_eval .+ transpose(J_eval)))
    r0 = maximum(eigvals(H))
    return ResilienceEstimate(r0, def, :transient_reactivity;
                              metadata=(; is_reactive=(r0 > 0.0), equilibrium=u_eq))
end

function EcologicalInterfaces.evaluate_resilience(def::RecoveryDebtResilience,
                                                  model::MutualisticModel;
                                                  eq::Union{Nothing,
                                                            AbstractVector{<:Real}}=nothing,
                                                  pulse_fraction::Real=0.5,
                                                  u_perturbed::Union{Nothing,
                                                                     AbstractVector{<:Real}}=nothing,
                                                  horizon::Union{Nothing,Real}=nothing)
    pf = Float64(pulse_fraction)
    (0.0 <= pf < 1.0) ||
        throw(NetworkDomainError(:pulse_fraction, pulse_fraction,
                                 "pulse_fraction must lie in [0, 1)"))
    u_eq = eq === nothing ? mutualistic_equilibrium(model).u : Float64.(eq)
    B_star = sum(u_eq)
    H = Float64(something(def.horizon, horizon, 50.0))
    u_start = u_perturbed === nothing ? (1.0 - pf) .* u_eq : Float64.(u_perturbed)
    sim = simulate_mutualism(model; u0=u_start, tspan=(0.0, H))
    val, raw = _integrated_recovery_debt(sim.t, sim.u, B_star, H, def.normalized)
    return ResilienceEstimate(val, def, :recovery_debt; horizon=H, counterfactual=B_star,
                              metadata=(; raw_debt=raw, normalized=def.normalized,
                                        baseline_biomass=B_star,
                                        final_biomass=sum(sim.final_state),
                                        pulse_fraction=pf))
end

# --- MultilayerScenarioProblem & MultilayerEcologicalNetwork resilience definitions ---

function EcologicalInterfaces.evaluate_resilience(def::StructuralStabilityResilience,
                                                  prob::MultilayerScenarioProblem;
                                                  u_ref::Union{Nothing,
                                                               AbstractVector{<:Real}}=nothing,
                                                  n_samples::Integer=4000,
                                                  rng::AbstractRNG=Xoshiro(1))
    u_eq = u_ref === nothing ?
           _multilayer_equilibrium_state(prob.network, prob.params, prob.u0, prob.tspan,
                                         prob.extinction_threshold) : Float64.(u_ref)
    J = multilayer_jacobian(prob.network, prob.params, u_eq)
    # Effective per-capita interaction matrix on active species (or full J if none active)
    active = findall(>(max(prob.extinction_threshold, 1e-6)), u_eq)
    M_eff, r_eff = if !isempty(active)
        S_a = length(active)
        Ma = Matrix{Float64}(undef, S_a, S_a)
        @inbounds for j in 1:S_a, i in 1:S_a
            Ma[i, j] = J[active[i], active[j]] / u_eq[active[i]]
        end
        (Ma, prob.params.r[active])
    else
        (J, prob.params.r)
    end
    fd = _matrix_structural_feasibility(M_eff, r_eff, Int(n_samples), rng)
    return ResilienceEstimate(fd.omega, def, :structural_feasibility;
                              metadata=(; Omega=fd.Omega, log_Omega=fd.log_Omega,
                                        angle_to_centroid=fd.angle_to_centroid,
                                        is_dynamically_stable=fd.is_dynamically_stable,
                                        n_active=length(active)))
end

function EcologicalInterfaces.evaluate_resilience(def::AsymptoticResilience,
                                                  prob::MultilayerScenarioProblem;
                                                  eq::Union{Nothing,
                                                            AbstractVector{<:Real}}=nothing,
                                                  living_only::Bool=true)
    u_eq = eq === nothing ?
           _multilayer_equilibrium_state(prob.network, prob.params, prob.u0, prob.tspan,
                                         prob.extinction_threshold) : Float64.(eq)
    J = multilayer_jacobian(prob.network, prob.params, u_eq)
    J_eval = if living_only
        active = findall(>(prob.extinction_threshold), u_eq)
        isempty(active) ? J : J[active, active]
    else
        J
    end
    max_re = maximum(real, eigvals(J_eval))
    ret_rate = -max_re
    return ResilienceEstimate(ret_rate, def, :asymptotic_return_rate;
                              metadata=(; max_real_eigval=max_re,
                                        is_stable=(ret_rate > 0.0), equilibrium=u_eq))
end

function EcologicalInterfaces.evaluate_resilience(def::TransientReactivity,
                                                  prob::MultilayerScenarioProblem;
                                                  eq::Union{Nothing,
                                                            AbstractVector{<:Real}}=nothing,
                                                  living_only::Bool=true)
    u_eq = eq === nothing ?
           _multilayer_equilibrium_state(prob.network, prob.params, prob.u0, prob.tspan,
                                         prob.extinction_threshold) : Float64.(eq)
    J = multilayer_jacobian(prob.network, prob.params, u_eq)
    J_eval = if living_only
        active = findall(>(prob.extinction_threshold), u_eq)
        isempty(active) ? J : J[active, active]
    else
        J
    end
    H = Symmetric(0.5 .* (J_eval .+ transpose(J_eval)))
    r0 = maximum(eigvals(H))
    return ResilienceEstimate(r0, def, :transient_reactivity;
                              metadata=(; is_reactive=(r0 > 0.0), equilibrium=u_eq))
end

function EcologicalInterfaces.evaluate_resilience(def::RecoveryDebtResilience,
                                                  prob::MultilayerScenarioProblem;
                                                  eq::Union{Nothing,
                                                            AbstractVector{<:Real}}=nothing,
                                                  pulse_fraction::Real=0.5,
                                                  u_perturbed::Union{Nothing,
                                                                     AbstractVector{<:Real}}=nothing,
                                                  horizon::Union{Nothing,Real}=nothing)
    pf = Float64(pulse_fraction)
    (0.0 <= pf < 1.0) ||
        throw(NetworkDomainError(:pulse_fraction, pulse_fraction,
                                 "pulse_fraction must lie in [0, 1)"))
    u_eq = eq === nothing ?
           _multilayer_equilibrium_state(prob.network, prob.params, prob.u0, prob.tspan,
                                         prob.extinction_threshold) : Float64.(eq)
    B_star = sum(u_eq)
    H = Float64(something(def.horizon, horizon, 50.0))
    u_start = u_perturbed === nothing ? (1.0 - pf) .* u_eq : Float64.(u_perturbed)
    sim = simulate_multilayer(prob.network, prob.params; u0=u_start, tspan=(0.0, H),
                              extinction_threshold=prob.extinction_threshold)
    val, raw = _integrated_recovery_debt(sim.t, sim.u, B_star, H, def.normalized)
    return ResilienceEstimate(val, def, :recovery_debt; horizon=H, counterfactual=B_star,
                              metadata=(; raw_debt=raw, normalized=def.normalized,
                                        baseline_biomass=B_star,
                                        final_biomass=sum(sim.final_state),
                                        pulse_fraction=pf))
end

for DefT in (StructuralStabilityResilience, AsymptoticResilience, TransientReactivity,
             RecoveryDebtResilience)
    @eval function EcologicalInterfaces.evaluate_resilience(def::$DefT,
                                                            net::MultilayerEcologicalNetwork;
                                                            params::MultilayerODEParams=MultilayerODEParams(net),
                                                            kwargs...)
        return EcologicalInterfaces.evaluate_resilience(def,
                                                        MultilayerScenarioProblem(net,
                                                                                  params);
                                                        kwargs...)
    end
end

# ==============================================================================
# 5. Weak-dependency extension stubs (Base.get_extension; zero method overwrites)
# ==============================================================================

"""
    network_utility(metric::Symbol=:pollinator_biomass; weights=nothing, fn=nothing, scale=1.0)

Construct a `NetworkConservationUtility <: EcologicalInterfaces.AbstractUtility` mapping
network simulation outcomes (`:pollinator_biomass`, `:plant_biomass`, `:total_biomass`,
`:persistence`, `:pollinator_persistence`, `:plant_persistence`, `:richness`,
`:min_abundance`, `:weighted`, or `:custom`) to scalar payoffs for `DecisionAnalysis.jl`.
Requires `using DecisionAnalysis` (extension `BipartiteEcologicalNetworksDecisionAnalysisExt`).
"""
function network_utility(metric::Symbol=:pollinator_biomass; kwargs...)
    ext = Base.get_extension(BipartiteEcologicalNetworks,
                             :BipartiteEcologicalNetworksDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingNetworkExtensionError(:network_utility, :DecisionAnalysis))
    return ext._network_utility(metric; kwargs...)
end

"""
    mutualistic_decision_problem(model::MutualisticModel, actions; draws=nothing,
                                 utility=network_utility(:pollinator_biomass),
                                 replicates=1, seed=1, baseline=nothing, feasible=nothing)

Build a `DecisionAnalysis.DecisionProblem` directly from a [`MutualisticModel`](@ref),
candidate management `actions` (such as `no_intervention`,
[`PollinatorHabitatRestoration`](@ref), [`PesticideReduction`](@ref), or
[`InvasiveSpeciesRemoval`](@ref)), and uncertain parameter draws. Requires
`using DecisionAnalysis` (extension `BipartiteEcologicalNetworksDecisionAnalysisExt`).
"""
function mutualistic_decision_problem(model::MutualisticModel, actions; kwargs...)
    ext = Base.get_extension(BipartiteEcologicalNetworks,
                             :BipartiteEcologicalNetworksDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingNetworkExtensionError(:mutualistic_decision_problem,
                                           :DecisionAnalysis))
    return ext._mutualistic_decision_problem(model, actions; kwargs...)
end

"""
    multilayer_decision_problem(prob_or_net, actions; draws=nothing,
                                utility=network_utility(:total_biomass),
                                replicates=1, seed=1, baseline=nothing, feasible=nothing)

Build a `DecisionAnalysis.DecisionProblem` directly from a [`MultilayerScenarioProblem`](@ref)
or [`MultilayerEcologicalNetwork`](@ref) and candidate conservation actions. Requires
`using DecisionAnalysis` (extension `BipartiteEcologicalNetworksDecisionAnalysisExt`).
"""
function multilayer_decision_problem(prob::Union{MultilayerScenarioProblem,
                                                 MultilayerEcologicalNetwork}, actions;
                                     kwargs...)
    ext = Base.get_extension(BipartiteEcologicalNetworks,
                             :BipartiteEcologicalNetworksDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingNetworkExtensionError(:multilayer_decision_problem,
                                           :DecisionAnalysis))
    return ext._multilayer_decision_problem(prob, actions; kwargs...)
end

"""
    to_community_jacobian(model::MutualisticModel, eq=nothing; meta=nothing)
    to_community_jacobian(net::MultilayerEcologicalNetwork, params::MultilayerODEParams, eq; meta=nothing)
    to_community_jacobian(prob::MultilayerScenarioProblem, eq=nothing; meta=nothing)

Convert the linearised Jacobian of a mutualistic or multilayer ecological network into a
typed `CommunityMatrices.Jacobian <: CommunityMatrices.InteractionMatrix` with complete
`MatrixMetadata`. Requires `using CommunityMatrices` (extension
`BipartiteEcologicalNetworksCommunityMatricesExt`).
"""
function to_community_jacobian(args...; kwargs...)
    ext = Base.get_extension(BipartiteEcologicalNetworks,
                             :BipartiteEcologicalNetworksCommunityMatricesExt)
    ext === nothing &&
        throw(MissingNetworkExtensionError(:to_community_jacobian, :CommunityMatrices))
    return ext._to_community_jacobian(args...; kwargs...)
end

"""
    to_interaction_matrix(obj, args...; kwargs...)

Convert a [`MutualisticModel`](@ref), [`MultilayerEcologicalNetwork`](@ref),
[`MultilayerScenarioProblem`](@ref), or [`AbstractBipartiteNetwork`](@ref) into a typed
`CommunityMatrices.InteractionMatrix` (`Jacobian` or `SignedDigraph`). Requires
`using CommunityMatrices` (extension `BipartiteEcologicalNetworksCommunityMatricesExt`).
"""
function to_interaction_matrix(args...; kwargs...)
    ext = Base.get_extension(BipartiteEcologicalNetworks,
                             :BipartiteEcologicalNetworksCommunityMatricesExt)
    ext === nothing &&
        throw(MissingNetworkExtensionError(:to_interaction_matrix, :CommunityMatrices))
    return ext._to_interaction_matrix(args...; kwargs...)
end

"""
    extract_foodweb(net::MultilayerEcologicalNetwork; layer=:trophic)

Extract the trophic layer of a [`MultilayerEcologicalNetwork`](@ref) as a
`FoodWebDynamics.FoodWeb`. Requires `using FoodWebDynamics` (extension
`BipartiteEcologicalNetworksFoodWebDynamicsExt`).
"""
function extract_foodweb(net::MultilayerEcologicalNetwork; kwargs...)
    ext = Base.get_extension(BipartiteEcologicalNetworks,
                             :BipartiteEcologicalNetworksFoodWebDynamicsExt)
    ext === nothing &&
        throw(MissingNetworkExtensionError(:extract_foodweb, :FoodWebDynamics))
    return ext._extract_foodweb(net; kwargs...)
end

"""
    embed_foodweb(web; species=nothing, layer_name=:trophic, extra_layers=InteractionLayer[],
                  interlayer_coupling=nothing, metadata=Dict{Symbol,Any}())

Embed a `FoodWebDynamics.FoodWeb` or `FoodWebDynamics.ObservedWeb` as a trophic layer inside
a [`MultilayerEcologicalNetwork`](@ref), optionally attaching additional non-trophic layers.
Requires `using FoodWebDynamics` (extension `BipartiteEcologicalNetworksFoodWebDynamicsExt`).
"""
function embed_foodweb(web; kwargs...)
    ext = Base.get_extension(BipartiteEcologicalNetworks,
                             :BipartiteEcologicalNetworksFoodWebDynamicsExt)
    ext === nothing &&
        throw(MissingNetworkExtensionError(:embed_foodweb, :FoodWebDynamics))
    return ext._embed_foodweb(web; kwargs...)
end

"""
    network_resilience_profile(model::MutualisticModel; eq=nothing, kwargs...)
    network_resilience_profile(net::MultilayerEcologicalNetwork, params=MultilayerODEParams(net); eq=nothing, kwargs...)
    network_resilience_profile(prob::MultilayerScenarioProblem; eq=nothing, kwargs...)

Compute `ResilienceCore` equilibrium stability diagnostics (`resilience`, `reactivity`,
`stochastic_invariability`, `max_amplification`, `is_stable`, and full `jacobian_profile`)
on the linearised equilibrium Jacobian of a mutualistic or multilayer ecological network.
Requires `using ResilienceCore` (extension `BipartiteEcologicalNetworksResilienceCoreExt`).
"""
function network_resilience_profile(args...; kwargs...)
    ext = Base.get_extension(BipartiteEcologicalNetworks,
                             :BipartiteEcologicalNetworksResilienceCoreExt)
    ext === nothing &&
        throw(MissingNetworkExtensionError(:network_resilience_profile, :ResilienceCore))
    return ext._network_resilience_profile(args...; kwargs...)
end

# ==============================================================================
# 6. Tables.jl row access
# ==============================================================================

Tables.istable(::Type{MutualisticSimulation}) = true
Tables.rowaccess(::Type{MutualisticSimulation}) = true
function Tables.rows(s::MutualisticSimulation)
    R = size(s.plants, 1)
    C = size(s.animals, 1)
    return [(; t=s.t[k], plant_biomass=sum(@view s.plants[:, k]),
             pollinator_biomass=sum(@view s.animals[:, k]),
             total_biomass=sum(@view s.u[:, k]),
             plant_richness=count(>(1e-6), @view s.plants[:, k]),
             pollinator_richness=count(>(1e-6), @view s.animals[:, k]),
             n_plants=R, n_animals=C) for k in eachindex(s.t)]
end

Tables.istable(::Type{MultilayerSimulation}) = true
Tables.rowaccess(::Type{MultilayerSimulation}) = true
function Tables.rows(s::MultilayerSimulation)
    return [(; t=s.t[k], total_biomass=sum(@view s.u[:, k]),
             richness=count(>(1e-6), @view s.u[:, k])) for k in eachindex(s.t)]
end

Tables.istable(::Type{TippingAnalysisResult}) = true
Tables.rowaccess(::Type{TippingAnalysisResult}) = true
function Tables.rows(r::TippingAnalysisResult)
    return [(; driver=r.driver_values[k], forward_plants=r.forward_plants[k],
             forward_animals=r.forward_animals[k], backward_plants=r.backward_plants[k],
             backward_animals=r.backward_animals[k],
             forward_richness=r.forward_richness[k],
             backward_richness=r.backward_richness[k])
            for k in eachindex(r.driver_values)]
end

# ==============================================================================
# 7. Plain-text Base.show formatting (no emojis, <= 80 columns)
# ==============================================================================

function _fmt_val(x::Real; digits::Int=4)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    return string(round(Float64(x); digits))
end

function Base.show(io::IO, ::MIME"text/plain", net::BipartiteNetwork)
    println(io, "BipartiteNetwork (", n_rows(net), " ", net.row_guild, " x ", n_cols(net),
            " ", net.col_guild, ", ", n_links(net), " links, C = ",
            _fmt_val(bipartite_connectance(net)), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", net::WeightedBipartiteNetwork)
    println(io, "WeightedBipartiteNetwork (", n_rows(net), " ", net.row_guild, " x ",
            n_cols(net), " ", net.col_guild, ", ", n_links(net), " links, C = ",
            _fmt_val(bipartite_connectance(net)), ", total weight = ",
            _fmt_val(sum(net.weights); digits=2), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", net::MultilayerEcologicalNetwork)
    println(io, "MultilayerEcologicalNetwork (", n_species(net), " species, ",
            n_layers(net), " layers: ", join(string.(layer_names(net)), ", "), ")")
    println(io, "  total links = ", n_links(net), ", aggregate connectance = ",
            _fmt_val(multilayer_connectance(net)))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", z::NullModelZScore)
    println(io, "NullModelZScore (method = :", z.method, ", n_null = ", z.n_null, "):")
    println(io, "  observed = ", _fmt_val(z.observed), ", null = ",
            _fmt_val(z.null_mean), " +/- ", _fmt_val(z.null_sd), ", z = ",
            _fmt_val(z.z_score), ", p(two-sided) = ", _fmt_val(z.p_two_sided))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::MutualisticModel)
    println(io, "MutualisticModel (", n_rows(m.network), " ", m.network.row_guild, " x ",
            n_cols(m.network), " ", m.network.col_guild, ", tspan = ", m.tspan, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::MutualisticSimulation)
    println(io, "MutualisticSimulation (", length(s.t), " time steps, t in [",
            _fmt_val(s.t[1]; digits=2), ", ", _fmt_val(s.t[end]; digits=2),
            "], converged = ", s.converged, ", max |du/dt| = ",
            _fmt_val(s.max_rhs_norm; digits=6), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::TippingAnalysisResult)
    println(io, "TippingAnalysisResult (", length(r.driver_values),
            " driver steps, hysteresis = ", r.has_hysteresis, "):")
    println(io, "  collapse = ", _fmt_val(r.collapse_threshold), ", recovery = ",
            _fmt_val(r.recovery_threshold), ", hysteresis area = ",
            _fmt_val(r.hysteresis_area))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::MultilayerSimulation)
    println(io, "MultilayerSimulation (", length(s.species), " species, ", length(s.t),
            " time steps, converged = ", s.converged, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::BehaviouralRewiring)
    println(io, "BehaviouralRewiring (rate = ", _fmt_val(r.rate), ", rule = :", r.rule,
            ", target_guild = :", r.target_guild, ")")
    return nothing
end
