"""
    BipartiteEcologicalNetworks

Bipartite and multilayer ecological interaction network structure, nestedness,
specialisation, modularity, saturating mutualistic ODE dynamics, structural stability,
pollinator-decline tipping analysis, and empirical network loaders for the `ecorecipes`
Julia ecosystem.

Provides:
- **Core network data structures**: [`BipartiteNetwork`](@ref),
  [`WeightedBipartiteNetwork`](@ref), [`InteractionLayer`](@ref), and
  [`MultilayerEcologicalNetwork`](@ref) with degree, strength, one-mode
  [`projection`](@ref), connectivity, and pruning helpers.
- **Structure, nestedness, specialisation, and modularity**: exact binary [`nodf`](@ref)
  (Almeida-Neto et al. 2008), quantitative [`wnodf`](@ref) (Almeida-Neto & Ulrich 2011),
  null models ([`null_network`](@ref): `:equiprobable`, `:proportional`, `:fixed_fixed`
  Curveball, `:patefield`, `:vazquez`) with [`nestedness_zscore`](@ref) /
  [`metric_zscore`](@ref), Blüthgen et al. (2006) [`species_specialization`](@ref) /
  [`d_prime`](@ref) and [`network_specialization`](@ref) / [`h2_prime`](@ref), and
  Barber (2007) / Beckett (2016) [`bipartite_modularity`](@ref) and
  [`detect_bipartite_modules`](@ref) (LPAb+ / DIRTLPAwb+).
- **Saturating mutualistic ODEs, behavioural rewiring & structural stability**: Bastolla et
  al. (2009) / Rohr et al. (2014) Holling type-II mutualistic model
  ([`MutualisticODEParams`](@ref), [`MutualisticModel`](@ref)), adaptive foraging rewiring
  ([`BehaviouralRewiring`](@ref), [`rewire_mutualistic_model`](@ref)), standalone
  Dormand–Prince 5(4) / RK4 integrator ([`simulate_mutualism`](@ref)), exact
  [`mutualistic_jacobian`](@ref), [`mutualistic_equilibrium`](@ref), Genz-based
  [`mutualistic_feasibility_domain`](@ref) / [`structural_stability`](@ref), and
  [`pollinator_decline_tipping`](@ref) hysteresis analysis.
- **Kéfi-style multilayer ecological networks**: [`layer_connectance`](@ref),
  [`multilayer_connectance`](@ref), [`multiplex_degree`](@ref),
  [`interlayer_degree_correlation`](@ref), [`multilayer_overlap`](@ref),
  [`layer_participation_coefficient`](@ref), [`multilayer_centrality`](@ref), coupled
  multilayer ODE dynamics ([`simulate_multilayer`](@ref), [`multilayer_jacobian`](@ref)),
  and structural/dynamical [`secondary_extinctions`](@ref).
- **Empirical network loaders & offline fixtures**: parsers and fetchers for Web-of-Life
  ([`parse_weboflife_csv`](@ref), [`parse_weboflife_json`](@ref),
  [`load_weboflife_network`](@ref), [`fetch_weboflife_network`](@ref)), Mangal
  ([`parse_mangal_json`](@ref), [`load_mangal_network`](@ref),
  [`fetch_mangal_network`](@ref)), GloBI ([`parse_globi_tsv`](@ref),
  [`parse_globi_json`](@ref), [`load_globi_network`](@ref), [`fetch_globi_network`](@ref)),
  and bundled datasets via [`load_bundled_network`](@ref).
- **Ecosystem interfaces & weak-dependency bridges**: `EcologicalInterfaces` verbs
  (`with_parameters`, `apply_action`, `simulate`, `outcome`) and pluggable
  `evaluate_resilience` definitions (`StructuralStabilityResilience`,
  `AsymptoticResilience`, `TransientReactivity`, `RecoveryDebtResilience`), `Tables.jl` row
  access, and optional extensions for `DecisionAnalysis`, `CommunityMatrices`,
  `FoodWebDynamics`, and `ResilienceCore`.
"""
module BipartiteEcologicalNetworks

using Downloads: Downloads
using EcologicalInterfaces: EcologicalInterfaces, AbstractEcologicalAction,
                            AbstractResilienceDefinition, AbstractUtility,
                            AsymptoticResilience, NoIntervention, RecoveryDebtResilience,
                            ResilienceEstimate, StructuralStabilityResilience,
                            TransientReactivity, apply_action, evaluate_resilience,
                            final_abundance, no_intervention, outcome, simulate,
                            species_trajectory, with_parameters
using JSON: JSON
using LinearAlgebra: I, LowerTriangular, Symmetric, cholesky, dot, eigvals, issuccess, lu,
                     norm
using Random: AbstractRNG, Xoshiro, shuffle, shuffle!
using Statistics: mean, std
using Tables: Tables

# Errors
export BipartiteNetworkError, NetworkDomainError, NetworkLoadError,
       MutualismDynamicsError, MissingNetworkExtensionError

# Core data structures & helpers
export AbstractBipartiteNetwork, BipartiteNetwork, WeightedBipartiteNetwork,
       InteractionLayer, MultilayerEcologicalNetwork, as_binary, as_weighted, n_rows,
       n_cols, n_links, n_species, n_layers, layer_names, get_layer, incidence_matrix,
       weight_matrix, bipartite_connectance, network_connectance, row_degrees, col_degrees,
       row_strengths, col_strengths, degree_distribution, interaction_strengths,
       projection, connected_components, is_connected, prune_isolated

# Nestedness & null models
export nodf, wnodf, null_network, NullModelZScore, metric_zscore, nestedness_zscore

# Specialization
export species_specialization, d_prime, network_specialization, h2_prime

# Modularity
export bipartite_modularity, detect_bipartite_modules

# Mutualistic ODEs, behavioural rewiring, structural stability & tipping
export MutualisticODEParams, MutualisticModel, MutualisticSimulation,
       BehaviouralRewiring, TippingAnalysisResult, mutualistic_rhs!,
       rewire_mutualistic_model, simulate_mutualism, mutualistic_jacobian,
       mutualistic_equilibrium, mutualistic_feasibility_domain, structural_stability,
       pollinator_decline_tipping

# Multilayer metrics, ODE dynamics & cascades
export layer_connectance, multilayer_connectance, multiplex_degree,
       interlayer_degree_correlation, multilayer_overlap, layer_participation_coefficient,
       multilayer_centrality, MultilayerODEParams, MultilayerSimulation,
       MultilayerScenarioProblem, multilayer_rhs!, multilayer_jacobian,
       simulate_multilayer, secondary_extinctions

# Empirical loaders & bundled fixtures
export parse_weboflife_csv, parse_weboflife_json, load_weboflife_network,
       fetch_weboflife_network, parse_mangal_json, load_mangal_network,
       fetch_mangal_network, parse_globi_tsv, parse_globi_json, load_globi_network,
       fetch_globi_network, load_bundled_network, bundled_network_names

# Actions, EcologicalInterfaces trajectory verbs & weak-dependency extension hooks
export PollinatorHabitatRestoration, InvasiveSpeciesRemoval, PesticideReduction,
       NetworkManagementAction, network_utility, mutualistic_decision_problem,
       multilayer_decision_problem, to_community_jacobian, to_interaction_matrix,
       extract_foodweb, embed_foodweb, network_resilience_profile,
       species_trajectory, final_abundance

include("errors.jl")
include("types.jl")
include("nestedness.jl")
include("null_models.jl")
include("specialization.jl")
include("modularity.jl")
include("mutualistic_ode.jl")
include("multilayer.jl")
include("loaders.jl")
include("interfaces.jl")

end # module BipartiteEcologicalNetworks
