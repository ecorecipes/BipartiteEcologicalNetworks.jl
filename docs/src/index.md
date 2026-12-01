# BipartiteEcologicalNetworks.jl

`BipartiteEcologicalNetworks.jl` provides structural metrics, null models, saturating
mutualistic ODE dynamics, structural stability analysis, Kéfi-style multilayer ecological
network modelling, and empirical interaction-network loaders for Julia 1.13+.

## Core Capabilities

- **Bipartite network architecture**: binary [`BipartiteNetwork`](@ref) and quantitative
  [`WeightedBipartiteNetwork`](@ref) types with connectance, degree distributions,
  dependence matrices, one-mode projections, connected components, and pruning.
- **Nestedness, specialisation, and modularity**: exact binary [`nodf`](@ref) and
  quantitative [`wnodf`](@ref); null models (`:equiprobable`, `:proportional`,
  `:fixed_fixed` Curveball, `:patefield`, `:vazquez`) with [`nestedness_zscore`](@ref);
  Blüthgen et al. (2006) [`d_prime`](@ref) and [`h2_prime`](@ref); and Barber (2007) /
  Beckett (2016) [`bipartite_modularity`](@ref) and [`detect_bipartite_modules`](@ref).
- **Mutualistic dynamics and tipping points**: Bastolla et al. (2009) / Rohr et al. (2014)
  Holling type-II saturating dynamics ([`MutualisticModel`](@ref),
  [`simulate_mutualism`](@ref), [`mutualistic_equilibrium`](@ref),
  [`mutualistic_jacobian`](@ref)), Genz-based [`structural_stability`](@ref), and
  [`pollinator_decline_tipping`](@ref) collapse and hysteresis detection.
- **Multilayer ecological networks**: [`MultilayerEcologicalNetwork`](@ref) analysis
  ([`layer_connectance`](@ref), [`multilayer_connectance`](@ref),
  [`multiplex_degree`](@ref), [`interlayer_degree_correlation`](@ref),
  [`multilayer_overlap`](@ref), [`layer_participation_coefficient`](@ref),
  [`multilayer_centrality`](@ref)), coupled multilayer ODEs ([`simulate_multilayer`](@ref)),
  and [`secondary_extinctions`](@ref).
- **Empirical data and ecosystem bridges**: parsers and loaders for Web-of-Life, Mangal,
  and GloBI; bundled offline fixtures via [`load_bundled_network`](@ref);
  `EcologicalInterfaces` verbs and pluggable `evaluate_resilience` definitions; and
  optional weak-dependency extensions for `DecisionAnalysis.jl`, `CommunityMatrices.jl`,
  `FoodWebDynamics.jl`, and `ResilienceCore.jl`.

## Tutorials

Three executed Quarto tutorials walk through end-to-end empirical and dynamical workflows:

- [Bipartite network structure, specialisation, modularity, and null models](tutorials/01_bipartite_structure_and_null_models.md)
- [Saturating mutualistic dynamics, structural stability, tipping points, and management](tutorials/02_mutualistic_dynamics_and_tipping.md)
- [Empirical network loaders, Kéfi multilayer communities, and extinction cascades](tutorials/03_kefi_multilayer_and_empirical_webs.md)

## Contents

```@contents
Pages = [
    "guide.md",
    "tutorials/01_bipartite_structure_and_null_models.md",
    "tutorials/02_mutualistic_dynamics_and_tipping.md",
    "tutorials/03_kefi_multilayer_and_empirical_webs.md",
    "api.md",
]
Depth = 2
```
