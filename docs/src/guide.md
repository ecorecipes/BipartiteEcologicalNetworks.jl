# User Guide

## 1. Bipartite Structure, Nestedness, Specialisation, and Modularity

Load one of the bundled empirical plant–pollinator webs and inspect its structural
properties:

```julia
using BipartiteEcologicalNetworks

web = load_bundled_network(:weboflife_pollination)
bipartite_connectance(web)
nodf(web)
wnodf(web)
z = nestedness_zscore(web; method=:patefield, n_null=99)

# Species-level d' and network-level H2' (Blüthgen et al. 2006)
dp = d_prime(web)
h2 = h2_prime(web)

# Barber's Q_B via multi-start DIRTLPAwb+ (Beckett 2016)
Q, row_mods, col_mods = detect_bipartite_modules(web; method=:dirtlpawb, n_starts=10)
```

## 2. Saturating Mutualistic Dynamics, Structural Stability, and Tipping

Parameterise a Bastolla–Rohr Holling type-II mutualistic community model directly from a
bipartite network, compute its interior equilibrium, structural feasibility domain, and
pollinator-decline hysteresis curve:

```julia
web = load_bundled_network(:weboflife_pollination_json)
model = MutualisticModel(web; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0, beta_inter=0.05,
                         gamma0=0.25, delta=0.5, h=0.2)
sim = simulate_mutualism(model; method=:dopri5)
eq = mutualistic_equilibrium(model)
ss = structural_stability(model)

tip = pollinator_decline_tipping(model; driver_values=range(0.0, 2.0; length=25))
```

## 3. Kéfi-Style Multilayer Ecological Networks

Inspect a multi-interaction network spanning trophic, facilitative, and competitive
layers over a shared species pool:

```julia
kefi = load_bundled_network(:kefi_intertidal)
layer_connectance(kefi)
multilayer_connectance(kefi; mode=:aggregate)
multiplex_degree(kefi)
interlayer_degree_correlation(kefi, :trophic, :facilitative)
layer_participation_coefficient(kefi)
multilayer_centrality(kefi; method=:versatility)

sim_ml = simulate_multilayer(kefi; tspan=(0.0, 150.0))
casc = secondary_extinctions(kefi; strategy=:most_connected, mode=:topological)
```

## 4. Empirical Loaders (Web-of-Life, Mangal, GloBI)

All parsers accept raw strings or `IO` streams offline, local files via `load_*_network`,
and remote endpoints via optional stdlib-`Downloads` `fetch_*_network` functions:

```julia
net_wol = load_bundled_network(:weboflife_pollination)
net_mangal = load_bundled_network(:mangal_pollination)
net_globi = load_bundled_network(:globi_interactions)
```

## 5. Resilience Definitions and Ecosystem Bridges

`MutualisticModel`, `MultilayerEcologicalNetwork`, and `MultilayerScenarioProblem`
implement `EcologicalInterfaces` management adapter verbs (`with_parameters`,
`apply_action`, `simulate`, `outcome`) and four pluggable resilience definitions via
`evaluate_resilience`:

```julia
using EcologicalInterfaces

evaluate_resilience(StructuralStabilityResilience(), model)
evaluate_resilience(AsymptoticResilience(), model)
evaluate_resilience(TransientReactivity(), model)
evaluate_resilience(RecoveryDebtResilience(; horizon=40.0, normalized=true), model)
```

Optional weak-dependency extensions activate automatically when sibling packages are
loaded:

- `using DecisionAnalysis`: [`network_utility`](@ref),
  [`mutualistic_decision_problem`](@ref), [`multilayer_decision_problem`](@ref).
- `using CommunityMatrices`: [`to_community_jacobian`](@ref),
  [`to_interaction_matrix`](@ref).
- `using FoodWebDynamics`: [`extract_foodweb`](@ref), [`embed_foodweb`](@ref), and
  unified `FoodWebDynamics.connectance`.
- `using ResilienceCore`: [`network_resilience_profile`](@ref),
  `ResilienceCore.linearise`, and provenance ledgers.
