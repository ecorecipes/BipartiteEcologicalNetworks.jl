# API Reference

```@meta
CurrentModule = BipartiteEcologicalNetworks
```

## Package Overview

```@docs
BipartiteEcologicalNetworks
```

## Core Types and Structural Helpers

```@docs
AbstractBipartiteNetwork
BipartiteNetwork
WeightedBipartiteNetwork
InteractionLayer
MultilayerEcologicalNetwork
as_binary
as_weighted
n_rows
n_cols
n_links
n_species
n_layers
layer_names
get_layer
incidence_matrix
weight_matrix
bipartite_connectance
network_connectance
row_degrees
col_degrees
row_strengths
col_strengths
degree_distribution
interaction_strengths
projection
connected_components
is_connected
prune_isolated
```

## Nestedness and Null Models

```@docs
nodf
wnodf
null_network
NullModelZScore
metric_zscore
nestedness_zscore
```

## Specialisation

```@docs
species_specialization
d_prime
network_specialization
h2_prime
```

## Bipartite Modularity

```@docs
bipartite_modularity
detect_bipartite_modules
```

## Mutualistic ODEs, Structural Stability, and Tipping

```@docs
MutualisticODEParams
MutualisticModel
MutualisticSimulation
BehaviouralRewiring
TippingAnalysisResult
mutualistic_rhs!
rewire_mutualistic_model
simulate_mutualism
mutualistic_jacobian
mutualistic_equilibrium
mutualistic_feasibility_domain
structural_stability
pollinator_decline_tipping
```

## Multilayer Metrics, Dynamics, and Extinction Cascades

```@docs
layer_connectance
multilayer_connectance
multiplex_degree
interlayer_degree_correlation
multilayer_overlap
layer_participation_coefficient
multilayer_centrality
MultilayerODEParams
MultilayerSimulation
MultilayerScenarioProblem
multilayer_rhs!
multilayer_jacobian
simulate_multilayer
secondary_extinctions
```

## Empirical Network Loaders and Bundled Fixtures

```@docs
parse_weboflife_csv
parse_weboflife_json
load_weboflife_network
fetch_weboflife_network
parse_mangal_json
load_mangal_network
fetch_mangal_network
parse_globi_tsv
parse_globi_json
load_globi_network
fetch_globi_network
load_bundled_network
bundled_network_names
```

## Conservation Actions, Ecosystem Bridges, and Exceptions

```@docs
PollinatorHabitatRestoration
InvasiveSpeciesRemoval
PesticideReduction
NetworkManagementAction
network_utility
mutualistic_decision_problem
multilayer_decision_problem
to_community_jacobian
to_interaction_matrix
extract_foodweb
embed_foodweb
network_resilience_profile
BipartiteNetworkError
NetworkDomainError
NetworkLoadError
MutualismDynamicsError
MissingNetworkExtensionError
```
