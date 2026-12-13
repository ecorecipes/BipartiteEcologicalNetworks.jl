# BipartiteEcologicalNetworks.jl

Bipartite and multilayer ecological interaction network structure, nestedness,
specialisation, modularity, saturating mutualistic ODE dynamics, structural stability,
pollinator-decline tipping analysis, and empirical network loaders for the `ecorecipes`
Julia ecosystem (Julia 1.13+).

## Features

- **Core network data structures**: `BipartiteNetwork` (binary incidence),
  `WeightedBipartiteNetwork` (quantitative interaction weights), `InteractionLayer`, and
  `MultilayerEcologicalNetwork` (Kéfi et al. 2015, 2016 multi-interaction networks over a
  shared species pool), with degree, strength, connectance, one-mode projection,
  connectivity, and isolated-species pruning utilities.
- **Nestedness and null models**: exact binary NODF (Almeida-Neto et al. 2008),
  quantitative weighted WNODF (Almeida-Neto & Ulrich 2011), randomised null models
  (`:equiprobable`, Bascompte `:proportional`, Strona et al. 2014 Curveball `:fixed_fixed`,
  exact Patefield 1981 `:patefield`, and Vázquez et al. 2007 `:vazquez`), and standardised
  z-score significance testing (`nestedness_zscore`, `metric_zscore`).
- **Interaction specialisation**: Blüthgen, Menzel & Blüthgen (2006) species-level `d'`
  (`species_specialization` / `d_prime`) and network-level `H_2'`
  (`network_specialization` / `h2_prime`) with exact discrete convex bounds for count
  matrices and continuous bounds for real-valued weights.
- **Bipartite modularity**: Barber (2007) bipartite modularity `Q_B`
  (`bipartite_modularity`) and Beckett (2016) LPAb+ / multi-start DIRTLPAwb+ community
  detection (`detect_bipartite_modules`) for both binary and weighted networks.
- **Saturating mutualistic ODEs and structural stability**: Bastolla et al. (2009) /
  Rohr, Saavedra & Bascompte (2014) Holling type-II plant–pollinator dynamics with a fast
  standalone pure-Julia Dormand–Prince 5(4) and RK4 solver (`simulate_mutualism`), exact
  analytical Jacobian (`mutualistic_jacobian`), damped Newton equilibrium solver
  (`mutualistic_equilibrium`), Genz-based feasibility-domain structural stability
  (`mutualistic_feasibility_domain` / `structural_stability`), and forward–backward
  continuation tipping and hysteresis analysis (`pollinator_decline_tipping`).
- **Multilayer ecological networks**: layer and aggregate connectance, multiplex degree,
  interlayer degree correlation, edge overlap, Battiston et al. (2014) participation
  coefficient, De Domenico et al. (2015) supra-adjacency versatility centrality, coupled
  trophic–mutualistic–facilitative–competitive ODE simulation (`simulate_multilayer`), and
  structural or dynamical secondary extinction cascades (`secondary_extinctions`).
- **Empirical loaders and bundled offline fixtures**: parsers, local loaders, and optional
  HTTP fetchers for Web-of-Life (CSV/JSON), Mangal REST API v2 (JSON), and GloBI
  (TSV/JSON), plus five bundled synthetic ecological demo datasets accessible via
  `load_bundled_network`.
- **Ecosystem integration**: implements `EcologicalInterfaces` decision-adapter verbs
  (`with_parameters`, `apply_action`, `simulate`, `outcome`) and pluggable
  `evaluate_resilience` definitions (`StructuralStabilityResilience`,
  `AsymptoticResilience`, `TransientReactivity`, `RecoveryDebtResilience`), `Tables.jl`
  row access, and optional weak-dependency extensions for `DecisionAnalysis.jl`,
  `CommunityMatrices.jl`, `FoodWebDynamics.jl`, and `ResilienceCore.jl`.

## Quick example

```julia
using BipartiteEcologicalNetworks

# Load a bundled synthetic Mediterranean-style plant-pollinator demo web
web = load_bundled_network(:weboflife_pollination)

# Structure: nestedness, specialisation, and modularity
nested = wnodf(web)
spec = h2_prime(web)
mods = detect_bipartite_modules(web)

# Holling type-II mutualistic dynamics and structural stability
model = MutualisticModel(web; alpha_P=0.6, alpha_A=0.5, gamma0=0.25, h=0.2)
eq = mutualistic_equilibrium(model)
ss = structural_stability(model)

# Multilayer Chilean rocky intertidal analysis
kefi = load_bundled_network(:kefi_intertidal)
sim = simulate_multilayer(kefi; tspan=(0.0, 120.0))
```

## Vignettes, Documentation, and Cross-Language Validation

- **Executed Quarto vignettes** live under `vignettes/` (rendered once to GitHub-flavoured
  Markdown, standalone HTML, and LuaLaTeX PDF via `scripts/render_vignettes.jl`) and are
  synced into `docs/src/tutorials/` via `scripts/sync_vignettes.jl`:
  1. `01_bipartite_structure_and_null_models`: plant–pollinator and
     seed-dispersal webs, `nodf` / `wnodf`, Blüthgen $d'$ / $H_2'$, Barber/Beckett
     modularity $Q_B$, and all five null models.
  2. `02_mutualistic_dynamics_and_tipping`: Bastolla–Rohr Holling type-II mutualistic
     ODEs, structural stability, pollinator-decline hysteresis, pluggable
     `EcologicalInterfaces.evaluate_resilience` metrics, and conservation management
     actions.
  3. `03_kefi_multilayer_and_empirical_webs`: Web-of-Life, Mangal, and GloBI ingestion
     pipelines, Kéfi 3-layer rocky-intertidal analysis, coupled multilayer ODEs, and
     topological versus dynamical secondary extinction cascades.
- **Cross-language R validation** (`validation/validate_bipartite.R`,
  `validation/run_validation.jl`, documented in `validation/README.md`) verifies binary
  and weighted NODF against CRAN `vegan::nestednodf`, saturating mutualistic ODEs
  against `deSolve::ode` (`lsoda` and `rk4`), graph degrees, strengths, components,
  projections, and modularity against `igraph`, Patefield/Curveball marginal invariants
  against `stats::r2dtable` and `vegan::nullmodel`, and exact Blüthgen $d'$ / $H_2'$ and
  Barber $Q_B$ formulas in independent base R.

```sh
# Render vignettes once (Markdown, HTML, PDF), sync into docs/, and build strict manual
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl
julia +1.13 --project=docs docs/make.jl --no-deploy

# Run cross-language R validation suite (requires R with vegan, deSolve, igraph, jsonlite)
julia +1.13 --project validation/run_validation.jl
```
