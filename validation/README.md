# Cross-Language Validation Suite for `BipartiteEcologicalNetworks.jl`

Numerical cross-validation of `BipartiteEcologicalNetworks.jl` against established CRAN R
ecology, dynamical-systems, and graph-theory packages (`vegan`, `deSolve`, `igraph`,
`stats`) together with independent base-R implementations of exact mathematical formulas
for Blüthgen et al. (2006) interaction specialisation ($d'$, $H_2'$), Barber (2007)
bipartite modularity ($Q_B$), and marginal-total weighted nestedness (WNODF).

## Licence & GPL Boundary

The R reference packages (`vegan`, `deSolve`, `igraph`) are distributed under the GPL.
No R source code and no GPL-licensed datasets shipped inside R packages are copied into
this repository. All validation benchmarks are constructed directly from the bundled
offline fixtures in `data/fixtures/` and deterministic synthetic matrices defined in
`validation/run_validation.jl`. `Pkg.test()` remains 100% pure Julia with no R
dependency.

## Reference Environment

- **Julia**: `1.13.4` (`BipartiteEcologicalNetworks.jl` `0.1.0`, `JSON` `1.13.4`)
- **R**: `4.6.0` (2026-04-24)
- **CRAN packages**: `vegan` `2.7.8`, `deSolve` `1.42`, `igraph` `2.3.4`, `jsonlite` `2.0.0`, `stats` (base R)

## How to Run

From the repository root (with `Rscript` and CRAN packages `vegan`, `deSolve`, `igraph`,
and `jsonlite` installed):

```sh
julia +1.13 --project validation/run_validation.jl
```

`validation/run_validation.jl` writes deterministic shared inputs to a temporary directory,
invokes `Rscript validation/validate_bipartite.R <inputs.json> <outputs.json>`, checks all
30 cross-language assertions against strict tolerances, prints the agreement table, and
leaves no temporary files in the repository.

## Recorded Numerical Agreement

All 30 cross-language checks pass:

| Validation Check | Reference | Max `\|Diff\|` | Tolerance | Status |
|:--|:--|--:|--:|:--|
| Binary NODF (ordered, 6 webs, `total`/`rows`/`cols`) | `vegan::nestednodf` | `1.421e-14` | `1.0e-12` | PASS |
| Binary NODF (unordered, 6 webs, `total`/`rows`/`cols`) | `vegan::nestednodf` | `1.421e-14` | `1.0e-12` | PASS |
| Weighted WNODF strict (distinct-degree webs) | `vegan::nestednodf(wbinary = FALSE)` | `0.000e+00` | `1.0e-12` | PASS |
| Weighted WNODF weak (distinct-degree webs) | `vegan::nestednodf(wbinary = TRUE)` | `0.000e+00` | `1.0e-12` | PASS |
| Weighted WNODF unordered (distinct-degree webs) | `vegan::nestednodf(order = FALSE)` | `7.105e-15` | `1.0e-12` | PASS |
| Weighted WNODF marginal-total (all 6 webs, strict/weak) | Independent base R | `0.000e+00` | `1.0e-12` | PASS |
| Mutualistic ODE `dopri5` vs `lsoda` (`alpine_12sp`) | `deSolve::ode(method = "lsoda")` | `7.246e-11` | `1.0e-07` | PASS |
| Mutualistic ODE `rk4` vs `rk4` (`alpine_12sp`, `dt = 0.01`) | `deSolve::ode(method = "rk4")` | `4.441e-16` | `1.0e-10` | PASS |
| Mutualistic equilibrium (`alpine_12sp`, `t = 500`) | `deSolve::ode(method = "lsoda")` | `4.441e-16` | `1.0e-08` | PASS |
| Mutualistic analytical Jacobian (`alpine_12sp`) | R central FD (`eps = 1e-6`) | `3.091e-10` | `1.0e-08` | PASS |
| Mutualistic ODE `dopri5` vs `lsoda` (`weboflife_22sp`) | `deSolve::ode(method = "lsoda")` | `5.069e-11` | `1.0e-07` | PASS |
| Mutualistic ODE `rk4` vs `rk4` (`weboflife_22sp`, `dt = 0.01`) | `deSolve::ode(method = "rk4")` | `6.661e-16` | `1.0e-10` | PASS |
| Mutualistic equilibrium (`weboflife_22sp`, `t = 500`) | `deSolve::ode(method = "lsoda")` | `9.548e-15` | `1.0e-08` | PASS |
| Mutualistic analytical Jacobian (`weboflife_22sp`) | R central FD (`eps = 1e-6`) | `2.865e-10` | `1.0e-08` | PASS |
| Row & column degrees (4 webs) | `igraph::degree` | `0.000e+00` | `0.0e+00` | PASS |
| Row & column strengths (4 webs) | `igraph::strength` | `0.000e+00` | `1.0e-12` | PASS |
| Connected components & sizes (4 webs) | `igraph::components` | `0.000e+00` | `0.0e+00` | PASS |
| Binary one-mode projections (rows & cols) | `igraph::bipartite_projection` | `0.000e+00` | `0.0e+00` | PASS |
| Count one-mode projections (rows & cols) | `igraph::bipartite_projection` | `0.000e+00` | `0.0e+00` | PASS |
| Weighted one-mode projections (rows & cols) | R matrix `W %*% t(W)` / `t(W) %*% W` | `0.000e+00` | `1.0e-12` | PASS |
| Barber bipartite modularity $Q_B$ (4 webs) | Independent base R | `0.000e+00` | `1.0e-12` | PASS |
| Barber $Q_B = Q_{\text{igraph}} + \sum_g (R_g - C_g)^2 / (4 m^2)$ | `igraph::modularity` identity | `1.110e-16` | `1.0e-12` | PASS |
| Species specialisation $d'$ & $d_{\text{raw}}$ (integer & continuous) | Independent base R | `4.441e-16` | `1.0e-12` | PASS |
| Network $H_2$, $H_{2,\max}$ & mutual information (4 webs) | Independent base R | `8.882e-16` | `1.0e-12` | PASS |
| Network $H_2'$ & $H_{2,\min}$ (3 empirical webs, multi-start) | Independent base R | `0.000e+00` | `1.0e-12` | PASS |
| Network $H_2'$ & $H_{2,\min}$ (all 4 webs, deterministic) | Independent base R | `0.000e+00` | `1.0e-12` | PASS |
| Patefield exact marginal sums (5,000 draws) | `stats::r2dtable` | `0.000e+00` | `0.0e+00` | PASS |
| Patefield Monte Carlo $\mathbb{E}[W_{ij}]$ vs `r2dtable` | `stats::r2dtable` ($n = 5{,}000$) | `2.066e-01` | `2.5e-01` | PASS |
| Patefield Monte Carlo $\mathbb{E}[W_{ij}]$ vs $r_i c_j / m$ | Exact independence expectation | `1.247e-01` | `2.5e-01` | PASS |
| Curveball exact binary degrees (200 draws) | `vegan::nullmodel(..., "curveball")` | `0.000e+00` | `0.0e+00` | PASS |

## Methodological Findings & Conventions

1. **Weighted WNODF decreasing-fill gating on tied-degree pairs.**
   On matrices where rows and columns have distinct binary degrees ordered consistently
   with marginal totals, `wnodf(W; order=true, strict=true)` and `wnodf(W; order=true,
   strict=false)` match `vegan::nestednodf(W, weighted = TRUE, wbinary = FALSE)` and
   `wbinary = TRUE` identically (`0.000e+00`). When two species share identical binary
   degree ($k_i = k_j$) yet differ in total interaction abundance ($r_i > r_j$),
   `vegan::nestednodf` skips the pair (strict decreasing binary fill), whereas
   `BipartiteEcologicalNetworks.wnodf` evaluates quantitative overlap whenever marginal
   totals strictly decrease ($r_i > r_j$). On `:weboflife_pollination` this yields
   `wnodf = 86.8490` (`rows = 87.9101`, `cols = 86.1255`) versus `vegan::nestednodf = 79.1173`
   (`rows = 85.5688`, `cols = 74.7186`), and on `:mangal_pollination` it yields `40.0463`
   versus `35.8796`; both implementations match their respective exact mathematical
   definitions to `0.000e+00`.

2. **Exact identity between Barber bipartite modularity $Q_B$ and unipartite `igraph::modularity`.**
   For a weighted bipartite network with total edge weight $m = \sum_{i,j} W_{ij}$ and
   module-level row/column marginal sums $R_g$ and $C_g$, `igraph::modularity` uses the
   unipartite null model $k_u k_v / (2m)$ across all node pairs, whereas Barber (2007)
   uses the bipartite null model $r_i c_j / m$ across inter-guild pairs only. They satisfy
   the exact identity
   $$Q_B = Q_{\text{igraph}} + \frac{1}{4 m^2} \sum_g (R_g - C_g)^2,$$
   verified to `1.110e-16` across all four benchmark networks.

3. **Concave minimisation for $H_{2,\min}$ on continuous transportation polytopes.**
   Computing $H_2$, discrete convex $H_{2,\max}$, continuous $H_{2,\max} = H(R) + H(C)$,
   and mutual information agrees to `8.882e-16` across all empirical and synthetic webs,
   and multi-start `h2_prime` agrees to `0.000e+00` on all three empirical pollination webs
   as well as under deterministic extreme-point rules (`n_restarts = 0`) on continuous
   weights. Because global minimisation of concave entropy over general transportation
   polytopes is NP-hard, random restart schedules on synthetic continuous matrices can find
   slightly tighter vertices when `n_restarts` is increased.
