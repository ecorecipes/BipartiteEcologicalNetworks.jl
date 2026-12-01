# Saturating mutualistic dynamics, structural stability, tipping points, and management
Simon Frost

- [About this tutorial](#about-this-tutorial)
- [1. Bastolla–Rohr Holling type-II mutualistic
  dynamics](#1-bastollarohr-holling-type-ii-mutualistic-dynamics)
- [2. Structural stability and feasibility
  domains](#2-structural-stability-and-feasibility-domains)
- [3. Pollinator-decline tipping points and
  hysteresis](#3-pollinator-decline-tipping-points-and-hysteresis)
- [4. Multi-dimensional resilience via
  `EcologicalInterfaces.evaluate_resilience`](#4-multi-dimensional-resilience-via-ecologicalinterfacesevaluate_resilience)
- [5. Conservation management
  interventions](#5-conservation-management-interventions)

## About this tutorial

Structural architecture alone does not tell us whether a
plant–pollinator community will persist under habitat loss, pesticide
mortality, or invasive species pressure. This tutorial connects
empirical bipartite webs to the nonlinear dynamical framework of
Bastolla et al. (2009), Rohr, Saavedra & Bascompte (2014), and Lever et
al. (2014):

1.  Parameterising and integrating Holling type-II saturating
    mutualistic ODEs (`MutualisticModel`, `simulate_mutualism`,
    `mutualistic_equilibrium`, `mutualistic_jacobian`).
2.  Measuring structural stability and feasibility domains
    (`mutualistic_feasibility_domain` / `structural_stability`) across
    mutualistic coupling gradients and against null topologies.
3.  Detecting abrupt community collapse and hysteresis under gradual
    pollinator decline (`pollinator_decline_tipping`).
4.  Evaluating all four pluggable
    `EcologicalInterfaces.evaluate_resilience` definitions
    (`StructuralStabilityResilience`, `AsymptoticResilience`,
    `TransientReactivity`, `RecoveryDebtResilience`) along a stress
    gradient.
5.  Comparing typed conservation interventions
    (`PollinatorHabitatRestoration`, `PesticideReduction`,
    `InvasiveSpeciesRemoval`, and a combined `NetworkManagementAction`)
    using the `EcologicalInterfaces` workflow (`with_parameters`,
    `apply_action`, `simulate`, `outcome`).

``` julia
using BipartiteEcologicalNetworks
using EcologicalInterfaces
using LinearAlgebra
using Plots
using Random
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. Bastolla–Rohr Holling type-II mutualistic dynamics

In the Bastolla et al. (2009) / Rohr et al. (2014) model, plant
abundances $P_i$ and pollinator abundances $A_j$ evolve under intrinsic
growth/mortality $\alpha_i$, intraguild competition $\beta_{ik}$, and
saturating mutualistic benefits with handling time $h_i$:

$$\frac{dP_i}{dt} = P_i \left(\alpha_i^P - \sum_{k=1}^R \beta_{ik}^P P_k +
\frac{\sum_{j=1}^C \gamma_{ij}^P A_j}{1 + h_i^P \sum_{j=1}^C \gamma_{ij}^P A_j}\right),$$

and symmetrically for pollinators $A_j$, where the degree trade-off
scales per-link mutualism as
$\gamma_{ij}^P = \gamma_0 W_{ij} / k_i^\delta$.

We parameterise a `MutualisticModel` directly on the Mediterranean
pollination web (`:weboflife_pollination`, 10 plants $\times$ 12
pollinators), simulate transients with the pure-Julia adaptive
Dormand–Prince 5(4) integrator (`simulate_mutualism`), and verify the
interior equilibrium and exact analytical Jacobian
(`mutualistic_equilibrium`, `mutualistic_jacobian`):

``` julia
wol = load_bundled_network(:weboflife_pollination)
u0_het = vcat(range(0.25, 0.90; length=n_rows(wol)),
              range(0.20, 0.85; length=n_cols(wol)))
model = MutualisticModel(wol; alpha_P=0.60, alpha_A=0.45, beta_intra=1.0,
                         beta_inter=0.05, gamma0=0.25, delta=0.5, h=0.20,
                         u0=u0_het, tspan=(0.0, 60.0))

sim = simulate_mutualism(model; method=:dopri5)
eq = mutualistic_equilibrium(model)
J_eq = mutualistic_jacobian(model, eq.u)
eig_J = eigvals(J_eq)

diag_rows = [Any["Converged equilibrium", eq.converged],
             Any["All species feasible (u* > 0)", eq.is_feasible],
             Any["Locally asymptotically stable", eq.is_locally_stable],
             Any["Max Newton residual (inf-norm)",
                 string(round(eq.residual; sigdigits=3))],
             Any["Dominant eigenvalue Re(lambda_max)", eq.max_real_eigval],
             Any["Total plant equilibrium biomass", sum(eq.plants)],
             Any["Total pollinator equilibrium biomass", sum(eq.animals)]]
md_table(["dynamical diagnostic (Mediterranean 22-species web)", "value"],
         diag_rows; digits=4)
```

| dynamical diagnostic (Mediterranean 22-species web) |    value |
|:----------------------------------------------------|---------:|
| Converged equilibrium                               |      yes |
| All species feasible (u\* \> 0)                     |      yes |
| Locally asymptotically stable                       |      yes |
| Max Newton residual (inf-norm)                      | 6.45e-16 |
| Dominant eigenvalue Re(lambda_max)                  |  -0.1744 |
| Total plant equilibrium biomass                     |   7.8501 |
| Total pollinator equilibrium biomass                |   7.1041 |

Plotting individual plant and pollinator abundance trajectories
alongside guild totals confirms smooth, monotone convergence toward the
globally stable interior attractor:

``` julia
p_dyn1 = plot(; xlabel="Time", ylabel="Plant biomass (P_i)",
              title="Plant guild trajectories (10 species)", legend=false)
for i in 1:n_rows(wol)
    plot!(p_dyn1, sim.t, sim.plants[i, :]; alpha=0.8, linewidth=1.6)
end

p_dyn2 = plot(; xlabel="Time", ylabel="Pollinator biomass (A_j)",
              title="Pollinator guild trajectories (12 species)", legend=false)
for j in 1:n_cols(wol)
    plot!(p_dyn2, sim.t, sim.animals[j, :]; alpha=0.8, linewidth=1.6)
end

png_figure(plot(p_dyn1, p_dyn2; layout=(1, 2), size=(860, 340)))
```

![](02_mutualistic_dynamics_and_tipping_files/figure-commonmark/cell-4-output-1.png)

## 2. Structural stability and feasibility domains

Rather than checking whether a single intrinsic growth vector $\alpha$
yields positive equilibrium abundances, Rohr, Saavedra & Bascompte
(2014) and Saavedra et al. (2017) measure the size of the entire
*feasibility domain* $\Omega$ — the fraction of the $S$-dimensional
sphere of intrinsic growth vectors supporting coexistence of all $S$
species — together with the species-normalised index
$\omega = \Omega^{1/S} \in [0, 1]$ and the angular distance
`angle_to_centroid` between $\alpha$ and the centre of the cone.

We sweep mutualistic strength $\gamma_0 \in [0.05, 0.35]$ across three
degree-trade-off exponents $\delta \in \{0.0, 0.5, 1.0\}$ on the alpine
meadow web (`:weboflife_pollination_json`, 6 plants $\times$ 6
pollinators):

``` julia
alpine = load_bundled_network(:weboflife_pollination_json)
gammas = [0.05, 0.12, 0.20, 0.28, 0.35]
deltas = [0.0, 0.5, 1.0]

ss_table = Any[]
omega_grid = zeros(length(gammas), length(deltas))
for (ig, g0) in enumerate(gammas), (id, del) in enumerate(deltas)
    m_gd = MutualisticModel(alpine; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0,
                            beta_inter=0.05, gamma0=g0, delta=del, h=0.2)
    eq_gd = mutualistic_equilibrium(m_gd)
    fd = structural_stability(m_gd; u_ref=eq_gd.u, n_samples=4000, rng=Xoshiro(77))
    omega_grid[ig, id] = fd.omega
    if del == 0.5
        push!(ss_table,
              Any[g0, fd.omega, fd.log_Omega, rad2deg(fd.angle_to_centroid),
                  fd.is_feasible_linear, fd.is_dynamically_stable])
    end
end
md_table(["gamma0 (delta = 0.5)", "omega = Omega^(1/S)", "log(Omega)",
          "angle to centroid (deg)", "linear feasible", "dynamically stable"],
         ss_table; digits=3)
```

| gamma0 (delta = 0.5) | omega = Omega^(1/S) | log(Omega) | angle to centroid (deg) | linear feasible | dynamically stable |
|:---|---:|---:|---:|---:|---:|
| 0.05 | 0.447 | -9.667 | 5.448 | yes | yes |
| 0.12 | 0.474 | -8.954 | 6.699 | yes | yes |
| 0.2 | 0.506 | -8.169 | 9.289 | yes | yes |
| 0.28 | 0.539 | -7.416 | 12.675 | yes | yes |
| 0.35 | 0.568 | -6.79 | 15.906 | yes | yes |

Stronger mutualism steadily enlarges the normalised feasibility domain
$\omega$ (from $0.447$ at $\gamma_0 = 0.05$ to $0.568$ at
$\gamma_0 = 0.35$, widening the set of environmental conditions
compatible with full coexistence) while rotating the feasibility cone
centroid away from the uniform intrinsic growth vector (from
$5.45^\circ$ to $15.91^\circ$), and a stronger degree trade-off
($\delta = 1.0$) moderates asymmetry between hubs and specialists. We
also compare the empirical alpine web against an ensemble of
degree-preserving Curveball (`:fixed_fixed`) randomisations at
$\gamma_0 = 0.25$, $\delta = 0.5$:

``` julia
m_emp = MutualisticModel(alpine; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0,
                         beta_inter=0.05, gamma0=0.25, delta=0.5, h=0.2)
fd_emp = structural_stability(m_emp; n_samples=4000, rng=Xoshiro(88))

rng_ss = Xoshiro(99)
null_omegas = Float64[]
for _ in 1:30
    nw = null_network(as_binary(alpine); method=:fixed_fixed, rng=rng_ss)
    m_n = MutualisticModel(nw; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0,
                           beta_inter=0.05, gamma0=0.25, delta=0.5, h=0.2)
    push!(null_omegas, structural_stability(m_n; n_samples=2000, rng=rng_ss).omega)
end

p_ss1 = plot(; xlabel="Mutualistic coupling strength (gamma0)",
             ylabel="Structural stability (omega = Omega^(1/S))",
             title="Feasibility domain vs mutualism & trade-off", legend=:topleft)
for (id, del) in enumerate(deltas)
    plot!(p_ss1, gammas, omega_grid[:, id]; marker=:circle, label="delta = $del")
end

p_ss2 = histogram(null_omegas; bins=10, color=:steelblue, alpha=0.75,
                  xlabel="Structural stability (omega)", ylabel="Null web count",
                  title="Empirical alpine web vs Curveball null webs",
                  label="Curveball null webs")
vline!(p_ss2, [fd_emp.omega]; color=:firebrick, linestyle=:dash, linewidth=2.2,
       label="Empirical web ($(round(fd_emp.omega; digits=3)))")

png_figure(plot(p_ss1, p_ss2; layout=(1, 2), size=(880, 350)))
```

![](02_mutualistic_dynamics_and_tipping_files/figure-commonmark/cell-6-output-1.png)

## 3. Pollinator-decline tipping points and hysteresis

When pollinators depend strongly on floral mutualism ($\alpha_A$ near
zero or negative, high mutualistic benefit $\gamma_0$ with Holling-II
saturation $h > 0$), gradual increases in pollinator mortality $d_A$
trigger an abrupt saddle-node collapse followed by a wide hysteresis
loop: reducing mortality back below the collapse point does *not*
restore the community until $d_A$ falls below a much lower recovery
threshold (Lever et al. 2014).

We run a 37-point forward–backward continuation sweep via
`pollinator_decline_tipping` on the alpine meadow web:

``` julia
model_tip = MutualisticModel(alpine; alpha_P=0.15, alpha_A=0.0, beta_intra=1.0,
                             beta_inter=0.05, gamma0=1.0, delta=0.5, h=0.30,
                             tspan=(0.0, 200.0))

drivers = collect(range(0.0, 0.90; length=37))
tip = pollinator_decline_tipping(model_tip; driver_values=drivers, tspan=(0.0, 200.0),
                                 recovery_seed=1e-4)

tip_rows = [Any["Forward collapse threshold (d_collapse)", tip.collapse_threshold],
            Any["Backward recovery threshold (d_recovery)", tip.recovery_threshold],
            Any["Hysteresis width (collapse - recovery)",
                tip.collapse_threshold - tip.recovery_threshold],
            Any["Hysteresis detected", tip.has_hysteresis],
            Any["Integrated hysteresis area", tip.hysteresis_area],
            Any["Initial pollinator biomass (d = 0)", tip.forward_animals[1]],
            Any["Collapsed pollinator biomass (d = 0.9)", tip.forward_animals[end]]]
md_table(["pollinator-decline tipping summary (Lever et al. 2014)", "value"],
         tip_rows; digits=3)
```

| pollinator-decline tipping summary (Lever et al. 2014) | value |
|:-------------------------------------------------------|------:|
| Forward collapse threshold (d_collapse)                |  0.55 |
| Backward recovery threshold (d_recovery)               | 0.275 |
| Hysteresis width (collapse - recovery)                 | 0.275 |
| Hysteresis detected                                    |   yes |
| Integrated hysteresis area                             | 0.508 |
| Initial pollinator biomass (d = 0)                     | 5.255 |
| Collapsed pollinator biomass (d = 0.9)                 |   0.0 |

The community endures pollinator decay up to
$d_{\text{collapse}} = 0.55$, where the entire pollinator guild
collapses abruptly to extinction; reversing the driver requires reducing
stress all the way back to $d_{\text{recovery}} = 0.275$ (a hysteresis
width of $0.275$) before re-colonisation restores the pollinator guild:

``` julia
p_tip1 = plot(tip.driver_values, tip.forward_animals; color=:firebrick, linewidth=2.4,
              marker=:circle, markersize=3.5, label="Forward (increasing stress)",
              xlabel="Pollinator mortality driver (d_A)",
              ylabel="Total pollinator biomass",
              title="Pollinator collapse and hysteresis loop", legend=:topright)
plot!(p_tip1, tip.driver_values, tip.backward_animals; color=:steelblue, linewidth=2.4,
      linestyle=:dash, marker=:diamond, markersize=3.5,
      label="Backward (recovery)")
vline!(p_tip1, [tip.collapse_threshold]; color=:firebrick, linestyle=:dot,
       label="Collapse ($(round(tip.collapse_threshold; digits=3)))")
vline!(p_tip1, [tip.recovery_threshold]; color=:steelblue, linestyle=:dot,
       label="Recovery ($(round(tip.recovery_threshold; digits=3)))")

p_tip2 = plot(tip.driver_values, tip.forward_richness; color=:firebrick, linewidth=2.2,
              label="Forward richness", xlabel="Pollinator mortality driver (d_A)",
              ylabel="Surviving species (plants + pollinators)",
              title="Community richness along tipping sweep",
              legend=:topright, ylims=(0, n_species(alpine) + 1))
plot!(p_tip2, tip.driver_values, tip.backward_richness; color=:steelblue, linewidth=2.2,
      linestyle=:dash, label="Backward richness")

png_figure(plot(p_tip1, p_tip2; layout=(1, 2), size=(880, 360)))
```

![](02_mutualistic_dynamics_and_tipping_files/figure-commonmark/cell-8-output-1.png)

## 4. Multi-dimensional resilience via `EcologicalInterfaces.evaluate_resilience`

Because ecological resilience is not a single scalar property,
`BipartiteEcologicalNetworks` implements all four pluggable
`EcologicalInterfaces.evaluate_resilience` definitions on
`MutualisticModel`:

- `StructuralStabilityResilience()`: species-normalised feasibility
  domain $\omega$.
- `AsymptoticResilience()`: local asymptotic return rate
  $-\max_k \operatorname{Re}(\lambda_k(J^*))$.
- `TransientReactivity()`: maximum instantaneous perturbation
  amplification $\lambda_{\max}(\tfrac{1}{2}(J^* + J^{*\top}))$ (Neubert
  & Caswell 1997).
- `RecoveryDebtResilience(; horizon=30.0, normalized=true)`: normalised
  cumulative biomass deficit following a 50% pulse shock.

We sweep moderate-to-severe pollinator stress (`pollinator_decay` from
$0.0$ to $0.45$) on the bistable alpine model using `with_parameters`
and track all four resilience dimensions prior to collapse:

``` julia
stress_grid = [0.0, 0.10, 0.20, 0.30, 0.40, 0.45]
res_rows = Any[]
ss_vals, ar_vals, tr_vals, rd_vals = Float64[], Float64[], Float64[], Float64[]

for d_stress in stress_grid
    m_s = with_parameters(model_tip, (; pollinator_decay=d_stress))
    eq_s = mutualistic_equilibrium(m_s)
    r_ss = evaluate_resilience(StructuralStabilityResilience(), m_s; u_ref=eq_s.u,
                               n_samples=3000, rng=Xoshiro(505))
    r_ar = evaluate_resilience(AsymptoticResilience(), m_s; eq=eq_s.u)
    r_tr = evaluate_resilience(TransientReactivity(), m_s; eq=eq_s.u)
    r_rd = evaluate_resilience(RecoveryDebtResilience(; horizon=30.0, normalized=true),
                               m_s; eq=eq_s.u, pulse_fraction=0.5)
    push!(ss_vals, r_ss.value)
    push!(ar_vals, r_ar.value)
    push!(tr_vals, r_tr.value)
    push!(rd_vals, r_rd.value)
    push!(res_rows,
          Any[d_stress, sum(eq_s.animals), r_ss.value, r_ar.value, r_tr.value, r_rd.value])
end
md_table(["pollinator decay", "pollinator biomass", "structural omega",
          "asymptotic return", "transient reactivity", "recovery debt"],
         res_rows; digits=3)
```

| pollinator decay | pollinator biomass | structural omega | asymptotic return | transient reactivity | recovery debt |
|:---|---:|---:|---:|---:|---:|
| 0.0 | 5.255 | 0.86 | 0.246 | -0.242 | 0.052 |
| 0.1 | 4.55 | 0.914 | 0.169 | -0.162 | 0.063 |
| 0.2 | 3.787 | 0.918 | 0.085 | -0.072 | 0.082 |
| 0.3 | 2.951 | 0.855 | 0.023 | -0.002 | 0.105 |
| 0.4 | 2.083 | 0.645 | 0.009 | 0.01 | 0.145 |
| 0.45 | 1.65 | 0.628 | 0.008 | 0.033 | 0.187 |

As pollinator mortality approaches the collapse threshold
($d_{\text{collapse}} = 0.55$), asymptotic return rate falls sharply
(critical slowing down), transient reactivity rises into the reactive
regime, and normalised recovery debt increases — providing clear
multi-dimensional early warning before abundance collapses:

``` julia
p_r1 = plot(stress_grid, ss_vals; marker=:circle, color=:steelblue, legend=false,
            xlabel="Pollinator decay", ylabel="omega",
            title="Structural stability")
p_r2 = plot(stress_grid, ar_vals; marker=:circle, color=:forestgreen, legend=false,
            xlabel="Pollinator decay", ylabel="-max Re(lambda)",
            title="Asymptotic return rate")
p_r3 = plot(stress_grid, tr_vals; marker=:circle, color=:darkorange, legend=false,
            xlabel="Pollinator decay", ylabel="r0 (reactivity)",
            title="Transient reactivity")
hline!(p_r3, [0.0]; color=:gray50, linestyle=:dot)
p_r4 = plot(stress_grid, rd_vals; marker=:circle, color=:firebrick, legend=false,
            xlabel="Pollinator decay", ylabel="Normalised debt",
            title="Recovery debt (50% pulse)")

png_figure(plot(p_r1, p_r2, p_r3, p_r4; layout=(2, 2), size=(860, 560)))
```

![](02_mutualistic_dynamics_and_tipping_files/figure-commonmark/cell-10-output-1.png)

## 5. Conservation management interventions

Finally, we place the Mediterranean plant–pollinator network
(`:weboflife_pollination`) under heavy agricultural pressure
(`pollinator_decay = 0.55`) and evaluate five typed management options
using the `EcologicalInterfaces` verbs (`apply_action`, `simulate`,
`outcome`, and `evaluate_resilience`):

1.  `no_intervention` (business-as-usual baseline).
2.  `PollinatorHabitatRestoration(; alpha_P_boost=0.18, alpha_A_boost=0.25, gamma_scale=1.18)`
    — floral wildflower margins and nesting habitat enhancement.
3.  `PesticideReduction(; decay_reduction=0.30, handling_scale=0.85)` —
    neonicotinoid phase-out reducing pollinator mortality and improving
    foraging efficiency.
4.  `InvasiveSpeciesRemoval(["Apis_mellifera"]; removal_fraction=0.75, competition_reduction=0.25)`
    — curbing managed honeybee super-competitor density to relieve
    intraguild competition on wild bees.
5.  Combined `NetworkManagementAction` pairing moderate habitat
    restoration with pesticide reduction.

``` julia
stressed_wol = with_parameters(model, (; pollinator_decay=0.55, tspan=(0.0, 120.0)))

combined_act = NetworkManagementAction(:integrated_stewardship,
                                       m -> apply_action(apply_action(m,
                                                                      PollinatorHabitatRestoration(;
                                                                                                   alpha_P_boost=0.12,
                                                                                                   alpha_A_boost=0.18,
                                                                                                   gamma_scale=1.12)),
                                                         PesticideReduction(;
                                                                            decay_reduction=0.20,
                                                                            handling_scale=0.90)))

actions = [("No intervention (BAU)", no_intervention),
           ("Habitat restoration",
            PollinatorHabitatRestoration(; alpha_P_boost=0.18, alpha_A_boost=0.25,
                                         gamma_scale=1.18)),
           ("Pesticide reduction",
            PesticideReduction(; decay_reduction=0.30, handling_scale=0.85)),
           ("Competitor suppression",
            InvasiveSpeciesRemoval(["Apis_mellifera"]; removal_fraction=0.75,
                                   competition_reduction=0.25)),
           ("Integrated stewardship", combined_act)]

mgmt_rows = Any[]
poll_bios = Float64[]
ret_rates = Float64[]
debts = Float64[]

for (label, act) in actions
    m_a = apply_action(stressed_wol, act)
    s_a = simulate(m_a)
    o_a = outcome(m_a, s_a)
    eq_a = mutualistic_equilibrium(m_a)
    ar_a = evaluate_resilience(AsymptoticResilience(), m_a; eq=eq_a.u).value
    rd_a = evaluate_resilience(RecoveryDebtResilience(; horizon=30.0, normalized=true),
                               m_a; eq=eq_a.u, pulse_fraction=0.5).value
    push!(poll_bios, o_a.pollinator_biomass)
    push!(ret_rates, ar_a)
    push!(debts, rd_a)
    push!(mgmt_rows,
          Any[label, o_a.plant_biomass, o_a.pollinator_biomass, o_a.persistence,
              ar_a, rd_a])
end
md_table(["management intervention", "plant biomass", "pollinator biomass",
          "persistence", "asymptotic return", "recovery debt"],
         mgmt_rows; digits=3)
```

| management intervention | plant biomass | pollinator biomass | persistence | asymptotic return | recovery debt |
|:---|---:|---:|---:|---:|---:|
| No intervention (BAU) | 5.983 | 2.22 | 0.864 | 0.023 | 0.071 |
| Habitat restoration | 9.746 | 6.092 | 1.0 | 0.003 | 0.038 |
| Pesticide reduction | 7.187 | 4.918 | 1.0 | 0.022 | 0.05 |
| Competitor suppression | 6.008 | 2.282 | 0.909 | 0.015 | 0.071 |
| Integrated stewardship | 9.328 | 6.816 | 1.0 | 0.04 | 0.037 |

``` julia
short_names = ["BAU", "Habitat", "Pesticide", "Competitor", "Integrated"]
p_m1 = bar(short_names, poll_bios; color=[:gray55, :forestgreen, :steelblue, :darkorange,
                                          :purple],
           legend=false, ylabel="Final pollinator biomass",
           title="Pollinator biomass by intervention", xrotation=18)
p_m2 = bar(short_names, debts; color=[:gray55, :forestgreen, :steelblue, :darkorange,
                                      :purple],
           legend=false, ylabel="Normalised recovery debt",
           title="Post-shock recovery debt (lower is better)", xrotation=18)

png_figure(plot(p_m1, p_m2; layout=(1, 2), size=(860, 350)))
```

![](02_mutualistic_dynamics_and_tipping_files/figure-commonmark/cell-12-output-1.png)

Both `PollinatorHabitatRestoration` and `PesticideReduction`
substantially outperform the stressed baseline — restoring pollinator
biomass and slashing recovery debt — while the integrated stewardship
portfolio achieves the strongest combined gains across biomass, return
rate, and post-shock recovery.

In [Tutorial
3](../03_kefi_multilayer_and_empirical_webs/03_kefi_multilayer_and_empirical_webs.md),
we extend these dynamical and robustness analyses beyond two guilds into
multi-interaction ecological networks combining trophic, facilitative,
and competitive layers.
