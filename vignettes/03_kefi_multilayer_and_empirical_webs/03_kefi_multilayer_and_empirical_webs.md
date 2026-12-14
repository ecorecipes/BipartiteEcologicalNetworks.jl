# Empirical network loaders, Kéfi multilayer communities, and extinction cascades
Simon Frost

- [About this tutorial](#about-this-tutorial)
- [1. Empirical network ingestion pipeline (Web-of-Life, Mangal,
  GloBI)](#1-empirical-network-ingestion-pipeline-web-of-life-mangal-globi)
- [2. Kéfi Chilean rocky-intertidal 3-layer
  network](#2-kéfi-chilean-rocky-intertidal-3-layer-network)
- [3. Coupled multilayer ODE simulation and layer
  ablations](#3-coupled-multilayer-ode-simulation-and-layer-ablations)
- [4. Topological versus dynamical secondary extinction
  cascades](#4-topological-versus-dynamical-secondary-extinction-cascades)

## About this tutorial

Real ecological communities rarely consist of a single interaction type:
species feed on one another, compete for space, shelter neighbours from
thermal stress, and pollinate or disperse mutualistic partners
simultaneously (Kéfi et al. 2015, 2016). This tutorial covers the
empirical data-ingestion and multilayer modelling toolkit in
`BipartiteEcologicalNetworks.jl`:

1.  Parsing empirical ecological networks offline from Web-of-Life CSV
    (`parse_weboflife_csv`), Mangal REST API v2 JSON
    (`parse_mangal_json`), and GloBI TSV (`parse_globi_tsv`), plus
    inspecting all bundled datasets (`bundled_network_names`,
    `load_bundled_network`).
2.  Analysing the 3-layer Kéfi-style Chilean rocky-intertidal network
    (`:kefi_intertidal`, 14 species across `:trophic`, `:facilitative`,
    and `:competitive` layers): `layer_connectance`,
    `multilayer_connectance`, `multiplex_degree`,
    `interlayer_degree_correlation`, `multilayer_overlap`,
    `layer_participation_coefficient`, and `multilayer_centrality`.
3.  Running coupled multilayer ODE simulations (`simulate_multilayer`)
    with layer-ablation experiments and pluggable
    `EcologicalInterfaces.evaluate_resilience` assessments.
4.  Comparing topological versus dynamical `secondary_extinctions`
    cascades and Burgos et al. (2007) robustness $R$ across both
    multilayer and bipartite communities.

``` julia
using BipartiteEcologicalNetworks
using EcologicalInterfaces
using Plots
using Random
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. Empirical network ingestion pipeline (Web-of-Life, Mangal, GloBI)

All three empirical format parsers accept raw strings or `IO` streams
offline (ideal for reproducible workflows and unit tests), while
`load_*_network` reads local files and `fetch_*_network` queries live
endpoints over stdlib `Downloads`.

We first demonstrate parsing compact inline payloads directly from
Web-of-Life CSV, Mangal v2 JSON, and multi-interaction GloBI TSV:

``` julia
# 1. Web-of-Life CSV matrix (auto-detects weighted vs binary)
wol_csv = """
,Bombus_terrestris,Apis_mellifera,Syrphus_ribesii
Trifolium_pratense,18,12,0
Centaurea_nigra,14,9,6
Leucanthemum_vulgare,4,8,11
"""
net_wol_inline = parse_weboflife_csv(wol_csv)

# 2. Mangal REST API v2 JSON object
mangal_json = """
{
  "id": 42,
  "name": "chalk_grassland_demo",
  "nodes": [
    {"id": 1, "original_name": "Thymus polytrichus", "guild": "plants"},
    {"id": 2, "original_name": "Scabiosa columbaria", "guild": "plants"},
    {"id": 10, "original_name": "Bombus lapidarius", "guild": "pollinators"},
    {"id": 11, "original_name": "Polyommatus coridon", "guild": "pollinators"}
  ],
  "interactions": [
    {"node_from": 10, "node_to": 1, "type": "pollination", "value": 15},
    {"node_from": 10, "node_to": 2, "type": "pollination", "value": 11},
    {"node_from": 11, "node_to": 2, "type": "pollination", "value": 9}
  ]
}
"""
net_mangal_inline = parse_mangal_json(mangal_json)

# 3. GloBI TSV with multiple interaction types -> auto-promotes to MultilayerEcologicalNetwork
globi_tsv = """
sourceTaxonName\tinteractionTypeName\ttargetTaxonName\tweight
Bombus terrestris\tpollinates\tTrifolium repens\t14
Apis mellifera\tpollinates\tTrifolium repens\t11
Misumena vatia\teats\tApis mellifera\t4
Trifolium repens\tfacilitates\tFestuca rubra\t3
"""
net_globi_inline = parse_globi_tsv(globi_tsv)

inline_rows = [Any["Web-of-Life CSV", string(typeof(net_wol_inline)),
                   n_species(net_wol_inline), n_links(net_wol_inline),
                   network_connectance(net_wol_inline)],
               Any["Mangal v2 JSON", string(typeof(net_mangal_inline)),
                   n_species(net_mangal_inline), n_links(net_mangal_inline),
                   network_connectance(net_mangal_inline)],
               Any["GloBI multi-type TSV", string(typeof(net_globi_inline)),
                   n_species(net_globi_inline), n_links(net_globi_inline),
                   network_connectance(net_globi_inline)]]
md_table(["inline source", "parsed Julia type", "species", "links", "connectance"],
         inline_rows; digits=3)
```

| inline source | parsed Julia type | species | links | connectance |
|:---|---:|---:|---:|---:|
| Web-of-Life CSV | BipartiteEcologicalNetworks.WeightedBipartiteNetwork | 6 | 8 | 0.889 |
| Mangal v2 JSON | BipartiteEcologicalNetworks.WeightedBipartiteNetwork | 4 | 3 | 0.75 |
| GloBI multi-type TSV | BipartiteEcologicalNetworks.MultilayerEcologicalNetwork | 5 | 6 | 0.24 |

Notice how `parse_globi_tsv` automatically recognises multiple
interaction ontologies (`pollinates`, `eats`, `facilitates`) spanning a
shared species pool and returns a `MultilayerEcologicalNetwork` with
`:mutualistic`, `:trophic`, and `:facilitative` layers
(`layer_names(net_globi_inline)` =
`[:facilitative, :mutualistic, :trophic]`).

We can also inspect all five offline synthetic demo fixtures bundled in
the package:

``` julia
bundled_rows = map(bundled_network_names()) do nm
    obj = load_bundled_network(nm)
    detail = obj isa MultilayerEcologicalNetwork ?
             "$(n_layers(obj)) layers ($(join(String.(layer_names(obj)), ", ")))" :
             "$(n_rows(obj)) $(obj.row_guild) × $(n_cols(obj)) $(obj.col_guild)"
    return Any[nm, string(nameof(typeof(obj))), n_species(obj), n_links(obj),
               network_connectance(obj), detail]
end
md_table(["fixture name", "type", "species", "links", "connectance", "structure"],
         bundled_rows; digits=3)
```

| fixture name | type | species | links | connectance | structure |
|:---|---:|---:|---:|---:|---:|
| `globi_interactions` | MultilayerEcologicalNetwork | 9 | 23 | 0.284 | 4 layers (competitive, facilitative, mutualistic, trophic) |
| `kefi_intertidal` | MultilayerEcologicalNetwork | 14 | 42 | 0.199 | 3 layers (trophic, facilitative, competitive) |
| `mangal_pollination` | WeightedBipartiteNetwork | 13 | 20 | 0.476 | 6 plants × 7 pollinators |
| `weboflife_pollination` | WeightedBipartiteNetwork | 22 | 76 | 0.633 | 10 plants × 12 pollinators |
| `weboflife_pollination_json` | WeightedBipartiteNetwork | 12 | 16 | 0.444 | 6 plants × 6 pollinators |

## 2. Kéfi Chilean rocky-intertidal 3-layer network

The bundled `:kefi_intertidal` fixture represents a 14-species
rocky-intertidal community inspired by Kéfi et al. (2015, 2016),
combining:

- **`:trophic`** (22 directed feeding links: herbivorous limpets,
  chitons, and snails on macroalgae; whelks, crabs, and sea stars on
  mussels, barnacles, and grazers).
- **`:facilitative`** (10 directed non-trophic refuge and
  habitat-modification links, driven primarily by the mussel bed
  *Perumytilus purpuratus* and kelp *Lessonia nigrescens*).
- **`:competitive`** (10 directed space-competition and algal-whiplash
  links among sessile algae, barnacles, and mussels).

``` julia
kefi = load_bundled_network(:kefi_intertidal)

lc = layer_connectance(kefi)
ov = multilayer_overlap(kefi)
ic_sp = interlayer_degree_correlation(kefi; method=:spearman)
ic_pe = interlayer_degree_correlation(kefi; method=:pearson)

layer_rows = [Any[l.name, l.kind, count(>(0.0), l.matrix), lc[l.name],
                  mean(multiplex_degree(kefi).by_layer[l.name])] for l in kefi.layers]
push!(layer_rows,
      Any[:aggregate, :union, count(>(0.0), sum(l.matrix for l in kefi.layers)),
          multilayer_connectance(kefi; mode=:aggregate),
          mean(multiplex_degree(kefi).overlapping)])
md_table(["layer", "kind", "links", "connectance", "mean degree"], layer_rows; digits=3)
```

| layer          |           kind | links | connectance | mean degree |
|:---------------|---------------:|------:|------------:|------------:|
| `trophic`      |      `trophic` |    22 |       0.112 |       3.143 |
| `facilitative` | `facilitative` |    10 |       0.051 |       1.429 |
| `competitive`  |  `competitive` |    10 |       0.051 |       1.429 |
| `aggregate`    |        `union` |    39 |       0.199 |       5.571 |

We next inspect interlayer overlap and Spearman/Pearson degree
correlations across layer pairs:

``` julia
lnames = layer_names(kefi)
pair_rows = Any[]
for a in 1:(length(lnames) - 1), b in (a + 1):length(lnames)
    la, lb = lnames[a], lnames[b]
    push!(pair_rows,
          Any["$la – $lb", ov.pairwise_overlap[a, b],
              multilayer_overlap(kefi; layer1=la, layer2=lb, undirected=true),
              ic_sp.matrix[a, b], ic_pe.matrix[a, b]])
end
md_table(["layer pair", "directed Jaccard overlap", "undirected overlap",
          "Spearman r_deg", "Pearson r_deg"], pair_rows; digits=3)
```

| layer pair | directed Jaccard overlap | undirected overlap | Spearman r_deg | Pearson r_deg |
|:---|---:|---:|---:|---:|
| trophic – facilitative | 0.103 | 0.103 | -0.314 | -0.281 |
| trophic – competitive | 0.0 | 0.0 | -0.485 | -0.405 |
| facilitative – competitive | 0.0 | 0.059 | 0.119 | 0.287 |

Global directed edge overlap across layers is low (0.077), showing that
feeding, facilitation, and space competition link mostly *distinct*
pairs of species. Moreover, degree correlations are negative between
`:trophic` and non-trophic layers (because mobile predators and grazers
have high trophic degree but little or no sessile space competition) and
positive between `:facilitative` and `:competitive` layers (because
sessile foundation species both compete for rock space and shelter
neighbours).

Computing Battiston et al. (2014) multiplex participation
$P_i \in [0, 1]$ and De Domenico et al. (2015) supra-adjacency
versatility centrality ranks the ecosystem engineers and keystone
predators of the intertidal web:

``` julia
md = multiplex_degree(kefi)
part = layer_participation_coefficient(kefi)
vers = multilayer_centrality(kefi; method=:versatility)
deg_c = multilayer_centrality(kefi; method=:degree)

ord_sp = sortperm(vers; rev=true)
sp_rows = [Any[kefi.species[i], md.by_layer[:trophic][i], md.by_layer[:facilitative][i],
               md.by_layer[:competitive][i], md.total[i], part[i], vers[i], deg_c[i]]
           for i in ord_sp]
md_table(["species", "k_troph", "k_facil", "k_comp", "k_total", "participation P_i",
          "versatility", "degree cent."], sp_rows; digits=3)
```

| species | k_troph | k_facil | k_comp | k_total | participation P_i | versatility | degree cent. |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Perumytilus_purpuratus | 3 | 5 | 3 | 11 | 0.967 | 0.09 | 0.131 |
| Lessonia_nigrescens | 2 | 4 | 3 | 9 | 0.963 | 0.078 | 0.107 |
| Jehlius_cirratus | 3 | 2 | 4 | 9 | 0.963 | 0.077 | 0.107 |
| Ulva_rigida | 3 | 0 | 4 | 7 | 0.735 | 0.074 | 0.083 |
| Heliaster_helianthus | 6 | 0 | 0 | 6 | 0.0 | 0.073 | 0.071 |
| Mazzaella_laminarioides | 3 | 1 | 3 | 7 | 0.918 | 0.071 | 0.083 |
| Tegula_atra | 4 | 1 | 0 | 5 | 0.48 | 0.069 | 0.06 |
| Fissurella_crassa | 4 | 1 | 0 | 5 | 0.48 | 0.069 | 0.06 |
| Concholepas_concholepas | 4 | 1 | 0 | 5 | 0.48 | 0.068 | 0.06 |
| Acanthocyclus_gayi | 4 | 1 | 0 | 5 | 0.48 | 0.067 | 0.06 |
| Chiton_granosis | 3 | 1 | 0 | 4 | 0.562 | 0.067 | 0.048 |
| Scurria_zebrina | 3 | 1 | 0 | 4 | 0.562 | 0.066 | 0.048 |
| Lithothamnion_sp | 1 | 2 | 0 | 3 | 0.667 | 0.065 | 0.036 |
| Notochthamalus_scabrosus | 1 | 0 | 3 | 4 | 0.562 | 0.064 | 0.048 |

*Perumytilus purpuratus* (the bed-forming mussel), *Lessonia nigrescens*
(bull kelp), and *Jehlius cirratus* (barnacle) stand out simultaneously
with the highest participation coefficients ($P_i > 0.85$) and highest
multilayer versatility — whereas the apex sea star *Heliaster
helianthus* has high trophic degree ($k_{\text{troph}} = 6$) yet zero
participation ($P_i = 0.0$) because it interacts exclusively in the
trophic layer:

``` julia
short_sp = [split(s, '_')[1][1:min(8, end)] for s in kefi.species]
k_t = md.by_layer[:trophic][ord_sp]
k_f = md.by_layer[:facilitative][ord_sp]
k_c = md.by_layer[:competitive][ord_sp]

p_ml1 = bar(1:n_species(kefi), k_t; color=:steelblue, label="Trophic",
            xticks=(1:n_species(kefi), short_sp[ord_sp]), xrotation=40, tickfontsize=7,
            ylabel="Layer degree", title="Multiplex degree profile (ranked by versatility)",
            legend=:topright)
bar!(p_ml1, 1:n_species(kefi), k_t .+ k_f; fillrange=k_t, color=:forestgreen,
     label="Facilitative")
bar!(p_ml1, 1:n_species(kefi), k_t .+ k_f .+ k_c; fillrange=k_t .+ k_f, color=:firebrick,
     label="Competitive")

p_ml2 = scatter(part, vers; markersize=4 .+ 0.7 .* md.total, color=:steelblue, alpha=0.85,
                xlabel="Multiplex participation coefficient (P_i)",
                ylabel="Supra-adjacency versatility centrality",
                title="Engineers vs single-layer specialists",
                legend=false, xlims=(-0.08, 1.08), ylims=(0.062, 0.094))
label_specs = [("Perumytilus_purpuratus", "Perumytilus", -0.05, 0.0005, :right, :gray20),
               ("Lessonia_nigrescens", "Lessonia", -0.05, 0.0022, :right, :gray20),
               ("Jehlius_cirratus", "Jehlius", -0.05, -0.0020, :right, :gray20),
               ("Ulva_rigida", "Ulva", 0.0, 0.0025, :center, :gray20),
               ("Heliaster_helianthus", "Heliaster", 0.04, 0.0005, :left, :firebrick)]
for (sp_name, lbl, dx, dy, align, col) in label_specs
    idx = findfirst(==(sp_name), kefi.species)
    annotate!(p_ml2, part[idx] + dx, vers[idx] + dy, Plots.text(lbl, 8, align, col))
end

png_figure(plot(p_ml1, p_ml2; layout=(1, 2), size=(900, 380)))
```

![](03_kefi_multilayer_and_empirical_webs_files/figure-commonmark/cell-8-output-1.png)

## 3. Coupled multilayer ODE simulation and layer ablations

`simulate_multilayer` integrates coupled Holling-II trophic predation,
saturating non-trophic facilitation, and competitive inhibition
simultaneously across all layers of `kefi`. To isolate the dynamical
role of non-trophic interactions, we compare three scenarios wrapped as
`MultilayerScenarioProblem` instances:

1.  **Full 3-layer web** (`trophic = 1.0`, `facilitative = 1.0`,
    `competitive = 1.0`).
2.  **Trophic + competitive only** (facilitation removed:
    `facilitative = 0.0`).
3.  **Trophic only** (both non-trophic layers removed:
    `facilitative = 0.0`, `competitive = 0.0`).

``` julia
p_base = MultilayerODEParams(kefi; r_basal=1.1, r_consumer=-0.08, self_regulation=1.0,
                             trophic_efficiency=0.50, trophic_handling=0.15,
                             facilitation_handling=0.20)
prob_full = MultilayerScenarioProblem(kefi, p_base; tspan=(0.0, 150.0))
prob_nofac = with_parameters(prob_full,
                             (; layer_weights=Dict(:facilitative => 0.0)))
prob_troph = with_parameters(prob_full,
                             (; layer_weights=Dict(:facilitative => 0.0,
                                                   :competitive => 0.0)))

scenarios = [("Full 3-layer community", prob_full),
             ("No facilitation (trophic + comp)", prob_nofac),
             ("Trophic layer only", prob_troph)]

sim_map = Dict{String,MultilayerSimulation}()
scen_rows = Any[]
for (label, prob) in scenarios
    s = simulate(prob)
    sim_map[label] = s
    o = outcome(prob, s)
    ar = evaluate_resilience(AsymptoticResilience(), prob; eq=s.final_state).value
    tr = evaluate_resilience(TransientReactivity(), prob; eq=s.final_state).value
    rd = evaluate_resilience(RecoveryDebtResilience(; horizon=30.0, normalized=true),
                             prob; eq=s.final_state, pulse_fraction=0.5).value
    push!(scen_rows, Any[label, o.total_biomass, o.richness, o.persistence, ar, tr, rd])
end
md_table(["multilayer scenario", "total biomass", "richness", "persistence",
          "asymptotic return", "reactivity", "recovery debt"],
         scen_rows; digits=3)
```

| multilayer scenario | total biomass | richness | persistence | asymptotic return | reactivity | recovery debt |
|:---|---:|---:|---:|---:|---:|---:|
| Full 3-layer community | 7.422 | 14.0 | 1.0 | 0.286 | -0.179 | 0.029 |
| No facilitation (trophic + comp) | 6.325 | 14.0 | 1.0 | 0.08 | -0.034 | 0.032 |
| Trophic layer only | 8.152 | 14.0 | 1.0 | 0.075 | -0.027 | 0.027 |

Removing non-trophic facilitation substantially reduces total standing
biomass and slows asymptotic return rate — whereas removing space
competition artificially inflates basal biomass — confirming Kéfi et
al.’s (2016) finding that food-web-only models misestimate both
community biomass and dynamical stability when non-trophic interactions
are omitted:

``` julia
s_full = sim_map["Full 3-layer community"]
s_nofac = sim_map["No facilitation (trophic + comp)"]
s_troph = sim_map["Trophic layer only"]

p_ode1 = plot(s_full.t, vec(sum(s_full.u; dims=1)); color=:steelblue, linewidth=2.4,
              label="Full 3-layer", xlabel="Time", ylabel="Total community biomass",
              title="Multilayer total biomass trajectories", legend=:bottomright)
plot!(p_ode1, s_nofac.t, vec(sum(s_nofac.u; dims=1)); color=:firebrick, linestyle=:dash,
      linewidth=2.2, label="No facilitation")
plot!(p_ode1, s_troph.t, vec(sum(s_troph.u; dims=1)); color=:darkorange, linestyle=:dot,
      linewidth=2.2, label="Trophic only")

bio_diff = s_full.final_state .- s_nofac.final_state
bar_cols = [d >= 0 ? :forestgreen : :firebrick for d in bio_diff]
p_ode2 = bar(1:n_species(kefi), bio_diff; color=bar_cols, legend=false,
             xticks=(1:n_species(kefi), short_sp), xrotation=40, tickfontsize=7,
             ylabel="Biomass gain from facilitation",
             title="Per-species effect of non-trophic facilitation")
hline!(p_ode2, [0.0]; color=:black, linewidth=1)

png_figure(plot(p_ode1, p_ode2; layout=(1, 2), size=(900, 360)))
```

![](03_kefi_multilayer_and_empirical_webs_files/figure-commonmark/cell-10-output-1.png)

## 4. Topological versus dynamical secondary extinction cascades

`secondary_extinctions` quantifies network robustness $R \in [0, 1]$
(the area under the secondary-extinction survival curve; Burgos et
al. 2007) under both topological dependency rules and full ODE dynamics.

On `:kefi_intertidal`, we compare three topological removal rules
(`:most_connected` targeted hubs, `:least_connected`, and `:random`
averaged over 20 replicates) for trophic-only obligate dependencies
(`obligate_layers=[:trophic]`) versus dual trophic-plus-facilitative
obligate dependencies (`obligate_layers=[:trophic, :facilitative]`),
alongside full coupled ODE dynamical extinctions (`mode=:dynamical`):

``` julia
c_top_hi = secondary_extinctions(kefi; strategy=:most_connected, mode=:topological,
                                 obligate_layers=[:trophic])
c_top_lo = secondary_extinctions(kefi; strategy=:least_connected, mode=:topological,
                                 obligate_layers=[:trophic])
c_top_dual = secondary_extinctions(kefi; strategy=:most_connected, mode=:topological,
                                   obligate_layers=[:trophic, :facilitative])
c_dyn_hi = secondary_extinctions(kefi; strategy=:most_connected, mode=:dynamical,
                                 params=p_base, tspan=(0.0, 100.0),
                                 extinction_threshold=1e-3)

rand_robs = [secondary_extinctions(kefi; strategy=:random, mode=:topological,
                                   obligate_layers=[:trophic], rng=Xoshiro(700 + k)).robustness
             for k in 1:20]

casc_rows = [Any["Topological (trophic obligate), most connected",
                 c_top_hi.total_secondary, c_top_hi.robustness],
             Any["Topological (trophic + facil obligate), most connected",
                 c_top_dual.total_secondary, c_top_dual.robustness],
             Any["Topological (trophic obligate), least connected",
                 c_top_lo.total_secondary, c_top_lo.robustness],
             Any["Topological (trophic obligate), random (20 reps)",
                 "-", mean(rand_robs)],
             Any["Dynamical ODE (full 3-layer), most connected",
                 c_dyn_hi.total_secondary, c_dyn_hi.robustness]]
md_table(["Kéfi intertidal cascade regime", "secondary extinctions", "robustness R"],
         casc_rows; digits=3)
```

| Kéfi intertidal cascade regime | secondary extinctions | robustness R |
|:---|---:|---:|
| Topological (trophic obligate), most connected | 4 | 0.413 |
| Topological (trophic + facil obligate), most connected | 7 | 0.23 |
| Topological (trophic obligate), least connected | 0 | 0.5 |
| Topological (trophic obligate), random (20 reps) | \- | 0.471 |
| Dynamical ODE (full 3-layer), most connected | 5 | 0.388 |

We also contrast topological versus dynamical secondary extinctions on
the Mediterranean plant–pollinator network (`:weboflife_pollination`),
where removing generalist plants first triggers far steeper pollinator
loss than removing specialist plants first:

``` julia
wol = load_bundled_network(:weboflife_pollination)
wol_hi = secondary_extinctions(wol; remove_guild=:rows, strategy=:most_connected)
wol_lo = secondary_extinctions(wol; remove_guild=:rows, strategy=:least_connected)
wol_rand = mean(secondary_extinctions(wol; remove_guild=:rows, strategy=:random,
                                      rng=Xoshiro(800 + k)).robustness for k in 1:30)

m_wol_casc = MutualisticModel(wol; alpha_P=0.25, alpha_A=-0.05, beta_intra=1.0,
                              beta_inter=0.05, gamma0=0.45, delta=0.5, h=0.25,
                              tspan=(0.0, 100.0))
wol_dyn = secondary_extinctions(m_wol_casc; strategy=:most_connected, tspan=(0.0, 100.0),
                                extinction_threshold=1e-3)

bip_rows = [Any["Bipartite topological (most-connected plants)", wol_hi.total_secondary,
                wol_hi.robustness],
            Any["Bipartite topological (least-connected plants)", wol_lo.total_secondary,
                wol_lo.robustness],
            Any["Bipartite topological (random plants, 30 reps)", "-", wol_rand],
            Any["Mutualistic ODE dynamical (most-connected species)",
                wol_dyn.total_secondary, wol_dyn.robustness]]
md_table(["Mediterranean pollination cascade regime", "secondary extinctions",
          "robustness R"], bip_rows; digits=3)
```

| Mediterranean pollination cascade regime | secondary extinctions | robustness R |
|:---|---:|---:|
| Bipartite topological (most-connected plants) | 12 | 0.675 |
| Bipartite topological (least-connected plants) | 12 | 0.95 |
| Bipartite topological (random plants, 30 reps) | \- | 0.872 |
| Mutualistic ODE dynamical (most-connected species) | 6 | 0.314 |

Plotting the Burgos et al. (2007) survival curves for both systems
highlights two core ecological lessons: (i) including obligate
non-trophic facilitation substantially lowers topological robustness
when foundation species are lost first, and (ii) dynamical ODE cascades
differ qualitatively from pure link-loss graphs because competitive
release and saturating benefits can either buffer or accelerate
secondary extinctions:

``` julia
frac_kefi = collect(0:n_species(kefi)) ./ n_species(kefi)
p_c1 = plot(frac_kefi, c_top_hi.surviving_fraction; color=:firebrick, linewidth=2.2,
            label="Topological (trophic, hubs)", xlabel="Fraction of species removed",
            ylabel="Surviving community fraction",
            title="Kéfi intertidal robustness curves", legend=:topright)
plot!(p_c1, frac_kefi, c_top_dual.surviving_fraction; color=:purple, linestyle=:dash,
      linewidth=2.2, label="Topological (trophic + facil, hubs)")
plot!(p_c1, frac_kefi, c_top_lo.surviving_fraction; color=:forestgreen, linestyle=:dot,
      linewidth=2.2, label="Topological (trophic, specialists)")
plot!(p_c1, frac_kefi, c_dyn_hi.surviving_fraction; color=:steelblue, linewidth=2.4,
      label="Dynamical ODE (full 3-layer, hubs)")

frac_wol = collect(0:n_rows(wol)) ./ n_rows(wol)
frac_wol_all = collect(0:n_species(wol)) ./ n_species(wol)
p_c2 = plot(frac_wol, wol_hi.surviving_fraction; color=:firebrick, linewidth=2.2,
            label="Topological (hub plants first)",
            xlabel="Fraction of targeted guild removed",
            ylabel="Surviving partner / community fraction",
            title="Mediterranean pollination robustness curves", legend=:bottomleft)
plot!(p_c2, frac_wol, wol_lo.surviving_fraction; color=:forestgreen, linestyle=:dash,
      linewidth=2.2, label="Topological (specialist plants first)")
plot!(p_c2, frac_wol_all, wol_dyn.surviving_fraction; color=:steelblue, linewidth=2.4,
      label="Dynamical mutualistic ODE (hubs first)")

png_figure(plot(p_c1, p_c2; layout=(1, 2), size=(900, 360)))
```

![](03_kefi_multilayer_and_empirical_webs_files/figure-commonmark/cell-13-output-1.png)

See [Tutorial
1](../01_bipartite_structure_and_null_models/01_bipartite_structure_and_null_models.md)
for bipartite nestedness, specialisation, modularity, and null models,
and [Tutorial
2](../02_mutualistic_dynamics_and_tipping/02_mutualistic_dynamics_and_tipping.md)
for saturating mutualistic stability, hysteresis, and conservation
actions.
