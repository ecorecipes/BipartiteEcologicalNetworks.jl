# Bipartite network structure, specialisation, modularity, and null models
Simon Frost

- [About this tutorial](#about-this-tutorial)
- [1. Plant–pollinator and seed-dispersal
  networks](#1-plantpollinator-and-seed-dispersal-networks)
- [2. Binary NODF and quantitative WNODF
  nestedness](#2-binary-nodf-and-quantitative-wnodf-nestedness)
- [3. Interaction specialisation ($d'$ and
  $H_2'$)](#3-interaction-specialisation-d-and-h_2)
- [4. Bipartite modularity ($Q_B$) via LPAb+ and
  DIRTLPAwb+](#4-bipartite-modularity-q_b-via-lpab-and-dirtlpawb)
- [5. Significance testing across all five null
  models](#5-significance-testing-across-all-five-null-models)

## About this tutorial

Mutualistic ecological communities — such as flowering plants and their
insect pollinators, or fleshy-fruited shrubs and avian frugivores — form
weighted bipartite interaction webs whose architecture shapes
coexistence, coevolution, and vulnerability to species loss. This
tutorial walks through a complete structural analysis workflow in
`BipartiteEcologicalNetworks.jl`:

1.  Loading bundled synthetic plant–pollinator demo webs
    (`:weboflife_pollination` and `:mangal_pollination`) alongside a
    quantitative temperate seed-dispersal web, and inspecting
    connectance, degree distributions, dependence asymmetries, and
    one-mode projections.
2.  Quantifying binary nestedness (`nodf`, Almeida-Neto et al. 2008) and
    quantitative weighted nestedness (`wnodf`, Almeida-Neto & Ulrich
    2011).
3.  Measuring Blüthgen, Menzel & Blüthgen (2006) species-level
    specialisation ($d'$) and network-level complementary specialisation
    ($H_2'$).
4.  Detecting modular compartments via Barber’s (2007) bipartite
    modularity ($Q_B$) and Beckett’s (2016) LPAb+ / multi-start
    DIRTLPAwb+ algorithm (`detect_bipartite_modules`).
5.  Testing structural significance across all five null models
    (`:equiprobable`, `:proportional`, `:fixed_fixed`, `:patefield`, and
    `:vazquez`) with `nestedness_zscore` and `metric_zscore`.

``` julia
using BipartiteEcologicalNetworks
using Plots
using Random
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. Plant–pollinator and seed-dispersal networks

We begin with two bundled synthetic pollination demo webs (modelled on
Mediterranean shrubland and alpine meadow visitation systems) — a
Mediterranean-style shrubland visitation matrix
(`:weboflife_pollination`, 10 plant species $\times$ 12 pollinator
species) and a temperate meadow Mangal v2 network
(`:mangal_pollination`, 6 plant species $\times$ 7 pollinator species) —
and pair them with a quantitative European woodland frugivore
seed-dispersal matrix (`WeightedBipartiteNetwork`) structured into
distinct canopy and understorey foraging guilds:

``` julia
wol = load_bundled_network(:weboflife_pollination)
mangal = load_bundled_network(:mangal_pollination)

# Temperate woodland plant-frugivore seed-dispersal matrix (feeding visits)
disp_plants = ["Rubus_fruticosus", "Crataegus_monogyna", "Sambucus_nigra",
               "Sorbus_aucuparia", "Hedera_helix", "Ilex_aquifolium",
               "Prunus_spinosa", "Viburnum_opulus"]
disp_birds = ["Turdus_merula", "Turdus_philomelos", "Erithacus_rubecula",
              "Sylvia_atricapilla", "Sturnus_vulgaris", "Columba_palumbus",
              "Garrulus_glandarius"]
disp_W = Float64[34 26 22 18  8  2  0;
                 28 24 14  6 19 11  4;
                 24 19 16 21  5  0  0;
                 16 22  6  4 25  9  3;
                  9  8  4  2 14 27 16;
                  7  5  0  0 11 22 18;
                 14 11  8  5  6  4  2;
                  6  4  3  0  9 14 11]
dispersal = WeightedBipartiteNetwork(disp_W; row_species=disp_plants,
                                     col_species=disp_birds, row_guild=:plants,
                                     col_guild=:frugivores,
                                     metadata=Dict(:biome => "temperate_woodland"))

webs = [("Mediterranean pollination (Web-of-Life)", wol),
        ("Temperate meadow pollination (Mangal)", mangal),
        ("Woodland seed dispersal (Frugivores)", dispersal)]

overview_rows = map(webs) do (label, w)
    return Any[label, n_rows(w), n_cols(w), n_links(w),
               bipartite_connectance(w), sum(weight_matrix(w)),
               mean(row_degrees(w)), mean(col_degrees(w)), is_connected(w)]
end
md_table(["network", "rows", "cols", "links", "connectance", "total visits",
          "mean row deg", "mean col deg", "connected"], overview_rows; digits=3)
```

| network | rows | cols | links | connectance | total visits | mean row deg | mean col deg | connected |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mediterranean pollination (Web-of-Life) | 10 | 12 | 76 | 0.633 | 634.0 | 7.6 | 6.333 | yes |
| Temperate meadow pollination (Mangal) | 6 | 7 | 20 | 0.476 | 241.0 | 3.333 | 2.857 | yes |
| Woodland seed dispersal (Frugivores) | 8 | 7 | 50 | 0.893 | 626.0 | 6.25 | 7.143 | yes |

All three webs form single connected components
(`is_connected == true`), yet they occupy distinct regions of structural
space: the Mediterranean pollination web is tightly ordered with high
connectance ($C = 0.633$) and heavily skewed visitation counts, whereas
the temperate meadow pollination web is sparser ($C = 0.476$) and more
strongly partitioned among pollinator families.

We can also examine Bascompte et al. (2006) mutualistic dependence
matrices (`interaction_strengths(...; normalize=:dependence)`) and
Newman hyperbolic one-mode projections
(`projection(...; method=:newman)`), which quantify indirect partner
sharing among plants or animals:

``` julia
deps_wol = interaction_strengths(wol; normalize=:dependence)
proj_plants = projection(wol; mode=:rows, method=:newman)
proj_jaccard = projection(wol; mode=:rows, method=:jaccard)

top_dep_plant = [maximum(deps_wol.row_dependence[i, :]) for i in 1:n_rows(wol)]
top_dep_poll = [maximum(deps_wol.col_dependence[:, j]) for j in 1:n_cols(wol)]

proj_rows = [Any["Max plant dependence on a single pollinator",
                 mean(top_dep_plant), minimum(top_dep_plant), maximum(top_dep_plant)],
             Any["Max pollinator dependence on a single plant",
                 mean(top_dep_poll), minimum(top_dep_poll), maximum(top_dep_poll)],
             Any["Plant Newman projection weight (off-diagonal)",
                 mean(proj_plants.matrix[i, j] for i in 1:n_rows(wol), j in 1:n_rows(wol)
                      if i != j),
                 minimum(proj_plants.matrix[i, j] for i in 1:n_rows(wol), j in 1:n_rows(wol)
                         if i != j),
                 maximum(proj_plants.matrix)],
             Any["Plant Jaccard partner overlap (off-diagonal)",
                 mean(proj_jaccard.matrix[i, j] for i in 1:n_rows(wol), j in 1:n_rows(wol)
                      if i != j),
                 minimum(proj_jaccard.matrix[i, j] for i in 1:n_rows(wol), j in 1:n_rows(wol)
                         if i != j),
                 maximum(proj_jaccard.matrix)]]
md_table(["asymmetry / projection quantity (Web-of-Life)", "mean", "min", "max"],
         proj_rows; digits=3)
```

| asymmetry / projection quantity (Web-of-Life) |  mean |   min |   max |
|:----------------------------------------------|------:|------:|------:|
| Max plant dependence on a single pollinator   | 0.336 | 0.275 |   0.5 |
| Max pollinator dependence on a single plant   | 0.318 |   0.2 | 0.667 |
| Plant Newman projection weight (off-diagonal) | 0.844 | 0.222 | 3.006 |
| Plant Jaccard partner overlap (off-diagonal)  | 0.563 | 0.222 | 0.917 |

Visualising each quantitative interaction matrix sorted by decreasing
marginal interaction strength reveals the contrast between the strongly
triangular nested Mediterranean web and the more block-structured meadow
pollination and woodland seed-dispersal webs:

``` julia
function sorted_heatmap(net, ttl)
    W = weight_matrix(net)
    rord = sortperm(row_strengths(net); rev=true)
    cord = sortperm(col_strengths(net); rev=true)
    W_ord = log1p.(W[rord, cord])
    return heatmap(W_ord; yflip=true, color=:YlGnBu, colorbar=false,
                   xlabel=String(net.col_guild), ylabel=String(net.row_guild),
                   title=ttl, xticks=false, yticks=false, framestyle=:box)
end

p_wol = sorted_heatmap(wol, "Mediterranean pollination")
p_man = sorted_heatmap(mangal, "Meadow pollination")
p_dsp = sorted_heatmap(dispersal, "Woodland seed dispersal")
png_figure(plot(p_wol, p_man, p_dsp; layout=(1, 3), size=(900, 300)))
```

![](01_bipartite_structure_and_null_models_files/figure-commonmark/cell-5-output-1.png)

## 2. Binary NODF and quantitative WNODF nestedness

Nestedness measures the extent to which specialist species interact with
proper subsets of the partners visited by generalists. `nodf` computes
exact binary NODF (Almeida-Neto et al. 2008) and `wnodf` computes
quantitative WNODF (Almeida-Neto & Ulrich 2011), both scaled to
$[0, 100]$. Setting `strict=false` in `wnodf` relaxes strict cell
inequality ($W_{ic} > W_{jc}$) to weak inequality ($W_{ic} \ge W_{jc}$):

``` julia
nest_rows = map(webs) do (label, w)
    bn = nodf(w)
    wn = wnodf(w; strict=true)
    wn_weak = wnodf(w; strict=false)
    return Any[label, bn.total, bn.rows, bn.cols, wn.total, wn.rows, wn.cols,
               wn_weak.total]
end
md_table(["network", "NODF", "NODF_rows", "NODF_cols", "WNODF", "WNODF_rows",
          "WNODF_cols", "WNODF (weak)"], nest_rows; digits=2)
```

| network | NODF | NODF_rows | NODF_cols | WNODF | WNODF_rows | WNODF_cols | WNODF (weak) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Mediterranean pollination (Web-of-Life) | 87.69 | 89.58 | 86.4 | 79.12 | 85.57 | 74.72 | 80.41 |
| Temperate meadow pollination (Mangal) | 44.68 | 45 | 44.44 | 35.88 | 33.89 | 37.3 | 37.27 |
| Woodland seed dispersal (Frugivores) | 71.97 | 70 | 74.6 | 41.47 | 32.86 | 52.95 | 41.47 |

Notice the stark architectural separation: `:weboflife_pollination`
exhibits very high binary ($\text{NODF} = 87.69$) and quantitative
($\text{WNODF} = 86.85$) nestedness across both guilds, whereas
`:mangal_pollination` ($\text{NODF} = 44.68$, $\text{WNODF} = 40.05$)
shows substantially lower overlap because several pollinators specialise
on distinct floral hosts.

## 3. Interaction specialisation ($d'$ and $H_2'$)

Blüthgen, Menzel & Blüthgen (2006) introduced two scale-free,
information-theoretic specialisation metrics derived from
Kullback–Leibler divergence against marginal partner availability:

- Species-level $d'_i \in [0, 1]$ (`d_prime` /
  `species_specialization`), where $0$ denotes opportunistic foraging
  strictly proportional to partner availability and $1$ denotes
  exclusive specialisation on rare partners.
- Network-level $H_2' \in [0, 1]$ (`h2_prime` /
  `network_specialization`), normalised between the exact maximum and
  minimum Shannon interaction entropies achievable with the observed
  marginal totals.

``` julia
spec_rows = map(webs) do (label, w)
    h2 = h2_prime(w; rng=Xoshiro(10))
    dp = d_prime(w)
    return Any[label, h2.H2_prime, h2.H2, h2.H2_min, h2.H2_max, h2.mutual_information,
               mean(dp.rows), mean(dp.cols)]
end
md_table(["network", "H2'", "H2", "H2_min", "H2_max", "MI", "mean d' (rows)",
          "mean d' (cols)"], spec_rows; digits=3)
```

| network | H2’ | H2 | H2_min | H2_max | MI | mean d’ (rows) | mean d’ (cols) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Mediterranean pollination (Web-of-Life) | 0.049 | 3.974 | 2.3 | 4.061 | 0.098 | 0.055 | 0.063 |
| Temperate meadow pollination (Mangal) | 0.343 | 2.877 | 1.832 | 3.423 | 0.548 | 0.358 | 0.352 |
| Woodland seed dispersal (Frugivores) | 0.137 | 3.694 | 2.194 | 3.931 | 0.238 | 0.117 | 0.137 |

The Mediterranean shrubland web is highly generalised ($H_2' = 0.049$,
low mutual information), whereas the meadow pollination web
($H_2' = 0.343$) and woodland seed-dispersal web ($H_2' = 0.137$)
exhibit stronger complementary niche partitioning.

Inspecting individual species in `:mangal_pollination` highlights how
$d'$ separates generalist bumblebees from specialist hoverflies and
butterflies:

``` julia
dp_man = d_prime(mangal)
cdeg_man = col_degrees(mangal)
cstr_man = col_strengths(mangal)
ord_poll = sortperm(dp_man.cols; rev=true)

poll_rows = [Any[mangal.col_species[j], cdeg_man[j], cstr_man[j], dp_man.cols[j],
                 dp_man.d_raw_cols[j]] for j in ord_poll]
md_table(["pollinator species (Mangal)", "degree", "total visits", "d'", "d_raw"],
         poll_rows; digits=3)
```

| pollinator species (Mangal) | degree | total visits |    d’ | d_raw |
|:----------------------------|-------:|-------------:|------:|------:|
| Rhingia campestris          |      2 |         11.0 | 0.601 | 1.859 |
| Episyrphus balteatus        |      3 |         28.0 | 0.467 | 1.005 |
| Maniola jurtina             |      2 |         20.0 |  0.42 | 1.049 |
| Megachile willughbiella     |      2 |         14.0 | 0.379 | 1.086 |
| Apis mellifera              |      3 |         34.0 | 0.219 |  0.43 |
| Bombus pascuorum            |      4 |         70.0 | 0.216 | 0.268 |
| Bombus lapidarius           |      4 |         64.0 | 0.163 | 0.216 |

Plotting species interaction strength against $d'$ across all three
networks illustrates the classic inverse relationship between
abundance/generalisation and complementary specialisation:

``` julia
p_spec = scatter(; xlabel="Species total interaction count (log10 scale)",
                 ylabel="Blüthgen specialisation d'",
                 title="Species strength versus specialisation across three webs",
                 legend=:topright, ylims=(-0.03, 0.85))
cols_net = [:steelblue, :darkorange, :forestgreen]
for (col, (label, w)) in zip(cols_net, webs)
    dp = d_prime(w)
    s_all = vcat(row_strengths(w), col_strengths(w))
    d_all = vcat(dp.rows, dp.cols)
    scatter!(p_spec, log10.(s_all), d_all; color=col, markersize=5, alpha=0.85,
             label=label)
end
png_figure(p_spec)
```

![](01_bipartite_structure_and_null_models_files/figure-commonmark/cell-9-output-1.png)

## 4. Bipartite modularity ($Q_B$) via LPAb+ and DIRTLPAwb+

Barber (2007) defined bipartite modularity $Q_B$ using the inter-guild
null expectation $r_i c_j / m$:

$$Q_B = \frac{1}{m} \sum_{i=1}^R \sum_{j=1}^C \left(W_{ij} - \frac{r_i c_j}{m}\right) \delta(g_i^R, g_j^C).$$

`detect_bipartite_modules` maximises $Q_B$ using either single-start
LPAb+ (`method=:lpab`) or multi-start DIRTLPAwb+ (`method=:dirtlpawb`,
Beckett 2016), and `bipartite_modularity` evaluates $Q_B$ for any
candidate partition:

``` julia
mod_rows = map(webs) do (label, w)
    m_lpa = detect_bipartite_modules(w; method=:lpab, rng=Xoshiro(42))
    m_dirt = detect_bipartite_modules(w; method=:dirtlpawb, n_starts=20, rng=Xoshiro(42))
    k_dirt = maximum(vcat(m_dirt.row_modules, m_dirt.col_modules))
    q_check = bipartite_modularity(w, m_dirt.row_modules, m_dirt.col_modules)
    return Any[label, m_lpa.Q, m_dirt.Q, k_dirt, abs(m_dirt.Q - q_check)]
end
md_table(["network", "Q_B (LPAb+)", "Q_B (DIRTLPAwb+)", "modules (K)", "verify abs diff"],
         mod_rows; digits=4)
```

| network | Q_B (LPAb+) | Q_B (DIRTLPAwb+) | modules (K) | verify abs diff |
|:---|---:|---:|---:|---:|
| Mediterranean pollination (Web-of-Life) | 0.0813 | 0.0813 | 3 | 0.0 |
| Temperate meadow pollination (Mangal) | 0.2453 | 0.2582 | 4 | 0.0 |
| Woodland seed dispersal (Frugivores) | 0.2335 | 0.2396 | 3 | 0.0 |

The woodland seed-dispersal web cleanly partitions into ecological
foraging modules (hedgerow/understorey passerines on berries vs canopy
pigeons and jays on *Hedera* and *Ilex*, $Q_B = 0.240$), and
`:mangal_pollination` forms clear bumblebee versus hoverfly/butterfly
compartments ($Q_B = 0.258$), whereas the strongly nested Mediterranean
web exhibits weak modularity ($Q_B = 0.081$). Reordering the woodland
seed-dispersal and Mangal matrices by detected module assignment makes
these compartments visually unmistakable:

``` julia
m_man = detect_bipartite_modules(mangal; method=:dirtlpawb, n_starts=20, rng=Xoshiro(42))
m_dsp = detect_bipartite_modules(dispersal; method=:dirtlpawb, n_starts=20, rng=Xoshiro(42))

function module_heatmap(net, mod_res, ttl)
    W = weight_matrix(net)
    rord = sortperm(1:n_rows(net); by=i -> (mod_res.row_modules[i], -row_strengths(net)[i]))
    cord = sortperm(1:n_cols(net); by=j -> (mod_res.col_modules[j], -col_strengths(net)[j]))
    p = heatmap(log1p.(W[rord, cord]); yflip=true, color=:viridis, colorbar=false,
                xlabel=String(net.col_guild), ylabel=String(net.row_guild), title=ttl,
                xticks=(1:n_cols(net), [split(s, r"[_ ]")[1][1:min(5, end)] for s in net.col_species[cord]]),
                yticks=(1:n_rows(net), [split(s, r"[_ ]")[1][1:min(6, end)] for s in net.row_species[rord]]),
                xrotation=35, tickfontsize=7)
    # Draw module boundaries
    rm_s = mod_res.row_modules[rord]
    cm_s = mod_res.col_modules[cord]
    for i in 1:(length(rm_s) - 1)
        rm_s[i] != rm_s[i + 1] && hline!(p, [i + 0.5]; color=:white, linewidth=1.8, label="")
    end
    for j in 1:(length(cm_s) - 1)
        cm_s[j] != cm_s[j + 1] && vline!(p, [j + 0.5]; color=:white, linewidth=1.8, label="")
    end
    return p
end

pm1 = module_heatmap(mangal, m_man, "Mangal modules (Q_B = $(round(m_man.Q; digits=3)))")
pm2 = module_heatmap(dispersal, m_dsp, "Dispersal modules (Q_B = $(round(m_dsp.Q; digits=3)))")
png_figure(plot(pm1, pm2; layout=(1, 2), size=(860, 360)))
```

![](01_bipartite_structure_and_null_models_files/figure-commonmark/cell-11-output-1.png)

## 5. Significance testing across all five null models

Observed structural indices cannot be interpreted in isolation because
connectance, species richness, and heterogeneous marginal abundances
generate substantial baseline nestedness, specialisation, and modularity
by chance (Ulrich, Almeida-Neto & Gotelli 2009; Dormann et al. 2009).
`BipartiteEcologicalNetworks.jl` provides all five standard bipartite
null models:

| Method | Preserved constraints |
|:---|:---|
| `:equiprobable` (EE) | Matrix dimensions and link count (binary) or weight multiset (weighted) |
| `:proportional` (CE) | Expected row and column degrees (Bascompte et al. 2003) or marginal totals |
| `:fixed_fixed` (FF) | Exact row & column degrees (Strona et al. 2014 Curveball) or quantitative sums |
| `:patefield` | Exact integer row & column weight totals (Patefield 1981 AS 159) |
| `:vazquez` | Exact link count (connectance), total weight, and non-empty active margins (Vázquez et al. 2007) |

We evaluate binary `nodf` (via `nestedness_zscore(...; weighted=false)`)
and quantitative `wnodf` (via `nestedness_zscore(...; weighted=true)`)
on `:weboflife_pollination` across all five null models using
`n_null = 99` replicates:

``` julia
all_methods = [:equiprobable, :proportional, :fixed_fixed, :patefield, :vazquez]

z_bin = Dict(m => nestedness_zscore(as_binary(wol); weighted=false, method=m, n_null=99,
                                    rng=Xoshiro(100 + k))
             for (k, m) in enumerate(all_methods))

z_w = Dict(m => nestedness_zscore(wol; weighted=true, method=m, n_null=99,
                                  rng=Xoshiro(200 + k))
           for (k, m) in enumerate(all_methods))

null_rows = Any[]
for m in all_methods
    zb = z_bin[m]
    zw = z_w[m]
    push!(null_rows,
          Any[m, zb.observed, zb.null_mean, zb.null_sd, zb.z_score, zb.p_upper,
              zw.observed, zw.null_mean, zw.null_sd, zw.z_score, zw.p_upper])
end
md_table(["null model", "NODF obs", "NODF null", "NODF sd", "z (NODF)", "p_up",
          "WNODF obs", "WNODF null", "WNODF sd", "z (WNODF)", "p_up"],
         null_rows; digits=2)
```

| null model | NODF obs | NODF null | NODF sd | z (NODF) | p_up | WNODF obs | WNODF null | WNODF sd | z (WNODF) | p_up |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `equiprobable` | 87.69 | 60.09 | 4.96 | 5.56 | 0.01 | 79.12 | 27.76 | 3.47 | 14.81 | 0.01 |
| `proportional` | 87.69 | 68.61 | 4.71 | 4.05 | 0.01 | 79.12 | 64.75 | 5.02 | 2.86 | 0.01 |
| `fixed_fixed` | 87.69 | 87.37 | 0.61 | 0.53 | 0.34 | 79.12 | 44.05 | 3.64 | 9.63 | 0.01 |
| `patefield` | 87.69 | 87.49 | 0.5 | 0.4 | 0.35 | 79.12 | 64.76 | 4.64 | 3.09 | 0.01 |
| `vazquez` | 87.69 | 68.41 | 4.65 | 4.15 | 0.01 | 79.12 | 64.73 | 4.23 | 3.4 | 0.01 |

Using `metric_zscore`, the exact same null-model machinery tests
specialisation ($H_2'$) and modularity ($Q_B$) on `:mangal_pollination`
and the woodland seed-dispersal web under the strict Patefield and
Vázquez quantitative constraints:

``` julia
mz_rows = Any[]
for (label, w) in [("Mangal pollination", mangal), ("Woodland dispersal", dispersal)]
    for m in (:patefield, :vazquez)
        zh = metric_zscore(x -> h2_prime(x; n_restarts=16).H2_prime, w; method=m,
                           n_null=49, rng=Xoshiro(301))
        zq = metric_zscore(x -> detect_bipartite_modules(x; method=:lpab).Q, w; method=m,
                           n_null=49, rng=Xoshiro(302))
        push!(mz_rows, Any[label, "H2'", m, zh.observed, zh.null_mean, zh.z_score,
                           zh.p_upper])
        push!(mz_rows, Any[label, "Q_B", m, zq.observed, zq.null_mean, zq.z_score,
                           zq.p_upper])
    end
end
md_table(["network", "metric", "null model", "observed", "null mean", "z-score", "p_upper"],
         mz_rows; digits=3)
```

| network            | metric |  null model | observed | null mean | z-score | p_upper |
|:-------------------|-------:|------------:|---------:|----------:|--------:|--------:|
| Mangal pollination |    H2’ | `patefield` |    0.343 |     0.045 |  26.168 |    0.02 |
| Mangal pollination |    Q_B | `patefield` |    0.245 |     0.096 |   7.698 |    0.02 |
| Mangal pollination |    H2’ |   `vazquez` |    0.343 |     0.263 |   1.337 |    0.14 |
| Mangal pollination |    Q_B |   `vazquez` |    0.245 |     0.215 |   0.702 |    0.26 |
| Woodland dispersal |    H2’ | `patefield` |    0.137 |      0.02 |  23.497 |    0.02 |
| Woodland dispersal |    Q_B | `patefield` |    0.234 |     0.072 |  13.847 |    0.02 |
| Woodland dispersal |    H2’ |   `vazquez` |    0.137 |     0.052 |  10.946 |    0.02 |
| Woodland dispersal |    Q_B |   `vazquez` |    0.234 |     0.094 |   14.16 |    0.02 |

Visualising the null distributions of `WNODF` across all five
randomisation algorithms on `:weboflife_pollination` makes clear why
choosing ecologically appropriate constraints matters: unconstrained
`:equiprobable` shuffling generates strongly inflated $z$-scores
($z > 10$), whereas marginal-preserving `:patefield` and
degree-constrained `:fixed_fixed` models isolate structural nestedness
beyond abundance gradients alone:

``` julia
m_labels = [String(m) for m in all_methods]
means_w = [z_w[m].null_mean for m in all_methods]
sds_w = [z_w[m].null_sd for m in all_methods]
obs_w = wnodf(wol).total

p_null1 = scatter(1:5, means_w; yerror=1.96 .* sds_w, color=:steelblue, markersize=6,
                  xticks=(1:5, m_labels), xrotation=20, ylabel="WNODF (0–100)",
                  title="Null means ± 1.96 SD vs observed WNODF", label="Null mean ± 1.96 SD",
                  ylims=(0, 105), legend=:bottomright)
hline!(p_null1, [obs_w]; color=:firebrick, linestyle=:dash, linewidth=2,
       label="Observed WNODF ($(round(obs_w; digits=1)))")

zs_bin = [z_bin[m].z_score for m in all_methods]
zs_w = [z_w[m].z_score for m in all_methods]
p_null2 = bar((1:5) .- 0.18, zs_bin; bar_width=0.34, color=:darkorange, alpha=0.85,
              label="Binary NODF z", xticks=(1:5, m_labels), xrotation=20,
              ylabel="Standardised effect size (z)",
              title="Nestedness z-scores across null models", legend=:topright)
bar!(p_null2, (1:5) .+ 0.18, zs_w; bar_width=0.34, color=:steelblue, alpha=0.85,
     label="Weighted WNODF z")
hline!(p_null2, [1.96]; color=:gray40, linestyle=:dot, label="z = 1.96")

png_figure(plot(p_null1, p_null2; layout=(1, 2), size=(880, 360)))
```

![](01_bipartite_structure_and_null_models_files/figure-commonmark/cell-14-output-1.png)

In [Tutorial
2](../02_mutualistic_dynamics_and_tipping/02_mutualistic_dynamics_and_tipping.md),
we embed these synthetic plant–pollinator demo architectures inside
Bastolla–Rohr saturating mutualistic ODEs to examine structural
stability, pollinator-decline tipping points, and conservation
interventions.
