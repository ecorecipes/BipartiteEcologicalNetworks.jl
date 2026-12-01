@testset "Kéfi multilayer ecological networks, ODEs, and cascades" begin
    kefi = load_bundled_network(:kefi_intertidal)
    @test kefi isa MultilayerEcologicalNetwork
    @test n_species(kefi) == 14
    @test n_layers(kefi) == 3
    @test layer_names(kefi) == [:trophic, :facilitative, :competitive]
    @test is_connected(kefi)

    # Connectance metrics
    lc = layer_connectance(kefi)
    @test lc[:trophic] ≈ count(>(0.0), get_layer(kefi, :trophic).matrix) / 14^2
    @test 0.0 < multilayer_connectance(kefi; mode=:aggregate) <= 1.0
    @test multilayer_connectance(kefi; mode=:mean) ≈ mean(values(lc))
    @test 0.0 < multilayer_connectance(kefi; mode=:supra) <= 1.0
    @test network_connectance(kefi) ≈ multilayer_connectance(kefi; mode=:aggregate)

    # Multiplex degree & degree distribution
    md = multiplex_degree(kefi; direction=:total)
    @test length(md.total) == 14
    @test md.total ==
          md.by_layer[:trophic] .+ md.by_layer[:facilitative] .+
          md.by_layer[:competitive]
    @test all(md.overlapping .<= md.total)
    @test sum(values(degree_distribution(kefi))) == 14

    # Interlayer degree correlation
    rho_tf = interlayer_degree_correlation(kefi, :trophic, :facilitative; method=:spearman)
    @test -1.0 <= rho_tf <= 1.0
    corr_all = interlayer_degree_correlation(kefi; method=:pearson)
    @test size(corr_all.matrix) == (3, 3)
    @test all(i -> corr_all.matrix[i, i] == 1.0, 1:3)

    # Multilayer overlap
    ov = multilayer_overlap(kefi)
    @test 0.0 <= ov.global_overlap <= 1.0
    @test size(ov.pairwise_overlap) == (3, 3)
    @test multilayer_overlap(kefi; layer1=:trophic, layer2=:facilitative) ≈
          ov.pairwise_overlap[1, 2]

    # Participation coefficient boundary identities
    # Species active equally in 2 layers -> P = 1.0; species active in only 1 layer -> P = 0.0
    M1 = [0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]
    M2 = [0.0 0.0 1.0; 0.0 0.0 0.0; 1.0 0.0 0.0]
    ml_part = MultilayerEcologicalNetwork(["hub", "only1", "only2"],
                                          [:mutualistic => M1, :facilitative => M2])
    P = layer_participation_coefficient(ml_part)
    @test P[1] ≈ 1.0 atol = 1e-12
    @test P[2] ≈ 0.0 atol = 1e-12
    @test P[3] ≈ 0.0 atol = 1e-12

    P_kefi = layer_participation_coefficient(kefi)
    @test all(x -> 0.0 <= x <= 1.0, P_kefi)

    # Multilayer centrality
    c_vers = multilayer_centrality(kefi; method=:versatility)
    c_deg = multilayer_centrality(kefi; method=:degree)
    @test sum(c_vers) ≈ 1.0 atol = 1e-10
    @test sum(c_deg) ≈ 1.0 atol = 1e-10
    @test all(>(0.0), c_vers)

    # Exact analytical multilayer_jacobian vs central finite differences across all layer kinds
    M_tr = [0.0 0.0 0.0 0.0; 0.4 0.0 0.0 0.0; 0.0 0.3 0.0 0.0; 0.2 0.0 0.0 0.0]
    M_mu = [0.0 0.0 0.0 0.25; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.25 0.0 0.0 0.0]
    M_fa = [0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.2; 0.0 0.0 0.0 0.0; 0.15 0.0 0.0 0.0]
    M_co = [0.0 0.0 0.0 0.1; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.1 0.0 0.0 0.0]
    ml4 = MultilayerEcologicalNetwork(["plant", "herb", "pred", "mut"],
                                      [:trophic => M_tr, :mutualistic => M_mu,
                                       :facilitative => M_fa, :competitive => M_co])
    p4 = MultilayerODEParams([0.9, -0.05, -0.05, 0.5], [1.0, 0.8, 0.9, 1.0];
                             trophic_efficiency=0.5, trophic_handling=0.15,
                             mutualism_handling=0.2, facilitation_handling=0.25)
    u_t = [0.8, 0.5, 0.3, 0.7]
    J_ana = multilayer_jacobian(ml4, p4, u_t)
    eps_fd = 1e-6
    J_fd = Matrix{Float64}(undef, 4, 4)
    dup = zeros(4)
    dum = zeros(4)
    for j in 1:4
        up = copy(u_t)
        um = copy(u_t)
        up[j] += eps_fd
        um[j] -= eps_fd
        multilayer_rhs!(dup, up, ml4, p4, 0.0)
        multilayer_rhs!(dum, um, ml4, p4, 0.0)
        J_fd[:, j] .= (dup .- dum) ./ (2 * eps_fd)
    end
    @test J_ana ≈ J_fd atol = 1e-7

    # Coupled multilayer ODE simulation (both :dopri5 and :rk4)
    sim_dp = simulate_multilayer(kefi; tspan=(0.0, 120.0), method=:dopri5)
    sim_rk = simulate_multilayer(kefi; tspan=(0.0, 120.0), method=:rk4, dt=0.05)
    @test sim_dp isa MultilayerSimulation
    @test sim_dp.final_state ≈ sim_rk.final_state atol = 1e-3
    @test all(>=(0.0), sim_dp.final_state)

    # Secondary extinction cascades (bipartite topological, multilayer topological & dynamical, mutualistic dynamical)
    web = load_bundled_network(:weboflife_pollination)
    ext_hub = secondary_extinctions(web; remove_guild=:rows, strategy=:most_connected)
    ext_periph = secondary_extinctions(web; remove_guild=:rows, strategy=:least_connected)
    @test ext_hub.robustness <= ext_periph.robustness
    @test ext_hub.surviving_fraction[1] == 1.0
    @test ext_hub.surviving_fraction[end] == 0.0

    # Multilayer topological cascade: removing all basal algae causes consumer collapse
    ext_kefi_top = secondary_extinctions(kefi;
                                         removed=["Ulva_rigida", "Mazzaella_laminarioides",
                                                  "Lessonia_nigrescens",
                                                  "Lithothamnion_sp"],
                                         mode=:topological, obligate_layers=[:trophic])
    @test ext_kefi_top.total_secondary > 0

    # Multilayer dynamical cascade
    ext_ml_dyn = secondary_extinctions(ml4; removed=["plant"], mode=:dynamical, params=p4,
                                       tspan=(0.0, 100.0))
    @test length(ext_ml_dyn.removed_species) == 1
    @test 0.0 <= ext_ml_dyn.robustness <= 1.0

    # Mutualistic dynamical cascade: obligate mutualists go extinct when partners are removed
    m_small = MutualisticModel(BipartiteNetwork(Bool[1 1; 1 0]); alpha_P=-0.2, alpha_A=-0.2,
                               gamma0=2.0, delta=0.2, h=0.2, u0=fill(1.5, 4))
    ext_mut = secondary_extinctions(m_small; removed=[1, 2], tspan=(0.0, 120.0))
    @test ext_mut.total_secondary >= 2
end
