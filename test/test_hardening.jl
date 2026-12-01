@testset "Wave 6.3A Hardening: Rewiring, h2_prime Alias & Trajectory Verbs" begin
    @testset "BehaviouralRewiring & rewire_mutualistic_model" begin
        # Asymmetric nested network with distinct plant degrees: P1=3, P2=2, P3=1; A1=3, A2=2, A3=1
        W = [4.0 2.0 1.0;
             2.0 1.0 0.0;
             1.0 0.0 0.0]
        net = WeightedBipartiteNetwork(W; row_species=["P1", "P2", "P3"],
                                       col_species=["A1", "A2", "A3"])
        model = MutualisticModel(net; alpha_P=[0.6, 0.4, 0.2], alpha_A=[0.5, 0.4, 0.3],
                                 beta_intra=1.0, beta_inter=0.05, gamma0=0.4, delta=0.5,
                                 h=0.1, u0=[3.0, 1.0, 0.5, 2.0, 1.0, 0.5],
                                 tspan=(0.0, 100.0))

        # Keep snapshot to verify non-mutation of input model
        gP_orig = copy(model.params.gamma_P)
        gA_orig = copy(model.params.gamma_A)
        W_orig = weight_matrix(model.network)

        # 1. Zero-rate rewiring preserves exact matrices without mutating input
        rw0 = BehaviouralRewiring(0.0; rule=:abundance_weighted, target_guild=:animals)
        @test rw0 isa AbstractEcologicalAction
        m0 = rewire_mutualistic_model(model, rw0)
        @test m0.params.gamma_P == gP_orig
        @test m0.params.gamma_A == gA_orig
        @test weight_matrix(m0.network) == W_orig
        @test m0.params.gamma_A !== model.params.gamma_A

        # 2. All three rules on :animals preserve exact animal row-effort & column sums
        ab_custom = [0.2, 0.3, 4.5, 1.0, 1.0, 1.0] # P3 is most abundant!
        for rule in (:abundance_weighted, :degree_weighted, :generalist_fallback)
            act = BehaviouralRewiring(0.5; rule, target_guild=:animals)
            m_rw = rewire_mutualistic_model(model, act; abundances=ab_custom)
            # Input model strictly untouched
            @test model.params.gamma_P == gP_orig
            @test model.params.gamma_A == gA_orig
            @test weight_matrix(model.network) == W_orig
            # Animal foraging effort (row sums of gamma_A) conserved identically
            @test vec(sum(m_rw.params.gamma_A; dims=2)) ≈ vec(sum(gA_orig; dims=2)) atol = 1e-12
            # Delivered pollination per animal (col sums of gamma_P) conserved identically
            @test vec(sum(m_rw.params.gamma_P; dims=1)) ≈ vec(sum(gP_orig; dims=1)) atol = 1e-12
            # Visitation total per animal (col sums of W) conserved identically
            @test vec(sum(weight_matrix(m_rw.network); dims=1)) ≈ vec(sum(W_orig; dims=1)) atol = 1e-12
            @test all(>=(0.0), m_rw.params.gamma_A) && all(>=(0.0), m_rw.params.gamma_P)
        end

        # Specific rule direction checks:
        # :generalist_fallback shifts weight toward unique max-degree plant P1 (row 1)
        m_gf = rewire_mutualistic_model(model,
                                        BehaviouralRewiring(1.0; rule=:generalist_fallback,
                                                            target_guild=:animals))
        @test all(iszero, m_gf.params.gamma_A[:, 2])
        @test all(iszero, m_gf.params.gamma_A[:, 3])
        @test m_gf.params.gamma_A[:, 1] ≈ vec(sum(gA_orig; dims=2)) atol = 1e-12

        # :abundance_weighted with P3 dominant concentrates effort on P3
        m_ab = rewire_mutualistic_model(model,
                                        BehaviouralRewiring(1.0; rule=:abundance_weighted,
                                                            target_guild=:animals);
                                        abundances=ab_custom)
        @test m_ab.params.gamma_A[3, 3] > m_ab.params.gamma_A[3, 1]
        @test m_ab.params.gamma_A[1, :] ./ sum(m_ab.params.gamma_A[1, :]) ≈
              ab_custom[1:3] ./ sum(ab_custom[1:3]) atol = 1e-12

        # :degree_weighted proportions match plant degrees [3, 2, 1] / 6
        m_deg = rewire_mutualistic_model(model,
                                         BehaviouralRewiring(1.0; rule=:degree_weighted,
                                                             target_guild=:animals))
        @test m_deg.params.gamma_A[1, :] ./ sum(m_deg.params.gamma_A[1, :]) ≈
              [3.0, 2.0, 1.0] ./ 6.0 atol = 1e-12

        # 3. :plants and :both guild invariants
        m_pl = rewire_mutualistic_model(model,
                                        BehaviouralRewiring(0.4; rule=:degree_weighted,
                                                            target_guild=:plants))
        @test vec(sum(m_pl.params.gamma_P; dims=2)) ≈ vec(sum(gP_orig; dims=2)) atol = 1e-12
        @test vec(sum(m_pl.params.gamma_A; dims=1)) ≈ vec(sum(gA_orig; dims=1)) atol = 1e-12
        @test vec(sum(weight_matrix(m_pl.network); dims=2)) ≈ vec(sum(W_orig; dims=2)) atol = 1e-12

        m_both = rewire_mutualistic_model(model,
                                          BehaviouralRewiring(0.4; rule=:abundance_weighted,
                                                              target_guild=:both))
        @test vec(sum(m_both.params.gamma_A; dims=2)) ≈ vec(sum(gA_orig; dims=2)) atol = 1e-12
        @test vec(sum(m_both.params.gamma_P; dims=2)) ≈ vec(sum(gP_orig; dims=2)) atol = 1e-12
        @test sum(weight_matrix(m_both.network)) ≈ sum(W_orig) atol = 1e-12

        # 4. EcologicalInterfaces.apply_action delegates identically to rewire_mutualistic_model
        act = BehaviouralRewiring(; rate=0.35, rule=:abundance_weighted,
                                  target_guild=:animals)
        m_act = apply_action(model, act)
        m_dir = rewire_mutualistic_model(model, act)
        @test m_act.params.gamma_A == m_dir.params.gamma_A
        @test m_act.params.gamma_P == m_dir.params.gamma_P
        @test weight_matrix(m_act.network) == weight_matrix(m_dir.network)
        @test occursin("BehaviouralRewiring",
                       sprint(show, MIME("text/plain"), act))

        # Validation errors
        @test_throws NetworkDomainError BehaviouralRewiring(-0.1)
        @test_throws NetworkDomainError BehaviouralRewiring(1.2)
        @test_throws NetworkDomainError BehaviouralRewiring(0.3; rule=:invalid)
        @test_throws NetworkDomainError BehaviouralRewiring(0.3; target_guild=:invalid)
        @test_throws MutualismDynamicsError rewire_mutualistic_model(model, act;
                                                                     abundances=[1.0, 2.0])
    end

    @testset "Dynamic rewiring in simulate_mutualism & pollinator_decline_tipping" begin
        # 1. Bit-identical zero-rewiring parity for both :dopri5 and :rk4
        web = load_bundled_network(:weboflife_pollination_json)
        model = MutualisticModel(web; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0,
                                 beta_inter=0.05, gamma0=0.25, delta=0.5, h=0.2,
                                 tspan=(0.0, 40.0))
        sim_base_dp = simulate_mutualism(model; method=:dopri5)
        sim_rw0_dp = simulate_mutualism(model; method=:dopri5, rewiring_rate=0.0)
        @test sim_base_dp.t == sim_rw0_dp.t
        @test sim_base_dp.u == sim_rw0_dp.u

        sim_base_rk = simulate_mutualism(model; method=:rk4, dt=0.1)
        sim_rw0_rk = simulate_mutualism(model; method=:rk4, dt=0.1, rewiring_rate=0.0)
        @test sim_base_rk.t == sim_rw0_rk.t
        @test sim_base_rk.u == sim_rw0_rk.u

        # 2. Static-rule consistency: dynamic :degree_weighted matches static rewired model!
        r_test = 0.4
        sim_dyn_deg = simulate_mutualism(model; method=:rk4, dt=0.1, rewiring_rate=r_test,
                                         rewiring_rule=:degree_weighted)
        m_stat_deg = rewire_mutualistic_model(model,
                                              BehaviouralRewiring(r_test;
                                                                  rule=:degree_weighted,
                                                                  target_guild=:animals))
        sim_stat_deg = simulate_mutualism(m_stat_deg; method=:rk4, dt=0.1)
        @test sim_dyn_deg.u ≈ sim_stat_deg.u atol = 1e-12

        # 3. Dynamic abundance-weighted rewiring redirects foraging effort away from
        #    declining plants onto resilient plants (Valdovinos et al. 2013/2016),
        #    shifting the pollinator-decline collapse threshold strictly upward!
        B_shift = BipartiteNetwork(Bool[1 1 0;
                                        1 1 0;
                                        1 0 1];
                                   row_species=["P_core", "P_vuln1", "P_vuln2"],
                                   col_species=["A_gen", "A_mid", "A_spec"])
        p_shift = MutualisticODEParams(B_shift; alpha_P=[0.6, -0.55, -0.55],
                                       alpha_A=[-0.05, -0.05, -0.05],
                                       beta_intra=1.0, beta_inter=0.05, gamma0=1.5,
                                       delta=0.4, h=0.35)
        m_shift = MutualisticModel(B_shift, p_shift; u0=fill(1.2, 6), tspan=(0.0, 150.0))

        # Under stress (d_A = 0.9), vulnerable plants decline; adaptive rewiring rescues
        # pollinator biomass by reallocating wasted effort onto surviving P_core.
        m_stress = with_parameters(m_shift, (; pollinator_decay=0.9))
        s_no_rw = simulate_mutualism(m_stress; rewiring_rate=0.0)
        s_with_rw = simulate_mutualism(m_stress; rewiring_rate=0.7,
                                       rewiring_rule=:abundance_weighted)
        @test sum(s_with_rw.final_state[4:6]) > sum(s_no_rw.final_state[4:6]) + 0.2

        # Full tipping sweep: zero-rewiring parity + upward shift of collapse threshold
        drivers = collect(range(0.0, 2.2; length=45))
        tip_base = pollinator_decline_tipping(m_shift; driver_values=drivers,
                                              tspan=(0.0, 120.0), recovery_seed=1e-3)
        tip_rw0 = pollinator_decline_tipping(m_shift; driver_values=drivers,
                                             tspan=(0.0, 120.0), recovery_seed=1e-3,
                                             rewiring_rate=0.0)
        @test tip_base.forward_animals == tip_rw0.forward_animals
        @test tip_base.backward_animals == tip_rw0.backward_animals

        tip_rw = pollinator_decline_tipping(m_shift; driver_values=drivers,
                                            tspan=(0.0, 120.0), recovery_seed=1e-3,
                                            rewiring_rate=0.7,
                                            rewiring_rule=:abundance_weighted)
        @test isfinite(tip_base.collapse_threshold)
        @test isfinite(tip_rw.collapse_threshold)
        @test tip_rw.collapse_threshold > tip_base.collapse_threshold
        @test sum(tip_rw.forward_animals) > sum(tip_base.forward_animals)

        # Validation errors
        @test_throws NetworkDomainError simulate_mutualism(model; rewiring_rate=-0.1)
        @test_throws NetworkDomainError simulate_mutualism(model; rewiring_rate=0.5,
                                                           rewiring_rule=:bogus)
    end

    @testset "Lowercase h2_prime alias & EcologicalInterfaces trajectory verbs" begin
        # 1. Lowercase h2_prime alias alongside H2_prime (both non-empty and zero matrices)
        web = load_bundled_network(:weboflife_pollination)
        sp = h2_prime(web)
        sp_ns = network_specialization(web)
        @test haskey(sp, :H2_prime) && haskey(sp, :h2_prime)
        @test sp.h2_prime === sp.H2_prime
        @test sp_ns.h2_prime === sp_ns.H2_prime
        sp_zero = network_specialization(zeros(2, 2))
        @test sp_zero.H2_prime == 0.0 && sp_zero.h2_prime == 0.0

        # 2. Zero export clash with EcologicalInterfaces
        @test BipartiteEcologicalNetworks.species_trajectory ===
              EcologicalInterfaces.species_trajectory
        @test BipartiteEcologicalNetworks.final_abundance ===
              EcologicalInterfaces.final_abundance

        # 3. species_trajectory & final_abundance on MutualisticSimulation (unambiguous orientation!)
        model = MutualisticModel(web; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0,
                                 beta_inter=0.05, gamma0=0.25, delta=0.5, h=0.2,
                                 tspan=(0.0, 50.0))
        sim = simulate_mutualism(model)
        R = size(sim.plants, 1)
        C = size(sim.animals, 1)
        T = length(sim.t)

        # Verify length equals n_times (NOT n_species!) for every selector form
        p1_sym = Symbol(sim.row_species[1])
        a2_sym = Symbol(sim.col_species[2])
        traj_p1_sym = species_trajectory(sim, p1_sym)
        traj_p1_int = species_trajectory(sim, 1)
        traj_p1_tup = species_trajectory(sim, (:plants, 1))
        traj_p1_str = species_trajectory(sim, sim.row_species[1])
        @test length(traj_p1_sym) == T
        @test traj_p1_sym == traj_p1_int == traj_p1_tup == traj_p1_str
        @test traj_p1_sym == vec(sim.plants[1, :])

        traj_a2_sym = species_trajectory(sim, a2_sym)
        traj_a2_int = species_trajectory(sim, R + 2)
        traj_a2_tup = species_trajectory(sim, (:animals, 2))
        traj_a2_pol = species_trajectory(sim, (:pollinators, 2))
        @test length(traj_a2_sym) == T
        @test traj_a2_sym == traj_a2_int == traj_a2_tup == traj_a2_pol
        @test traj_a2_sym == vec(sim.animals[2, :])

        # final_abundance single-species & all-species Dict
        @test final_abundance(sim, p1_sym) == sim.final_state[1]
        @test final_abundance(sim, (:plants, 1)) == sim.final_state[1]
        @test final_abundance(sim, a2_sym) == sim.final_state[R + 2]
        @test final_abundance(sim, (:animals, 2)) == sim.final_state[R + 2]
        @test final_abundance(sim, R + 2) == sim.final_state[R + 2]

        fa_all = final_abundance(sim)
        @test fa_all isa Dict{Symbol,Float64}
        @test length(fa_all) == R + C
        @test fa_all[p1_sym] == sim.final_state[1]
        @test fa_all[a2_sym] == sim.final_state[R + 2]

        @test_throws BoundsError species_trajectory(sim, R + C + 1)
        @test_throws BoundsError species_trajectory(sim, (:plants, R + 1))
        @test_throws NetworkDomainError species_trajectory(sim, :nonexistent_sp)
        @test_throws NetworkDomainError species_trajectory(sim, (:invalid_guild, 1))
    end
end
