@testset "EcologicalInterfaces verbs, pluggable resilience, Tables, and show" begin
    web = load_bundled_network(:weboflife_pollination_json)
    model = MutualisticModel(web; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0, beta_inter=0.05,
                             gamma0=0.25, delta=0.5, h=0.2, tspan=(0.0, 120.0))

    # 1. EcologicalInterfaces model-to-decision adapter verbs on MutualisticModel
    m_param = with_parameters(model, (; pollinator_decay=0.35, gamma_scale=1.1))
    @test m_param.params.alpha_A ≈ model.params.alpha_A .- 0.35
    @test m_param.params.gamma_P ≈ model.params.gamma_P .* 1.1
    # Must not mutate original model
    @test model.params.alpha_A[1] == 0.5

    m_bau = apply_action(m_param, no_intervention)
    m_hab = apply_action(m_param,
                         PollinatorHabitatRestoration(; alpha_A_boost=0.3,
                                                      alpha_P_boost=0.2,
                                                      gamma_scale=1.2))
    m_pest = apply_action(m_param,
                          PesticideReduction(; decay_reduction=0.3,
                                             handling_scale=0.85))
    m_rem = apply_action(m_param,
                         InvasiveSpeciesRemoval(["Bombus_alpinus"];
                                                removal_fraction=1.0))
    m_cust = apply_action(m_param,
                          NetworkManagementAction(:boost,
                                                  x -> with_parameters(x,
                                                                       (;
                                                                        alpha_A_shift=0.2))))
    @test m_rem.u0[n_rows(web) + findfirst(==("Bombus_alpinus"), web.col_species)] == 0.0

    o_bau = outcome(m_bau, simulate(m_bau))
    o_hab = outcome(m_hab, simulate(m_hab))
    o_pest = outcome(m_pest, simulate(m_pest))
    o_cust = outcome(m_cust, simulate(m_cust))
    @test o_hab.pollinator_biomass > o_bau.pollinator_biomass
    @test o_pest.pollinator_biomass > o_bau.pollinator_biomass
    @test o_cust.pollinator_biomass > o_bau.pollinator_biomass
    @test 0.0 <= o_hab.persistence <= 1.0

    # 2. EcologicalInterfaces verbs on MultilayerEcologicalNetwork & MultilayerScenarioProblem
    kefi = load_bundled_network(:kefi_intertidal)
    prob_ml = MultilayerScenarioProblem(kefi; tspan=(0.0, 100.0))
    prob_ml2 = with_parameters(prob_ml, (; r_shift=0.1))
    prob_ml_hab = apply_action(prob_ml2,
                               PollinatorHabitatRestoration(; alpha_P_boost=0.1,
                                                            alpha_A_boost=0.1))
    sim_ml = simulate(prob_ml_hab)
    out_ml = outcome(prob_ml_hab, sim_ml)
    @test out_ml.total_biomass > 0.0
    @test 0.0 <= out_ml.persistence <= 1.0
    # Direct verbs on MultilayerEcologicalNetwork
    @test outcome(kefi, simulate(kefi; tspan=(0.0, 60.0))).total_biomass > 0.0

    # 3. Pluggable EcologicalInterfaces.evaluate_resilience (all 4 definitions!)
    # (a) StructuralStabilityResilience on MutualisticModel
    est_ss = evaluate_resilience(StructuralStabilityResilience(), model; n_samples=2000,
                                 rng=Xoshiro(10))
    fd_ref = mutualistic_feasibility_domain(model; n_samples=2000, rng=Xoshiro(10))
    @test est_ss isa ResilienceEstimate{StructuralStabilityResilience}
    @test est_ss.endpoint === :structural_feasibility
    @test est_ss.value ≈ fd_ref.omega atol = 1e-12
    @test est_ss.metadata.Omega ≈ fd_ref.Omega atol = 1e-12
    @test est_ss.metadata.is_dynamically_stable

    # (b) AsymptoticResilience on MutualisticModel
    eq = mutualistic_equilibrium(model)
    J = mutualistic_jacobian(model, eq.u)
    est_ar = evaluate_resilience(AsymptoticResilience(), model; eq=eq.u)
    @test est_ar isa ResilienceEstimate{AsymptoticResilience}
    @test est_ar.endpoint === :asymptotic_return_rate
    @test est_ar.value ≈ -maximum(real, eigvals(J)) atol = 1e-12
    @test est_ar.value > 0.0
    @test est_ar.metadata.is_stable

    # (c) TransientReactivity on MutualisticModel
    est_tr = evaluate_resilience(TransientReactivity(), model; eq=eq.u)
    @test est_tr isa ResilienceEstimate{TransientReactivity}
    @test est_tr.endpoint === :transient_reactivity
    @test est_tr.value ≈ maximum(eigvals(Symmetric(0.5 .* (J .+ transpose(J))))) atol = 1e-12

    # (d) RecoveryDebtResilience (raw & normalized) on MutualisticModel
    est_rd_raw = evaluate_resilience(RecoveryDebtResilience(; horizon=30.0,
                                                            normalized=false), model;
                                     eq=eq.u, pulse_fraction=0.5)
    est_rd_norm = evaluate_resilience(RecoveryDebtResilience(; horizon=30.0,
                                                             normalized=true), model;
                                      eq=eq.u, pulse_fraction=0.5)
    est_rd_small = evaluate_resilience(RecoveryDebtResilience(; horizon=30.0,
                                                              normalized=false), model;
                                       eq=eq.u, pulse_fraction=0.2)
    @test est_rd_raw isa ResilienceEstimate{RecoveryDebtResilience}
    @test est_rd_raw.endpoint === :recovery_debt
    @test est_rd_raw.horizon == 30.0
    @test est_rd_raw.counterfactual ≈ sum(eq.u)
    @test est_rd_raw.value > 0.0
    @test est_rd_raw.value > est_rd_small.value
    @test est_rd_norm.value ≈ est_rd_raw.value / (sum(eq.u) * 30.0) atol = 1e-12
    @test 0.0 < est_rd_norm.value < 1.0

    # (e) All 4 resilience definitions on MultilayerEcologicalNetwork & MultilayerScenarioProblem
    est_ml_ss = evaluate_resilience(StructuralStabilityResilience(), kefi; n_samples=1500,
                                    rng=Xoshiro(11))
    est_ml_ar = evaluate_resilience(AsymptoticResilience(), kefi)
    est_ml_tr = evaluate_resilience(TransientReactivity(), kefi)
    est_ml_rd = evaluate_resilience(RecoveryDebtResilience(; horizon=25.0, normalized=true),
                                    kefi; pulse_fraction=0.4)
    @test est_ml_ss.endpoint === :structural_feasibility && 0.0 < est_ml_ss.value <= 1.0
    @test est_ml_ar.endpoint === :asymptotic_return_rate && isfinite(est_ml_ar.value)
    @test est_ml_tr.endpoint === :transient_reactivity && isfinite(est_ml_tr.value)
    @test est_ml_rd.endpoint === :recovery_debt && est_ml_rd.value > 0.0

    # 4. Tables.jl row access & plain-text show
    sim_mut = simulate_mutualism(model; tspan=(0.0, 20.0))
    @test Tables.istable(typeof(sim_mut))
    @test length(Tables.rows(sim_mut)) == length(sim_mut.t)
    @test Tables.istable(typeof(sim_ml))
    @test length(Tables.rows(sim_ml)) == length(sim_ml.t)

    z = nestedness_zscore(web; n_null=5, rng=Xoshiro(1))
    tip = pollinator_decline_tipping(model; driver_values=[0.0, 0.5, 1.0],
                                     tspan=(0.0, 30.0))
    @test Tables.istable(typeof(tip)) && length(Tables.rows(tip)) == 3
    for obj in (as_binary(web), web, kefi, z, model, sim_mut, tip, sim_ml)
        txt = sprint(show, MIME("text/plain"), obj)
        @test !isempty(txt)
    end
end
