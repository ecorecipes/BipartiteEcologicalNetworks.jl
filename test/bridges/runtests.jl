using Test
using BipartiteEcologicalNetworks
using CommunityMatrices
using DecisionAnalysis
using EcologicalInterfaces
using FoodWebDynamics
using LinearAlgebra
using Random: Xoshiro
using ResilienceCore

import CommunityMatrices as CM
import DecisionAnalysis as DA
import EcologicalInterfaces as EI
import FoodWebDynamics as FWD
import ResilienceCore as RC

@testset "BipartiteEcologicalNetworks.jl weakdep bridges (4 extensions + clash-free imports)" begin
    @testset "Zero export clashes across ecosystem packages" begin
        ben_set = Set(names(BipartiteEcologicalNetworks))
        for (nm, mod) in [("EcologicalInterfaces", EI),
                          ("DecisionAnalysis", DA),
                          ("CommunityMatrices", CM),
                          ("FoodWebDynamics", FWD),
                          ("ResilienceCore", RC)]
            other = Set(names(mod))
            conflicts = Symbol[]
            for s in intersect(ben_set, other)
                if isdefined(BipartiteEcologicalNetworks, s) && isdefined(mod, s) &&
                   getfield(BipartiteEcologicalNetworks, s) !== getfield(mod, s)
                    push!(conflicts, s)
                end
            end
            @test isempty(conflicts)
        end
    end

    web = load_bundled_network(:weboflife_pollination_json)
    model = MutualisticModel(web; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0, beta_inter=0.05,
                             gamma0=0.25, delta=0.5, h=0.2, tspan=(0.0, 120.0))
    eq = mutualistic_equilibrium(model)
    kefi = load_bundled_network(:kefi_intertidal)

    @testset "1. DecisionAnalysis bridge (BipartiteEcologicalNetworksDecisionAnalysisExt)" begin
        u_poll = network_utility(:pollinator_biomass)
        @test u_poll isa AbstractUtility
        u_w = network_utility(:weighted;
                              weights=(; pollinator_biomass=0.6, persistence=0.4))
        u_c = network_utility(:custom; fn=o -> o.plant_biomass + o.pollinator_biomass)
        o_sample = outcome(model, simulate(model))
        @test u_poll(o_sample) ≈ o_sample.pollinator_biomass
        @test u_w(o_sample) ≈ 0.6 * o_sample.pollinator_biomass + 0.4 * o_sample.persistence
        @test u_c(o_sample) ≈ o_sample.total_biomass

        rng = Xoshiro(42)
        draws = (; pollinator_decay=0.15 .+ 0.35 .* rand(rng, 12),
                 gamma_scale=0.85 .+ 0.3 .* rand(rng, 12))
        actions = [:status_quo => no_intervention,
                   :restore_habitat => PollinatorHabitatRestoration(; alpha_P_boost=0.2,
                                                                    alpha_A_boost=0.3,
                                                                    gamma_scale=1.2),
                   :reduce_pesticides => PesticideReduction(; decay_reduction=0.25,
                                                            handling_scale=0.9)]
        dp = mutualistic_decision_problem(model, actions; draws, utility=u_poll,
                                          baseline=:status_quo, seed=5)
        @test dp isa DecisionProblem
        dec = decide(dp, MaxExpectedUtility())
        @test first_choice(dec) === :restore_habitat
        @test evpi(dp) >= -1e-12

        # Multilayer decision problem
        prob_ml = MultilayerScenarioProblem(kefi; tspan=(0.0, 80.0))
        draws_ml = (; r_shift=-0.05 .+ 0.1 .* rand(rng, 6))
        dp_ml = multilayer_decision_problem(prob_ml,
                                            [:bau => no_intervention,
                                             :restore => PollinatorHabitatRestoration(;
                                                                                      alpha_P_boost=0.15,
                                                                                      alpha_A_boost=0.15)];
                                            draws=draws_ml,
                                            utility=network_utility(:total_biomass),
                                            baseline=:bau, seed=7)
        @test dp_ml isa DecisionProblem
        @test first_choice(decide(dp_ml, MaxExpectedUtility())) === :restore
    end

    @testset "2. CommunityMatrices bridge (BipartiteEcologicalNetworksCommunityMatricesExt)" begin
        J_cm = to_community_jacobian(model, eq.u)
        @test J_cm isa CM.InteractionMatrix
        @test J_cm isa CM.Jacobian
        @test CM.nspecies(J_cm) == n_species(web)
        @test CM.taxa(J_cm) == vcat(web.row_species, web.col_species)
        @test CM.matrix(J_cm) ≈ mutualistic_jacobian(model, eq.u) atol = 1e-12
        @test CM.isstable(J_cm)
        @test CM.resilience(J_cm) > 0.0

        # Direct constructor and SignedDigraph
        @test CM.matrix(CM.Jacobian(model, eq.u)) ≈ CM.matrix(J_cm)
        sd_bip = to_interaction_matrix(web)
        @test sd_bip isa CM.InteractionMatrix
        @test sd_bip isa CM.SignedDigraph
        @test CM.nspecies(sd_bip) == n_species(web)

        sd_ml = to_interaction_matrix(kefi)
        @test sd_ml isa CM.InteractionMatrix
        @test sd_ml isa CM.SignedDigraph
        @test CM.nspecies(sd_ml) == n_species(kefi)

        prob_ml = MultilayerScenarioProblem(kefi; tspan=(0.0, 80.0))
        J_ml_cm = to_community_jacobian(prob_ml)
        @test J_ml_cm isa CM.Jacobian
        @test CM.nspecies(J_ml_cm) == n_species(kefi)
    end

    @testset "3. FoodWebDynamics bridge (BipartiteEcologicalNetworksFoodWebDynamicsExt)" begin
        fw = extract_foodweb(kefi; layer=:trophic)
        @test fw isa FWD.FoodWeb
        @test FWD.richness(fw) == n_species(kefi)
        @test FWD.connectance(fw) ≈ layer_connectance(kefi, :trophic) atol = 1e-12
        @test FWD.FoodWeb(kefi).A == fw.A

        # Round-trip embedding a niche-model FoodWeb + extra facilitative layer
        niche_fw = FWD.niche_model(Xoshiro(19), 8, 0.2)
        fac_mat = zeros(8, 8)
        fac_mat[2, 1] = 0.3
        fac_mat[4, 2] = 0.25
        ml_embedded = embed_foodweb(niche_fw;
                                    extra_layers=[InteractionLayer(:facilitative, fac_mat)])
        @test ml_embedded isa MultilayerEcologicalNetwork
        @test n_species(ml_embedded) == 8
        @test layer_names(ml_embedded) == [:trophic, :facilitative]
        @test extract_foodweb(ml_embedded).A == niche_fw.A

        # ObservedWeb embedding preserves taxa and metadata
        obs = FWD.ObservedWeb("demo_web", "marine", niche_fw, ["sp_$i" for i in 1:8],
                              ones(8), trues(8), fill("invertebrate", 8))
        ml_obs = embed_foodweb(obs)
        @test ml_obs.species == obs.taxa
        @test ml_obs.metadata[:ecosystem] == "marine"

        # Clash-free unified FoodWebDynamics.connectance dispatch
        @test connectance(web) ≈ bipartite_connectance(web)
        @test connectance(kefi) ≈ multilayer_connectance(kefi)
        @test connectance(niche_fw) ≈ FWD.connectance(niche_fw)
    end

    @testset "4. ResilienceCore bridge (BipartiteEcologicalNetworksResilienceCoreExt)" begin
        op_mut = RC.linearise(model, eq.u)
        @test op_mut isa RC.ContinuousJacobian
        prof = network_resilience_profile(model; eq=eq.u)
        @test prof.is_stable
        @test prof.resilience ≈ RC.resilience(op_mut) atol = 1e-12
        @test prof.reactivity ≈ RC.reactivity(op_mut) atol = 1e-12
        @test prof.stochastic_invariability ≈ RC.stochastic_invariability(op_mut) atol = 1e-12
        @test prof.jacobian_profile !== nothing
        @test prof.jacobian_profile.Rinf ≈ prof.resilience atol = 1e-12

        # Exact consistency between ResilienceCore bridge and EcologicalInterfaces.evaluate_resilience
        @test evaluate_resilience(AsymptoticResilience(), model; eq=eq.u).value ≈
              prof.resilience atol = 1e-12
        @test evaluate_resilience(TransientReactivity(), model; eq=eq.u).value ≈
              prof.reactivity atol = 1e-12

        # Multilayer ResilienceCore linearisation & profile
        prof_ml = network_resilience_profile(kefi)
        @test prof_ml.continuous_jacobian isa RC.ContinuousJacobian
        @test isfinite(prof_ml.resilience) && isfinite(prof_ml.reactivity)

        # Provenance ledgers
        sim_mut = simulate_mutualism(model; tspan=(0.0, 40.0))
        led = RC.derivation_ledger(sim_mut)
        @test led isa RC.ModelLedger
        @test length(led.events) == 1
        @test RC.derivation_ledger(nestedness_zscore(web; n_null=5,
                                                     rng=Xoshiro(1))) isa RC.ModelLedger
    end
end
