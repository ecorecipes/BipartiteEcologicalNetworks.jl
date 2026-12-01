@testset "Errors and missing-extension guards" begin
    # Domain errors
    @test_throws NetworkDomainError BipartiteNetwork(zeros(Bool, 0, 2))
    @test_throws NetworkDomainError WeightedBipartiteNetwork([-1.0 2.0; 0.0 1.0])
    @test_throws NetworkDomainError WeightedBipartiteNetwork([NaN 1.0; 0.0 1.0])
    @test_throws NetworkDomainError BipartiteNetwork([1 0; 0 1]; row_species=["a", "a"])
    @test_throws NetworkDomainError BipartiteNetwork([1 0; 0 1]; row_species=["a"])
    @test_throws NetworkDomainError InteractionLayer(:bad, ones(2, 3))
    @test_throws NetworkDomainError InteractionLayer(:trophic, ones(2, 2); kind=:nonsense)
    @test_throws NetworkDomainError prune_isolated(BipartiteNetwork(falses(2, 2)))

    # showerror formatting
    e1 = NetworkDomainError(:x, -1, "must be >= 0")
    @test occursin("NetworkDomainError", sprint(showerror, e1))
    e2 = NetworkLoadError(:mangal, "bad payload", ArgumentError("oops"))
    @test occursin("NetworkLoadError", sprint(showerror, e2))
    @test occursin("caused by", sprint(showerror, e2))
    e3 = MutualismDynamicsError(:ode, "diverged")
    @test occursin("MutualismDynamicsError", sprint(showerror, e3))
    e4 = MissingNetworkExtensionError(:network_utility, :DecisionAnalysis)
    @test occursin("DecisionAnalysis", sprint(showerror, e4))

    # Missing-extension errors when weakdeps are not loaded in root test env
    bnet = BipartiteNetwork([1 1; 1 0])
    m = MutualisticModel(bnet)
    ml = MultilayerEcologicalNetwork(["s1", "s2"],
                                     [:trophic => [0.0 1.0; 0.0 0.0],
                                      :facilitative => [0.0 0.0; 0.5 0.0]])
    @test_throws MissingNetworkExtensionError network_utility(:pollinator_biomass)
    @test_throws MissingNetworkExtensionError mutualistic_decision_problem(m,
                                                                           [:bau =>
                                                                                no_intervention])
    @test_throws MissingNetworkExtensionError multilayer_decision_problem(ml,
                                                                          [:bau =>
                                                                               no_intervention])
    @test_throws MissingNetworkExtensionError to_community_jacobian(m)
    @test_throws MissingNetworkExtensionError to_interaction_matrix(bnet)
    @test_throws MissingNetworkExtensionError extract_foodweb(ml)
    @test_throws MissingNetworkExtensionError embed_foodweb(nothing)
    @test_throws MissingNetworkExtensionError network_resilience_profile(m)
end
