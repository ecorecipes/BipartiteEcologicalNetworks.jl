@testset "Core bipartite & multilayer types and helpers" begin
    M_bin = Bool[1 1 1 0; 1 1 0 0; 0 0 0 1]
    bnet = BipartiteNetwork(
        M_bin; row_species = ["P1", "P2", "P3"],
        col_species = ["A1", "A2", "A3", "A4"]
    )
    @test size(bnet) == (3, 4)
    @test n_rows(bnet) == 3 && n_cols(bnet) == 4 && n_species(bnet) == 7
    @test n_links(bnet) == 6
    @test bipartite_connectance(bnet) ≈ 6 / 12
    @test network_connectance(bnet) ≈ 0.5
    @test BipartiteEcologicalNetworks.connectance(bnet) ≈ 0.5
    @test row_degrees(bnet) == [3, 2, 1]
    @test col_degrees(bnet) == [2, 2, 1, 1]
    @test row_strengths(bnet) == [3.0, 2.0, 1.0]
    @test col_strengths(bnet) == [2.0, 2.0, 1.0, 1.0]

    dd = degree_distribution(bnet)
    @test dd.rows == Dict(3 => 1, 2 => 1, 1 => 1)
    @test dd.cols == Dict(2 => 2, 1 => 2)
    @test degree_distribution(bnet; side = :rows) == dd.rows
    @test degree_distribution(bnet; side = :cols) == dd.cols
    @test_throws NetworkDomainError degree_distribution(bnet; side = :invalid)

    # Disconnected (two components: {P1,P2,A1,A2,A3} and {P3,A4})
    @test !is_connected(bnet)
    comps = connected_components(bnet)
    @test length(comps) == 2
    @test comps[1].rows == [1, 2] && comps[1].cols == [1, 2, 3]
    @test comps[2].rows == [3] && comps[2].cols == [4]

    # Weighted network and conversions
    W = [10.0 5.0 0.0; 4.0 6.0 0.0; 0.0 0.0 0.0]
    wnet = WeightedBipartiteNetwork(
        W; row_species = ["P1", "P2", "P3"],
        col_species = ["A1", "A2", "A3"]
    )
    @test n_links(wnet) == 4
    @test row_strengths(wnet) == [15.0, 10.0, 0.0]
    @test col_strengths(wnet) == [14.0, 11.0, 0.0]
    @test as_binary(wnet) == BipartiteNetwork(
        W .> 0.0; row_species = wnet.row_species,
        col_species = wnet.col_species
    )
    @test as_weighted(as_binary(wnet)).weights == Float64.(W .> 0.0)

    # Prune isolated species
    pruned_w = prune_isolated(wnet)
    @test size(pruned_w) == (2, 2)
    @test pruned_w.row_species == ["P1", "P2"]
    @test pruned_w.col_species == ["A1", "A2"]
    @test is_connected(pruned_w)
    pruned_b = prune_isolated(as_binary(wnet))
    @test size(pruned_b) == (2, 2) && is_connected(pruned_b)

    # Interaction strengths normalisations
    @test sum(interaction_strengths(pruned_w; normalize = :total)) ≈ 1.0
    dep = interaction_strengths(pruned_w; normalize = :dependence)
    @test all(x -> isapprox(x, 1.0), vec(sum(dep.row_dependence; dims = 2)))
    @test all(x -> isapprox(x, 1.0), vec(sum(dep.col_dependence; dims = 1)))
    @test interaction_strengths(pruned_w; normalize = :row) == dep.row_dependence
    @test interaction_strengths(pruned_w; normalize = :col) == dep.col_dependence

    # One-mode projections
    proj_bin = projection(bnet; mode = :rows, method = :binary)
    @test proj_bin.matrix == [0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]
    proj_cnt = projection(bnet; mode = :rows, method = :count)
    @test proj_cnt.matrix[1, 2] == 2.0 && proj_cnt.matrix[1, 3] == 0.0
    proj_newman = projection(bnet; mode = :rows, method = :newman)
    # A1 and A2 each have degree 2 -> 1/(2-1) + 1/(2-1) = 2.0
    @test proj_newman.matrix[1, 2] ≈ 2.0
    proj_jac = projection(bnet; mode = :rows, method = :jaccard)
    # P1 has {A1,A2,A3}, P2 has {A1,A2} -> Jaccard = 2/3
    @test proj_jac.matrix[1, 2] ≈ 2 / 3
    proj_w = projection(pruned_w; mode = :cols, method = :weighted)
    @test proj_w.matrix[1, 2] ≈ 10.0 * 5.0 + 4.0 * 6.0
    @test proj_w.matrix[1, 1] == 0.0
end
