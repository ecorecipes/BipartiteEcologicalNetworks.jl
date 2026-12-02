@testset "Barber bipartite modularity Q_B and LPAb+ / DIRTLPAwb+" begin
    # 1. Exact Barber Q_B identities
    # Trivial 1-module partition always yields Q_B = 0
    web = load_bundled_network(:weboflife_pollination)
    @test bipartite_modularity(web, ones(Int, n_rows(web)), ones(Int, n_cols(web))) ≈ 0.0 atol = 1.0e-12

    # 2. K equal disconnected complete bipartite blocks -> exact theoretical Q_B = 1 - 1/K
    B2 = zeros(Int, 6, 6)
    B2[1:3, 1:3] .= 1
    B2[4:6, 4:6] .= 1
    @test bipartite_modularity(B2, [1, 1, 1, 2, 2, 2], [1, 1, 1, 2, 2, 2]) ≈ 0.5 atol = 1.0e-12

    Q2, rm2, cm2 = detect_bipartite_modules(BipartiteNetwork(B2); rng = Xoshiro(11))
    @test Q2 ≈ 0.5 atol = 1.0e-12
    @test length(unique(rm2)) == 2
    @test rm2[1] == rm2[2] == rm2[3] == cm2[1] == cm2[2] == cm2[3]
    @test rm2[4] == rm2[5] == rm2[6] == cm2[4] == cm2[5] == cm2[6]
    @test rm2[1] != rm2[4]

    # 3 equal weighted blocks -> exact theoretical Q_B = 2/3
    W3 = zeros(Float64, 6, 6)
    W3[1:2, 1:2] .= [10.0 5.0; 5.0 10.0]
    W3[3:4, 3:4] .= [10.0 5.0; 5.0 10.0]
    W3[5:6, 5:6] .= [10.0 5.0; 5.0 10.0]
    res3 = detect_bipartite_modules(
        WeightedBipartiteNetwork(W3); method = :dirtlpawb,
        n_starts = 8, rng = Xoshiro(12)
    )
    @test res3.Q ≈ 2.0 / 3.0 atol = 1.0e-10
    @test bipartite_modularity(W3, res3.row_modules, res3.col_modules) ≈ res3.Q atol = 1.0e-12
    @test length(unique(res3.row_modules)) == 3

    # 3. Empirical web: DIRTLPAwb+ >= 0 and matches direct Barber formula
    res_lpab = detect_bipartite_modules(web; method = :lpab, rng = Xoshiro(5))
    res_dirt = detect_bipartite_modules(web; method = :dirtlpawb, n_starts = 12, rng = Xoshiro(5))
    @test res_lpab.Q >= 0.0
    @test res_dirt.Q >= 0.0
    @test bipartite_modularity(web, res_dirt.row_modules, res_dirt.col_modules) ≈
        res_dirt.Q atol = 1.0e-12

    # 4. Weakly linked 3-module weighted network
    W_weak = copy(W3)
    W_weak[1, 3] = 0.5
    W_weak[4, 5] = 0.5
    res_w = detect_bipartite_modules(WeightedBipartiteNetwork(W_weak); rng = Xoshiro(3))
    @test res_w.Q > 0.6
    @test length(unique(res_w.row_modules)) == 3
end
