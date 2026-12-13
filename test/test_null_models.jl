@testset "Bipartite null models and z-scores" begin
    web = load_bundled_network(:weboflife_pollination)
    bweb = as_binary(web)
    rng = Xoshiro(42)

    # Binary :equiprobable preserves exact link count & dimensions
    b_ee = null_network(bweb; method = :equiprobable, rng)
    @test size(b_ee) == size(bweb)
    @test n_links(b_ee) == n_links(bweb)

    # Binary :proportional matches expected connectance over replicates
    cs_prop = [
        bipartite_connectance(null_network(bweb; method = :proportional, rng))
            for _ in 1:200
    ]
    @test abs(mean(cs_prop) - bipartite_connectance(bweb)) < 0.03

    # Binary :fixed_fixed (Curveball) preserves EXACT row and column degrees
    b_ff = null_network(bweb; method = :fixed_fixed, rng, n_swaps = 1000)
    @test row_degrees(b_ff) == row_degrees(bweb)
    @test col_degrees(b_ff) == col_degrees(bweb)
    @test n_links(b_ff) == n_links(bweb)

    # BipartiteEcologicalNetworks-002: binary :patefield preserves exact row and column degrees
    M_nest5 = BitMatrix([
        1 1 1 1 1;
        1 1 1 1 0;
        1 1 1 0 0;
        1 1 0 0 0;
        1 0 0 0 0
    ])
    bnest5 = BipartiteNetwork(M_nest5)
    rdeg5, cdeg5 = row_degrees(bnest5), col_degrees(bnest5)
    for _ in 1:200
        bp = null_network(bnest5; method = :patefield, rng)
        @test row_degrees(bp) == rdeg5
        @test col_degrees(bp) == cdeg5
    end

    # Weighted :equiprobable preserves exact weight multiset
    w_ee = null_network(web; method = :equiprobable, rng)
    @test sort(vec(w_ee.weights)) == sort(vec(web.weights))

    # Weighted :proportional preserves total weight
    w_prop = null_network(web; method = :proportional, rng)
    @test sum(w_prop.weights) ≈ sum(web.weights)

    # Weighted :fixed_fixed preserves EXACT row and column sums
    w_ff = null_network(web; method = :fixed_fixed, rng, n_swaps = 2000)
    @test row_strengths(w_ff) ≈ row_strengths(web) atol = 1.0e-10
    @test col_strengths(w_ff) ≈ col_strengths(web) atol = 1.0e-10

    # Weighted :patefield (exact AS 159) preserves EXACT integer row and column sums
    w_pat = null_network(web; method = :patefield, rng)
    @test row_strengths(w_pat) == row_strengths(web)
    @test col_strengths(w_pat) == col_strengths(web)
    @test w_pat.weights != web.weights

    # Continuous non-integer matrix works with :patefield and :proportional and :vazquez
    W_cont = [1.5 0.7 0.0; 0.4 2.3 1.1; 0.0 0.8 1.9]
    wcont = WeightedBipartiteNetwork(W_cont)
    wc_pat = null_network(wcont; method = :patefield, rng)
    @test row_strengths(wc_pat) ≈ row_strengths(wcont) atol = 1.0e-10
    @test col_strengths(wc_pat) ≈ col_strengths(wcont) atol = 1.0e-10
    wc_vaz = null_network(wcont; method = :vazquez, rng)
    @test n_links(wc_vaz) == n_links(wcont)
    @test sum(wc_vaz.weights) ≈ sum(wcont.weights) atol = 1.0e-10

    # Weighted :vazquez preserves exact connectance (link count), total weight, and non-empty margins
    w_vaz = null_network(web; method = :vazquez, rng)
    @test n_links(w_vaz) == n_links(web)
    @test sum(w_vaz.weights) ≈ sum(web.weights)
    @test all(>(0), row_degrees(w_vaz))
    @test all(>(0), col_degrees(w_vaz))

    # z-score & nestedness_zscore on strongly nested web vs equiprobable null
    z_bin = nestedness_zscore(
        bweb; weighted = false, method = :equiprobable, n_null = 49,
        rng = Xoshiro(7)
    )
    @test z_bin isa NullModelZScore
    @test z_bin.observed ≈ nodf(bweb).total
    @test z_bin.z_score > 3.0
    @test z_bin.p_upper <= 0.05

    z_w = nestedness_zscore(
        web; weighted = true, method = :equiprobable, n_null = 49,
        rng = Xoshiro(7)
    )
    @test z_w.observed ≈ wnodf(web).total
    @test z_w.z_score > 3.0

    # Generic metric_zscore
    z_h2 = metric_zscore(
        x -> h2_prime(x).H2_prime, web; method = :patefield, n_null = 29,
        rng = Xoshiro(9)
    )
    @test z_h2.n_null == 29
    @test 0.0 <= z_h2.p_two_sided <= 1.0
    @test_throws NetworkDomainError metric_zscore(x -> 1.0, web; n_null = 1)
    @test_throws NetworkDomainError null_network(web; method = :unknown_null)
end
