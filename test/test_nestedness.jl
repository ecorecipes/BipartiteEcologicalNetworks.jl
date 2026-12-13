@testset "NODF and WNODF nestedness" begin
    # 1. Perfectly nested upper-left triangular matrix (strictly decreasing degrees)
    M_perf = Bool[
        1 1 1 1;
        1 1 1 0;
        1 1 0 0;
        1 0 0 0
    ]
    res_perf = nodf(BipartiteNetwork(M_perf))
    t, r, c = res_perf
    @test t ≈ 100.0 && r ≈ 100.0 && c ≈ 100.0

    # Permutation invariance when order = true
    perm_r = [3, 1, 4, 2]
    perm_c = [2, 4, 1, 3]
    res_perm = nodf(M_perf[perm_r, perm_c]; order = true)
    @test res_perm.total ≈ 100.0 && res_perm.rows ≈ 100.0 && res_perm.cols ≈ 100.0
    # Unordered scrambled matrix has strictly lower NODF
    @test nodf(M_perf[perm_r, perm_c]; order = false).total < 100.0

    # 2. Diagonal identity (anti-nested, equal row/col degrees -> NODF = 0)
    M_diag = Matrix{Bool}(I, 4, 4)
    res_diag = nodf(M_diag)
    @test res_diag.total == 0.0 && res_diag.rows == 0.0 && res_diag.cols == 0.0

    # 3. Hand-verified asymmetric 3 x 4 matrix
    # Row degrees: [4, 2, 1] -> pairs (1,2): 2/2=100, (1,3): 1/1=100, (2,3): 0/1=0 => rows = 200/3
    # Col degrees: [2, 2, 2, 1] -> pairs (1,2),(1,3),(2,3) equal -> 0; (1,4),(2,4),(3,4): 1/1=100 each => cols = 300/6 = 50
    # Total = (200 + 300) / (3 + 6) = 500/9
    M_hand = Bool[
        1 1 1 1;
        1 1 0 0;
        0 0 1 0
    ]
    res_hand = nodf(M_hand)
    @test res_hand.rows ≈ 200.0 / 3.0 atol = 1.0e-12
    @test res_hand.cols ≈ 50.0 atol = 1.0e-12
    @test res_hand.total ≈ 500.0 / 9.0 atol = 1.0e-12

    # 4. Quantitative WNODF (Almeida-Neto & Ulrich 2011)
    W_perf = [
        10.0 8.0 6.0 4.0;
        7.0 5.0 3.0 0.0;
        4.0 2.0 0.0 0.0;
        1.0 0.0 0.0 0.0
    ]
    wres = wnodf(WeightedBipartiteNetwork(W_perf))
    @test wres.total ≈ 100.0 && wres.rows ≈ 100.0 && wres.cols ≈ 100.0

    # Binary matrix: strict WNODF == 0, non-strict WNODF == binary NODF
    @test wnodf(BipartiteNetwork(M_perf); strict = true).total == 0.0
    @test wnodf(BipartiteNetwork(M_perf); strict = false).total ≈ nodf(M_perf).total
    @test wnodf(M_hand; strict = false).total ≈ nodf(M_hand).total

    # Empirical pollination fixture exhibits high nestedness
    web = load_bundled_network(:weboflife_pollination)
    @test nodf(web).total > 70.0
    @test wnodf(web).total > 50.0

    # BipartiteEcologicalNetworks-001: Almeida-Neto & Ulrich (2011) fill-first ordering and gating
    # W = [9 0 0; 2 2 2; 1 1 0] has fill-ordered WNODF = 100/6 ≈ 16.6667 (not 30.6 from marginal totals)
    W_fill = [9.0 0.0 0.0; 2.0 2.0 2.0; 1.0 1.0 0.0]
    wfill = wnodf(WeightedBipartiteNetwork(W_fill))
    @test wfill.rows ≈ 100.0 / 3.0 atol = 1.0e-12
    @test wfill.cols ≈ 0.0 atol = 1.0e-12
    @test wfill.total ≈ 100.0 / 6.0 atol = 1.0e-12
end
