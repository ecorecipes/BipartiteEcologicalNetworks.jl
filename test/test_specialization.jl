@testset "Blüthgen d' and H2' specialization" begin
    # 1. Perfect 1-to-1 specialist diagonal matrix -> d' = 1 and H2' = 1
    W_spec = [
        10.0 0.0 0.0 0.0;
        0.0 20.0 0.0 0.0;
        0.0 0.0 15.0 0.0;
        0.0 0.0 0.0 5.0
    ]
    d_spec = d_prime(W_spec)
    @test all(x -> isapprox(x, 1.0; atol = 1.0e-10), d_spec.rows)
    @test all(x -> isapprox(x, 1.0; atol = 1.0e-10), d_spec.cols)
    h2_spec = h2_prime(W_spec)
    @test h2_spec.H2_prime ≈ 1.0 atol = 1.0e-10

    # 2. Exact independence matrix W_ij = r_i * c_j / m -> d' = 0 and H2' = 0
    r = [20.0, 30.0, 50.0]
    c = [10.0, 40.0, 20.0, 30.0]
    W_indep = (r * transpose(c)) ./ sum(r)
    d_ind = species_specialization(W_indep)
    @test all(x -> isapprox(x, 0.0; atol = 1.0e-10), d_ind.rows)
    @test all(x -> isapprox(x, 0.0; atol = 1.0e-10), d_ind.cols)
    h2_ind = network_specialization(W_indep)
    @test h2_ind.H2_prime ≈ 0.0 atol = 1.0e-10
    @test h2_ind.mutual_information ≈ 0.0 atol = 1.0e-10

    # Continuous non-integer independence matrix
    W_cont = ([1.2, 2.8, 4.0] * transpose([0.5, 1.5, 2.0])) ./ 4.0
    @test h2_prime(W_cont).H2_prime ≈ 0.0 atol = 1.0e-10
    @test all(x -> isapprox(x, 0.0; atol = 1.0e-10), d_prime(W_cont; side = :rows))

    # 3. Empirical networks: bounds and transpose symmetry
    web = load_bundled_network(:weboflife_pollination)
    h2_web = h2_prime(web)
    @test 0.0 <= h2_web.H2_prime <= 1.0
    @test h2_web.H2_min <= h2_web.H2 + 1.0e-10
    @test h2_web.H2 <= h2_web.H2_max + 1.0e-10
    @test h2_web.H2_prime ≈ h2_prime(Matrix(transpose(web.weights))).H2_prime atol = 1.0e-3

    dp_web = d_prime(web)
    @test all(x -> 0.0 <= x <= 1.0, dp_web.rows)
    @test all(x -> 0.0 <= x <= 1.0, dp_web.cols)
    @test dp_web.rows ≈ d_prime(Matrix(transpose(web.weights)); side = :cols) atol = 1.0e-12

    # Modular block-diagonal web has much higher H2' than nested generalist web
    W_mod = [
        20 15 0 0 0 0;
        18 22 0 0 0 0;
        0 0 19 14 0 0;
        0 0 16 21 0 0;
        0 0 0 0 25 17;
        0 0 0 0 13 19
    ]
    @test h2_prime(W_mod).H2_prime > 0.6
    @test h2_prime(W_mod).H2_prime > h2_web.H2_prime
end
