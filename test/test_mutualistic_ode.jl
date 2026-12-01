@testset "Saturating mutualistic ODEs, structural stability, and tipping" begin
    # 1. Standalone Dormand-Prince 5(4) & RK4 verified against exact analytical logistic ODE
    # With gamma = 0, dP/dt = P * (r - beta * P), exact solution P(t) = K*P0 / (P0 + (K-P0)exp(-r*t))
    b1 = BipartiteNetwork(Bool[1;;])
    p_log = MutualisticODEParams([0.8], [0.5], [0.4;;], [0.25;;], [0.0;;], [0.0;;], [0.1],
                                 [0.1])
    m_log = MutualisticModel(b1, p_log; u0=[0.2, 0.3], tspan=(0.0, 10.0))
    sim_dp = simulate_mutualism(m_log; method=:dopri5, reltol=1e-9, abstol=1e-11)
    sim_rk = simulate_mutualism(m_log; method=:rk4, dt=0.02)

    exact_P(t) = (2.0 * 0.2) / (0.2 + (2.0 - 0.2) * exp(-0.8 * t))
    exact_A(t) = (2.0 * 0.3) / (0.3 + (2.0 - 0.3) * exp(-0.5 * t))
    @test sim_dp.final_state[1] ≈ exact_P(10.0) atol = 1e-7
    @test sim_dp.final_state[2] ≈ exact_A(10.0) atol = 1e-7
    @test sim_rk.final_state[1] ≈ exact_P(10.0) atol = 1e-6
    @test sim_rk.final_state[2] ≈ exact_A(10.0) atol = 1e-6

    # 2. Exact analytical mutualistic_jacobian vs central finite differences
    web = load_bundled_network(:weboflife_pollination_json)
    model = MutualisticModel(web; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0, beta_inter=0.05,
                             gamma0=0.25, delta=0.5, h=0.2)
    u_test = collect(range(0.4, 1.8; length=n_species(web)))
    J_ana = mutualistic_jacobian(model, u_test)
    eps_fd = 1e-6
    S = length(u_test)
    J_fd = Matrix{Float64}(undef, S, S)
    du_p = zeros(S)
    du_m = zeros(S)
    for j in 1:S
        up = copy(u_test)
        um = copy(u_test)
        up[j] += eps_fd
        um[j] -= eps_fd
        mutualistic_rhs!(du_p, up, model.params, 0.0)
        mutualistic_rhs!(du_m, um, model.params, 0.0)
        J_fd[:, j] .= (du_p .- du_m) ./ (2 * eps_fd)
    end
    @test J_ana ≈ J_fd atol = 1e-7

    # 3. Equilibrium solver reaches accurate, feasible, locally stable interior steady state
    eq = mutualistic_equilibrium(model)
    @test eq.converged
    @test eq.residual < 1e-10
    @test eq.is_feasible
    @test eq.is_locally_stable
    @test eq.max_real_eigval < 0.0
    @test all(>(0.0), eq.plants) && all(>(0.0), eq.animals)

    # 4. Feasibility domain & structural stability
    # Pure diagonal self-regulation (gamma = 0, beta = I) -> exact Omega = 0.5^S, omega = 0.5
    b2 = BipartiteNetwork(Bool[1 0; 0 1])
    p_diag = MutualisticODEParams([1.0, 1.0], [1.0, 1.0], Matrix{Float64}(I, 2, 2),
                                  Matrix{Float64}(I, 2, 2), zeros(2, 2), zeros(2, 2),
                                  [0.0, 0.0], [0.0, 0.0])
    fd_diag = mutualistic_feasibility_domain(p_diag; n_samples=5000, rng=Xoshiro(1))
    @test fd_diag.Omega ≈ 0.5^4 atol = 0.005
    @test fd_diag.omega ≈ 0.5 atol = 0.01
    @test fd_diag.is_feasible_linear
    @test fd_diag.is_dynamically_stable

    # Exact 2-species closed-form test: M = [-1 g; g -1] -> V_hat columns (1, -g), (-g, 1) / sqrt(1+g^2)
    g = 0.4
    p_2sp = MutualisticODEParams([1.0], [1.0], [1.0;;], [1.0;;], [g;;], [g;;], [0.0], [0.0])
    fd_2 = structural_stability(p_2sp)
    rho_exact = -2 * g / (1 + g^2)
    @test fd_2.Omega ≈ acos(rho_exact) / (2 * pi) atol = 1e-12
    @test fd_2.omega ≈ sqrt(fd_2.Omega) atol = 1e-12

    # Moderate mutualism expands structural stability domain relative to zero mutualism
    m_nomut = MutualisticModel(web; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0,
                               beta_inter=0.05, gamma0=0.0, h=0.0)
    m_mut = MutualisticModel(web; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0, beta_inter=0.05,
                             gamma0=0.2, h=0.0)
    @test structural_stability(m_mut; n_samples=3000, rng=Xoshiro(2)).omega >
          structural_stability(m_nomut; n_samples=3000, rng=Xoshiro(2)).omega

    # 5. Pollinator decline tipping & genuine hysteresis (Allee / bistable mutualistic network)
    # Obligate plants (alpha_P < 0) + strong saturating mutualism creates alternative stable states
    b_tip = BipartiteNetwork(Bool[1 1 1; 1 1 0; 1 0 1])
    p_tip = MutualisticODEParams(b_tip; alpha_P=-0.35, alpha_A=-0.05, beta_intra=1.0,
                                 beta_inter=0.05, gamma0=1.2, delta=0.3, h=0.35)
    m_tip = MutualisticModel(b_tip, p_tip; u0=fill(1.5, 6), tspan=(0.0, 200.0))
    tip = pollinator_decline_tipping(m_tip;
                                     driver_values=collect(range(0.0, 2.2; length=23)),
                                     tspan=(0.0, 150.0), recovery_seed=1e-3)
    @test tip isa TippingAnalysisResult
    @test tip.forward_animals[1] > 1.0
    @test tip.forward_animals[end] < 0.05
    @test isfinite(tip.collapse_threshold)
    @test tip.has_hysteresis
    @test tip.hysteresis_area > 0.1
    @test isnan(tip.recovery_threshold) || tip.recovery_threshold < tip.collapse_threshold
end
