# End-to-end cross-language numerical validation of BipartiteEcologicalNetworks.jl
# against CRAN R packages (vegan, deSolve, igraph, stats) and independent base-R
# formula implementations.
#
# Usage (from repository root):
#   julia +1.13 --project validation/run_validation.jl

using BipartiteEcologicalNetworks
using JSON: JSON
using LinearAlgebra: norm
using Printf: @printf
using Random: Xoshiro
using Statistics: mean

const R_SCRIPT = joinpath(@__DIR__, "validate_bipartite.R")

function mat_to_rows(M::AbstractMatrix{<:Real})
    R, C = size(M)
    return [Float64[Float64(M[i, j]) for j in 1:C] for i in 1:R]
end

function rows_to_mat(rows)
    R = length(rows)
    C = length(rows[1])
    M = Matrix{Float64}(undef, R, C)
    for i in 1:R, j in 1:C
        M[i, j] = Float64(rows[i][j])
    end
    return M
end

function integrate_dopri5_at_times(model::MutualisticModel, times::Vector{Float64};
                                   reltol::Float64=1e-10, abstol::Float64=1e-12)
    S = length(model.u0)
    T = length(times)
    out = Matrix{Float64}(undef, T, S)
    u_cur = copy(model.u0)
    out[1, :] .= u_cur
    for k in 2:T
        sim = simulate_mutualism(model; u0=u_cur, tspan=(times[k - 1], times[k]),
                                 method=:dopri5, reltol, abstol, dt=0.01)
        u_cur = copy(sim.final_state)
        out[k, :] .= u_cur
    end
    return out
end

function integrate_rk4_at_times(model::MutualisticModel, times::Vector{Float64},
                                dt::Float64)
    sim = simulate_mutualism(model; u0=model.u0, tspan=(0.0, maximum(times)), method=:rk4,
                             dt)
    S = length(model.u0)
    T = length(times)
    out = Matrix{Float64}(undef, T, S)
    for (k, tt) in enumerate(times)
        idx = argmin(abs.(sim.t .- tt))
        out[k, :] .= @view sim.u[:, idx]
    end
    return out
end

function main()
    wol = load_bundled_network(:weboflife_pollination)
    mangal = load_bundled_network(:mangal_pollination)
    alpine = load_bundled_network(:weboflife_pollination_json)

    # Strictly graded 6x6 weighted matrices (distinct row & col degrees aligned with totals)
    W_nested = Float64[25 20 16 12 8 4;
                       19 15 11 7 3 0;
                       14 10 6 3 0 0;
                       9 6 3 0 0 0;
                       5 2 0 0 0 0;
                       2 0 0 0 0 0]

    # Graded 6x6 with repeated cell weights (testing strict vs weak WNODF) & permuted order
    W_disp_base = Float64[18 12 10 7 4 2;
                          12 12 8 5 3 0;
                          10 8 8 4 0 0;
                          7 6 4 0 0 0;
                          5 3 0 0 0 0;
                          2 0 0 0 0 0]
    W_dispersal = W_disp_base[[4, 1, 6, 2, 5, 3], [3, 6, 1, 5, 2, 4]]

    # Modular two-block 6x6 network
    W_modular = Float64[10 8 6 0 0 0;
                        9 7 5 1 0 0;
                        7 6 4 0 0 0;
                        0 0 0 11 8 5;
                        0 1 0 9 7 4;
                        0 0 0 6 5 3]

    # Disconnected 7x8 bipartite network (2 connected components + 1 isolated species)
    W_disconn = zeros(Float64, 7, 8)
    W_disconn[1:3, 1:4] .= Float64[8 5 3 0; 6 4 2 1; 3 0 5 4]
    W_disconn[4:6, 5:7] .= Float64[7 4 0; 5 6 2; 0 3 9]

    # Continuous non-integer weighted 5x6 network for continuous H2'/d' validation
    W_cont = Float64[4.25 2.75 1.10 0.00 0.40 0.00;
                     3.10 5.40 0.85 1.20 0.00 0.00;
                     0.00 1.60 4.80 2.30 0.90 0.00;
                     0.00 0.00 1.25 3.90 2.60 1.45;
                     0.50 0.00 0.00 0.80 3.15 4.70]

    # Mutualistic ODE models for deSolve cross-check
    m_alpine = MutualisticModel(alpine; alpha_P=0.6, alpha_A=0.5, beta_intra=1.0,
                                beta_inter=0.05, gamma0=0.25, delta=0.5, h=0.2,
                                u0=[0.35, 0.80, 1.25, 0.50, 0.95, 0.40, 1.10, 0.60, 0.30,
                                    1.40, 0.75, 0.55], tspan=(0.0, 120.0))
    m_wol = MutualisticModel(wol; alpha_P=0.7, alpha_A=0.45, beta_intra=1.0,
                             beta_inter=0.04, gamma0=0.22, delta=0.5, h=0.18,
                             u0=collect(range(0.30, 1.50; length=n_species(wol))),
                             tspan=(0.0, 120.0))

    times_lsoda = Float64[0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 120.0]
    times_rk4 = Float64[0.0, 1.0, 2.0, 5.0, 10.0, 20.0]
    dt_rk4 = 0.01

    # Detect bipartite modules in Julia to cross-verify Barber Q_B & igraph identity in R
    ig_nets = [("weboflife_pollination", weight_matrix(wol)),
               ("mangal_pollination", weight_matrix(mangal)),
               ("modular_6x6", W_modular),
               ("disconnected_7x8", W_disconn)]
    ig_mods = Dict(nm => detect_bipartite_modules(W; method=:dirtlpawb, n_starts=12,
                                                  rng=Xoshiro(42)) for (nm, W) in ig_nets)

    payload = Dict{String,Any}("nodf_networks" =>
                                   Dict("weboflife_pollination" => Dict("weights" =>
                                                                            mat_to_rows(weight_matrix(wol))),
                                        "mangal_pollination" => Dict("weights" =>
                                                                         mat_to_rows(weight_matrix(mangal))),
                                        "weboflife_pollination_json" => Dict("weights" =>
                                                                                 mat_to_rows(weight_matrix(alpine))),
                                        "nested_graded_6x6" =>
                                            Dict("weights" => mat_to_rows(W_nested)),
                                        "dispersal_graded_6x6" =>
                                            Dict("weights" => mat_to_rows(W_dispersal)),
                                        "modular_6x6" =>
                                            Dict("weights" => mat_to_rows(W_modular))),
                               "ode_systems" => Dict("alpine_12sp" =>
                                                         Dict("alpha_P" => m_alpine.params.alpha_P,
                                                              "alpha_A" => m_alpine.params.alpha_A,
                                                              "beta_P" =>
                                                                  mat_to_rows(m_alpine.params.beta_P),
                                                              "beta_A" =>
                                                                  mat_to_rows(m_alpine.params.beta_A),
                                                              "gamma_P" =>
                                                                  mat_to_rows(m_alpine.params.gamma_P),
                                                              "gamma_A" =>
                                                                  mat_to_rows(m_alpine.params.gamma_A),
                                                              "h_P" => m_alpine.params.h_P,
                                                              "h_A" => m_alpine.params.h_A,
                                                              "u0" => m_alpine.u0,
                                                              "u_jac" => m_alpine.u0 .*
                                                                         1.15,
                                                              "times_lsoda" => times_lsoda,
                                                              "times_rk4" => times_rk4,
                                                              "dt_rk4" => dt_rk4,
                                                              "t_eq" => 500.0),
                                                     "weboflife_22sp" =>
                                                         Dict("alpha_P" => m_wol.params.alpha_P,
                                                              "alpha_A" => m_wol.params.alpha_A,
                                                              "beta_P" =>
                                                                  mat_to_rows(m_wol.params.beta_P),
                                                              "beta_A" =>
                                                                  mat_to_rows(m_wol.params.beta_A),
                                                              "gamma_P" =>
                                                                  mat_to_rows(m_wol.params.gamma_P),
                                                              "gamma_A" =>
                                                                  mat_to_rows(m_wol.params.gamma_A),
                                                              "h_P" => m_wol.params.h_P,
                                                              "h_A" => m_wol.params.h_A,
                                                              "u0" => m_wol.u0,
                                                              "u_jac" => m_wol.u0 .*
                                                                         0.85,
                                                              "times_lsoda" => times_lsoda,
                                                              "times_rk4" => times_rk4,
                                                              "dt_rk4" => dt_rk4,
                                                              "t_eq" => 500.0)),
                               "igraph_networks" =>
                                   Dict(nm => Dict("weights" => mat_to_rows(W),
                                                   "row_modules" => ig_mods[nm].row_modules,
                                                   "col_modules" => ig_mods[nm].col_modules)
                                        for (nm, W) in ig_nets),
                               "specialization_networks" =>
                                   Dict("weboflife_pollination" => Dict("weights" =>
                                                                            mat_to_rows(weight_matrix(wol)),
                                                                        "integer_bounds" => true),
                                        "mangal_pollination" => Dict("weights" =>
                                                                         mat_to_rows(weight_matrix(mangal)),
                                                                     "integer_bounds" => true),
                                        "weboflife_pollination_json" => Dict("weights" =>
                                                                                 mat_to_rows(weight_matrix(alpine)),
                                                                             "integer_bounds" => true),
                                        "continuous_5x6" =>
                                            Dict("weights" => mat_to_rows(W_cont),
                                                 "integer_bounds" => false)),
                               "null_model_network" =>
                                   Dict("weights" => mat_to_rows(weight_matrix(wol))))

    ref = mktempdir() do tmp
        in_path = joinpath(tmp, "inputs.json")
        out_path = joinpath(tmp, "r_outputs.json")
        write(in_path, JSON.json(payload))
        run(`Rscript $R_SCRIPT $in_path $out_path`)
        return JSON.parsefile(out_path)
    end

    vers = ref["versions"]
    println("\nCross-language validation reference environment:")
    println("  R:        ", vers["R"])
    println("  vegan:    ", vers["vegan"])
    println("  deSolve:  ", vers["deSolve"])
    println("  igraph:   ", vers["igraph"])
    println("  jsonlite: ", vers["jsonlite"])
    println("  Julia:    ", VERSION, "\n")

    # Collect (category, metric, reference, max_diff, tol, passed)
    results = NamedTuple{(:check, :reference, :max_diff, :tol, :passed),
                         Tuple{String,String,Float64,Float64,Bool}}[]
    function record!(check::String, reference::String, diff::Real, tol::Real)
        d = Float64(diff)
        t = Float64(tol)
        ok = isfinite(d) && d <= t
        push!(results, (; check, reference, max_diff=d, tol=t, passed=ok))
        return ok
    end

    # --- 1. Binary NODF vs vegan::nestednodf ---
    nodf_mats = [("weboflife_pollination", weight_matrix(wol)),
                 ("mangal_pollination", weight_matrix(mangal)),
                 ("weboflife_pollination_json", weight_matrix(alpine)),
                 ("nested_graded_6x6", W_nested),
                 ("dispersal_graded_6x6", W_dispersal),
                 ("modular_6x6", W_modular)]

    err_bin_ord = 0.0
    err_bin_unord = 0.0
    for (nm, W) in nodf_mats
        r_ord = ref["nodf"][nm]["vegan_binary_ordered"]
        r_uno = ref["nodf"][nm]["vegan_binary_unordered"]
        j_ord = nodf(W; order=true)
        j_uno = nodf(W; order=false)
        err_bin_ord = max(err_bin_ord, abs(j_ord.total - r_ord["total"]),
                          abs(j_ord.rows - r_ord["rows"]), abs(j_ord.cols - r_ord["cols"]))
        err_bin_unord = max(err_bin_unord, abs(j_uno.total - r_uno["total"]),
                            abs(j_uno.rows - r_uno["rows"]),
                            abs(j_uno.cols - r_uno["cols"]))
    end
    record!("Binary NODF (ordered, 6 webs, total/rows/cols)", "vegan::nestednodf",
            err_bin_ord, 1e-12)
    record!("Binary NODF (unordered, 6 webs, total/rows/cols)", "vegan::nestednodf",
            err_bin_unord, 1e-12)

    # --- 2. Weighted WNODF vs vegan::nestednodf & independent base-R ---
    err_w_vegan_strict = 0.0
    err_w_vegan_weak = 0.0
    err_w_vegan_unord = 0.0
    for (nm, W) in [("nested_graded_6x6", W_nested), ("dispersal_graded_6x6", W_dispersal)]
        r_st = ref["nodf"][nm]["vegan_weighted_strict"]
        r_wk = ref["nodf"][nm]["vegan_weighted_weak"]
        r_un = ref["nodf"][nm]["vegan_weighted_unordered"]
        j_st = wnodf(W; order=true, strict=true)
        j_wk = wnodf(W; order=true, strict=false)
        j_un = wnodf(W; order=false, strict=true)
        err_w_vegan_strict = max(err_w_vegan_strict, abs(j_st.total - r_st["total"]),
                                 abs(j_st.rows - r_st["rows"]),
                                 abs(j_st.cols - r_st["cols"]))
        err_w_vegan_weak = max(err_w_vegan_weak, abs(j_wk.total - r_wk["total"]),
                               abs(j_wk.rows - r_wk["rows"]), abs(j_wk.cols - r_wk["cols"]))
        err_w_vegan_unord = max(err_w_vegan_unord, abs(j_un.total - r_un["total"]),
                                abs(j_un.rows - r_un["rows"]),
                                abs(j_un.cols - r_un["cols"]))
    end
    record!("Weighted WNODF strict (distinct-degree webs)", "vegan::nestednodf(wbinary=F)",
            err_w_vegan_strict, 1e-12)
    record!("Weighted WNODF weak (distinct-degree webs)", "vegan::nestednodf(wbinary=T)",
            err_w_vegan_weak, 1e-12)
    record!("Weighted WNODF unordered (distinct-degree webs)", "vegan::nestednodf(order=F)",
            err_w_vegan_unord, 1e-12)

    err_w_marg = 0.0
    for (nm, W) in nodf_mats
        r_st = ref["nodf"][nm]["base_r_marginal_wnodf_strict"]
        r_wk = ref["nodf"][nm]["base_r_marginal_wnodf_weak"]
        j_st = wnodf(W; order=true, strict=true)
        j_wk = wnodf(W; order=true, strict=false)
        err_w_marg = max(err_w_marg, abs(j_st.total - r_st["total"]),
                         abs(j_st.rows - r_st["rows"]), abs(j_st.cols - r_st["cols"]),
                         abs(j_wk.total - r_wk["total"]), abs(j_wk.rows - r_wk["rows"]),
                         abs(j_wk.cols - r_wk["cols"]))
    end
    record!("Weighted WNODF marginal-total (all 6 webs, strict/weak)", "Independent base R",
            err_w_marg, 1e-12)

    # --- 3. Mutualistic ODEs vs deSolve::ode (lsoda & rk4) + FD Jacobian ---
    for (nm, model, j_scale) in
        [("alpine_12sp", m_alpine, 1.15), ("weboflife_22sp", m_wol, 0.85)]
        r_ode = ref["ode"][nm]
        U_lsoda_r = rows_to_mat(r_ode["lsoda_states"])
        U_rk4_r = rows_to_mat(r_ode["rk4_states"])
        u_eq_r = Float64.(r_ode["eq_state"])
        J_fd_r = rows_to_mat(r_ode["fd_jacobian"])

        U_dopri_j = integrate_dopri5_at_times(model, times_lsoda)
        U_rk4_j = integrate_rk4_at_times(model, times_rk4, dt_rk4)
        eq_j = mutualistic_equilibrium(model; tspan=(0.0, 500.0))
        J_an_j = mutualistic_jacobian(model, model.u0 .* j_scale)

        record!("Mutualistic ODE dopri5 vs lsoda ($nm)", "deSolve::ode(lsoda)",
                maximum(abs.(U_dopri_j .- U_lsoda_r)), 1e-7)
        record!("Mutualistic ODE rk4 vs rk4 ($nm, dt=0.01)", "deSolve::ode(rk4)",
                maximum(abs.(U_rk4_j .- U_rk4_r)), 1e-10)
        record!("Mutualistic equilibrium ($nm, t=500)", "deSolve::ode(lsoda)",
                maximum(abs.(eq_j.u .- u_eq_r)), 1e-8)
        record!("Mutualistic analytical Jacobian ($nm)", "R central FD (eps=1e-6)",
                maximum(abs.(J_an_j .- J_fd_r)), 1e-8)
    end

    # --- 4. Graph topology, projections, components & modularity vs igraph ---
    err_deg = 0.0
    err_str = 0.0
    err_comp = 0.0
    err_proj_bin = 0.0
    err_proj_cnt = 0.0
    err_proj_w = 0.0
    err_qb_r = 0.0
    err_qb_ig = 0.0

    for (nm, W) in ig_nets
        net = WeightedBipartiteNetwork(W)
        r_ig = ref["igraph"][nm]
        err_deg = max(err_deg, maximum(abs.(row_degrees(net) .- Int.(r_ig["row_degrees"]))),
                      maximum(abs.(col_degrees(net) .- Int.(r_ig["col_degrees"]))))
        err_str = max(err_str,
                      maximum(abs.(row_strengths(net) .- Float64.(r_ig["row_strengths"]))),
                      maximum(abs.(col_strengths(net) .- Float64.(r_ig["col_strengths"]))))
        comps = connected_components(net)
        j_sizes = [length(c.rows) + length(c.cols) for c in comps]
        r_sizes = Int.(r_ig["component_sizes"])
        err_comp = max(err_comp, abs(length(comps) - Int(r_ig["n_components"])),
                       abs(Int(is_connected(net)) - Int(Bool(r_ig["is_connected"]))),
                       maximum(abs.(j_sizes .- r_sizes)))

        err_proj_bin = max(err_proj_bin,
                           maximum(abs.(projection(net; mode=:rows, method=:binary).matrix .-
                                        rows_to_mat(r_ig["proj_row_binary"]))),
                           maximum(abs.(projection(net; mode=:cols, method=:binary).matrix .-
                                        rows_to_mat(r_ig["proj_col_binary"]))))
        err_proj_cnt = max(err_proj_cnt,
                           maximum(abs.(projection(net; mode=:rows, method=:count).matrix .-
                                        rows_to_mat(r_ig["proj_row_count"]))),
                           maximum(abs.(projection(net; mode=:cols, method=:count).matrix .-
                                        rows_to_mat(r_ig["proj_col_count"]))))
        err_proj_w = max(err_proj_w,
                         maximum(abs.(projection(net; mode=:rows, method=:weighted).matrix .-
                                      rows_to_mat(r_ig["proj_row_weighted"]))),
                         maximum(abs.(projection(net; mode=:cols, method=:weighted).matrix .-
                                      rows_to_mat(r_ig["proj_col_weighted"]))))

        mod_j = ig_mods[nm]
        qb_j = bipartite_modularity(net, mod_j.row_modules, mod_j.col_modules)
        err_qb_r = max(err_qb_r, abs(qb_j - Float64(r_ig["barber_Q_base_r"])),
                       abs(mod_j.Q - Float64(r_ig["barber_Q_base_r"])))
        err_qb_ig = max(err_qb_ig, abs(qb_j - Float64(r_ig["barber_Q_from_igraph"])))
    end
    record!("Row & column degrees (4 webs)", "igraph::degree", err_deg, 0.0)
    record!("Row & column strengths (4 webs)", "igraph::strength", err_str, 1e-12)
    record!("Connected components & sizes (4 webs)", "igraph::components", err_comp, 0.0)
    record!("Binary one-mode projections (rows & cols)", "igraph::bipartite_projection",
            err_proj_bin, 0.0)
    record!("Count one-mode projections (rows & cols)", "igraph::bipartite_projection",
            err_proj_cnt, 0.0)
    record!("Weighted one-mode projections (rows & cols)", "R matrix W*W' / W'*W",
            err_proj_w, 1e-12)
    record!("Barber bipartite modularity Q_B (4 webs)", "Independent base R", err_qb_r,
            1e-12)
    record!("Barber Q_B = Q_igraph + sum(Rg-Cg)^2/(4m^2)", "igraph::modularity identity",
            err_qb_ig, 1e-12)

    # --- 5. Bluthgen et al. (2006) d' and H2' vs independent base R ---
    spec_mats = [("weboflife_pollination", weight_matrix(wol), true),
                 ("mangal_pollination", weight_matrix(mangal), true),
                 ("weboflife_pollination_json", weight_matrix(alpine), true),
                 ("continuous_5x6", W_cont, false)]
    err_dp = 0.0
    err_h2_core = 0.0
    err_h2_emp = 0.0
    err_h2_det = 0.0
    for (nm, W, int_b) in spec_mats
        r_sp = ref["specialization"][nm]
        j_dp = d_prime(W; side=:both, integer_bounds=int_b)
        j_h2 = h2_prime(W; integer_bounds=int_b, n_restarts=128, rng=Xoshiro(7))
        j_h2_det = h2_prime(W; integer_bounds=int_b, n_restarts=0)
        err_dp = max(err_dp,
                     maximum(abs.(j_dp.rows .- Float64.(r_sp["d_prime_rows"]))),
                     maximum(abs.(j_dp.cols .- Float64.(r_sp["d_prime_cols"]))),
                     maximum(abs.(j_dp.d_raw_rows .- Float64.(r_sp["d_raw_rows"]))),
                     maximum(abs.(j_dp.d_raw_cols .- Float64.(r_sp["d_raw_cols"]))))
        err_h2_core = max(err_h2_core, abs(j_h2.H2 - Float64(r_sp["H2"])),
                          abs(j_h2.H2_max - Float64(r_sp["H2_max"])),
                          abs(j_h2.mutual_information - Float64(r_sp["mutual_information"])))
        err_h2_det = max(err_h2_det, abs(j_h2_det.H2_prime - Float64(r_sp["H2_prime_det"])),
                         abs(j_h2_det.H2_min - Float64(r_sp["H2_min_det"])))
        if int_b
            err_h2_emp = max(err_h2_emp, abs(j_h2.H2_prime - Float64(r_sp["H2_prime"])),
                             abs(j_h2.H2_min - Float64(r_sp["H2_min"])))
        end
    end
    record!("Species specialisation d' & d_raw (int & cont)", "Independent base R", err_dp,
            1e-12)
    record!("Network H2, H2_max & MI (3 empirical + continuous)", "Independent base R",
            err_h2_core, 1e-12)
    record!("Network H2' & H2_min (3 empirical webs, multi-start)", "Independent base R",
            err_h2_emp, 1e-12)
    record!("Network H2' & H2_min (all 4 webs, deterministic)", "Independent base R",
            err_h2_det, 1e-12)

    # --- 6. Patefield & Curveball null-model marginals vs R stats::r2dtable & vegan ---
    rng = Xoshiro(20261201)
    r_obs = row_strengths(wol)
    c_obs = col_strengths(wol)
    pat_marg_err = 0.0
    pat_mean = zeros(Float64, size(wol)...)
    n_pat = 5000
    for _ in 1:n_pat
        nw = null_network(wol; method=:patefield, rng)
        pat_marg_err = max(pat_marg_err, maximum(abs.(row_strengths(nw) .- r_obs)),
                           maximum(abs.(col_strengths(nw) .- c_obs)))
        pat_mean .+= weight_matrix(nw)
    end
    pat_mean ./= n_pat
    r2d_mean = rows_to_mat(ref["null_models"]["r2dtable_mean_matrix"])
    expected_indep = (r_obs * transpose(c_obs)) ./ sum(r_obs)
    pat_mean_diff_r = maximum(abs.(pat_mean .- r2d_mean))
    pat_mean_diff_exact = maximum(abs.(pat_mean .- expected_indep))

    wol_bin = as_binary(wol)
    rdeg_obs = row_degrees(wol_bin)
    cdeg_obs = col_degrees(wol_bin)
    cb_deg_err = 0.0
    for _ in 1:200
        nb = null_network(wol_bin; method=:fixed_fixed, rng)
        cb_deg_err = max(cb_deg_err, maximum(abs.(row_degrees(nb) .- rdeg_obs)),
                         maximum(abs.(col_degrees(nb) .- cdeg_obs)))
    end

    record!("Patefield exact marginal sums (5000 draws)", "stats::r2dtable (err=0)",
            max(pat_marg_err, Float64(ref["null_models"]["r2dtable_max_marginal_err"])),
            0.0)
    record!("Patefield Monte Carlo E[W_ij] vs r2dtable", "stats::r2dtable (n=5000)",
            pat_mean_diff_r, 0.25)
    record!("Patefield Monte Carlo E[W_ij] vs r_i*c_j/m", "Exact expectation",
            pat_mean_diff_exact, 0.25)
    record!("Curveball exact binary degrees (200 draws)", "vegan::nullmodel(curveball)",
            max(cb_deg_err, Float64(ref["null_models"]["curveball_max_degree_err"])), 0.0)

    # Print tied-degree WNODF diagnostic for validation/README.md
    println("--- Convention diagnostic: WNODF on tied-degree empirical webs ---")
    for (nm, W) in [("weboflife_pollination", weight_matrix(wol)),
                    ("mangal_pollination", weight_matrix(mangal))]
        j_st = wnodf(W; order=true, strict=true)
        v_st = ref["nodf"][nm]["vegan_weighted_strict"]
        @printf("  %-24s Julia wnodf=%8.4f (R=%7.4f, C=%7.4f) | vegan=%8.4f (R=%7.4f, C=%7.4f)\n",
                nm, j_st.total, j_st.rows, j_st.cols, v_st["total"], v_st["rows"],
                v_st["cols"])
    end
    println()

    # Print formatted results table
    println("=====================================================================================================")
    @printf("%-52s | %-28s | %10s | %8s | %s\n", "Validation Check", "Reference",
            "Max |Diff|", "Tol", "Status")
    println("-----------------------------------------------------------------------------------------------------")
    n_fail = 0
    for r in results
        status = r.passed ? "PASS" : "FAIL"
        r.passed || (n_fail += 1)
        @printf("%-52s | %-28s | %10.3e | %8.1e | %s\n", r.check, r.reference, r.max_diff,
                r.tol, status)
    end
    println("=====================================================================================================")
    println("Total checks: ", length(results), ", Passed: ", length(results) - n_fail,
            ", Failed: ", n_fail)
    n_fail == 0 ||
        error("Cross-language validation failed ($n_fail check(s) exceeded tolerance)")
    return nothing
end

main()
