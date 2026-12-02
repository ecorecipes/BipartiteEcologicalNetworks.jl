# Bastolla et al. (2009) & Rohr-Saavedra-Bascompte (2014) Holling-II saturating
# mutualistic plant-pollinator dynamics, standalone Dormand-Prince 5(4) / RK4 integrator,
# analytical Jacobian, feasibility domain / structural stability, and tipping / hysteresis.

# ------------------------------------------------------------------------------
# Pure-Julia Normal CDF & inverse CDF (zero heavy dependency; accurate to ~1e-9)
# ------------------------------------------------------------------------------

function _erfc_approx(x::Float64)
    ax = abs(x)
    t = 1.0 / (1.0 + 0.5 * ax)
    # Press et al. / Chebyshev rational fit accurate to ~1.2e-7, refined with erfc asymptotic
    poly = -1.26551223 +
        t * (
        1.00002368 +
            t * (
            0.37409196 +
                t * (
                0.09678418 +
                    t * (
                    -0.18628806 +
                        t * (
                        0.27886807 +
                            t * (
                            -1.13520398 +
                                t * (
                                1.48851587 +
                                    t * (-0.82215223 + t * 0.17087277)
                            )
                        )
                    )
                )
            )
        )
    )
    r = t * exp(-ax * ax + poly)
    return x >= 0.0 ? r : 2.0 - r
end

@inline _normcdf(x::Float64) = 0.5 * _erfc_approx(-x * 0.7071067811865475)

# Peter Acklam's rational approximation for standard normal quantile (error < 1.15e-9)
function _norminvcdf(p::Float64)
    pc = clamp(p, 1.0e-15, 1.0 - 1.0e-15)
    p_low = 0.02425
    p_high = 1.0 - p_low
    if pc < p_low
        q = sqrt(-2.0 * log(pc))
        return (
            (
                (
                    (
                        (-7.784894002430293e-3 * q - 0.3223964580411365) * q -
                            2.400758277161838
                    ) * q - 2.549732539343734
                ) * q +
                    4.374664141464968
            ) * q + 2.938163982698783
        ) /
            (
            (
                (
                    (7.784695709041462e-3 * q + 0.3224671290700398) * q +
                        2.445134137142996
                ) * q + 3.754408661907416
            ) * q + 1.0
        )
    elseif pc <= p_high
        q = pc - 0.5
        r = q * q
        return (
            (
                (
                    (
                        (-39.69683028665376 * r + 220.9460984245205) * r -
                            275.9285104469687
                    ) * r + 138.357751867269
                ) * r -
                    30.66479806614716
            ) * r + 2.506628277459239
        ) * q /
            (
            (
                (
                    (
                        (-54.47609879822406 * r + 161.5858368580409) * r -
                            155.6989798598866
                    ) * r + 66.80131188771972
                ) * r -
                    13.28068155288572
            ) * r + 1.0
        )
    else
        q = sqrt(-2.0 * log(1.0 - pc))
        return -(
            (
                (
                    (
                        (-7.784894002430293e-3 * q - 0.3223964580411365) * q -
                            2.400758277161838
                    ) * q - 2.549732539343734
                ) * q +
                    4.374664141464968
            ) * q + 2.938163982698783
        ) /
            (
            (
                (
                    (7.784695709041462e-3 * q + 0.3224671290700398) * q +
                        2.445134137142996
                ) * q + 3.754408661907416
            ) * q + 1.0
        )
    end
end

# ------------------------------------------------------------------------------
# Standalone deterministic RK4 & Dormand-Prince 5(4) ODE integrator (zero SciML)
# ------------------------------------------------------------------------------

function _integrate_rk4(
        rhs!::F, u0::Vector{Float64}, tspan::Tuple{Float64, Float64}, p;
        dt::Float64 = 0.05, extinction_threshold::Float64 = 0.0,
        max_steps::Int = 500_000
    ) where {F}
    t0, tf = tspan
    n = length(u0)
    h = abs(dt)
    h > 0.0 || throw(MutualismDynamicsError(:integrate, "dt must be > 0"))
    n_steps = max(1, ceil(Int, (tf - t0) / h))
    n_steps <= max_steps ||
        throw(
        MutualismDynamicsError(
            :integrate,
            "RK4 requires $n_steps steps exceeding max_steps=$max_steps"
        )
    )
    h_actual = (tf - t0) / n_steps

    ts = Vector{Float64}(undef, n_steps + 1)
    us = Matrix{Float64}(undef, n, n_steps + 1)
    u = max.(u0, 0.0)
    if extinction_threshold > 0.0
        @inbounds for i in 1:n
            u[i] < extinction_threshold && (u[i] = 0.0)
        end
    end
    ts[1] = t0
    us[:, 1] .= u

    k1 = Vector{Float64}(undef, n)
    k2 = Vector{Float64}(undef, n)
    k3 = Vector{Float64}(undef, n)
    k4 = Vector{Float64}(undef, n)
    tmp = Vector{Float64}(undef, n)

    t = t0
    for step in 1:n_steps
        rhs!(k1, u, p, t)
        @inbounds for i in 1:n
            tmp[i] = max(0.0, u[i] + 0.5 * h_actual * k1[i])
        end
        rhs!(k2, tmp, p, t + 0.5 * h_actual)
        @inbounds for i in 1:n
            tmp[i] = max(0.0, u[i] + 0.5 * h_actual * k2[i])
        end
        rhs!(k3, tmp, p, t + 0.5 * h_actual)
        @inbounds for i in 1:n
            tmp[i] = max(0.0, u[i] + h_actual * k3[i])
        end
        rhs!(k4, tmp, p, t + h_actual)

        @inbounds for i in 1:n
            ui = u[i] + (h_actual / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            isfinite(ui) ||
                throw(
                MutualismDynamicsError(
                    :integrate,
                    "non-finite state encountered at t = $t"
                )
            )
            ui = ui < extinction_threshold ? 0.0 : max(0.0, ui)
            u[i] = ui
        end
        t = step == n_steps ? tf : t0 + step * h_actual
        ts[step + 1] = t
        us[:, step + 1] .= u
    end
    return ts, us
end

function _integrate_dopri5(
        rhs!::F, u0::Vector{Float64}, tspan::Tuple{Float64, Float64}, p;
        reltol::Float64 = 1.0e-7, abstol::Float64 = 1.0e-9,
        max_steps::Int = 100_000, extinction_threshold::Float64 = 0.0,
        dt_init::Float64 = 0.05
    ) where {F}
    t0, tf = tspan
    n = length(u0)
    u = max.(u0, 0.0)
    if extinction_threshold > 0.0
        @inbounds for i in 1:n
            u[i] < extinction_threshold && (u[i] = 0.0)
        end
    end

    ts = Float64[t0]
    u_cols = Vector{Vector{Float64}}()
    push!(u_cols, copy(u))

    if tf <= t0
        return ts, reshape(copy(u), n, 1)
    end

    # Dormand-Prince 5(4) coefficients (Dormand & Prince 1980)
    a21 = 1.0 / 5.0
    a31 = 3.0 / 40.0
    a32 = 9.0 / 40.0
    a41 = 44.0 / 45.0
    a42 = -56.0 / 15.0
    a43 = 32.0 / 9.0
    a51 = 19372.0 / 6561.0
    a52 = -25360.0 / 2187.0
    a53 = 64448.0 / 6561.0
    a54 = -212.0 / 729.0
    a61 = 9017.0 / 3168.0
    a62 = -355.0 / 33.0
    a63 = 46732.0 / 5247.0
    a64 = 49.0 / 176.0
    a65 = -5103.0 / 18656.0

    b1 = 35.0 / 384.0
    b3 = 500.0 / 1113.0
    b4 = 125.0 / 192.0
    b5 = -2187.0 / 6784.0
    b6 = 11.0 / 84.0

    e1 = 71.0 / 57600.0
    e3 = -71.0 / 16695.0
    e4 = 71.0 / 1920.0
    e5 = -17253.0 / 339200.0
    e6 = 22.0 / 525.0
    e7 = -1.0 / 40.0

    k1 = Vector{Float64}(undef, n)
    k2 = Vector{Float64}(undef, n)
    k3 = Vector{Float64}(undef, n)
    k4 = Vector{Float64}(undef, n)
    k5 = Vector{Float64}(undef, n)
    k6 = Vector{Float64}(undef, n)
    k7 = Vector{Float64}(undef, n)
    tmp = Vector{Float64}(undef, n)
    u_new = Vector{Float64}(undef, n)

    t = t0
    h = min(dt_init, (tf - t0) * 0.1)
    h = max(h, 1.0e-8)
    rhs!(k1, u, p, t)

    steps = 0
    while t < tf - 1.0e-13
        steps += 1
        steps <= max_steps ||
            throw(
            MutualismDynamicsError(
                :integrate,
                "Dormand-Prince exceeded max_steps=$max_steps at t=$t"
            )
        )
        if t + h > tf
            h = tf - t
        end

        @inbounds for i in 1:n
            tmp[i] = max(0.0, u[i] + h * a21 * k1[i])
        end
        rhs!(k2, tmp, p, t + 0.2 * h)

        @inbounds for i in 1:n
            tmp[i] = max(0.0, u[i] + h * (a31 * k1[i] + a32 * k2[i]))
        end
        rhs!(k3, tmp, p, t + 0.3 * h)

        @inbounds for i in 1:n
            tmp[i] = max(0.0, u[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]))
        end
        rhs!(k4, tmp, p, t + 0.8 * h)

        @inbounds for i in 1:n
            tmp[i] = max(
                0.0,
                u[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i])
            )
        end
        rhs!(k5, tmp, p, t + (8.0 / 9.0) * h)

        @inbounds for i in 1:n
            tmp[i] = max(
                0.0,
                u[i] +
                    h * (
                    a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] +
                        a65 * k5[i]
                )
            )
        end
        rhs!(k6, tmp, p, t + h)

        finite_ok = true
        @inbounds for i in 1:n
            val = u[i] +
                h * (
                b1 * k1[i] + b3 * k3[i] + b4 * k4[i] + b5 * k5[i] +
                    b6 * k6[i]
            )
            if !isfinite(val)
                finite_ok = false
                break
            end
            u_new[i] = max(0.0, val)
        end

        if !finite_ok
            h *= 0.25
            h < 1.0e-13 &&
                throw(
                MutualismDynamicsError(
                    :integrate,
                    "step size underflow due to divergence at t=$t"
                )
            )
            continue
        end

        rhs!(k7, u_new, p, t + h)

        err_sq = 0.0
        @inbounds for i in 1:n
            err_i = h * (
                e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] +
                    e7 * k7[i]
            )
            sc = abstol + reltol * max(abs(u[i]), abs(u_new[i]))
            r = err_i / sc
            err_sq += r * r
        end
        err = sqrt(err_sq / max(n, 1))

        if !isfinite(err)
            h *= 0.25
            h < 1.0e-13 &&
                throw(
                MutualismDynamicsError(
                    :integrate,
                    "non-finite error estimate at t=$t"
                )
            )
            continue
        end

        if err <= 1.0 || h <= 1.0e-12
            t += h
            extinguished = false
            @inbounds for i in 1:n
                if extinction_threshold > 0.0 && u_new[i] < extinction_threshold
                    u[i] = 0.0
                    extinguished = true
                else
                    u[i] = u_new[i]
                end
            end
            if extinguished
                rhs!(k1, u, p, t)
            else
                copyto!(k1, k7)
            end
            push!(ts, t)
            push!(u_cols, copy(u))
            factor = err == 0.0 ? 5.0 : clamp(0.9 * err^(-0.2), 0.2, 5.0)
            h = min(h * factor, max(0.5, (tf - t0) * 0.2))
        else
            factor = clamp(0.9 * err^(-0.2), 0.1, 0.5)
            h *= factor
        end
    end

    T = length(ts)
    us = Matrix{Float64}(undef, n, T)
    @inbounds for k in 1:T
        us[:, k] .= u_cols[k]
    end
    return ts, us
end

# ------------------------------------------------------------------------------
# Mutualistic ODE parameterisation & model types
# ------------------------------------------------------------------------------

"""
    MutualisticODEParams(alpha_P, alpha_A, beta_P, beta_A, gamma_P, gamma_A, h_P, h_A)
    MutualisticODEParams(net::AbstractBipartiteNetwork; alpha_P=1.0, alpha_A=1.0,
                         beta_intra=1.0, beta_inter=0.1, gamma0=0.2, delta=0.5, h=0.1)

Parameter container for the Bastolla et al. (2009) / Rohr, Saavedra & Bascompte (2014)
Holling type-II saturating mutualistic plant–pollinator ODE system:

```math
\\frac{dP_i}{dt} = P_i \\left(\\alpha_i^P - \\sum_k \\beta_{ik}^P P_k +
\\frac{\\sum_j \\gamma_{ij}^P A_j}{1 + h_i^P \\sum_j \\gamma_{ij}^P A_j}\\right)
```
and symmetrically for the animal/pollinator guild ``A_j``.

When constructed from a bipartite network, uses the Rohr et al. (2014) degree-trade-off
scaling ``\\gamma_{ij}^P = \\gamma_0 W_{ij} / k_i^\\delta`` and
``\\gamma_{ji}^A = \\gamma_0 W_{ij} / k_j^\\delta``.
"""
struct MutualisticODEParams
    alpha_P::Vector{Float64}
    alpha_A::Vector{Float64}
    beta_P::Matrix{Float64}
    beta_A::Matrix{Float64}
    gamma_P::Matrix{Float64}
    gamma_A::Matrix{Float64}
    h_P::Vector{Float64}
    h_A::Vector{Float64}
    function MutualisticODEParams(
            alpha_P::AbstractVector{<:Real},
            alpha_A::AbstractVector{<:Real},
            beta_P::AbstractMatrix{<:Real},
            beta_A::AbstractMatrix{<:Real},
            gamma_P::AbstractMatrix{<:Real},
            gamma_A::AbstractMatrix{<:Real},
            h_P::AbstractVector{<:Real},
            h_A::AbstractVector{<:Real}
        )
        R = length(alpha_P)
        C = length(alpha_A)
        (R > 0 && C > 0) ||
            throw(MutualismDynamicsError(:params, "must have >= 1 plant and >= 1 animal"))
        size(beta_P) == (R, R) ||
            throw(MutualismDynamicsError(:params, "beta_P must have size ($R, $R)"))
        size(beta_A) == (C, C) ||
            throw(MutualismDynamicsError(:params, "beta_A must have size ($C, $C)"))
        size(gamma_P) == (R, C) ||
            throw(MutualismDynamicsError(:params, "gamma_P must have size ($R, $C)"))
        size(gamma_A) == (C, R) ||
            throw(MutualismDynamicsError(:params, "gamma_A must have size ($C, $R)"))
        length(h_P) == R ||
            throw(MutualismDynamicsError(:params, "h_P must have length $R"))
        length(h_A) == C ||
            throw(MutualismDynamicsError(:params, "h_A must have length $C"))

        aP = Float64.(alpha_P)
        aA = Float64.(alpha_A)
        bP = Matrix{Float64}(beta_P)
        bA = Matrix{Float64}(beta_A)
        gP = _validate_nonneg_matrix(gamma_P, :gamma_P)
        gA = _validate_nonneg_matrix(gamma_A, :gamma_A)
        hPv = Float64.(h_P)
        hAv = Float64.(h_A)
        (
            all(isfinite, aP) && all(isfinite, aA) && all(isfinite, bP) &&
                all(isfinite, bA)
        ) ||
            throw(MutualismDynamicsError(:params, "all ODE parameters must be finite"))
        (
            all(x -> isfinite(x) && x >= 0.0, hPv) &&
                all(x -> isfinite(x) && x >= 0.0, hAv)
        ) ||
            throw(
            MutualismDynamicsError(
                :params,
                "handling times h_P and h_A must be >= 0"
            )
        )
        return new(aP, aA, bP, bA, gP, gA, hPv, hAv)
    end
end

function _expand_guild_vec(v::Real, n::Int, name::Symbol)
    fv = Float64(v)
    isfinite(fv) || throw(MutualismDynamicsError(:params, "$name must be finite"))
    return fill(fv, n)
end

function _expand_guild_vec(v::AbstractVector{<:Real}, n::Int, name::Symbol)
    length(v) == n ||
        throw(
        MutualismDynamicsError(
            :params,
            "$name must have length $n, got $(length(v))"
        )
    )
    out = Float64.(v)
    all(isfinite, out) || throw(MutualismDynamicsError(:params, "$name must be finite"))
    return out
end

function MutualisticODEParams(
        net::AbstractBipartiteNetwork; alpha_P = 1.0, alpha_A = 1.0,
        beta_intra::Real = 1.0, beta_inter::Real = 0.1,
        gamma0::Real = 0.2, delta::Real = 0.5, h = 0.1,
        normalize_weights::Bool = true
    )
    R, C = size(net)
    W = weight_matrix(net)
    W_eff = if normalize_weights && maximum(W; init = 0.0) > 0.0
        W ./ mean(W[W .> 0.0])
    else
        W
    end
    rdeg = row_degrees(net)
    cdeg = col_degrees(net)
    g0 = Float64(gamma0)
    (isfinite(g0) && g0 >= 0.0) ||
        throw(MutualismDynamicsError(:params, "gamma0 must be finite and >= 0"))
    d_exp = Float64(delta)
    isfinite(d_exp) || throw(MutualismDynamicsError(:params, "delta must be finite"))

    gamma_P = zeros(Float64, R, C)
    gamma_A = zeros(Float64, C, R)
    @inbounds for j in 1:C, i in 1:R
        if W_eff[i, j] > 0.0
            gamma_P[i, j] = g0 * W_eff[i, j] / (max(rdeg[i], 1)^d_exp)
            gamma_A[j, i] = g0 * W_eff[i, j] / (max(cdeg[j], 1)^d_exp)
        end
    end

    bi = Float64(beta_intra)
    bo = Float64(beta_inter)
    beta_P = fill(bo, R, R)
    @inbounds for i in 1:R
        beta_P[i, i] = bi
    end
    beta_A = fill(bo, C, C)
    @inbounds for j in 1:C
        beta_A[j, j] = bi
    end

    aP = _expand_guild_vec(alpha_P, R, :alpha_P)
    aA = _expand_guild_vec(alpha_A, C, :alpha_A)
    hP = _expand_guild_vec(h, R, :h)
    hA = _expand_guild_vec(h, C, :h)
    return MutualisticODEParams(aP, aA, beta_P, beta_A, gamma_P, gamma_A, hP, hA)
end

"""
    MutualisticModel(network, params; u0=ones(n_species(network)), tspan=(0.0, 200.0),
                     extinction_threshold=1e-9, metadata=Dict{Symbol,Any}())
    MutualisticModel(network::AbstractBipartiteNetwork; kwargs...)

Complete dynamical mutualistic community model coupling a bipartite interaction network
with [`MutualisticODEParams`](@ref), initial state `u0 = [P0; A0]`, integration window
`tspan`, and extinction threshold.
"""
struct MutualisticModel
    network::WeightedBipartiteNetwork
    params::MutualisticODEParams
    u0::Vector{Float64}
    tspan::Tuple{Float64, Float64}
    extinction_threshold::Float64
    metadata::Dict{Symbol, Any}
    function MutualisticModel(
            network::AbstractBipartiteNetwork,
            params::MutualisticODEParams;
            u0::Union{Nothing, AbstractVector{<:Real}} = nothing,
            tspan::Tuple{Real, Real} = (0.0, 200.0),
            extinction_threshold::Real = 1.0e-9,
            metadata::AbstractDict = Dict{Symbol, Any}()
        )
        wnet = as_weighted(network)
        R, C = size(wnet)
        (length(params.alpha_P) == R && length(params.alpha_A) == C) ||
            throw(
            MutualismDynamicsError(
                :model,
                "params dimensions ($(length(params.alpha_P)), $(length(params.alpha_A))) do not match network size ($R, $C)"
            )
        )
        u_init = u0 === nothing ? ones(Float64, R + C) : Float64.(u0)
        length(u_init) == R + C ||
            throw(
            MutualismDynamicsError(
                :model,
                "u0 must have length $(R + C), got $(length(u_init))"
            )
        )
        all(x -> isfinite(x) && x >= 0.0, u_init) ||
            throw(MutualismDynamicsError(:model, "u0 entries must be finite and >= 0"))
        t0, tf = Float64(tspan[1]), Float64(tspan[2])
        (isfinite(t0) && isfinite(tf) && tf >= t0) ||
            throw(
            MutualismDynamicsError(
                :model,
                "tspan must satisfy t0 <= tf and be finite"
            )
        )
        thr = Float64(extinction_threshold)
        (isfinite(thr) && thr >= 0.0) ||
            throw(MutualismDynamicsError(:model, "extinction_threshold must be >= 0"))
        return new(wnet, params, u_init, (t0, tf), thr, _copy_metadata(metadata))
    end
end

function MutualisticModel(
        network::AbstractBipartiteNetwork; u0 = nothing,
        tspan::Tuple{Real, Real} = (0.0, 200.0),
        extinction_threshold::Real = 1.0e-9,
        metadata::AbstractDict = Dict{Symbol, Any}(), kwargs...
    )
    params = MutualisticODEParams(network; kwargs...)
    return MutualisticModel(network, params; u0, tspan, extinction_threshold, metadata)
end

"""
    mutualistic_rhs!(du, u, params::MutualisticODEParams, t=0.0)

In-place vector field for the Bastolla–Rohr Holling-II saturating mutualistic ODE system.
"""
function mutualistic_rhs!(
        du::AbstractVector{Float64}, u::AbstractVector{Float64},
        p::MutualisticODEParams, t::Float64 = 0.0
    )
    R = length(p.alpha_P)
    C = length(p.alpha_A)
    # Plant guild (indices 1:R)
    @inbounds for i in 1:R
        Pi = u[i]
        if Pi <= 0.0
            du[i] = 0.0
            continue
        end
        comp = 0.0
        for k in 1:R
            comp += p.beta_P[i, k] * u[k]
        end
        mut = 0.0
        for j in 1:C
            mut += p.gamma_P[i, j] * u[R + j]
        end
        du[i] = Pi * (p.alpha_P[i] - comp + mut / (1.0 + p.h_P[i] * mut))
    end
    # Animal guild (indices R+1:R+C)
    @inbounds for j in 1:C
        Aj = u[R + j]
        if Aj <= 0.0
            du[R + j] = 0.0
            continue
        end
        comp = 0.0
        for l in 1:C
            comp += p.beta_A[j, l] * u[R + l]
        end
        mut = 0.0
        for i in 1:R
            mut += p.gamma_A[j, i] * u[i]
        end
        du[R + j] = Aj * (p.alpha_A[j] - comp + mut / (1.0 + p.h_A[j] * mut))
    end
    return du
end

"""
    MutualisticSimulation

Result returned by [`simulate_mutualism`](@ref), storing time grid `t`, full trajectory
`u` (``(R+C) \\times T``), guild slices `plants` and `animals`, `final_state`,
`converged`, `max_rhs_norm`, and species labels.

Supports `EcologicalInterfaces` trajectory verbs (`species_trajectory` and
`final_abundance`) accepting an integer index `1:(R+C)`, a species `Symbol` or `String`
label, or a `(guild, idx)` tuple such as `(:plants, 1)` or `(:animals, 2)`, always
returning a time-ordered vector of length `length(sim.t)`.
"""
struct MutualisticSimulation
    t::Vector{Float64}
    u::Matrix{Float64}
    plants::Matrix{Float64}
    animals::Matrix{Float64}
    final_state::Vector{Float64}
    converged::Bool
    max_rhs_norm::Float64
    row_species::Vector{String}
    col_species::Vector{String}
end

# ------------------------------------------------------------------------------
# Behavioural interaction rewiring (static action & dynamic adaptive foraging)
# ------------------------------------------------------------------------------

const _VALID_REWIRING_RULES = (:abundance_weighted, :generalist_fallback, :degree_weighted)
const _VALID_REWIRING_GUILDS = (:animals, :plants, :both)

"""
    BehaviouralRewiring(rate; rule = :abundance_weighted, target_guild = :animals)
    BehaviouralRewiring(; rate = 0.3, rule = :abundance_weighted, target_guild = :animals)

Adaptive foraging / behavioural interaction rewiring intervention
(`<:` `EcologicalInterfaces.AbstractEcologicalAction`) redistributing fraction
`rate ∈ [0, 1]` of each species' interaction effort toward partner species according to
`rule`:

- `:abundance_weighted` (default): shift foraging effort proportionally to partner
  abundances (Valdovinos et al. 2013, 2016).
- `:degree_weighted`: shift effort proportionally to partner network degrees.
- `:generalist_fallback`: shift effort toward the most generalist partner(s) (maximum
  degree).

`target_guild` specifies which guild rewires (`:animals`, `:plants`, or `:both`). Apply
to a [`MutualisticModel`](@ref) via [`rewire_mutualistic_model`](@ref) or
`EcologicalInterfaces.apply_action`.
"""
struct BehaviouralRewiring <: AbstractEcologicalAction
    rate::Float64
    rule::Symbol
    target_guild::Symbol
    function BehaviouralRewiring(
            rate::Real;
            rule::Symbol = :abundance_weighted,
            target_guild::Symbol = :animals
        )
        rf = Float64(rate)
        (isfinite(rf) && 0.0 <= rf <= 1.0) ||
            throw(NetworkDomainError(:rate, rate, "rewiring rate must lie in [0, 1]"))
        rule in _VALID_REWIRING_RULES ||
            throw(
            NetworkDomainError(
                :rule, rule,
                "rewiring rule must be one of $_VALID_REWIRING_RULES"
            )
        )
        target_guild in _VALID_REWIRING_GUILDS ||
            throw(
            NetworkDomainError(
                :target_guild, target_guild,
                "target_guild must be one of $_VALID_REWIRING_GUILDS"
            )
        )
        return new(rf, rule, target_guild)
    end
end

function BehaviouralRewiring(;
        rate::Real = 0.3, rule::Symbol = :abundance_weighted,
        target_guild::Symbol = :animals
    )
    return BehaviouralRewiring(rate; rule, target_guild)
end

function _rewiring_target_dist(
        rule::Symbol, degrees::Vector{Int},
        abundances::AbstractVector{Float64}
    )
    n = length(degrees)
    q = Vector{Float64}(undef, n)
    if rule === :abundance_weighted
        tot = 0.0
        @inbounds for k in 1:n
            v = max(0.0, abundances[k])
            q[k] = v
            tot += v
        end
        if tot > 0.0
            inv_t = 1.0 / tot
            @inbounds for k in 1:n
                q[k] *= inv_t
            end
        else
            fill!(q, 1.0 / n)
        end
    elseif rule === :degree_weighted
        tot = 0.0
        @inbounds for k in 1:n
            v = Float64(max(degrees[k], 0))
            q[k] = v
            tot += v
        end
        if tot > 0.0
            inv_t = 1.0 / tot
            @inbounds for k in 1:n
                q[k] *= inv_t
            end
        else
            fill!(q, 1.0 / n)
        end
    elseif rule === :generalist_fallback
        dmax = maximum(degrees; init = 0)
        if dmax > 0
            cnt = 0
            @inbounds for k in 1:n
                if degrees[k] == dmax
                    q[k] = 1.0
                    cnt += 1
                else
                    q[k] = 0.0
                end
            end
            inv_c = 1.0 / cnt
            @inbounds for k in 1:n
                q[k] *= inv_c
            end
        else
            fill!(q, 1.0 / n)
        end
    else
        throw(
            NetworkDomainError(
                :rule, rule,
                "rewiring rule must be one of $_VALID_REWIRING_RULES"
            )
        )
    end
    return q
end

"""
    rewire_mutualistic_model(model::MutualisticModel, rewiring::BehaviouralRewiring;
                             abundances = nothing) -> MutualisticModel

Return a new [`MutualisticModel`](@ref) (without mutating `model`) whose mutualistic
interaction matrices (`params.gamma_P`, `params.gamma_A`) and network weights redistribute
fraction `rewiring.rate` of foraging effort according to `rewiring.rule` and
`rewiring.target_guild`, preserving total foraging effort invariants cleanly:

- `target_guild = :animals`: preserves every animal's row sum of `gamma_A`, column sum of
  `gamma_P`, and column sum of `network.weights`.
- `target_guild = :plants`: preserves every plant's row sum of `gamma_P`, column sum of
  `gamma_A`, and row sum of `network.weights`.
- `target_guild = :both`: preserves every animal's row sum of `gamma_A`, every plant's row
  sum of `gamma_P`, and total weight sum of `network.weights`.

When `abundances` is omitted (`nothing`), `:abundance_weighted` rewiring uses `model.u0`.
"""
function rewire_mutualistic_model(
        model::MutualisticModel, rewiring::BehaviouralRewiring;
        abundances::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    R = length(model.params.alpha_P)
    C = length(model.params.alpha_A)
    ab = if abundances === nothing
        model.u0
    else
        length(abundances) == R + C ||
            throw(
            MutualismDynamicsError(
                :rewiring,
                "abundances must have length $(R + C), got $(length(abundances))"
            )
        )
        v = Float64.(abundances)
        all(x -> isfinite(x) && x >= 0.0, v) ||
            throw(
            MutualismDynamicsError(
                :rewiring,
                "abundances must be finite and >= 0"
            )
        )
        v
    end

    r = rewiring.rate
    p = model.params
    W = weight_matrix(model.network)
    if r == 0.0
        p_copy = MutualisticODEParams(
            copy(p.alpha_P), copy(p.alpha_A), copy(p.beta_P),
            copy(p.beta_A), copy(p.gamma_P), copy(p.gamma_A),
            copy(p.h_P), copy(p.h_A)
        )
        net_copy = WeightedBipartiteNetwork(
            copy(W), copy(model.network.row_species),
            copy(model.network.col_species),
            model.network.row_guild,
            model.network.col_guild,
            copy(model.network.metadata)
        )
        return MutualisticModel(
            net_copy, p_copy; u0 = copy(model.u0), tspan = model.tspan,
            extinction_threshold = model.extinction_threshold,
            metadata = model.metadata
        )
    end

    rdeg = row_degrees(model.network)
    cdeg = col_degrees(model.network)
    q_P = _rewiring_target_dist(rewiring.rule, rdeg, @view ab[1:R])
    q_A = _rewiring_target_dist(rewiring.rule, cdeg, @view ab[(R + 1):(R + C)])

    gP_new = Matrix{Float64}(undef, R, C)
    gA_new = Matrix{Float64}(undef, C, R)
    W_new = Matrix{Float64}(undef, R, C)
    keep = 1.0 - r

    if rewiring.target_guild === :animals
        @inbounds for j in 1:C
            ea = 0.0
            cp = 0.0
            wc = 0.0
            for i in 1:R
                ea += p.gamma_A[j, i]
                cp += p.gamma_P[i, j]
                wc += W[i, j]
            end
            for i in 1:R
                gA_new[j, i] = keep * p.gamma_A[j, i] + r * ea * q_P[i]
                gP_new[i, j] = keep * p.gamma_P[i, j] + r * cp * q_P[i]
                W_new[i, j] = keep * W[i, j] + r * wc * q_P[i]
            end
        end
    elseif rewiring.target_guild === :plants
        @inbounds for i in 1:R
            ep = 0.0
            ca = 0.0
            wr = 0.0
            for j in 1:C
                ep += p.gamma_P[i, j]
                ca += p.gamma_A[j, i]
                wr += W[i, j]
            end
            for j in 1:C
                gP_new[i, j] = keep * p.gamma_P[i, j] + r * ep * q_A[j]
                gA_new[j, i] = keep * p.gamma_A[j, i] + r * ca * q_A[j]
                W_new[i, j] = keep * W[i, j] + r * wr * q_A[j]
            end
        end
    else # :both
        w_row = vec(sum(W; dims = 2))
        w_col = vec(sum(W; dims = 1))
        @inbounds for j in 1:C
            ea = 0.0
            for i in 1:R
                ea += p.gamma_A[j, i]
            end
            for i in 1:R
                gA_new[j, i] = keep * p.gamma_A[j, i] + r * ea * q_P[i]
            end
        end
        @inbounds for i in 1:R
            ep = 0.0
            for j in 1:C
                ep += p.gamma_P[i, j]
            end
            for j in 1:C
                gP_new[i, j] = keep * p.gamma_P[i, j] + r * ep * q_A[j]
                W_new[i, j] = keep * W[i, j] +
                    0.5 * r * (w_col[j] * q_P[i] + w_row[i] * q_A[j])
            end
        end
    end

    p_new = MutualisticODEParams(
        copy(p.alpha_P), copy(p.alpha_A), copy(p.beta_P),
        copy(p.beta_A), gP_new, gA_new, copy(p.h_P), copy(p.h_A)
    )
    net_new = WeightedBipartiteNetwork(
        W_new, copy(model.network.row_species),
        copy(model.network.col_species),
        model.network.row_guild, model.network.col_guild,
        copy(model.network.metadata)
    )
    return MutualisticModel(
        net_new, p_new; u0 = copy(model.u0), tspan = model.tspan,
        extinction_threshold = model.extinction_threshold,
        metadata = model.metadata
    )
end

struct _RewiringODEParams
    base::MutualisticODEParams
    rewiring_rate::Float64
    rewiring_rule::Symbol
    animal_row_effort::Vector{Float64}
    animal_col_effort_P::Vector{Float64}
    static_q_P::Vector{Float64}
end

function _build_rewiring_ode_params(
        model::MutualisticModel, rewiring_rate::Float64,
        rewiring_rule::Symbol
    )
    p = model.params
    R = length(p.alpha_P)
    C = length(p.alpha_A)
    e_A = Vector{Float64}(undef, C)
    c_P = Vector{Float64}(undef, C)
    @inbounds for j in 1:C
        sa = 0.0
        sp = 0.0
        for i in 1:R
            sa += p.gamma_A[j, i]
            sp += p.gamma_P[i, j]
        end
        e_A[j] = sa
        c_P[j] = sp
    end
    rdeg = row_degrees(model.network)
    q_static = rewiring_rule === :abundance_weighted ? fill(1.0 / R, R) :
        _rewiring_target_dist(rewiring_rule, rdeg, ones(Float64, R))
    return _RewiringODEParams(p, rewiring_rate, rewiring_rule, e_A, c_P, q_static)
end

function _mutualistic_rewiring_rhs!(
        du::AbstractVector{Float64},
        u::AbstractVector{Float64},
        rp::_RewiringODEParams,
        t::Float64 = 0.0
    )
    _ = t
    p = rp.base
    R = length(p.alpha_P)
    C = length(p.alpha_A)
    r = rp.rewiring_rate
    keep = 1.0 - r

    # Compute effective plant foraging target share q_P(u) and summary moments
    P_tot = 0.0
    P_sq = 0.0
    @inbounds for i in 1:R
        Pi = max(0.0, u[i])
        P_tot += Pi
        P_sq += Pi * Pi
    end

    # Total rewired pollination pool sum_j C_j^P * A_j
    rewired_poll_pool = 0.0
    @inbounds for j in 1:C
        Aj = max(0.0, u[R + j])
        rewired_poll_pool += rp.animal_col_effort_P[j] * Aj
    end

    # Mean plant abundance weighted by q_P(u): sum_i q_P[i] * P_i
    weighted_P = if rp.rewiring_rule === :abundance_weighted
        P_tot > 0.0 ? (P_sq / P_tot) : 0.0
    else
        acc = 0.0
        @inbounds for i in 1:R
            acc += rp.static_q_P[i] * max(0.0, u[i])
        end
        acc
    end

    # Plant guild (indices 1:R)
    @inbounds for i in 1:R
        Pi = u[i]
        if Pi <= 0.0
            du[i] = 0.0
            continue
        end
        comp = 0.0
        for k in 1:R
            comp += p.beta_P[i, k] * u[k]
        end
        mut_base = 0.0
        for j in 1:C
            mut_base += p.gamma_P[i, j] * u[R + j]
        end
        qi = if rp.rewiring_rule === :abundance_weighted
            P_tot > 0.0 ? (Pi / P_tot) : (1.0 / R)
        else
            rp.static_q_P[i]
        end
        mut = keep * mut_base + r * qi * rewired_poll_pool
        du[i] = Pi * (p.alpha_P[i] - comp + mut / (1.0 + p.h_P[i] * mut))
    end

    # Animal guild (indices R+1:R+C)
    @inbounds for j in 1:C
        Aj = u[R + j]
        if Aj <= 0.0
            du[R + j] = 0.0
            continue
        end
        comp = 0.0
        for l in 1:C
            comp += p.beta_A[j, l] * u[R + l]
        end
        mut_base = 0.0
        for i in 1:R
            mut_base += p.gamma_A[j, i] * u[i]
        end
        mut = keep * mut_base + r * rp.animal_row_effort[j] * weighted_P
        du[R + j] = Aj * (p.alpha_A[j] - comp + mut / (1.0 + p.h_A[j] * mut))
    end
    return du
end

function _run_mutualism_ode(
        rhs!::F, u_init::Vector{Float64}, ts_f::Tuple{Float64, Float64},
        ode_p, method::Symbol, dt::Float64, reltol::Float64,
        abstol::Float64, max_steps::Int,
        extinction_threshold::Float64
    ) where {F}
    ts, us = if method === :dopri5
        _integrate_dopri5(
            rhs!, u_init, ts_f, ode_p;
            reltol, abstol, max_steps,
            extinction_threshold, dt_init = dt
        )
    elseif method === :rk4
        _integrate_rk4(rhs!, u_init, ts_f, ode_p; dt, extinction_threshold, max_steps)
    else
        throw(
            MutualismDynamicsError(
                :simulate,
                "method must be :dopri5 or :rk4, got :$method"
            )
        )
    end
    final_u = vec(us[:, end])
    du = zeros(Float64, length(u_init))
    rhs!(du, final_u, ode_p, ts[end])
    return ts, us, final_u, du
end

"""
    simulate_mutualism(model::MutualisticModel; u0=model.u0, tspan=model.tspan,
                       method=:dopri5, dt=0.05, reltol=1e-7, abstol=1e-9,
                       max_steps=100_000, steady_tol=1e-6,
                       rewiring_rate=0.0,
                       rewiring_rule=:abundance_weighted) -> MutualisticSimulation

Integrate the saturating mutualistic ODE system using a standalone pure-Julia adaptive
Dormand–Prince 5(4) (`method=:dopri5`, default) or fixed-step RK4 (`method=:rk4`) solver.

When `rewiring_rate > 0` (`∈ (0, 1]`), pollinators dynamically rewire fraction
`rewiring_rate` of their foraging effort according to `rewiring_rule`
(`:abundance_weighted`, `:generalist_fallback`, or `:degree_weighted`), while
`rewiring_rate == 0.0` (default) preserves bit-identical unrewired dynamics.
"""
function simulate_mutualism(
        model::MutualisticModel;
        u0::AbstractVector{<:Real} = model.u0,
        tspan::Tuple{Real, Real} = model.tspan,
        method::Symbol = :dopri5, dt::Real = 0.05, reltol::Real = 1.0e-7,
        abstol::Real = 1.0e-9, max_steps::Integer = 100_000,
        steady_tol::Real = 1.0e-6,
        rewiring_rate::Real = 0.0,
        rewiring_rule::Symbol = :abundance_weighted
    )
    R = length(model.params.alpha_P)
    C = length(model.params.alpha_A)
    u_init = Float64.(u0)
    length(u_init) == R + C ||
        throw(MutualismDynamicsError(:simulate, "u0 must have length $(R + C)"))
    rr = Float64(rewiring_rate)
    (isfinite(rr) && 0.0 <= rr <= 1.0) ||
        throw(
        NetworkDomainError(
            :rewiring_rate, rewiring_rate,
            "rewiring_rate must lie in [0, 1]"
        )
    )
    rewiring_rule in _VALID_REWIRING_RULES ||
        throw(
        NetworkDomainError(
            :rewiring_rule, rewiring_rule,
            "rewiring_rule must be one of $_VALID_REWIRING_RULES"
        )
    )

    ts_f = (Float64(tspan[1]), Float64(tspan[2]))
    ts, us, final_u, du = if rr > 0.0
        rewiring_p = _build_rewiring_ode_params(model, rr, rewiring_rule)
        _run_mutualism_ode(
            _mutualistic_rewiring_rhs!, u_init, ts_f, rewiring_p, method,
            Float64(dt), Float64(reltol), Float64(abstol), Int(max_steps),
            model.extinction_threshold
        )
    else
        _run_mutualism_ode(
            mutualistic_rhs!, u_init, ts_f, model.params, method,
            Float64(dt), Float64(reltol), Float64(abstol), Int(max_steps),
            model.extinction_threshold
        )
    end
    rhs_norm = maximum(abs, du; init = 0.0)
    return MutualisticSimulation(
        ts, us, us[1:R, :], us[(R + 1):(R + C), :], final_u,
        rhs_norm <= Float64(steady_tol), rhs_norm,
        copy(model.network.row_species),
        copy(model.network.col_species)
    )
end

"""
    mutualistic_jacobian(params::MutualisticODEParams, u::AbstractVector{<:Real}) -> Matrix{Float64}
    mutualistic_jacobian(model::MutualisticModel, u::AbstractVector{<:Real}) -> Matrix{Float64}

Exact analytical ``(R+C) \\times (R+C)`` Jacobian matrix ``J_{ij} = \\partial \\dot{u}_i / \\partial u_j``
of the Bastolla–Rohr Holling-II mutualistic ODE system evaluated at state `u = [P; A]`.
"""
function mutualistic_jacobian(p::MutualisticODEParams, u_in::AbstractVector{<:Real})
    R = length(p.alpha_P)
    C = length(p.alpha_A)
    length(u_in) == R + C ||
        throw(
        MutualismDynamicsError(
            :jacobian,
            "state vector must have length $(R + C), got $(length(u_in))"
        )
    )
    u = Float64.(u_in)
    J = zeros(Float64, R + C, R + C)

    # Plant rows (1:R)
    @inbounds for i in 1:R
        Pi = u[i]
        comp = 0.0
        for k in 1:R
            comp += p.beta_P[i, k] * u[k]
        end
        mut = 0.0
        for j in 1:C
            mut += p.gamma_P[i, j] * u[R + j]
        end
        denom = 1.0 + p.h_P[i] * mut
        fi = p.alpha_P[i] - comp + mut / denom
        inv_d2 = 1.0 / (denom * denom)

        for k in 1:R
            J[i, k] = -Pi * p.beta_P[i, k]
        end
        J[i, i] += fi
        for j in 1:C
            J[i, R + j] = Pi * p.gamma_P[i, j] * inv_d2
        end
    end

    # Animal rows (R+1:R+C)
    @inbounds for j in 1:C
        Aj = u[R + j]
        comp = 0.0
        for l in 1:C
            comp += p.beta_A[j, l] * u[R + l]
        end
        mut = 0.0
        for i in 1:R
            mut += p.gamma_A[j, i] * u[i]
        end
        denom = 1.0 + p.h_A[j] * mut
        fj = p.alpha_A[j] - comp + mut / denom
        inv_d2 = 1.0 / (denom * denom)

        for i in 1:R
            J[R + j, i] = Aj * p.gamma_A[j, i] * inv_d2
        end
        for l in 1:C
            J[R + j, R + l] = -Aj * p.beta_A[j, l]
        end
        J[R + j, R + j] += fj
    end
    return J
end

function mutualistic_jacobian(model::MutualisticModel, u::AbstractVector{<:Real})
    return mutualistic_jacobian(model.params, u)
end

"""
    mutualistic_equilibrium(model::MutualisticModel; u0=model.u0, tspan=(0.0, 500.0),
                            polish=true, tol=1e-10, max_newton=40) -> NamedTuple

Find the equilibrium state of `model` by integrating to the attractor and optionally
polishing active species via damped Newton–Raphson using the exact analytical Jacobian
[`mutualistic_jacobian`](@ref).

Returns `(u=..., plants=..., animals=..., converged=..., residual=..., is_feasible=...,
is_locally_stable=..., max_real_eigval=...)`.
"""
function mutualistic_equilibrium(
        model::MutualisticModel;
        u0::AbstractVector{<:Real} = model.u0,
        tspan::Tuple{Real, Real} = (0.0, 500.0), polish::Bool = true,
        tol::Real = 1.0e-10, max_newton::Integer = 40
    )
    R = length(model.params.alpha_P)
    C = length(model.params.alpha_A)
    sim = simulate_mutualism(model; u0, tspan, steady_tol = tol)
    u = copy(sim.final_state)
    du = zeros(Float64, R + C)
    mutualistic_rhs!(du, u, model.params, 0.0)
    res = maximum(abs, du; init = 0.0)

    if polish && res > Float64(tol)
        active = findall(>(model.extinction_threshold), u)
        if !isempty(active)
            for _ in 1:Int(max_newton)
                mutualistic_rhs!(du, u, model.params, 0.0)
                res = maximum(abs, du; init = 0.0)
                res <= Float64(tol) && break
                J = mutualistic_jacobian(model.params, u)
                Ja = J[active, active]
                fa = du[active]
                F = lu(Ja; check = false)
                issuccess(F) || break
                step_a = -(F \ fa)
                # Backtracking line search keeping active species non-negative
                lam = 1.0
                accepted = false
                u_try = copy(u)
                du_try = similar(du)
                for _ in 1:12
                    copyto!(u_try, u)
                    valid = true
                    for (k, idx) in enumerate(active)
                        val = u[idx] + lam * step_a[k]
                        if !isfinite(val) || val < 0.0
                            valid = false
                            break
                        end
                        u_try[idx] = val
                    end
                    if valid
                        mutualistic_rhs!(du_try, u_try, model.params, 0.0)
                        res_try = maximum(abs, du_try; init = 0.0)
                        if res_try < res
                            copyto!(u, u_try)
                            res = res_try
                            accepted = true
                            break
                        end
                    end
                    lam *= 0.5
                end
                accepted || break
            end
        end
    end

    mutualistic_rhs!(du, u, model.params, 0.0)
    res = maximum(abs, du; init = 0.0)
    J_eq = mutualistic_jacobian(model.params, u)
    eigs = eigvals(J_eq)
    max_re = maximum(real, eigs)
    feas = all(>(model.extinction_threshold), u)
    return (;
        u, plants = u[1:R], animals = u[(R + 1):(R + C)],
        converged = (res <= max(Float64(tol), 1.0e-6)), residual = res, is_feasible = feas,
        is_locally_stable = (max_re < -1.0e-9), max_real_eigval = max_re,
    )
end

# ------------------------------------------------------------------------------
# Feasibility domain & structural stability (Rohr et al. 2014; Saavedra et al. 2017)
# ------------------------------------------------------------------------------

function _effective_interaction_matrix(
        p::MutualisticODEParams,
        u_ref::Union{Nothing, AbstractVector{<:Real}}
    )
    R = length(p.alpha_P)
    C = length(p.alpha_A)
    S = R + C
    M = zeros(Float64, S, S)
    M[1:R, 1:R] .= -p.beta_P
    M[(R + 1):S, (R + 1):S] .= -p.beta_A
    if u_ref === nothing
        M[1:R, (R + 1):S] .= p.gamma_P
        M[(R + 1):S, 1:R] .= p.gamma_A
    else
        u = Float64.(u_ref)
        @inbounds for i in 1:R
            mut = 0.0
            for j in 1:C
                mut += p.gamma_P[i, j] * u[R + j]
            end
            inv_d = 1.0 / (1.0 + p.h_P[i] * mut)
            for j in 1:C
                M[i, R + j] = p.gamma_P[i, j] * inv_d
            end
        end
        @inbounds for j in 1:C
            mut = 0.0
            for i in 1:R
                mut += p.gamma_A[j, i] * u[i]
            end
            inv_d = 1.0 / (1.0 + p.h_A[j] * mut)
            for i in 1:R
                M[R + j, i] = p.gamma_A[j, i] * inv_d
            end
        end
    end
    return M
end

# Genz (1992) separation-of-variables Monte Carlo estimator for orthant probability
# P(L * w > 0), w ~ N(0, I_S), computing log(Omega) accurately without underflow.
function _genz_log_orthant(
        L::LowerTriangular{Float64, Matrix{Float64}}, n_samples::Int,
        rng::AbstractRNG
    )
    S = size(L, 1)
    S == 1 && return log(0.5)
    log_vals = Vector{Float64}(undef, n_samples)
    w = Vector{Float64}(undef, S)
    for m in 1:n_samples
        log_p = log(0.5)
        w[1] = _norminvcdf(0.5 + 0.5 * rand(rng))
        @inbounds for k in 2:S
            acc = 0.0
            for j in 1:(k - 1)
                acc += L[k, j] * w[j]
            end
            a_k = -acc / L[k, k]
            cdf_a = _normcdf(a_k)
            pk = max(1.0 - cdf_a, 1.0e-300)
            log_p += log(pk)
            if k < S
                w[k] = _norminvcdf(cdf_a + pk * rand(rng))
            end
        end
        log_vals[m] = log_p
    end
    # Log-sum-exp mean
    m_max = maximum(log_vals)
    acc = 0.0
    @inbounds for lv in log_vals
        acc += exp(lv - m_max)
    end
    return m_max + log(acc / n_samples)
end

"""
    mutualistic_feasibility_domain(model_or_params; u_ref=nothing, n_samples=4000,
                                   rng=Xoshiro(1)) -> NamedTuple

Compute the feasibility domain ``\\Omega`` and species-normalised structural stability
``\\omega = \\Omega^{1/S}`` of a mutualistic network (Rohr, Saavedra & Bascompte 2014,
*Science* 345:1253497; Saavedra et al. 2017, *Ecological Monographs* 87:470–486).

Constructs the effective interaction matrix ``M_{\\text{eff}}`` (exact Lotka–Volterra
form when `u_ref=nothing`, or saturated effective matrix at reference state `u_ref`),
computes the exact spherical orthant probability via closed form for ``S = 2`` or Genz's
(1992) Cholesky separation-of-variables estimator for ``S \\ge 3``, and returns:

- `Omega`: raw fraction of the ``S``-sphere occupied by the feasibility cone.
- `omega`: per-species normalised structural stability ``\\Omega^{1/S} \\in [0, 1]``.
- `log_Omega`: natural log of `Omega` (never underflows in high dimensions).
- `centroid`: unit vector at the centre of the feasibility cone.
- `angle_to_centroid`: angle (radians) between the model's intrinsic growth vector
  ``\\alpha`` and `centroid`.
- `is_feasible_linear`: whether ``u^* = -M_{\\text{eff}}^{-1} \\alpha > 0``.
- `is_dynamically_stable`: whether all eigenvalues of ``M_{\\text{eff}}`` have negative real parts.
- `effective_matrix`: the ``S \\times S`` matrix ``M_{\\text{eff}}``.
"""
function mutualistic_feasibility_domain(
        p::MutualisticODEParams;
        u_ref::Union{Nothing, AbstractVector{<:Real}} = nothing,
        n_samples::Integer = 4000,
        rng::AbstractRNG = Xoshiro(1)
    )
    ns = Int(n_samples)
    ns >= 10 || throw(MutualismDynamicsError(:feasibility, "n_samples must be >= 10"))
    M = _effective_interaction_matrix(p, u_ref)
    S = size(M, 1)
    alpha = vcat(p.alpha_P, p.alpha_A)

    # Spanning cone vectors V = -M (columns normalised to unit vectors)
    V = -M
    V_hat = similar(V)
    @inbounds for j in 1:S
        nj = norm(@view V[:, j])
        if nj <= 1.0e-15
            return (;
                Omega = 0.0, omega = 0.0, log_Omega = -Inf, centroid = zeros(S),
                angle_to_centroid = NaN, is_feasible_linear = false,
                is_dynamically_stable = false, effective_matrix = M,
            )
        end
        for i in 1:S
            V_hat[i, j] = V[i, j] / nj
        end
    end

    # Centroid vector of the simplicial cone
    c_raw = vec(sum(V_hat; dims = 2))
    cnorm = norm(c_raw)
    centroid = cnorm > 0.0 ? c_raw ./ cnorm : zeros(S)
    anorm = norm(alpha)
    angle = if anorm > 0.0 && cnorm > 0.0
        acos(clamp(dot(alpha ./ anorm, centroid), -1.0, 1.0))
    else
        NaN
    end

    eigs = eigvals(M)
    dyn_stable = all(ev -> real(ev) < -1.0e-9, eigs)

    F_M = lu(M; check = false)
    lin_feas = if issuccess(F_M)
        u_lin = -(F_M \ alpha)
        all(>(0.0), u_lin)
    else
        false
    end

    # Gram matrix G = V_hat' * V_hat and inverse covariance Sigma = G^{-1}
    G = Symmetric(transpose(V_hat) * V_hat)
    chol_G = cholesky(G; check = false)
    if !issuccess(chol_G)
        return (;
            Omega = 0.0, omega = 0.0, log_Omega = -Inf, centroid, angle_to_centroid = angle,
            is_feasible_linear = lin_feas, is_dynamically_stable = dyn_stable,
            effective_matrix = M,
        )
    end

    log_Omega = if S == 2
        rho = clamp(dot(@view(V_hat[:, 1]), @view(V_hat[:, 2])), -1.0, 1.0)
        log(max(acos(rho) / (2.0 * pi), 1.0e-300))
    else
        Sigma = Symmetric(inv(chol_G))
        chol_S = cholesky(Sigma; check = false)
        if !issuccess(chol_S)
            -Inf
        else
            _genz_log_orthant(LowerTriangular(Matrix{Float64}(chol_S.L)), ns, rng)
        end
    end

    Omega = isfinite(log_Omega) ? exp(log_Omega) : 0.0
    omega = isfinite(log_Omega) ? exp(log_Omega / S) : 0.0
    return (;
        Omega, omega, log_Omega, centroid, angle_to_centroid = angle,
        is_feasible_linear = lin_feas, is_dynamically_stable = dyn_stable,
        effective_matrix = M,
    )
end

function mutualistic_feasibility_domain(
        model::MutualisticModel;
        u_ref::Union{Nothing, AbstractVector{<:Real}} = nothing,
        n_samples::Integer = 4000,
        rng::AbstractRNG = Xoshiro(1)
    )
    return mutualistic_feasibility_domain(model.params; u_ref, n_samples, rng)
end

"""
    structural_stability(model_or_params; u_ref=nothing, n_samples=4000, rng=Xoshiro(1))

Alias for [`mutualistic_feasibility_domain`](@ref), computing Rohr–Saavedra–Bascompte
structural stability metrics (`Omega`, `omega`, `centroid`, `angle_to_centroid`).
"""
const structural_stability = mutualistic_feasibility_domain

# ------------------------------------------------------------------------------
# Pollinator decline tipping & hysteresis sweep (Lever et al. 2014)
# ------------------------------------------------------------------------------

"""
    TippingAnalysisResult

Output of [`pollinator_decline_tipping`](@ref), holding forward and backward continuation
branches across `driver_values`, detected `collapse_threshold`, `recovery_threshold`,
`has_hysteresis`, and `hysteresis_area`.
"""
struct TippingAnalysisResult
    driver_values::Vector{Float64}
    forward_plants::Vector{Float64}
    forward_animals::Vector{Float64}
    backward_plants::Vector{Float64}
    backward_animals::Vector{Float64}
    forward_richness::Vector{Int}
    backward_richness::Vector{Int}
    collapse_threshold::Float64
    recovery_threshold::Float64
    has_hysteresis::Bool
    hysteresis_area::Float64
end

function _shift_pollinator_decay(
        model::MutualisticModel, decay::Float64,
        u0::Vector{Float64}, tspan::Tuple{Float64, Float64}
    )
    p = model.params
    p_new = MutualisticODEParams(
        copy(p.alpha_P), p.alpha_A .- decay, copy(p.beta_P),
        copy(p.beta_A), copy(p.gamma_P), copy(p.gamma_A),
        copy(p.h_P), copy(p.h_A)
    )
    return MutualisticModel(
        model.network, p_new; u0, tspan,
        extinction_threshold = model.extinction_threshold,
        metadata = model.metadata
    )
end

"""
    pollinator_decline_tipping(model::MutualisticModel;
                               driver_values=collect(range(0.0, 1.5; length=31)),
                               tspan=(0.0, 200.0), recovery_seed=1e-3,
                               collapse_fraction=0.1, hysteresis_tol=0.05,
                               rewiring_rate=0.0,
                               rewiring_rule=:abundance_weighted) -> TippingAnalysisResult

Sweep a pollinator mortality/decay driver ``d_A`` (subtracted from `params.alpha_A`)
forward (from high abundance) and backward (from collapsed abundance with small
re-colonisation seed `recovery_seed`) to detect abrupt community collapse and hysteresis
(Lever et al. 2014, *Ecology Letters* 17:350–359).

Optionally enables dynamic behavioural foraging rewiring via `rewiring_rate ∈ [0, 1]` and
`rewiring_rule` (`:abundance_weighted`, `:generalist_fallback`, or `:degree_weighted`),
preserving bit-identical dynamics when `rewiring_rate == 0.0`.
"""
function pollinator_decline_tipping(
        model::MutualisticModel;
        driver_values::AbstractVector{<:Real} = collect(
            range(
                0.0,
                1.5;
                length = 31
            )
        ),
        tspan::Tuple{Real, Real} = (0.0, 200.0),
        recovery_seed::Real = 1.0e-3,
        collapse_fraction::Real = 0.1,
        hysteresis_tol::Real = 0.05,
        rewiring_rate::Real = 0.0,
        rewiring_rule::Symbol = :abundance_weighted
    )
    dvals = sort(Float64.(driver_values))
    length(dvals) >= 2 ||
        throw(MutualismDynamicsError(:tipping, "driver_values must have >= 2 values"))
    seed_val = Float64(recovery_seed)
    (isfinite(seed_val) && seed_val >= 0.0) ||
        throw(MutualismDynamicsError(:tipping, "recovery_seed must be >= 0"))
    rr = Float64(rewiring_rate)
    (isfinite(rr) && 0.0 <= rr <= 1.0) ||
        throw(
        NetworkDomainError(
            :rewiring_rate, rewiring_rate,
            "rewiring_rate must lie in [0, 1]"
        )
    )
    rewiring_rule in _VALID_REWIRING_RULES ||
        throw(
        NetworkDomainError(
            :rewiring_rule, rewiring_rule,
            "rewiring_rule must be one of $_VALID_REWIRING_RULES"
        )
    )
    ts = (Float64(tspan[1]), Float64(tspan[2]))
    R = length(model.params.alpha_P)
    C = length(model.params.alpha_A)
    K = length(dvals)

    fwd_P = Vector{Float64}(undef, K)
    fwd_A = Vector{Float64}(undef, K)
    fwd_S = Vector{Int}(undef, K)

    # Forward branch (increasing driver)
    u_cur = copy(model.u0)
    for k in 1:K
        u_start = max.(u_cur, seed_val)
        m_k = _shift_pollinator_decay(model, dvals[k], u_start, ts)
        sim = simulate_mutualism(
            m_k; u0 = u_start, tspan = ts, rewiring_rate = rr,
            rewiring_rule = rewiring_rule
        )
        u_cur = sim.final_state
        fwd_P[k] = sum(@view u_cur[1:R])
        fwd_A[k] = sum(@view u_cur[(R + 1):(R + C)])
        fwd_S[k] = count(>(max(model.extinction_threshold, 1.0e-4)), u_cur)
    end

    # Backward branch (decreasing driver starting from high-stress state)
    bwd_P = Vector{Float64}(undef, K)
    bwd_A = Vector{Float64}(undef, K)
    bwd_S = Vector{Int}(undef, K)

    u_back = min.(u_cur, seed_val)
    for k in K:-1:1
        u_start = max.(u_back, seed_val)
        m_k = _shift_pollinator_decay(model, dvals[k], u_start, ts)
        sim = simulate_mutualism(
            m_k; u0 = u_start, tspan = ts, rewiring_rate = rr,
            rewiring_rule = rewiring_rule
        )
        u_back = sim.final_state
        bwd_P[k] = sum(@view u_back[1:R])
        bwd_A[k] = sum(@view u_back[(R + 1):(R + C)])
        bwd_S[k] = count(>(max(model.extinction_threshold, 1.0e-4)), u_back)
    end

    # Detect collapse and recovery thresholds relative to initial pollinator abundance
    base_A = max(fwd_A[1], maximum(fwd_A))
    thr_A = Float64(collapse_fraction) * base_A
    collapse_idx = findfirst(k -> fwd_A[k] <= thr_A, 1:K)
    collapse_thr = collapse_idx === nothing ? NaN : dvals[collapse_idx]

    # Recovery threshold: highest driver value on backward branch where pollinators exceed thr_A
    rec_idx = findlast(k -> bwd_A[k] > thr_A, 1:K)
    recovery_thr = (collapse_idx === nothing || rec_idx === nothing) ? NaN : dvals[rec_idx]

    # Hysteresis area via trapezoidal rule
    area = 0.0
    max_diff = 0.0
    @inbounds for k in 1:K
        diff_k = abs(fwd_A[k] - bwd_A[k])
        diff_k > max_diff && (max_diff = diff_k)
        if k < K
            diff_next = abs(fwd_A[k + 1] - bwd_A[k + 1])
            area += 0.5 * (diff_k + diff_next) * (dvals[k + 1] - dvals[k])
        end
    end
    has_hyst = max_diff > Float64(hysteresis_tol) * max(base_A, 1.0)
    return TippingAnalysisResult(
        dvals, fwd_P, fwd_A, bwd_P, bwd_A, fwd_S, bwd_S,
        collapse_thr, recovery_thr, has_hyst, area
    )
end
