#!/usr/bin/env Rscript
# Cross-language R reference computations for BipartiteEcologicalNetworks.jl.
#
# Uses CRAN packages:
#   - vegan    (nestednodf, nullmodel / curveball)
#   - deSolve  (ode with lsoda and rk4)
#   - igraph   (graph_from_biadjacency_matrix, degree, strength, components,
#               bipartite_projection, modularity)
#   - jsonlite (JSON I/O)
#   - stats    (r2dtable, Patefield AS 159)
# plus independent base-R implementations of Bluthgen et al. (2006) d' and H2',
# Barber (2007) bipartite modularity Q_B, marginal-total WNODF, and central
# finite-difference Jacobians.
#
# Usage:
#   Rscript validation/validate_bipartite.R <inputs.json> <outputs.json>

suppressPackageStartupMessages({
  library(jsonlite)
  library(vegan)
  library(deSolve)
  library(igraph)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript validation/validate_bipartite.R <inputs.json> <outputs.json>")
}
input_path <- args[1]
output_path <- args[2]

inp <- fromJSON(input_path, simplifyVector = FALSE)

# Helper: convert row-major JSON list-of-lists to numeric R matrix
to_mat <- function(x) {
  rows <- lapply(x, function(r) as.numeric(unlist(r)))
  do.call(rbind, rows)
}

# Helper: convert R matrix to row-major list-of-lists for exact JSON transport
from_mat <- function(M) {
  lapply(seq_len(nrow(M)), function(i) as.numeric(M[i, ]))
}

# ------------------------------------------------------------------------------
# 1. Independent base-R marginal-total WNODF (Almeida-Neto & Ulrich 2011 variant
#    sorting by decreasing marginal totals with tie-breaking by degree)
# ------------------------------------------------------------------------------
wnodf_marginal_r <- function(W, order = TRUE, strict = TRUE) {
  R <- nrow(W)
  C <- ncol(W)
  rtot <- rowSums(W)
  ctot <- colSums(W)
  rdeg <- rowSums(W > 0)
  cdeg <- colSums(W > 0)

  if (order) {
    rord <- order(-rtot, -rdeg, seq_len(R))
    cord <- order(-ctot, -cdeg, seq_len(C))
    W <- W[rord, cord, drop = FALSE]
    rtot <- rtot[rord]
    ctot <- ctot[cord]
    rdeg <- rdeg[rord]
    cdeg <- cdeg[cord]
  }

  row_sum <- 0.0
  n_rp <- R * (R - 1) / 2
  if (R >= 2) {
    for (i in 1:(R - 1)) {
      for (j in (i + 1):R) {
        if (rtot[i] > rtot[j] && rdeg[j] > 0) {
          pos <- W[j, ] > 0
          kij <- if (strict) sum(W[i, pos] > W[j, pos]) else sum(W[i, pos] >= W[j, pos])
          row_sum <- row_sum + 100.0 * kij / rdeg[j]
        }
      }
    }
  }

  col_sum <- 0.0
  n_cp <- C * (C - 1) / 2
  if (C >= 2) {
    for (k in 1:(C - 1)) {
      for (l in (k + 1):C) {
        if (ctot[k] > ctot[l] && cdeg[l] > 0) {
          pos <- W[, l] > 0
          kkl <- if (strict) sum(W[pos, k] > W[pos, l]) else sum(W[pos, k] >= W[pos, l])
          col_sum <- col_sum + 100.0 * kkl / cdeg[l]
        }
      }
    }
  }

  list(
    total = (row_sum + col_sum) / (n_rp + n_cp),
    rows = if (n_rp > 0) row_sum / n_rp else 0.0,
    cols = if (n_cp > 0) col_sum / n_cp else 0.0
  )
}

# ------------------------------------------------------------------------------
# 2. Independent base-R Bluthgen et al. (2006) d' and H2'
# ------------------------------------------------------------------------------
xlogx <- function(x) ifelse(x > 0, x * log(x), 0.0)

d_min_integer_r <- function(ri, c_int, q) {
  C <- length(c_int)
  if (ri <= 0) return(0.0)
  x <- integer(C)
  rem <- ri
  for (j in seq_len(C)) {
    if (c_int[j] > 0 && q[j] > 0) {
      xj <- min(c_int[j], as.integer(floor(ri * q[j])))
      x[j] <- xj
      rem <- rem - xj
    }
  }
  while (rem > 0) {
    best_j <- 0L
    best_delta <- Inf
    for (j in seq_len(C)) {
      if (x[j] < c_int[j] && q[j] > 0) {
        delta <- xlogx(x[j] + 1) - xlogx(x[j]) - log(q[j])
        if (delta < best_delta) {
          best_delta <- delta
          best_j <- j
        }
      }
    }
    if (best_j == 0L) break
    x[best_j] <- x[best_j] + 1L
    rem <- rem - 1L
  }
  pos <- x > 0
  p <- x[pos] / ri
  max(0.0, sum(p * log(p / q[pos])))
}

d_prime_rows_r <- function(W, integer_bounds = TRUE) {
  R <- nrow(W)
  C <- ncol(W)
  m <- sum(W)
  rs <- rowSums(W)
  cs <- colSums(W)
  q <- cs / m
  c_int <- as.integer(round(cs))
  d_raw <- numeric(R)
  d_norm <- numeric(R)
  for (i in seq_len(R)) {
    if (rs[i] <= 0) next
    pos <- W[i, ] > 0
    p <- W[i, pos] / rs[i]
    di <- max(0.0, sum(p * log(p / q[pos])))
    d_raw[i] <- di
    d_max <- log(m / rs[i])
    d_min <- if (integer_bounds) d_min_integer_r(as.integer(round(rs[i])), c_int, q) else 0.0
    denom <- d_max - d_min
    d_norm[i] <- if (denom > 1e-14) min(1.0, max(0.0, (di - d_min) / denom)) else 0.0
  }
  list(d_prime = d_norm, d_raw = d_raw)
}

h2_matrix_r <- function(W) {
  m <- sum(W)
  if (m <= 0) return(0.0)
  p <- W[W > 0] / m
  -sum(p * log(p))
}

h2_max_integer_r <- function(r_int, c_int) {
  R <- length(r_int)
  C <- length(c_int)
  m <- sum(r_int)
  B <- floor(outer(r_int, c_int) / m)
  r_rem <- r_int - rowSums(B)
  c_rem <- c_int - colSums(B)
  while (sum(r_rem) > 0) {
    best_i <- 0L
    best_j <- 0L
    best_cost <- Inf
    for (i in seq_len(R)) {
      if (r_rem[i] <= 0) next
      for (j in seq_len(C)) {
        if (c_rem[j] <= 0) next
        cost <- xlogx(B[i, j] + 1) - xlogx(B[i, j])
        if (cost < best_cost) {
          best_cost <- cost
          best_i <- i
          best_j <- j
        }
      }
    }
    B[best_i, best_j] <- B[best_i, best_j] + 1
    r_rem[best_i] <- r_rem[best_i] - 1
    c_rem[best_j] <- c_rem[best_j] - 1
  }
  # 2x2 discrete convex descent on sum B_ij log B_ij
  improved <- TRUE
  iter <- 0L
  while (improved && iter < 500L) {
    improved <- FALSE
    iter <- iter + 1L
    for (i1 in 1:(R - 1)) {
      for (i2 in (i1 + 1):R) {
        for (j1 in 1:(C - 1)) {
          for (j2 in (j1 + 1):C) {
            a <- B[i1, j1]; b <- B[i1, j2]; cc <- B[i2, j1]; d <- B[i2, j2]
            cur <- xlogx(a) + xlogx(b) + xlogx(cc) + xlogx(d)
            if (b > 0 && cc > 0) {
              nxt <- xlogx(a + 1) + xlogx(b - 1) + xlogx(cc - 1) + xlogx(d + 1)
              if (nxt < cur - 1e-13) {
                B[i1, j1] <- a + 1; B[i1, j2] <- b - 1
                B[i2, j1] <- cc - 1; B[i2, j2] <- d + 1
                improved <- TRUE
                next
              }
            }
            if (a > 0 && d > 0) {
              nxt <- xlogx(a - 1) + xlogx(b + 1) + xlogx(cc + 1) + xlogx(d - 1)
              if (nxt < cur - 1e-13) {
                B[i1, j1] <- a - 1; B[i1, j2] <- b + 1
                B[i2, j1] <- cc + 1; B[i2, j2] <- d - 1
                improved <- TRUE
              }
            }
          }
        }
      }
    }
  }
  h2_matrix_r(B)
}

h2_min_greedy_r <- function(r, c, r_ord, c_ord) {
  r <- as.numeric(r)
  c <- as.numeric(c)
  m <- sum(r)
  h2 <- 0.0
  ri <- 1L; ci <- 1L
  while (ri <= length(r_ord) && ci <= length(c_ord)) {
    i <- r_ord[ri]; j <- c_ord[ci]
    if (r[i] <= 1e-14) { ri <- ri + 1L; next }
    if (c[j] <= 1e-14) { ci <- ci + 1L; next }
    v <- min(r[i], c[j])
    p <- v / m
    h2 <- h2 - p * log(p)
    r[i] <- r[i] - v
    c[j] <- c[j] - v
    if (r[i] <= 1e-14) ri <- ri + 1L
    if (c[j] <= 1e-14) ci <- ci + 1L
  }
  h2
}

h2_min_largest_pair_r <- function(r, c) {
  r <- as.numeric(r)
  c <- as.numeric(c)
  m <- sum(r)
  h2 <- 0.0
  repeat {
    if (max(r) <= 1e-14 || max(c) <= 1e-14) break
    i <- which.max(r)
    j <- which.max(c)
    v <- min(r[i], c[j])
    p <- v / m
    h2 <- h2 - p * log(p)
    r[i] <- r[i] - v
    c[j] <- c[j] - v
  }
  h2
}

h2_min_exact_match_r <- function(r, c) {
  r <- as.numeric(r)
  c <- as.numeric(c)
  m <- sum(r)
  h2 <- 0.0
  for (i in seq_along(r)) {
    if (r[i] <= 1e-14) next
    for (j in seq_along(c)) {
      if (c[j] > 1e-14 && abs(r[i] - c[j]) <= 1e-12) {
        p <- r[i] / m
        h2 <- h2 - p * log(p)
        r[i] <- 0.0
        c[j] <- 0.0
        break
      }
    }
  }
  h2 + h2_min_largest_pair_r(r, c)
}

h2_prime_r <- function(W, integer_bounds = TRUE, n_restarts = 500L) {
  m <- sum(W)
  rs <- rowSums(W)
  cs <- colSums(W)
  h2_obs <- h2_matrix_r(W)
  h_r <- -sum((rs[rs > 0] / m) * log(rs[rs > 0] / m))
  h_c <- -sum((cs[cs > 0] / m) * log(cs[cs > 0] / m))
  h2_cont_max <- h_r + h_c
  mi <- max(0.0, h2_cont_max - h2_obs)
  h2_max <- if (integer_bounds) {
    max(h2_obs, h2_max_integer_r(as.integer(round(rs)), as.integer(round(cs))))
  } else {
    max(h2_obs, h2_cont_max)
  }
  set.seed(2026)
  best_min <- min(
    h2_obs,
    h2_min_largest_pair_r(rs, cs),
    h2_min_exact_match_r(rs, cs),
    h2_min_greedy_r(rs, cs, order(rs, decreasing = TRUE), order(cs, decreasing = TRUE)),
    h2_min_greedy_r(rs, cs, order(rs, decreasing = FALSE), order(cs, decreasing = FALSE)),
    h2_min_greedy_r(rs, cs, order(rs, decreasing = TRUE), order(cs, decreasing = FALSE)),
    h2_min_greedy_r(rs, cs, order(rs, decreasing = FALSE), order(cs, decreasing = TRUE))
  )
  for (k in seq_len(as.integer(n_restarts))) {
    cand <- h2_min_greedy_r(rs, cs, sample.int(length(rs)), sample.int(length(cs)))
    if (cand < best_min) best_min <- cand
  }
  h2p <- if (h2_max - best_min > 1e-14) {
    min(1.0, max(0.0, (h2_max - h2_obs) / (h2_max - best_min)))
  } else {
    0.0
  }
  list(H2_prime = h2p, H2 = h2_obs, H2_min = best_min, H2_max = h2_max,
       mutual_information = mi)
}

# ------------------------------------------------------------------------------
# Run all validations
# ------------------------------------------------------------------------------
out <- list(
  versions = list(
    R = R.version.string,
    vegan = as.character(packageVersion("vegan")),
    deSolve = as.character(packageVersion("deSolve")),
    igraph = as.character(packageVersion("igraph")),
    jsonlite = as.character(packageVersion("jsonlite"))
  )
)

# --- A. Binary & Weighted NODF via vegan::nestednodf ---
nodf_res <- list()
for (nm in names(inp$nodf_networks)) {
  W <- to_mat(inp$nodf_networks[[nm]]$weights)
  v_bin_ord   <- nestednodf(W, order = TRUE,  weighted = FALSE)$statistic
  v_bin_noord <- nestednodf(W, order = FALSE, weighted = FALSE)$statistic
  v_w_strict  <- nestednodf(W, order = TRUE,  weighted = TRUE, wbinary = FALSE)$statistic
  v_w_weak    <- nestednodf(W, order = TRUE,  weighted = TRUE, wbinary = TRUE)$statistic
  v_w_noord   <- nestednodf(W, order = FALSE, weighted = TRUE, wbinary = FALSE)$statistic
  r_w_strict  <- wnodf_marginal_r(W, order = TRUE, strict = TRUE)
  r_w_weak    <- wnodf_marginal_r(W, order = TRUE, strict = FALSE)
  nodf_res[[nm]] <- list(
    vegan_binary_ordered = list(
      total = unname(v_bin_ord["NODF"]),
      rows  = unname(v_bin_ord["N.rows"]),
      cols  = unname(v_bin_ord["N.columns"])
    ),
    vegan_binary_unordered = list(
      total = unname(v_bin_noord["NODF"]),
      rows  = unname(v_bin_noord["N.rows"]),
      cols  = unname(v_bin_noord["N.columns"])
    ),
    vegan_weighted_strict = list(
      total = unname(v_w_strict["NODF"]),
      rows  = unname(v_w_strict["N.rows"]),
      cols  = unname(v_w_strict["N.columns"])
    ),
    vegan_weighted_weak = list(
      total = unname(v_w_weak["NODF"]),
      rows  = unname(v_w_weak["N.rows"]),
      cols  = unname(v_w_weak["N.columns"])
    ),
    vegan_weighted_unordered = list(
      total = unname(v_w_noord["NODF"]),
      rows  = unname(v_w_noord["N.rows"]),
      cols  = unname(v_w_noord["N.columns"])
    ),
    base_r_marginal_wnodf_strict = r_w_strict,
    base_r_marginal_wnodf_weak   = r_w_weak
  )
}
out$nodf <- nodf_res

# --- B. Mutualistic ODEs via deSolve::ode (lsoda & rk4) + FD Jacobian ---
mutualistic_ode_rhs <- function(t, state, parms) {
  R <- parms$R
  C <- parms$C
  P <- pmax(state[1:R], 0.0)
  A <- pmax(state[(R + 1):(R + C)], 0.0)
  comp_P <- as.numeric(parms$beta_P %*% P)
  mut_P  <- as.numeric(parms$gamma_P %*% A)
  dP <- ifelse(P > 0, P * (parms$alpha_P - comp_P + mut_P / (1.0 + parms$h_P * mut_P)), 0.0)

  comp_A <- as.numeric(parms$beta_A %*% A)
  mut_A  <- as.numeric(parms$gamma_A %*% P)
  dA <- ifelse(A > 0, A * (parms$alpha_A - comp_A + mut_A / (1.0 + parms$h_A * mut_A)), 0.0)

  list(c(dP, dA))
}

ode_res <- list()
for (nm in names(inp$ode_systems)) {
  sys <- inp$ode_systems[[nm]]
  parms <- list(
    R = length(sys$alpha_P),
    C = length(sys$alpha_A),
    alpha_P = as.numeric(unlist(sys$alpha_P)),
    alpha_A = as.numeric(unlist(sys$alpha_A)),
    beta_P  = to_mat(sys$beta_P),
    beta_A  = to_mat(sys$beta_A),
    gamma_P = to_mat(sys$gamma_P),
    gamma_A = to_mat(sys$gamma_A),
    h_P     = as.numeric(unlist(sys$h_P)),
    h_A     = as.numeric(unlist(sys$h_A))
  )
  u0 <- as.numeric(unlist(sys$u0))
  times_lsoda <- as.numeric(unlist(sys$times_lsoda))
  times_rk4_out <- as.numeric(unlist(sys$times_rk4))
  dt_rk4 <- as.numeric(sys$dt_rk4)
  t_eq <- as.numeric(sys$t_eq)

  sol_lsoda <- ode(y = u0, times = times_lsoda, func = mutualistic_ode_rhs,
                   parms = parms, method = "lsoda", rtol = 1e-11, atol = 1e-13)
  sol_eq <- ode(y = u0, times = c(0.0, t_eq), func = mutualistic_ode_rhs,
                parms = parms, method = "lsoda", rtol = 1e-11, atol = 1e-13)

  rk4_grid <- seq(0.0, max(times_rk4_out), by = dt_rk4)
  sol_rk4 <- ode(y = u0, times = rk4_grid, func = mutualistic_ode_rhs,
                 parms = parms, method = "rk4")
  rk4_idx <- sapply(times_rk4_out, function(tt) which.min(abs(sol_rk4[, 1] - tt)))

  # Central finite-difference Jacobian at u_jac
  u_jac <- as.numeric(unlist(sys$u_jac))
  S <- length(u_jac)
  eps <- 1e-6
  J_fd <- matrix(0.0, nrow = S, ncol = S)
  for (j in seq_len(S)) {
    up <- u_jac; up[j] <- up[j] + eps
    um <- u_jac; um[j] <- um[j] - eps
    fp <- mutualistic_ode_rhs(0.0, up, parms)[[1]]
    fm <- mutualistic_ode_rhs(0.0, um, parms)[[1]]
    J_fd[, j] <- (fp - fm) / (2.0 * eps)
  }

  ode_res[[nm]] <- list(
    lsoda_states = from_mat(unname(sol_lsoda[, -1, drop = FALSE])),
    rk4_states   = from_mat(unname(sol_rk4[rk4_idx, -1, drop = FALSE])),
    eq_state     = as.numeric(unname(sol_eq[nrow(sol_eq), -1])),
    fd_jacobian  = from_mat(J_fd)
  )
}
out$ode <- ode_res

# --- C. Bipartite Graph Structure, Projections & Modularity via igraph ---
igraph_res <- list()
for (nm in names(inp$igraph_networks)) {
  item <- inp$igraph_networks[[nm]]
  W <- to_mat(item$weights)
  R <- nrow(W); C <- ncol(W)
  g <- graph_from_biadjacency_matrix(W, weighted = TRUE)

  deg_all <- as.numeric(degree(g))
  str_all <- as.numeric(strength(g, weights = E(g)$weight))
  comp <- components(g)
  comp_sizes <- sort(as.numeric(comp$csize), decreasing = TRUE)

  proj_bin <- bipartite_projection(g, multiplicity = FALSE)
  proj_cnt <- bipartite_projection(g, multiplicity = TRUE)

  P_row_bin <- as.matrix(as_adjacency_matrix(proj_bin$proj1, sparse = FALSE))
  P_col_bin <- as.matrix(as_adjacency_matrix(proj_bin$proj2, sparse = FALSE))
  P_row_cnt <- as.matrix(as_adjacency_matrix(proj_cnt$proj1, attr = "weight", sparse = FALSE))
  P_col_cnt <- as.matrix(as_adjacency_matrix(proj_cnt$proj2, attr = "weight", sparse = FALSE))

  P_row_w <- W %*% t(W); diag(P_row_w) <- 0.0
  P_col_w <- t(W) %*% W; diag(P_col_w) <- 0.0

  rm_vec <- as.integer(unlist(item$row_modules))
  cm_vec <- as.integer(unlist(item$col_modules))
  mem <- c(rm_vec, cm_vec)
  q_ig <- as.numeric(modularity(g, membership = mem, weights = E(g)$weight))
  rs <- rowSums(W); cs <- colSums(W); m <- sum(W)
  q_barber_r <- sum((W - outer(rs, cs) / m) * outer(rm_vec, cm_vec, "==")) / m

  mods <- sort(unique(mem))
  Rg <- sapply(mods, function(k) sum(rs[rm_vec == k]))
  Cg <- sapply(mods, function(k) sum(cs[cm_vec == k]))
  q_barber_from_igraph <- q_ig + sum((Rg - Cg)^2) / (4.0 * m^2)

  igraph_res[[nm]] <- list(
    row_degrees = deg_all[1:R],
    col_degrees = deg_all[(R + 1):(R + C)],
    row_strengths = str_all[1:R],
    col_strengths = str_all[(R + 1):(R + C)],
    n_components = as.integer(comp$no),
    component_sizes = comp_sizes,
    is_connected = (comp$no == 1L),
    proj_row_binary = from_mat(P_row_bin),
    proj_col_binary = from_mat(P_col_bin),
    proj_row_count  = from_mat(P_row_cnt),
    proj_col_count  = from_mat(P_col_cnt),
    proj_row_weighted = from_mat(P_row_w),
    proj_col_weighted = from_mat(P_col_w),
    igraph_modularity = q_ig,
    barber_Q_base_r = q_barber_r,
    barber_Q_from_igraph = q_barber_from_igraph
  )
}
out$igraph <- igraph_res

# --- D. Bluthgen et al. (2006) d' and H2' in independent base R ---
spec_res <- list()
for (nm in names(inp$specialization_networks)) {
  item <- inp$specialization_networks[[nm]]
  W <- to_mat(item$weights)
  int_b <- isTRUE(item$integer_bounds)
  rr <- d_prime_rows_r(W, integer_bounds = int_b)
  cc <- d_prime_rows_r(t(W), integer_bounds = int_b)
  h2 <- h2_prime_r(W, integer_bounds = int_b, n_restarts = 500L)
  h2_det <- h2_prime_r(W, integer_bounds = int_b, n_restarts = 0L)
  spec_res[[nm]] <- list(
    d_prime_rows = rr$d_prime,
    d_prime_cols = cc$d_prime,
    d_raw_rows   = rr$d_raw,
    d_raw_cols   = cc$d_raw,
    H2_prime     = h2$H2_prime,
    H2           = h2$H2,
    H2_min       = h2$H2_min,
    H2_max       = h2$H2_max,
    mutual_information = h2$mutual_information,
    H2_prime_det = h2_det$H2_prime,
    H2_min_det   = h2_det$H2_min
  )
}
out$specialization <- spec_res

# --- E. Null-model marginal checks via stats::r2dtable & vegan::curveball ---
W_null <- to_mat(inp$null_model_network$weights)
r_int <- as.integer(round(rowSums(W_null)))
c_int <- as.integer(round(colSums(W_null)))
set.seed(20261201)
r2d_draws <- r2dtable(5000L, r_int, c_int)
r2d_mean <- Reduce(`+`, r2d_draws) / length(r2d_draws)
r2d_max_marg_err <- max(sapply(r2d_draws, function(M) {
  max(abs(rowSums(M) - r_int), abs(colSums(M) - c_int))
}))

B_null <- ifelse(W_null > 0, 1L, 0L)
nm_cb <- nullmodel(B_null, method = "curveball")
cb_sims <- simulate(nm_cb, nsim = 200L, burnin = 500L, thin = 20L, seed = 20261201)
r_deg <- rowSums(B_null)
c_deg <- colSums(B_null)
cb_max_deg_err <- max(sapply(seq_len(dim(cb_sims)[3]), function(k) {
  Mk <- cb_sims[, , k]
  max(abs(rowSums(Mk) - r_deg), abs(colSums(Mk) - c_deg))
}))

out$null_models <- list(
  r2dtable_max_marginal_err = r2d_max_marg_err,
  r2dtable_mean_matrix = from_mat(r2d_mean),
  curveball_max_degree_err = cb_max_deg_err
)

write_json(out, output_path, auto_unbox = TRUE, digits = 16, pretty = TRUE)
cat("R validation reference written to:", output_path, "\n")
