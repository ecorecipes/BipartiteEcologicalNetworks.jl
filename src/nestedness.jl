# Exact binary NODF (Almeida-Neto et al. 2008) and quantitative WNODF
# (Almeida-Neto & Ulrich 2011).

function _binary_nodf_matrix(B::AbstractMatrix{Bool}; order::Bool = true)
    R, C = size(B)
    rdeg = Int[count(@view B[i, :]) for i in 1:R]
    cdeg = Int[count(@view B[:, j]) for j in 1:C]

    M = if order
        rperm = sortperm(rdeg; rev = true)
        cperm = sortperm(cdeg; rev = true)
        rdeg = rdeg[rperm]
        cdeg = cdeg[cperm]
        B[rperm, cperm]
    else
        B
    end

    # Row pairs: i < j requires strict decreasing fill (k_i > k_j > 0)
    row_sum = 0.0
    n_row_pairs = (R * (R - 1)) ÷ 2
    @inbounds for i in 1:(R - 1)
        ki = rdeg[i]
        for j in (i + 1):R
            kj = rdeg[j]
            if ki > kj && kj > 0
                shared = 0
                for c in 1:C
                    shared += (M[i, c] & M[j, c])
                end
                row_sum += 100.0 * shared / kj
            end
        end
    end

    # Column pairs: k < l requires strict decreasing fill (c_k > c_l > 0)
    col_sum = 0.0
    n_col_pairs = (C * (C - 1)) ÷ 2
    @inbounds for k in 1:(C - 1)
        ck = cdeg[k]
        for l in (k + 1):C
            cl = cdeg[l]
            if ck > cl && cl > 0
                shared = 0
                for r in 1:R
                    shared += (M[r, k] & M[r, l])
                end
                col_sum += 100.0 * shared / cl
            end
        end
    end

    nodf_rows = n_row_pairs > 0 ? row_sum / n_row_pairs : 0.0
    nodf_cols = n_col_pairs > 0 ? col_sum / n_col_pairs : 0.0
    denom = n_row_pairs + n_col_pairs
    nodf_total = denom > 0 ? (row_sum + col_sum) / denom : 0.0
    return (; total = nodf_total, rows = nodf_rows, cols = nodf_cols)
end

"""
    nodf(net::AbstractBipartiteNetwork; order=true) -> NamedTuple
    nodf(M::AbstractMatrix{<:Real}; order=true) -> NamedTuple

Compute exact binary NODF (Nestedness metric based on Overlap and Decreasing Fill;
Almeida-Neto et al. 2008, *Oikos* 117:1227–1239) on a scale of ``[0, 100]``.

When `order=true` (default), rows and columns are sorted by decreasing marginal fill prior
to pair evaluation. Returns `(total=..., rows=..., cols=...)`, where `total` is the
pair-weighted average over all ``\\binom{R}{2} + \\binom{C}{2}`` row and column pairs.
"""
function nodf(net::AbstractBipartiteNetwork; order::Bool = true)
    return _binary_nodf_matrix(incidence_matrix(net); order)
end

function nodf(M::AbstractMatrix{Bool}; order::Bool = true)
    (size(M, 1) > 0 && size(M, 2) > 0) ||
        throw(NetworkDomainError(:M, size(M), "matrix must be non-empty"))
    return _binary_nodf_matrix(M; order)
end

function nodf(M::AbstractMatrix{<:Real}; order::Bool = true)
    W = _validate_nonneg_matrix(M, :M)
    return _binary_nodf_matrix(BitMatrix(W .> 0.0); order)
end

function _weighted_nodf_matrix(W_in::Matrix{Float64}; order::Bool = true, strict::Bool = true)
    R, C = size(W_in)
    rtot = vec(sum(W_in; dims = 2))
    ctot = vec(sum(W_in; dims = 1))
    rdeg = Int[count(>(0.0), @view W_in[i, :]) for i in 1:R]
    cdeg = Int[count(>(0.0), @view W_in[:, j]) for j in 1:C]

    W, rtot_ord, ctot_ord, rdeg_ord, cdeg_ord = if order
        # Almeida-Neto & Ulrich (2011) WNODF: sort by decreasing fill (degree) first,
        # breaking ties by decreasing marginal total.
        rperm = sortperm(1:R; by = i -> (-rdeg[i], -rtot[i], i))
        cperm = sortperm(1:C; by = j -> (-cdeg[j], -ctot[j], j))
        (W_in[rperm, cperm], rtot[rperm], ctot[cperm], rdeg[rperm], cdeg[cperm])
    else
        (W_in, rtot, ctot, rdeg, cdeg)
    end

    row_sum = 0.0
    n_row_pairs = (R * (R - 1)) ÷ 2
    @inbounds for i in 1:(R - 1)
        ni = rdeg_ord[i]
        for j in (i + 1):R
            nj = rdeg_ord[j]
            if ni > nj && nj > 0
                kij = 0
                for c in 1:C
                    wjc = W[j, c]
                    if wjc > 0.0
                        wic = W[i, c]
                        if strict ? (wic > wjc) : (wic >= wjc)
                            kij += 1
                        end
                    end
                end
                row_sum += 100.0 * kij / nj
            end
        end
    end

    col_sum = 0.0
    n_col_pairs = (C * (C - 1)) ÷ 2
    @inbounds for k in 1:(C - 1)
        nk = cdeg_ord[k]
        for l in (k + 1):C
            nl = cdeg_ord[l]
            if nk > nl && nl > 0
                kkl = 0
                for r in 1:R
                    wrl = W[r, l]
                    if wrl > 0.0
                        wrk = W[r, k]
                        if strict ? (wrk > wrl) : (wrk >= wrl)
                            kkl += 1
                        end
                    end
                end
                col_sum += 100.0 * kkl / nl
            end
        end
    end

    wnodf_rows = n_row_pairs > 0 ? row_sum / n_row_pairs : 0.0
    wnodf_cols = n_col_pairs > 0 ? col_sum / n_col_pairs : 0.0
    denom = n_row_pairs + n_col_pairs
    wnodf_total = denom > 0 ? (row_sum + col_sum) / denom : 0.0
    return (; total = wnodf_total, rows = wnodf_rows, cols = wnodf_cols)
end

"""
    wnodf(net::AbstractBipartiteNetwork; order=true, strict=true) -> NamedTuple
    wnodf(W::AbstractMatrix{<:Real}; order=true, strict=true) -> NamedTuple

Compute quantitative weighted NODF (WNODF; Almeida-Neto & Ulrich 2011, *Environmental
Modelling & Software* 26:173–178) on a scale of ``[0, 100]``.

When `order=true` (default), rows and columns are sorted by decreasing marginal total
(breaking ties by decreasing degree). With `strict=true` (the exact Almeida-Neto & Ulrich
2011 definition), a cell in the sparser row/column contributes to quantitative overlap if
the corresponding cell in the richer row/column is strictly greater (`W[i, c] > W[j, c] > 0`);
setting `strict=false` uses weak inequality (`>=`) so binary matrices reduce to [`nodf`](@ref).

Returns `(total=..., rows=..., cols=...)`.
"""
function wnodf(net::AbstractBipartiteNetwork; order::Bool = true, strict::Bool = true)
    return _weighted_nodf_matrix(weight_matrix(net); order, strict)
end

function wnodf(W::AbstractMatrix{<:Real}; order::Bool = true, strict::Bool = true)
    M = _validate_nonneg_matrix(W, :W)
    return _weighted_nodf_matrix(M; order, strict)
end
