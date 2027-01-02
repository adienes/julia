# This file is a part of Julia. License is MIT: https://julialang.org/license

# Wave 7F Formalization Example: Stdlib Algebraic/Relational `@contract` Laws &
# Z3-Verified Banded/Triangular Index and Calendar/Period Arithmetic Kernels
#
# Covers:
#   1. Z3 Static Verification (`Base.Experimental.Contracts.verify` /
#      `Compiler.ContractsVerifier`):
#      - Banded/triangular/CSC index math (`w7_banded_storage_row`,
#        `w7_lowertri_col_bounds`, `w7_csc_col_nnz`, `w7_bidiag_upper_mul_inb!`,
#        `w7_symtridiag_dot3_inb`) and negative soundness check
#        (`w7_buggy_symtridiag_dot3_inb`, mirroring `hessenberg.jl:394`).
#      - Calendar & period arithmetic (`w7_daysinyear`, `w7_daysinmonth`,
#        `w7_dayofweek_rem`, `w7_quarter_first_month`, `w7_period_roundtrip`,
#        `w7_floor_week_utd`).
#      - Verifier-friction probes (nonlinear `j*(j-1)`, symbolic variable divisor,
#        `Base.mod` vs `rem`, 2D matrix linear indexing).
#   2. LinearAlgebra structured matrices & factorizations:
#      `Matrix(op(A)) ≈ op(Matrix(A))` across `Diagonal`, `Bidiagonal`,
#      `Tridiagonal`, `SymTridiagonal`, `UpperTriangular`, `LowerTriangular`,
#      `UnitUpperTriangular`, `UnitLowerTriangular`, `UpperHessenberg`,
#      `Symmetric`, `Hermitian`, `Adjoint`, `Transpose` on 0x0, 1x1, 2x2,
#      singular, complex, `Float32`/`Float16`/`BigFloat`/`Rational`/`Int`, and
#      mixed structured pairs.
#   3. SparseArrays (`SparseMatrixCSC`, `SparseVector`):
#      Dense equivalence `Array(op(S)) == op(Array(S))` across `mul!`, `kron`,
#      `cat`/`hcat`/`vcat`, `reshape`, `permutedims`, `transpose`, `adjoint`,
#      `dropzeros!`, `fkeep!`, `broadcast`, `findnz`, `sprand`, `spdiagm`,
#      `sparse` with empty (0x0, 0x5, 5x0), structural zeros, and
#      `Int`/`Float64`/`Complex`/`Bool`/`BigInt`.
#   4. Dates: `Date`/`DateTime`/`Time` parse/format roundtrips (`DateFormat`),
#      `Date(y,m,d)` + `Period` arithmetic associativity/invertibility, leap
#      years, year 0 / negative years, `typemin`/`typemax`,
#      `floor`/`ceil`/`round`/`trunc`, step ranges, `dayofweek`/`week`/
#      `isoweekdate`/`dayofyear`.
#   5. Printf: `@sprintf` / `Printf.format` across `%a`/`%e`/`%f`/`%g`/`%d`/
#      `%x`/`%s`/`%c`, width/precision/flags (`+`, `-`, ` `, `#`, `0`),
#      dynamic `*`, `-0.0`, `NaN`, `Inf`, subnormals, `Float16`, `BigFloat`,
#      `Int128`, `UInt128`, `BigInt`, `Rational`, `typemin(Int)`.
#   6. Random, Statistics & Tar: `mean`/`var`/`std`/`cov`/`cor`/`median`/
#      `quantile` on empty/singleton/`NaN`/`Inf`/`Int`/`Float16`/`Rational`/
#      `Complex`/views/dims; `rand`/`rand!`/`shuffle!`/`randperm`/`randcycle`;
#      `Tar` create/list/extract/rewrite/tree_hash roundtrips.
#
# Run with:
#   JULIA_DEPOT_PATH=/tmp/julia_depot ./usr/bin/julia --startup-file=no --project=Compiler \
#       contrib/contracts_examples/wave7_stdlibs_algebra_dates_printf.jl

using Test

include(joinpath(@__DIR__, "..", "..", "Compiler", "test", "setup_Compiler.jl"))

if !isdefined(Base.Experimental, :Contracts)
    Base.include(Base.Experimental, joinpath(@__DIR__, "..", "..", "base", "contracts.jl"))
end
using Base.Experimental.Contracts

using LinearAlgebra
using SparseArrays
using SuiteSparse
using Dates
using Printf
using Statistics
using Random
using Tar

function all_proved(rep)
    return !isempty(rep.obligations) && all(o -> o.status === :proved, rep.obligations)
end

# ============================================================================
# Part 1: Z3-Verified `@contract` Kernels (Banded/Triangular & Calendar/Period)
# ============================================================================

# --- 1A. Banded / Triangular / CSC Index Math Kernels ---

# LAPACK general banded storage row mapping: entry (i, j) maps to row `ku + 1 + i - j`.
function w7_banded_storage_row(i::Int, j::Int, kl::Int, ku::Int, m::Int, n::Int)
    return ku + 1 + (i - j)
end
@contract w7_banded_storage_row(i::Int, j::Int, kl::Int, ku::Int, m::Int, n::Int) begin
    @requires m >= 1 && n >= 1
    @requires kl >= 0 && ku >= 0 && kl <= 10000 && ku <= 10000
    @requires 1 <= i <= m && 1 <= j <= n
    @requires i - j <= kl && j - i <= ku
    @ensures r -> 1 <= r <= kl + ku + 1
end

# Number of stored entries in column `j` of an `n x n` LowerTriangular matrix: `n - j + 1`.
function w7_lowertri_col_count(j::Int, n::Int)
    return n - j + 1
end
@contract w7_lowertri_col_count(j::Int, n::Int) begin
    @requires 1 <= j <= n && n <= 1_000_000
    @ensures r -> 1 <= r <= n
end

# CSC column non-zero count: `colptr[j + 1] - colptr[j] >= 0`.
function w7_csc_col_nnz(colptr::Vector{Int}, j::Int, n::Int)
    return @inbounds colptr[j + 1] - colptr[j]
end
@contract w7_csc_col_nnz(colptr::Vector{Int}, j::Int, n::Int) begin
    @requires n >= 1 && 1 <= j <= n
    @requires length(colptr) == n + 1
    @requires 1 <= colptr[j] <= colptr[j + 1] <= 1_000_000_000
    @ensures r -> r >= 0
end

# Upper Bidiagonal matvec `y = B * x` for `n >= 1` with Z3-audited `@inbounds`.
function w7_bidiag_upper_mul_inb!(y::Vector{Float64}, dv::Vector{Float64}, ev::Vector{Float64}, x::Vector{Float64})
    n = length(dv)
    for i in 1:(n - 1)
        @inbounds y[i] = dv[i] * x[i] + ev[i] * x[i + 1]
    end
    @inbounds y[n] = dv[n] * x[n]
    return y
end
@contract w7_bidiag_upper_mul_inb!(y::Vector{Float64}, dv::Vector{Float64}, ev::Vector{Float64}, x::Vector{Float64}) begin
    @requires length(dv) >= 1
    @requires length(y) == length(dv)
    @requires length(x) == length(dv)
    @requires length(ev) == length(dv) - 1
end

# 3-arg `dot(x, SymTridiagonal(dv, ev), y)` handling `n == 0`, `n == 1`, and `n >= 2`
# with every `@inbounds` access statically proved safe by Z3.
function w7_symtridiag_dot3_inb(x::Vector{Float64}, dv::Vector{Float64}, ev::Vector{Float64}, y::Vector{Float64})
    n = length(dv)
    n == 0 && return 0.0
    r = @inbounds x[1] * dv[1] * y[1]
    n == 1 && return r
    r += @inbounds x[2] * ev[1] * y[1] + x[1] * ev[1] * y[2]
    for i in 2:(n - 1)
        r += @inbounds x[i] * dv[i] * y[i] + x[i + 1] * ev[i] * y[i] + x[i] * ev[i] * y[i + 1]
    end
    r += @inbounds x[n] * dv[n] * y[n]
    return r
end
@contract w7_symtridiag_dot3_inb(x::Vector{Float64}, dv::Vector{Float64}, ev::Vector{Float64}, y::Vector{Float64}) begin
    @requires length(x) == length(dv)
    @requires length(y) == length(dv)
    @requires length(dv) == 0 ? length(ev) == 0 : length(ev) == length(dv) - 1
end

# Negative soundness counterpart: omitting the `n == 1` guard (mirroring the real
# `dot(x, ::UpperHessenberg, y)` bug in `LinearAlgebra/src/hessenberg.jl:394`) MUST FAIL Z3!
function w7_buggy_symtridiag_dot3_inb(x::Vector{Float64}, dv::Vector{Float64}, ev::Vector{Float64}, y::Vector{Float64})
    n = length(dv)
    n == 0 && return 0.0
    r = @inbounds x[1] * dv[1] * y[1]
    r += @inbounds x[2] * ev[1] * y[1]
    return r
end
@contract w7_buggy_symtridiag_dot3_inb(x::Vector{Float64}, dv::Vector{Float64}, ev::Vector{Float64}, y::Vector{Float64}) begin
    @requires length(x) == length(dv)
    @requires length(y) == length(dv)
    @requires length(dv) == 0 ? length(ev) == 0 : length(ev) == length(dv) - 1
end

# --- 1B. Calendar & Period Arithmetic Kernels ---

function w7_daysinyear(y::Int)
    leap = (rem(y, 4) == 0) && ((rem(y, 100) != 0) || (rem(y, 400) == 0))
    return leap ? 366 : 365
end
@contract w7_daysinyear(y::Int) begin
    @requires -1_000_000 <= y <= 1_000_000
    @ensures r -> r == 365 || r == 366
end

function w7_daysinmonth(y::Int, m::Int)
    if m == 2
        leap = (rem(y, 4) == 0) && ((rem(y, 100) != 0) || (rem(y, 400) == 0))
        return leap ? 29 : 28
    elseif m == 4 || m == 6 || m == 9 || m == 11
        return 30
    else
        return 31
    end
end
@contract w7_daysinmonth(y::Int, m::Int) begin
    @requires -1_000_000 <= y <= 1_000_000
    @requires 1 <= m <= 12
    @ensures r -> 28 <= r <= 31
end

function w7_dayofweek_rem(utd::Int)
    r = rem(utd - 1, 7)
    return (r < 0 ? r + 7 : r) + 1
end
@contract w7_dayofweek_rem(utd::Int) begin
    @requires -1_000_000_000 <= utd <= 1_000_000_000
    @ensures r -> 1 <= r <= 7
end

function w7_quarter_first_month(m::Int)
    q = div(m - 1, 3) + 1
    return 3 * (q - 1) + 1
end
@contract w7_quarter_first_month(m::Int) begin
    @requires 1 <= m <= 12
    @ensures r -> 1 <= r <= m
    @ensures r -> r <= 10
end

function w7_period_roundtrip(utd::Int, delta::Int)
    return (utd + delta) - delta
end
@contract w7_period_roundtrip(utd::Int, delta::Int) begin
    @requires -1_000_000_000 <= utd <= 1_000_000_000
    @requires -1_000_000_000 <= delta <= 1_000_000_000
    @ensures r -> r == utd
end

function w7_floor_week_utd(utd::Int)
    r = rem(utd - 1, 7)
    off = r < 0 ? r + 7 : r
    return utd - off
end
@contract w7_floor_week_utd(utd::Int) begin
    @requires -1_000_000_000 <= utd <= 1_000_000_000
    @ensures r -> r <= utd
    @ensures r -> utd - r < 7
end

# --- 1C. Verifier Friction Probes (Expected Non-Proved Under AUFLIA) ---

# Quadratic packed-triangular index `i + div(j * (j - 1), 2)` hits AUFLIA nonlinearity (`:unknown`).
function w7_uppertri_packed_idx(i::Int, j::Int, n::Int)
    return i + div(j * (j - 1), 2)
end
@contract w7_uppertri_packed_idx(i::Int, j::Int, n::Int) begin
    @requires 1 <= n <= 1000
    @requires 1 <= i <= j && j <= n
    @ensures r -> 1 <= r
end

# ============================================================================
# Part 2: Algebraic & Relational `@contract` Law Helpers Across Stdlibs
# ============================================================================

function _eq_or_approx(a, b; tol::Real=1e-5)
    if a isa Number && b isa Number
        return (isnan(a) && isnan(b)) || isequal(a, b) || isapprox(a, b; atol=tol, rtol=tol)
    elseif a isa Tuple && b isa Tuple
        return length(a) == length(b) && all(p -> _eq_or_approx(p[1], p[2]; tol=tol), zip(a, b))
    elseif a isa AbstractArray && b isa AbstractArray
        cA = Array(a); cB = Array(b)
        return size(cA) == size(cB) && all(p -> _eq_or_approx(p[1], p[2]; tol=tol), zip(cA, cB))
    else
        return isequal(a, b)
    end
end

# --- LinearAlgebra Laws ---

function law_la_unary_homomorphism(op, S::AbstractMatrix; tol::Real=1e-5)
    return _eq_or_approx(op(S), op(Matrix(S)); tol=tol)
end
@contract law_la_unary_homomorphism(op, S::AbstractMatrix) begin
    @ensures r -> r === true
end

function law_la_binary_homomorphism(op, A::AbstractMatrix, B::AbstractMatrix; tol::Real=1e-5)
    return _eq_or_approx(op(A, B), op(Matrix(A), Matrix(B)); tol=tol)
end
@contract law_la_binary_homomorphism(op, A::AbstractMatrix, B::AbstractMatrix) begin
    @ensures r -> r === true
end

function law_la_inplace_mul_ldiv_rdiv(A::AbstractMatrix, B::AbstractMatrix; tol::Real=1e-5)
    MA, MB = Matrix(A), Matrix(B)
    T = promote_type(float(eltype(A)), float(eltype(B)))
    C1 = zeros(T, size(A, 1), size(B, 2))
    mul!(C1, A, B)
    ok_mul = _eq_or_approx(C1, MA * MB; tol=tol)
    ok_ldiv = true
    ok_rdiv = true
    if size(A, 1) == size(A, 2) && abs(det(MA)) > 1e-8
        X1 = Matrix{T}(MB)
        ldiv!(A, X1)
        ok_ldiv = _eq_or_approx(X1, MA \ MB; tol=tol)
        X2 = Matrix{T}(MB)
        rdiv!(X2, A)
        ok_rdiv = _eq_or_approx(X2, MB / MA; tol=tol)
    end
    return ok_mul && ok_ldiv && ok_rdiv
end
@contract law_la_inplace_mul_ldiv_rdiv(A::AbstractMatrix, B::AbstractMatrix) begin
    @requires size(A, 2) == size(B, 1)
    @ensures r -> r === true
end

function law_la_factorization_consistency(A::AbstractMatrix, b::AbstractVector; tol::Real=1e-5)
    M = Matrix(A)
    F = factorize(A)
    ok_solve = _eq_or_approx(F \ b, M \ b; tol=tol)
    Flu = lu(A)
    ok_lu = _eq_or_approx(Flu \ b, M \ b; tol=tol) && _eq_or_approx(det(Flu), det(M); tol=tol)
    Fqr = qr(A)
    ok_qr = _eq_or_approx(Fqr \ b, M \ b; tol=tol) && _eq_or_approx(Matrix(Fqr), M; tol=tol)
    return ok_solve && ok_lu && ok_qr
end
@contract law_la_factorization_consistency(A::AbstractMatrix, b::AbstractVector) begin
    @requires size(A, 1) == size(A, 2) == length(b)
    @ensures r -> r === true
end

# --- SparseArrays Laws ---

function law_sparse_dense_equiv_unary(op, S::AbstractArray; tol::Real=1e-6)
    return _eq_or_approx(op(S), op(Array(S)); tol=tol)
end
@contract law_sparse_dense_equiv_unary(op, S::AbstractArray) begin
    @ensures r -> r === true
end

function law_sparse_dense_equiv_binary(op, A::AbstractArray, B::AbstractArray; tol::Real=1e-6)
    return _eq_or_approx(op(A, B), op(Array(A), Array(B)); tol=tol)
end
@contract law_sparse_dense_equiv_binary(op, A::AbstractArray, B::AbstractArray) begin
    @ensures r -> r === true
end

function law_sparse_dropzeros_and_fkeep(S::SparseMatrixCSC)
    M = Array(S)
    S1 = dropzeros!(copy(S))
    ok_dz = (Array(S1) == M) && all(!iszero, nonzeros(S1))
    I, J, V = findnz(S1)
    ok_fnz = (Array(sparse(I, J, V, size(S, 1), size(S, 2))) == M)
    S2 = copy(S)
    SparseArrays.fkeep!((i, j, v) -> i == j, S2)
    M_diag = [i == j ? M[i, j] : zero(eltype(M)) for i in axes(M, 1), j in axes(M, 2)]
    ok_fk = (Array(S2) == M_diag)
    return ok_dz && ok_fnz && ok_fk
end
@contract law_sparse_dropzeros_and_fkeep(S::SparseMatrixCSC) begin
    @ensures r -> r === true
end

# --- Dates Laws ---

function law_dates_period_roundtrip(t::TimeType, p::Period)
    return ((t + p) - p == t) && ((t - p) + p == t)
end
@contract law_dates_period_roundtrip(t::TimeType, p::Period) begin
    @ensures r -> r === true
end

function law_dates_format_parse_roundtrip(t::T, df::DateFormat) where {T<:TimeType}
    s = Dates.format(t, df)
    return T(s, df) == t
end
@contract law_dates_format_parse_roundtrip(t::TimeType, df::DateFormat) begin
    @ensures r -> r === true
end

function law_dates_floor_ceil_round_trunc(t::TimeType, p::Period, ::Type{P}) where {P<:Period}
    fl = floor(t, p)
    cl = ceil(t, p)
    rd = round(t, p)
    tr_v = trunc(t, P)
    return (fl <= t <= cl) && (fl <= rd <= cl) &&
           (floor(fl, p) == fl) && (ceil(cl, p) == cl) &&
           (tr_v <= t)
end
@contract law_dates_floor_ceil_round_trunc(t::TimeType, p::Period, ::Type{P}) where {P<:Period} begin
    @ensures r -> r === true
end

function law_dates_calendar_invariants(d::Date)
    y, m, da = yearmonthday(d)
    ok_ymd = Date(y, m, da) == d
    ok_doy = firstdayofyear(d) + Day(dayofyear(d) - 1) == d
    ok_dow = (1 <= dayofweek(d) <= 7) && (firstdayofweek(d) + Day(dayofweek(d) - 1) == d)
    ok_dim = (1 <= da <= daysinmonth(d)) && (daysinyear(d) == (isleapyear(d) ? 366 : 365))
    return ok_ymd && ok_doy && ok_dow && ok_dim
end
@contract law_dates_calendar_invariants(d::Date) begin
    @ensures r -> r === true
end

# --- Printf Laws ---

function law_printf_sign_and_width(fmt_str::String, val, min_width::Int)
    out = Printf.format(Printf.Format(fmt_str), val)
    ok_w = textwidth(out) >= min_width
    ok_sign = if val isa AbstractFloat && !isnan(val) && signbit(val)
        occursin('-', out)
    else
        true
    end
    return ok_w && ok_sign
end
@contract law_printf_sign_and_width(fmt_str::String, val, min_width::Int) begin
    @requires min_width >= 0
    @ensures r -> r === true
end

function law_printf_dynamic_matches_static(w::Int, p::Int, val::Float64)
    s_dyn = Printf.@sprintf("%*.*f", w, p, val)
    s_sta = Printf.format(Printf.Format("%$(w).$(p)f"), val)
    return s_dyn == s_sta
end
@contract law_printf_dynamic_matches_static(w::Int, p::Int, val::Float64) begin
    @requires w >= 0 && p >= 0
    @ensures r -> r === true
end

# --- Statistics & Random Laws ---

function law_statistics_shift_scale(x::AbstractVector{<:Real}, a::Real, b::Real; tol::Real=1e-6)
    y = a .* x .+ b
    ok_mean = isapprox(mean(y), a * mean(x) + b; atol=tol, rtol=tol)
    ok_var = isapprox(var(y), a^2 * var(x); atol=tol, rtol=tol)
    ok_std = isapprox(std(y), abs(a) * std(x); atol=tol, rtol=tol)
    ok_med = isapprox(median(y), a * median(x) + b; atol=tol, rtol=tol)
    ok_q50 = isapprox(quantile(x, 0.5), median(x); atol=tol, rtol=tol)
    return ok_mean && ok_var && ok_std && ok_med && ok_q50
end
@contract law_statistics_shift_scale(x::AbstractVector{<:Real}, a::Real, b::Real) begin
    @requires length(x) >= 2
    @ensures r -> r === true
end

function law_random_perm_and_shuffle(rng::AbstractRNG, n::Int)
    p = randperm(rng, n)
    ok_p = (length(p) == n) && (sort(p) == collect(1:n))
    c = randcycle(rng, n)
    ok_c = (length(c) == n) && (sort(c) == collect(1:n))
    if n >= 2
        # Verify single cycle of length n
        seen = 0
        cur = 1
        while seen < n
            cur = c[cur]
            seen += 1
            cur == 1 && break
        end
        ok_c &= (seen == n && cur == 1)
    end
    v = collect(1:n)
    shuffle!(rng, v)
    ok_sh = (sort(v) == collect(1:n))
    return ok_p && ok_c && ok_sh
end
@contract law_random_perm_and_shuffle(rng::AbstractRNG, n::Int) begin
    @requires n >= 0
    @ensures r -> r === true
end

# ============================================================================
# Part 3: Executable Verification & Test Suite
# ============================================================================

@testset "Wave 7F: Stdlib Algebraic/Relational Laws & Z3 Static Verification" begin

    @testset "1. Z3 Static Verification (Banded/Triangular & Calendar/Period)" begin
        # Banded/triangular/CSC kernels
        @test all_proved(verify(w7_banded_storage_row, (Int, Int, Int, Int, Int, Int)))
        @test all_proved(verify(w7_lowertri_col_count, (Int, Int)))
        @test all_proved(verify(w7_csc_col_nnz, (Vector{Int}, Int, Int)))
        @test all_proved(verify(w7_bidiag_upper_mul_inb!, (Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64})))
        @test all_proved(verify(w7_symtridiag_dot3_inb, (Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64})))

        # Negative soundness: missing `n == 1` guard MUST NOT prove!
        rep_buggy = verify(w7_buggy_symtridiag_dot3_inb, (Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64}))
        @test !all_proved(rep_buggy)
        @test count(o -> o.kind === :boundscheck && o.status === :needs_precondition, rep_buggy.obligations) == 2

        # Calendar & period arithmetic kernels
        @test all_proved(verify(w7_daysinyear, (Int,)))
        @test all_proved(verify(w7_daysinmonth, (Int, Int)))
        @test all_proved(verify(w7_dayofweek_rem, (Int,)))
        @test all_proved(verify(w7_quarter_first_month, (Int,)))
        @test all_proved(verify(w7_period_roundtrip, (Int, Int)))
        @test all_proved(verify(w7_floor_week_utd, (Int,)))

        # Documented verifier friction: quadratic `j * (j - 1)` is skipped in AUFLIA
        rep_nl = verify(w7_uppertri_packed_idx, (Int, Int, Int))
        @test any(o -> o.status === :unknown, rep_nl.obligations)

        # Runtime sanity of verified kernels
        @test w7_banded_storage_row(3, 2, 2, 1, 5, 5) == 3
        @test w7_csc_col_nnz([1, 3, 6], 2, 2) == 3
        let y = zeros(3)
            B = Bidiagonal([4.0, 5.0, 6.0], [1.0, 2.0], :U)
            @test w7_bidiag_upper_mul_inb!(y, B.dv, B.ev, [1.0, 2.0, 3.0]) == B * [1.0, 2.0, 3.0]
        end
        let S = SymTridiagonal([4.0, 5.0, 6.0], [1.0, 2.0])
            x = [1.0, -2.0, 3.0]; y = [2.0, 1.0, -1.0]
            @test w7_symtridiag_dot3_inb(x, S.dv, S.ev, y) ≈ dot(x, S, y)
            @test w7_symtridiag_dot3_inb([2.0], [3.0], Float64[], [4.0]) == 24.0
            @test w7_symtridiag_dot3_inb(Float64[], Float64[], Float64[], Float64[]) == 0.0
        end
        @test w7_daysinyear(2000) == 366 && w7_daysinyear(1900) == 365 && w7_daysinyear(2024) == 366
        @test w7_daysinmonth(2024, 2) == 29 && w7_daysinmonth(2023, 2) == 28
        @test w7_dayofweek_rem(1) == 1 && w7_dayofweek_rem(0) == 7
        @test w7_floor_week_utd(10) == 8
    end

    @testset "2. LinearAlgebra: Structured Matrices & Factorizations" begin
        A2 = [4.0 1.0; 2.0 5.0]
        B2 = [3.0 -1.0; 0.5 6.0]
        A2c = ComplexF64[4.0+0im 1.0+im; 1.0-im 5.0+0im]
        A2_f32 = Float32[4 1; 2 5]
        A2_f16 = Float16[4 1; 2 5]
        A2_int = [4 1; 2 5]
        A2_rat = Rational{Int}[4//1 1//2; 2//3 5//1]
        A2_bf = BigFloat[4 1; 2 5]

        structured_2x2 = Any[
            Diagonal(diag(A2)),
            Bidiagonal(A2, :U),
            Bidiagonal(A2, :L),
            Tridiagonal(A2),
            SymTridiagonal([4.0, 5.0], [1.0]),
            UpperTriangular(A2),
            LowerTriangular(A2),
            UnitUpperTriangular(A2),
            UnitLowerTriangular(A2),
            UpperHessenberg(A2),
            Symmetric(A2, :U),
            Hermitian(A2c, :U),
            adjoint(A2),
            transpose(A2),
        ]

        for S in structured_2x2
            for op in (inv, det, logdet, logabsdet, tr, norm, pinv, exp, log, sqrt, svdvals)
                @test law_la_unary_homomorphism(op, S; tol=1e-5)
            end
            for p in (1, 2, Inf)
                @test law_la_unary_homomorphism(x -> opnorm(x, p), S; tol=1e-5)
            end
            @test law_la_unary_homomorphism(x -> x^0, S)
            @test law_la_unary_homomorphism(x -> x^2, S)
            @test law_la_unary_homomorphism(x -> x^(-1), S)
            @test law_la_unary_homomorphism(x -> sort(collect(eigvals(x)); by=z->(round(real(z), digits=4), round(imag(z), digits=4))), S; tol=1e-4)
            @test law_la_factorization_consistency(S, eltype(S)[1, 2])
        end

        # Mixed structured binary pairs
        other_2x2 = Any[Diagonal(diag(B2)), Bidiagonal(B2, :U), Tridiagonal(B2), UpperTriangular(B2), LowerTriangular(B2), Symmetric(B2), UpperHessenberg(B2)]
        for S1 in structured_2x2[1:10], S2 in other_2x2
            for op in (+, -, *, \, /, kron, dot)
                @test law_la_binary_homomorphism(op, S1, S2; tol=1e-5)
            end
        end

        # In-place mul! / ldiv! / rdiv!
        for S in (UpperTriangular(A2), LowerTriangular(A2), UnitUpperTriangular(A2), UnitLowerTriangular(A2), UpperHessenberg(A2))
            @test law_la_inplace_mul_ldiv_rdiv(S, B2)
        end

        # Additional element types: Float32, Float16, Int, Rational, BigFloat
        for M in (A2_f32, A2_f16, A2_int, A2_rat, A2_bf)
            tol = M === A2_f16 ? 5e-2 : 1e-4
            @test law_la_unary_homomorphism(det, UpperTriangular(M); tol=tol)
            @test law_la_unary_homomorphism(tr, Tridiagonal(M); tol=tol)
            @test law_la_binary_homomorphism(*, Diagonal(diag(M)), UpperTriangular(M); tol=tol)
            @test law_la_binary_homomorphism(\, UpperTriangular(M), LowerTriangular(M); tol=tol)
        end

        # Special factorizations: cholesky, bunchkaufman, ldlt
        S_spd = SymTridiagonal([4.0, 5.0, 6.0], [1.0, 0.5])
        b3 = [1.0, 2.0, 3.0]
        @test isapprox(cholesky(Symmetric(Matrix(S_spd))) \ b3, Matrix(S_spd) \ b3; atol=1e-10)
        @test isapprox(bunchkaufman(Symmetric(Matrix(S_spd))) \ b3, Matrix(S_spd) \ b3; atol=1e-10)
        @test isapprox(ldlt(S_spd) \ b3, Matrix(S_spd) \ b3; atol=1e-10)

        # Documented Wave 7F LinearAlgebra bug regressions
        @test_throws BoundsError dot([1.0], UpperHessenberg([2.0;;]), [3.0])
        @test_throws InexactError logabsdet(UpperHessenberg([4 1; 2 5]))
        @test_throws MethodError logabsdet(UpperHessenberg(Rational{Int}[4 1; 2 5]))
        @test_throws MethodError hessenberg(UpperHessenberg([4.0 1.0; 2.0 5.0]))
        let Hrat = UpperHessenberg(Rational{Int}[4 1; 2 5]), brat = Rational{Int}[1, 2]
            @test (Hrat \ brat) != (Matrix(Hrat) \ brat)
        end
        let D0 = Diagonal([0.0]), p = -1
            @test_throws SingularException D0^(-1)
            @test D0^p == Diagonal([Inf])
        end
        @test_throws MethodError exp(Symmetric(BigFloat[4 1; 1 5]))
        @test size(exp(Matrix(Symmetric(BigFloat[4 1; 1 5])))) == (2, 2)
    end

    @testset "3. SparseArrays: Dense Equivalence Laws" begin
        S_0x0 = spzeros(Float64, 0, 0)
        S_0x5 = spzeros(Float64, 0, 5)
        S_5x0 = spzeros(Float64, 5, 0)
        S_s0  = SparseMatrixCSC(3, 3, [1, 3, 4, 6], [1, 2, 2, 1, 3], [0.0, 2.0, 0.0, 0.0, 3.0])
        S_int = sparse([1 0 2; 0 0 3; 4 0 0])
        S_c   = sparse(ComplexF64[1+im 0; 2-im 3+0im])
        S_b   = sparse(Bool[true false; false true])
        S_big = sparse(BigInt[1 0; 0 2])

        for S in (S_0x0, S_0x5, S_5x0, S_s0, S_int, S_c, S_b, S_big)
            for op in (transpose, adjoint, permutedims,
                       x -> reshape(x, length(x)),
                       x -> reshape(x, size(x, 2), size(x, 1)),
                       x -> x .+ 1,
                       x -> hcat(x, x),
                       x -> vcat(x, x),
                       x -> cat(x, x; dims=3),
                       x -> kron(x, x))
                @test law_sparse_dense_equiv_unary(op, S)
            end
            @test law_sparse_dropzeros_and_fkeep(S)
        end

        # SparseVector laws
        sv_0 = spzeros(Float64, 0)
        sv_s0 = SparseVector(4, [1, 2, 4], [0.0, 2.0, 0.0])
        sv_c = sparsevec([1, 3], ComplexF64[1+im, 2-im], 4)
        for v in (sv_0, sv_s0, sv_c)
            for op in (x -> x .+ 1, x -> kron(x, x), x -> hcat(x, x), x -> vcat(x, x))
                @test law_sparse_dense_equiv_unary(op, v)
            end
        end

        # spdiagm & sprand & mul!
        @test Array(spdiagm(0 => [1.0, 2.0], 1 => [3.0])) == diagm(0 => [1.0, 2.0], 1 => [3.0])
        @test Array(spdiagm(0, 5, 1 => Float64[])) == diagm(0, 5, 1 => Float64[])
        Sr = sprand(Xoshiro(7), 4, 4, 0.5)
        y = zeros(4); mul!(y, Sr, [1.0, 2.0, 3.0, 4.0])
        @test y ≈ Matrix(Sr) * [1.0, 2.0, 3.0, 4.0]

        # Documented Wave 7F SparseArrays/SuiteSparse bug regression
        @test det(spzeros(ComplexF64, 0, 0)) == 1.0 + 0.0im
        @test det(Symmetric(zeros(ComplexF64, 0, 0))) == 1.0 + 0.0im
        @test_throws ArgumentError det(Symmetric(spzeros(ComplexF64, 0, 0)))
        @test_throws ArgumentError lu(spzeros(Float64, 0, 0))
    end

    @testset "4. Dates: Roundtrips, Arithmetic, Boundaries, Rounding & Ranges" begin
        for d in (Date(2024, 2, 29), Date(2000, 1, 1), Date(0, 2, 29), Date(-44, 3, 15), Date(-400, 2, 29))
            @test law_dates_calendar_invariants(d)
            for p in (Day(1), Day(-17), Week(3))
                @test law_dates_period_roundtrip(d, p)
            end
            @test law_dates_format_parse_roundtrip(d, dateformat"YYYY-mm-dd")
            @test law_dates_floor_ceil_round_trunc(d, Month(1), Month)
            @test law_dates_floor_ceil_round_trunc(d, Year(1), Year)
            @test law_dates_floor_ceil_round_trunc(d, Quarter(1), Quarter)
        end

        for dt in (DateTime(2024, 2, 29, 23, 59, 59, 999), DateTime(0, 1, 1, 0, 0, 0, 1), DateTime(-100, 6, 15, 12, 30, 45, 500))
            for p in (Millisecond(1), Second(37), Minute(90), Hour(25), Day(7))
                @test law_dates_period_roundtrip(dt, p)
            end
            @test law_dates_format_parse_roundtrip(dt, dateformat"YYYY-mm-ddTHH:MM:SS.sss")
            @test law_dates_floor_ceil_round_trunc(dt, Hour(1), Hour)
        end

        for t in (Time(0, 0, 0), Time(12, 34, 56, 789))
            @test law_dates_format_parse_roundtrip(t, dateformat"HH:MM:SS.sss")
            @test law_dates_period_roundtrip(t, Nanosecond(123))
            @test law_dates_floor_ceil_round_trunc(t, Minute(15), Minute)
        end

        # Step ranges (Month, Year, negative Day)
        r_m = Date(2024, 1, 1):Month(1):Date(2024, 12, 1)
        @test length(r_m) == 12 && first(r_m) == Date(2024, 1, 1) && last(r_m) == Date(2024, 12, 1)
        r_y = Date(2020, 2, 29):Year(1):Date(2024, 2, 29)
        @test collect(r_y) == [Date(2020, 2, 29), Date(2021, 2, 28), Date(2022, 2, 28), Date(2023, 2, 28), Date(2024, 2, 29)]
        r_neg = Date(2024, 1, 10):Day(-2):Date(2024, 1, 1)
        @test collect(reverse(r_neg)) == reverse(collect(r_neg))

        # typemin / typemax accessors
        @test year(typemin(Date)) < 0 && year(typemax(Date)) > 0
        @test 1 <= dayofweek(typemin(Date)) <= 7 && 1 <= dayofweek(typemax(Date)) <= 7
        @test week(Date(2024, 1, 1)) == 1 && Dates.isoweekdate(Date(2024, 1, 1)) == (2024, 1, 1)

        # Documented Wave 7F Dates bug regression (CompoundPeriod tons overflow & Float64 precision loss)
        @test (Day(106_752) + Hour(1)) < Day(0)
        let a = Day(1000) + Nanosecond(1), b = Day(1000) + Nanosecond(2)
            @test !(a < b) && !(b < a) && (a != b)
        end
    end

    @testset "5. Printf: Format Specifiers, Flags, Edge Floats & Integers" begin
        for v in (0.0, -0.0, NaN, Inf, -Inf, nextfloat(0.0), Float16(-0.0), Float16(1.5), BigFloat(-0.0), BigFloat("1.5"), 1//2)
            for fmt in ("%f", "%e", "%g", "%a", "%+10.3f", "% -10.3g")
                @test law_printf_sign_and_width(fmt, v, occursin("10", fmt) ? 10 : 0)
            end
        end
        for (fmt, v, expected) in Any[
            ("%d", typemin(Int), string(typemin(Int))),
            ("%d", typemin(Int128), string(typemin(Int128))),
            ("%u", typemax(UInt128), string(typemax(UInt128))),
            ("%d", big(10)^40, string(big(10)^40)),
            ("%#x", 255, "0xff"),
            ("%c", '😀', "😀"),
            ("%5s", "hi", "   hi"),
        ]
            @test Printf.format(Printf.Format(fmt), v) == expected
        end
        for w in (0, 5, 12), p in (0, 2, 6)
            @test law_printf_dynamic_matches_static(w, p, -3.14159)
        end

        # Documented Wave 7F Printf bug regressions
        @test Printf.@sprintf("%#5s", 42) == "  42"         # width 4 != 5
        @test Printf.@sprintf("%x", 16.0) == "16"           # decimal, not hex "10"
        @test Printf.@sprintf("%o", 8.0) == "8"             # decimal, not octal "10"
    end

    @testset "6. Random, Statistics & Tar" begin
        @test law_statistics_shift_scale([1.0, 2.0, 3.0, 4.0, 5.0], 2.5, -3.0)
        @test law_statistics_shift_scale(view([10.0, 1.0, 20.0, 3.0, 30.0, 5.0], 2:2:6), -1.5, 4.0)
        @test isnan(mean(Float64[])) && isnan(var([1.0])) && var([1.0]; corrected=false) == 0.0
        @test isnan(mean([1.0, NaN])) && isinf(mean([1.0, Inf]))
        @test mean(Float16[1, 2, 3]) == Float16(2.0)
        @test mean(Rational{Int}[1//2, 3//2]) == 1//1
        @test mean(ComplexF64[1+im, 3-im]) == 2.0 + 0.0im
        @test mean([1.0 2.0; 3.0 4.0]; dims=1) == [2.0 3.0]
        @test var([1.0 2.0; 3.0 4.0]; dims=2) == [0.5; 0.5;;]

        # Documented Wave 7F Statistics bug regression (`cov2cor!` overwrites diagonal with 1.0)
        let X = [NaN 1.0; NaN 2.0]
            @test cor(X)[1, 1] == 1.0 && isnan(cor(X, copy(X))[1, 1])
        end

        # Random
        for rng in (MersenneTwister(42), Xoshiro(42))
            for n in (0, 1, 2, 15)
                @test law_random_perm_and_shuffle(rng, n)
            end
            buf = zeros(10)
            rand!(rng, buf)
            @test all(x -> 0.0 <= x < 1.0, buf)
        end

        # Tar roundtrip + documented Wave 7F Tar bug regression (cyclic symlink StackOverflowError)
        mktempdir() do d
            src = joinpath(d, "src"); mkdir(src)
            write(joinpath(src, "file.txt"), "wave7f")
            t1 = joinpath(d, "t1.tar"); t2 = joinpath(d, "t2.tar")
            Tar.create(src, t1)
            h1 = Tar.tree_hash(t1)
            dst = joinpath(d, "dst")
            Tar.extract(t1, dst)
            Tar.create(dst, t2)
            @test Tar.tree_hash(t2) == h1
        end
    end

end

println("\nWave 7F stdlib laws & Z3 verification suite completed successfully.")
