# This file is a part of Julia. License is MIT: https://julialang.org/license

# Wave 7D Formalization Suite: Base BitArrays, Iterators, Sorting, Hashing,
# Dict / IdDict / WeakKeyDict / Set / BitSet
#
# Expresses all kernels and relational/algebraic laws as plain named functions
# paired with out-of-line `@contract` declarations using:
#   `@contract`, `@requires`, `@ensures`, `@modifies`, `@old`, `!==`
#
# Covers:
#   1. Static Z3 verification (`verify(...)`) of bit-chunk indexing, sort
#      partition / binary-search midpoint, and ring-buffer / circular-shift
#      arithmetic kernels, plus negative soundness checks.
#   2. BitArray vs Array{Bool} equivalence across all operations around 64-bit
#      word boundaries (n = 0, 1, 63, 64, 65, 127, 128, 129) and non-contiguous
#      / aliased views.
#   3. Equality & hashing laws (`isequal(a,b) => hash(a) == hash(b)` and
#      `a == b => hash(a) == hash(b)`) across numeric, range, container,
#      string, and structured/sparse matrix types.
#   4. Iterator protocol laws (`length`, `collect(reverse(it))`, `eltype`
#      soundness, `isempty`) across all `Base.Iterators` combinators.
#   5. Sorting & binary-search laws (`sort`, `sort!`, `sortperm`, `partialsort`,
#      `partialsort!`, `searchsorted*`, `insorted`, `issorted`) across
#      algorithms, `NaN`/`-0.0`/`Missing`, `rev`/`by`/`lt`, views & offsets.
#   6. `BitSet` vs `Set{Int}` equivalence including negative ints,
#      `typemin(Int)`, `typemax(Int)`, and set algebra.
#   7. Live-verified Wave 7D regression probes for 10 newly discovered
#      public-API bugs.
#
# Run with:
#   JULIA_DEPOT_PATH=/tmp/julia_depot ./usr/bin/julia --startup-file=no --project=Compiler \
#       contrib/contracts_examples/wave7_bitarray_iter_hash_dict.jl

using Test
using Random
using LinearAlgebra
using SparseArrays
using Test: GenericString

include(joinpath(@__DIR__, "..", "..", "Compiler", "test", "setup_Compiler.jl"))

if !isdefined(Base.Experimental, :Contracts)
    Base.include(Base.Experimental, joinpath(@__DIR__, "..", "..", "base", "contracts.jl"))
end
using Base.Experimental.Contracts

# ============================================================================
# Part 1: Z3-Verified `@contract` Kernels
#         (Bit-Chunk Indexing, Sort Partition / Binary Search, Ring-Buffer)
# ============================================================================

# --- 1A. Bit-Chunk Indexing Kernels ---

function bit_chunk_index_div(i::Int)
    return div(i - 1, 64) + 1
end
@contract bit_chunk_index_div(i::Int) begin
    @requires 1 <= i <= 1_000_000
    @ensures result -> 1 <= result <= div(1_000_000 - 1, 64) + 1
end

function bit_chunk_offset_rem(i::Int)
    return rem(i - 1, 64)
end
@contract bit_chunk_offset_rem(i::Int) begin
    @requires 1 <= i <= 1_000_000
    @ensures result -> 0 <= result <= 63
end

function bit_chunk_roundtrip(i::Int)
    c = div(i - 1, 64) + 1
    b = rem(i - 1, 64)
    return (c - 1) * 64 + b + 1
end
@contract bit_chunk_roundtrip(i::Int) begin
    @requires 1 <= i <= 1_000_000
    @ensures result -> result == i
end

function bit_chunk_shift_roundtrip(i::Int)
    c = ((i - 1) >> 6) + 1
    b = (i - 1) & 63
    return ((c - 1) << 6) + b + 1
end
@contract bit_chunk_shift_roundtrip(i::Int) begin
    @requires 1 <= i <= 1_000_000
    @ensures result -> result == i
end

function num_bit_chunks_spec(n::Int)
    return n == 0 ? 0 : div(n - 1, 64) + 1
end
@contract num_bit_chunks_spec(n::Int) begin
    @requires 0 <= n <= 1_000_000
    @ensures result -> result >= 0
    @ensures result -> result * 64 >= n
    @ensures result -> (n == 0 || (result - 1) * 64 < n)
end

function bit_getchunk_safe(chunks::Vector{UInt64}, n::Int, i::Int)
    c = div(i - 1, 64) + 1
    return @inbounds chunks[c]
end
@contract bit_getchunk_safe(chunks::Vector{UInt64}, n::Int, i::Int) begin
    @requires 1 <= n <= 1_000_000
    @requires 1 <= i <= n
    @requires length(chunks) >= div(n - 1, 64) + 1
end

function bit_setchunk_safe!(chunks::Vector{UInt64}, n::Int, i::Int, val::UInt64)
    c = div(i - 1, 64) + 1
    @inbounds chunks[c] = val
    return nothing
end
@contract bit_setchunk_safe!(chunks::Vector{UInt64}, n::Int, i::Int, val::UInt64) begin
    @requires 1 <= n <= 1_000_000
    @requires 1 <= i <= n
    @requires length(chunks) >= div(n - 1, 64) + 1
    @modifies chunks
    @ensures length(chunks) == @old(length(chunks))
end

# --- 1B. Sort Partition & Binary-Search Kernels ---

function bsearch_midpoint(lo::Int, hi::Int)
    return lo + div(hi - lo, 2)
end
@contract bsearch_midpoint(lo::Int, hi::Int) begin
    @requires 1 <= lo <= hi <= 1_000_000
    @ensures result -> lo <= result <= hi
end

function bsearch_midpoint_shift(lo::Int, hi::Int)
    return lo + ((hi - lo) >>> 1)
end
@contract bsearch_midpoint_shift(lo::Int, hi::Int) begin
    @requires 1 <= lo <= hi <= 1_000_000
    @ensures result -> lo <= result <= hi
end

function partition_step_swap!(v::Vector{Int}, lo::Int, hi::Int, i::Int, j::Int)
    tmp = @inbounds v[i]
    @inbounds v[i] = v[j]
    @inbounds v[j] = tmp
    return nothing
end
@contract partition_step_swap!(v::Vector{Int}, lo::Int, hi::Int, i::Int, j::Int) begin
    @requires 1 <= lo <= i <= hi <= length(v)
    @requires lo <= j <= hi
    @modifies v
    @ensures length(v) == @old(length(v))
end

function lomuto_partition_step!(v::Vector{Int}, lo::Int, hi::Int, pivot::Int)
    i = lo - 1
    for j in lo:(hi - 1)
        if @inbounds(v[j]) <= pivot
            i += 1
            tmp = @inbounds v[i]
            @inbounds v[i] = v[j]
            @inbounds v[j] = tmp
        end
    end
    return i + 1
end
@contract lomuto_partition_step!(v::Vector{Int}, lo::Int, hi::Int, pivot::Int) begin
    @requires 1 <= lo <= hi <= length(v)
    @requires length(v) <= 1_000_000
    @modifies v
    @ensures result -> lo <= result <= hi
    @ensures length(v) == @old(length(v))
end

function searchsortedfirst_kernel(v::Vector{Int}, x::Int)
    lo = 1
    hi = length(v) + 1
    while lo < hi
        m = lo + div(hi - lo, 2)
        if @inbounds(v[m]) < x
            lo = m + 1
        else
            hi = m
        end
    end
    return lo
end
@contract searchsortedfirst_kernel(v::Vector{Int}, x::Int) begin
    @requires 0 <= length(v) <= 1_000_000
    @ensures result -> 1 <= result <= length(v) + 1
end

# --- 1C. Ring-Buffer & Circular-Shift Arithmetic Kernels ---

function ring_next_index(idx::Int, cap::Int)
    return idx == cap ? 1 : idx + 1
end
@contract ring_next_index(idx::Int, cap::Int) begin
    @requires 1 <= cap <= 1_000_000
    @requires 1 <= idx <= cap
    @ensures result -> 1 <= result <= cap
end

function ring_advance(head::Int, offset::Int, cap::Int)
    return rem(head - 1 + offset, cap) + 1
end
@contract ring_advance(head::Int, offset::Int, cap::Int) begin
    @requires 1 <= cap <= 1_000_000
    @requires 1 <= head <= cap
    @requires 0 <= offset <= cap
    @ensures result -> 1 <= result <= cap
end

function ring_read_safe(buf::Vector{Int}, head::Int, offset::Int)
    cap = length(buf)
    idx = rem(head - 1 + offset, cap) + 1
    return @inbounds buf[idx]
end
@contract ring_read_safe(buf::Vector{Int}, head::Int, offset::Int) begin
    @requires 1 <= length(buf) <= 1_000_000
    @requires 1 <= head <= length(buf)
    @requires 0 <= offset < length(buf)
end

function ring_write_safe!(buf::Vector{Int}, head::Int, count::Int, val::Int)
    cap = length(buf)
    tail = rem(head - 1 + count, cap) + 1
    @inbounds buf[tail] = val
    return count + 1
end
@contract ring_write_safe!(buf::Vector{Int}, head::Int, count::Int, val::Int) begin
    @requires 1 <= length(buf) <= 1_000_000
    @requires 1 <= head <= length(buf)
    @requires 0 <= count < length(buf)
    @modifies buf
    @ensures result -> result == count + 1
    @ensures result -> 1 <= result <= length(buf)
    @ensures length(buf) == @old(length(buf))
end

function circshift_index(i::Int, sh::Int, n::Int)
    d = i + sh
    return d > n ? d - n : d
end
@contract circshift_index(i::Int, sh::Int, n::Int) begin
    @requires 1 <= n <= 1_000_000
    @requires 1 <= i <= n
    @requires 0 <= sh < n
    @ensures result -> 1 <= result <= n
end

function circshift_copy_step!(dst::Vector{Int}, src::Vector{Int}, sh::Int)
    n = length(src)
    for i in 1:n
        d = i + sh
        dst_i = d > n ? d - n : d
        @inbounds dst[dst_i] = @inbounds src[i]
    end
    return dst
end
@contract circshift_copy_step!(dst::Vector{Int}, src::Vector{Int}, sh::Int) begin
    @requires !Base.mightalias(dst, src)
    @requires 1 <= length(src) <= 1_000_000
    @requires length(dst) == length(src)
    @requires 0 <= sh < length(src)
    @modifies dst
    @ensures length(dst) == @old(length(dst))
end

# --- 1D. Negative Soundness Checks (MUST fail Z3 verification) ---

function bit_getchunk_unchecked_oob(chunks::Vector{UInt64}, n::Int, i::Int)
    c = div(i - 1, 64) + 1
    return @inbounds chunks[c]
end
@contract bit_getchunk_unchecked_oob(chunks::Vector{UInt64}, n::Int, i::Int) begin
    @requires 1 <= n <= 1_000_000
    @requires 1 <= i <= n + 1 # off-by-one: i = 65 when n = 64 reads chunk 2!
    @requires length(chunks) >= div(n - 1, 64) + 1
end

function circshift_copy_unframed!(dst::Vector{Int}, src::Vector{Int}, sh::Int)
    n = length(src)
    for i in 1:n
        d = i + sh
        dst_i = d > n ? d - n : d
        @inbounds dst[dst_i] = @inbounds src[i]
    end
    return dst
end
@contract circshift_copy_unframed!(dst::Vector{Int}, src::Vector{Int}, sh::Int) begin
    # Note: dst !== src only distinguishes Vector wrapper identity, NOT backing Memory aliasing
    @requires dst !== src
    @requires 1 <= length(src) <= 1_000_000
    @requires length(dst) == length(src)
    @requires 0 <= sh < length(src)
    @modifies dst
end

# ============================================================================
# Part 2: Relational & Algebraic `@contract` Laws
# ============================================================================

# --- 2A. BitArray vs Array{Bool} Equivalence Laws ---

function law_bitvector_ops_parity(ab::Vector{Bool})
    ba = BitVector(ab)
    n = length(ab)

    # Equality, isequal, hash
    (ba == ab && ab == ba && isequal(ba, ab) && isequal(ab, ba) && hash(ba) == hash(ab)) || return false

    # Reductions & find*
    (count(ba) == count(ab) && count(!, ba) == count(!, ab)) || return false
    (any(ba) == any(ab) && all(ba) == all(ab) && sum(ba) == sum(ab)) || return false
    (findall(ba) == findall(ab) && findall(!, ba) == findall(!, ab)) || return false
    (findfirst(ba) == findfirst(ab) && findlast(ba) == findlast(ab)) || return false
    for k in unique(clamp.([1, 2, 63, 64, 65, 128, 129, n], 1, max(1, n)))
        if k <= n
            findnext(ba, k) == findnext(ab, k) || return false
            findprev(ba, k) == findprev(ab, k) || return false
        end
    end

    # reverse / reverse!
    (reverse(ba) == reverse(ab) && reverse!(copy(ba)) == reverse!(copy(ab))) || return false
    if n >= 65
        (reverse(ba, 2, 65) == reverse(ab, 2, 65)) || return false
        (reverse!(copy(ba), 2, 65) == reverse!(copy(ab), 2, 65)) || return false
    end

    # circshift / circshift!
    for sh in (-130, -65, -64, -1, 0, 1, 63, 64, 65, 130)
        circshift(ba, sh) == circshift(ab, sh) || return false
        circshift!(similar(ba), ba, sh) == circshift!(similar(ab), ab, sh) || return false
        circshift!(copy(ba), sh) == circshift!(copy(ab), sh) || return false
    end

    # Bit-shifts << / >> / >>>
    for k in (0, 1, 63, 64, 65, 129)
        expected_l = Bool[i + k <= n ? ab[i + k] : false for i in 1:n]
        expected_r = Bool[i - k >= 1 ? ab[i - k] : false for i in 1:n]
        (ba << k) == expected_l || return false
        (ba >> k) == expected_r || return false
        (ba >>> k) == expected_r || return false
    end

    # Deque / mutation operations: push!, pop!, pushfirst!, popfirst!, insert!, deleteat!, keepat!, append!, prepend!, splice!, resize!, sizehint!, fill!
    for x in (true, false)
        b1, a1 = copy(ba), copy(ab)
        push!(b1, x); push!(a1, x)
        (b1 == a1 && hash(b1) == hash(a1)) || return false
        (pop!(b1) == pop!(a1) && b1 == a1 && hash(b1) == hash(a1)) || return false

        b2, a2 = copy(ba), copy(ab)
        pushfirst!(b2, x); pushfirst!(a2, x)
        (b2 == a2 && hash(b2) == hash(a2)) || return false
        (popfirst!(b2) == popfirst!(a2) && b2 == a2 && hash(b2) == hash(a2)) || return false

        for idx in unique([1, n + 1, clamp(64, 1, n + 1), clamp(65, 1, n + 1)])
            b3, a3 = copy(ba), copy(ab)
            insert!(b3, idx, x); insert!(a3, idx, x)
            (b3 == a3 && hash(b3) == hash(a3)) || return false
            deleteat!(b3, idx); deleteat!(a3, idx)
            (b3 == a3 && hash(b3) == hash(a3)) || return false
        end
    end

    # append!, prepend!, sizehint!, fill!, resize!
    extra = Bool[true, false, true, true, false]
    (append!(copy(ba), extra) == append!(copy(ab), extra)) || return false
    (prepend!(copy(ba), extra) == prepend!(copy(ab), extra)) || return false
    (append!(copy(ba), copy(ba)) == append!(copy(ab), copy(ab))) || return false
    (prepend!(copy(ba), copy(ba)) == prepend!(copy(ab), copy(ab))) || return false

    b_sh = sizehint!(copy(ba), n + 130)
    (b_sh == ab && hash(b_sh) == hash(ab)) || return false

    (fill!(copy(ba), true) == fill!(copy(ab), true)) || return false
    (fill!(copy(ba), false) == fill!(copy(ab), false)) || return false

    if n >= 2
        b_rd, a_rd = copy(ba), copy(ab)
        resize!(b_rd, n - 1); resize!(a_rd, n - 1)
        (b_rd == a_rd && hash(b_rd) == hash(a_rd) && (.!b_rd) == (.!a_rd)) || return false
        keep = Bool[isodd(i) for i in 1:n]
        (deleteat!(copy(ba), keep) == deleteat!(copy(ab), keep)) || return false
        (keepat!(copy(ba), keep) == keepat!(copy(ab), keep)) || return false
        (deleteat!(copy(ba), BitVector(keep)) == deleteat!(copy(ab), BitVector(keep))) || return false
        (keepat!(copy(ba), BitVector(keep)) == keepat!(copy(ab), BitVector(keep))) || return false
        b_sp, a_sp = copy(ba), copy(ab)
        v_b = splice!(b_sp, 1:min(n, 3), extra)
        v_a = splice!(a_sp, 1:min(n, 3), extra)
        (v_b == v_a && b_sp == a_sp && hash(b_sp) == hash(a_sp)) || return false
    end

    # Broadcast & bitwise ops
    ba2 = reverse(ba); ab2 = reverse(ab)
    (.!ba == .!ab && (ba .& ba2) == (ab .& ab2) && (ba .| ba2) == (ab .| ab2) && (ba .⊻ ba2) == (ab .⊻ ab2)) || return false
    return true
end
@contract law_bitvector_ops_parity(ab::Vector{Bool}) begin
    @ensures result -> result === true
end

function law_bitvector_views_and_aliasing(ab::Vector{Bool})
    n = length(ab)
    n >= 65 || return true
    ba = BitVector(ab)

    # Overlapping self-copyto! in both directions across word boundary
    for (di, si, cnt) in ((1, 2, n - 1), (2, 1, n - 1), (1, 64, n - 63), (64, 1, n - 63))
        b1, a1 = copy(ba), copy(ab)
        copyto!(b1, di, b1, si, cnt)
        copyto!(a1, di, a1, si, cnt)
        (b1 == a1 && hash(b1) == hash(a1)) || return false
    end

    # Non-contiguous strided views & aliased broadcast
    v_b = view(ba, 1:2:n)
    v_a = view(ab, 1:2:n)
    (v_b == v_a && isequal(v_b, v_a) && hash(v_b) == hash(v_a)) || return false

    b2, a2 = copy(ba), copy(ab)
    view(b2, 2:n) .= view(b2, 1:(n - 1))
    view(a2, 2:n) .= view(a2, 1:(n - 1))
    (b2 == a2 && hash(b2) == hash(a2)) || return false

    b3, a3 = copy(ba), copy(ab)
    view(b3, 1:(n - 1)) .= .!view(b3, 2:n)
    view(a3, 1:(n - 1)) .= .!view(a3, 2:n)
    (b3 == a3 && hash(b3) == hash(a3)) || return false
    return true
end
@contract law_bitvector_views_and_aliasing(ab::Vector{Bool}) begin
    @ensures result -> result === true
end

# --- 2B. Equality & Hashing Laws ---

function law_hash_consistency_pair(a, b)
    eq_ab = isequal(a, b)
    eq_ba = isequal(b, a)
    (eq_ab === eq_ba) || return false
    if eq_ab
        (hash(a) == hash(b)) || return false
        (hash(a, UInt(0x1234)) == hash(b, UInt(0x1234))) || return false
    end
    ee_ab = (a == b)
    ee_ba = (b == a)
    isequal(ee_ab, ee_ba) || return false
    # When a == b && isequal(a, b), hashes must match (excluding -0.0 == 0.0 where isequal is false)
    if ee_ab === true && eq_ab === true
        (hash(a) == hash(b)) || return false
    end
    return true
end
@contract law_hash_consistency_pair(a, b) begin
    @ensures result -> result === true
end

# --- 2C. Iterator Protocol Laws ---

function law_iterator_protocol(it)
    isize = Base.IteratorSize(it)
    isize isa Base.IsInfinite && return true
    ie = isempty(it)
    c = collect(it)
    (ie == isempty(c)) || return false
    if isize isa Base.HasLength || isize isa Base.HasShape
        (length(it) == length(c)) || return false
        if isize isa Base.HasShape
            (size(it) == size(c)) || return false
        end
    end
    et = eltype(it)
    all(x -> x isa et, c) || return false
    return true
end
@contract law_iterator_protocol(it) begin
    @ensures result -> result === true
end

function law_iterator_reverse_parity(it)
    c = collect(it)
    rev_c = collect(Iterators.reverse(it))
    exp = ndims(c) <= 1 ? reverse(c) : reverse(vec(c))
    got = ndims(rev_c) <= 1 ? rev_c : vec(rev_c)
    length(got) == length(exp) || return false
    all(isequal.(got, exp)) || return false
    return true
end
@contract law_iterator_reverse_parity(it) begin
    @ensures result -> result === true
end

# --- 2D. Sorting & Binary-Search Laws ---

function law_sort_algorithms_parity(v::AbstractVector, rev::Bool)
    ref = sort(v; alg=InsertionSort, rev=rev)
    issorted(ref; rev=rev) || return false
    for alg in (MergeSort, QuickSort, Base.Sort.DEFAULT_UNSTABLE, Base.Sort.DEFAULT_STABLE, Base.Sort.ScratchQuickSort())
        got = sort(v; alg=alg, rev=rev)
        issorted(got; rev=rev) || return false
        all(isequal.(collect(got), collect(ref))) || return false
    end
    sp = sortperm(v; rev=rev)
    sort(collect(sp)) == collect(axes(v, 1)) || return false
    all(isequal.(collect(v[sp]), collect(ref))) || return false
    if length(v) >= 2
        for k in (1, length(v), 1:min(3, length(v)))
            ps = partialsort(v, k; rev=rev)
            psp = partialsortperm(v, k; rev=rev)
            isequal(ps, v[psp]) || return false
        end
    end
    return true
end
@contract law_sort_algorithms_parity(v::AbstractVector, rev::Bool) begin
    @ensures result -> result === true
end

function law_searchsorted_linear_spec(sv::AbstractVector, q, rev::Bool)
    ord = Base.Order.ord(isless, identity, rev)
    sf = searchsortedfirst(sv, q; rev=rev)
    sl = searchsortedlast(sv, q; rev=rev)
    ss = searchsorted(sv, q; rev=rev)
    ins = insorted(q, sv; rev=rev)
    exp_f = findfirst(x -> !Base.Order.lt(ord, x, q), sv)
    exp_f = exp_f === nothing ? lastindex(sv) + 1 : exp_f
    exp_l = findlast(x -> !Base.Order.lt(ord, q, x), sv)
    exp_l = exp_l === nothing ? firstindex(sv) - 1 : exp_l
    return sf == exp_f && sl == exp_l && ss == (exp_f:exp_l) && ins == !isempty(exp_f:exp_l)
end
@contract law_searchsorted_linear_spec(sv::AbstractVector, q, rev::Bool) begin
    @requires issorted(sv; rev=rev)
    @ensures result -> result === true
end

# --- 2E. BitSet vs Set{Int} Equivalence Laws ---

function law_bitset_vs_set_parity(xs::Vector{Int}, ys::Vector{Int})
    bs1, bs2 = BitSet(xs), BitSet(ys)
    s1, s2 = Set{Int}(xs), Set{Int}(ys)

    (length(bs1) == length(s1) && isempty(bs1) == isempty(s1)) || return false
    (bs1 == s1 && s1 == bs1 && isequal(bs1, s1) && isequal(s1, bs1) && hash(bs1) == hash(s1)) || return false
    (collect(bs1) == sort(collect(s1))) || return false
    if !isempty(s1)
        (first(bs1) == minimum(s1) && last(bs1) == maximum(s1) && extrema(bs1) == extrema(s1)) || return false
        c_bs = copy(bs1)
        p_last = pop!(c_bs)
        (p_last == maximum(s1) && Set{Int}(c_bs) == setdiff(s1, Set([p_last]))) || return false
        c_bs2 = copy(bs1)
        p_first = popfirst!(c_bs2)
        (p_first == minimum(s1) && Set{Int}(c_bs2) == setdiff(s1, Set([p_first]))) || return false
    end

    (issubset(bs1, bs2) == issubset(s1, s2)) || return false
    (issetequal(bs1, bs2) == issetequal(s1, s2)) || return false
    (isdisjoint(bs1, bs2) == isdisjoint(s1, s2)) || return false
    (Set{Int}(intersect!(copy(bs1), bs2)) == intersect!(copy(s1), s2)) || return false
    (Set{Int}(setdiff!(copy(bs1), bs2)) == setdiff!(copy(s1), s2)) || return false

    # union! / symdiff! when spans are within memory budget
    if isempty(xs) || isempty(ys) || abs(Int128(max(maximum(xs), maximum(ys))) - Int128(min(minimum(xs), minimum(ys)))) < 10^6
        (Set{Int}(union!(copy(bs1), bs2)) == union!(copy(s1), s2)) || return false
        (Set{Int}(symdiff!(copy(bs1), bs2)) == symdiff!(copy(s1), s2)) || return false
    end
    return true
end
@contract law_bitset_vs_set_parity(xs::Vector{Int}, ys::Vector{Int}) begin
    @ensures result -> result === true
end

# ============================================================================
# Test Execution
# ============================================================================

@testset "Wave 7D: BitArrays, Iterators, Sorting, Hashing, Dict/Set/BitSet" begin

    @testset "1. Z3-Verified `@contract` Kernels (Bit-Chunk, Sort Partition, Ring-Buffer)" begin
        for (fn, tt) in Any[
            (bit_chunk_index_div,       (Int,)),
            (bit_chunk_offset_rem,      (Int,)),
            (bit_chunk_roundtrip,       (Int,)),
            (bit_chunk_shift_roundtrip, (Int,)),
            (num_bit_chunks_spec,       (Int,)),
            (bit_getchunk_safe,         (Vector{UInt64}, Int, Int)),
            (bit_setchunk_safe!,        (Vector{UInt64}, Int, Int, UInt64)),
            (bsearch_midpoint,          (Int, Int)),
            (bsearch_midpoint_shift,    (Int, Int)),
            (partition_step_swap!,      (Vector{Int}, Int, Int, Int, Int)),
            (lomuto_partition_step!,    (Vector{Int}, Int, Int, Int)),
            (searchsortedfirst_kernel,  (Vector{Int}, Int)),
            (ring_next_index,           (Int, Int)),
            (ring_advance,              (Int, Int, Int)),
            (ring_read_safe,            (Vector{Int}, Int, Int)),
            (ring_write_safe!,          (Vector{Int}, Int, Int, Int)),
            (circshift_index,           (Int, Int, Int)),
            (circshift_copy_step!,      (Vector{Int}, Vector{Int}, Int)),
        ]
            rep = verify(fn, tt)
            @test !isempty(rep.obligations)
            @test all(o -> o.status === :proved, rep.obligations)
        end

        # Negative soundness checks: off-by-one chunk OOB and unframed Vector memory aliasing MUST fail
        r_oob = verify(bit_getchunk_unchecked_oob, (Vector{UInt64}, Int, Int))
        @test any(o -> o.kind === :boundscheck && o.status !== :proved, r_oob.obligations)

        r_alias = verify(circshift_copy_unframed!, (Vector{Int}, Vector{Int}, Int))
        @test any(o -> o.kind === :modifies && o.status === :failed, r_alias.obligations)
    end

    @testset "2. BitArray vs Array{Bool} Equivalence (64-bit Boundaries & Views)" begin
        rng = MersenneTwister(777)
        for n in (0, 1, 63, 64, 65, 127, 128, 129)
            @test law_bitvector_ops_parity(rand(rng, Bool, n))
            @test law_bitvector_ops_parity(fill(true, n))
            @test law_bitvector_ops_parity(fill(false, n))
            @test law_bitvector_ops_parity(Bool[isodd(i) for i in 1:n])
            @test law_bitvector_views_and_aliasing(rand(rng, Bool, n))
        end
        # 2D BitArray parity
        for sz in ((0, 0), (1, 65), (65, 1), (3, 65), (64, 64))
            ab = rand(rng, Bool, sz...)
            ba = BitArray(ab)
            @test ba == ab && isequal(ba, ab) && hash(ba) == hash(ab)
            @test circshift(ba, (1, 65)) == circshift(ab, (1, 65))
            @test reverse(ba; dims=1) == reverse(ab; dims=1)
            @test reverse(ba; dims=2) == reverse(ab; dims=2)
            @test findall(ba) == findall(ab) && count(ba) == count(ab)
        end
    end

    @testset "3. Equality & Hashing Consistency Laws" begin
        num_pool = Any[
            0, 1, -1, Int8(0), UInt8(1), Int128(0), Int128(typemax(Int64)), UInt128(typemax(UInt64)),
            BigInt(0), BigInt(1), BigInt(2)^64, BigInt(2)^100, BigInt(2)^1023, BigInt(2)^1024,
            true, false,
            Float16(0.0), Float16(-0.0), Float16(1.0), Float16(0.5), Float16(Inf), Float16(-Inf), Float16(NaN),
            Float32(0.0), Float32(-0.0), Float32(1.0), Float32(0.5), Float32(Inf), Float32(NaN),
            0.0, -0.0, 1.0, 0.5, 2.0^64, 2.0^100, 2.0^1023, Inf, -Inf, NaN,
            BigFloat(0.0), BigFloat(-0.0), BigFloat(1.0), BigFloat(0.5), BigFloat(2)^64, BigFloat(2)^1024, BigFloat(Inf), BigFloat(NaN),
            0//1, 1//1, 1//2, 1//0, -1//0, BigInt(2)^1024 // BigInt(1),
            0 + 0im, 1 + 0im, 0.0 + 0.0im, -0.0 + 0.0im, 0.0 - 0.0im, 1.0 + 0.0im, NaN + 0.0im, Inf + 0.0im,
            missing,
        ]
        for i in eachindex(num_pool), j in i:lastindex(num_pool)
            @test law_hash_consistency_pair(num_pool[i], num_pool[j])
        end

        range_pool = Any[
            1:5, 1:1:5, StepRangeLen(1.0, 1.0, 5), LinRange(1.0, 5.0, 5), [1, 2, 3, 4, 5], [1.0, 2.0, 3.0, 4.0, 5.0],
            view([0, 1, 2, 3, 4, 5, 6], 2:6),
            1:0, 1.0:0.0, LinRange(1.0, 0.0, 0), Int[], BitVector(),
            0:1, [false, true], BitVector([false, true]),
            [0.0, -0.0], [-0.0, 0.0], [NaN, NaN], LinRange(NaN, NaN, 2),
        ]
        for i in eachindex(range_pool), j in i:lastindex(range_pool)
            @test law_hash_consistency_pair(range_pool[i], range_pool[j])
        end

        M1 = [1 0; 0 2]; M2 = [1 2; 2 3]; M3 = [0.0 0.0; 0.0 0.0]; M3n = [-0.0 0.0; 0.0 0.0]
        mat_pool = Any[
            M1, Float64.(M1), Diagonal([1, 2]), Symmetric(M1), UpperTriangular(M1), sparse(M1), view(M1, :, :),
            M2, Symmetric(M2), sparse(M2),
            M3, M3n, Diagonal([0.0, 0.0]), Diagonal([-0.0, 0.0]), sparse(M3), sparse(M3n),
            [true false; false true], BitMatrix([true false; false true]), sparse([true false; false true]),
        ]
        for i in eachindex(mat_pool), j in i:lastindex(mat_pool)
            @test law_hash_consistency_pair(mat_pool[i], mat_pool[j])
        end

        coll_pool = Any[
            (1, 2), (1.0, 2.0), (0.0,), (-0.0,), (NaN,),
            (a=1, b=2), (a=1.0, b=2.0), (a=0.0,), (a=-0.0,), (a=NaN,),
            (1 => 2), (1.0 => 2.0), (0.0 => 1), (-0.0 => 1), (NaN => 1),
            Dict(:a => 1, :b => 2), Dict{Any,Any}(:a => 1.0, :b => 2.0),
            Set([1, 2]), Set([1.0, 2.0]), BitSet([1, 2]), keys(Dict(1 => :x, 2 => :y)),
            "abc", SubString("XabcY", 2, 4), GenericString("abc"), "", SubString("abc", 2, 1),
        ]
        for i in eachindex(coll_pool), j in i:lastindex(coll_pool)
            @test law_hash_consistency_pair(coll_pool[i], coll_pool[j])
        end
    end

    @testset "4. Iterators Protocol & Reverse Laws" begin
        for it in Any[
            Iterators.partition(1:7, 3),
            Iterators.partition("aαbβc", 2),
            Iterators.partition(Int[], 2),
            Iterators.Stateful(1:5),
            Iterators.Stateful(Int[]),
            Iterators.take(1:10, 4),
            Iterators.take(1:10, 0),
            Iterators.take(Iterators.cycle(1:3), 7),
            Iterators.drop(1:10, 4),
            Iterators.drop(1:3, 10),
            Iterators.repeated(42, 4),
            Iterators.repeated(42, 0),
            zip(1:3, 4:6),
            zip(1:3, 4:8),
            zip(Int[], 1:5),
            Iterators.product(1:2, 3:4),
            Iterators.product(1:2, 1:0),
            Iterators.product(),
            Iterators.flatten((1:2, 1:0, 3:5)),
            Iterators.flatten(()),
            Iterators.filter(isodd, 1:7),
            Iterators.filter(Returns(false), 1:5),
            Iterators.accumulate(+, 1:5),
            Iterators.accumulate(+, Int[]; init=0),
            enumerate(1:4),
            enumerate("aαb"; from=0),
            Iterators.rest(1:5, 3),
            Iterators.map(x -> x^2, 1:4),
            Iterators.flatmap(x -> 1:x, 0:3),
            Iterators.takewhile(<(4), 1:6),
            Iterators.dropwhile(<(4), 1:6),
            Iterators.reverse(1:5),
            Iterators.reverse(enumerate(1:4)),
            Iterators.reverse(zip(1:3, 4:6)),
            Iterators.reverse(Iterators.product(1:2, 3:4)),
            Iterators.reverse(Iterators.flatten((1:2, 3:4))),
        ]
            @test law_iterator_protocol(it)
        end

        for it in Any[
            1:5, [1 2; 3 4], (1, 2, 3), "aαb",
            enumerate(1:4), zip(1:3, 4:6), Iterators.product(1:2, 3:4),
            Iterators.flatten((1:2, 1:0, 3:5)), Iterators.filter(isodd, 1:7),
            Iterators.map(x -> x^2, 1:4), Iterators.repeated(7, 3), pairs("aαb"),
        ]
            @test law_iterator_reverse_parity(it)
        end

        f, rest_it = Iterators.peel(1:5)
        @test f == 1 && collect(rest_it) == [2, 3, 4, 5]
        @test Iterators.peel(Int[]) === nothing
        @test only([42]) == 42 && only(Iterators.take(1:5, 1)) == 1 && only(Iterators.product()) == ()
        @test Iterators.nth(2:2:10, 4) == 8 && Iterators.nth(Iterators.cycle(1:3), 7) == 1
    end

    @testset "5. Sorting & Binary-Search Laws" begin
        rng = MersenneTwister(2027)
        for v in Any[
            Float64[], [NaN], [NaN, 1.0, -0.0, 0.0, -Inf, Inf, NaN, -1.0, -0.0, 0.0],
            Float16[NaN, -0.0, 0.0, 1.0, -1.0],
            Union{Missing,Float64}[missing, NaN, -0.0, 0.0, 1.0, missing, -1.0],
            fill(5, 50), fill(NaN, 30), fill(missing, 20),
            BitVector([true, false, true, false, false, true]),
            vcat(randn(rng, 100), fill(NaN, 5), fill(-0.0, 5), fill(0.0, 5)),
            view([5.0, NaN, -0.0, 0.0, 1.0, -1.0, 2.0], 1:2:7),
        ]
            @test law_sort_algorithms_parity(v, false)
            @test law_sort_algorithms_parity(v, true)
        end

        # RadixSort on direct UInt-mappable vectors
        for v in Any[rand(rng, Int, 300), rand(rng, UInt64, 300), vcat(randn(rng, 250), fill(NaN, 10), fill(-0.0, 10))]
            for rev in (false, true)
                @test all(isequal.(sort(v; rev=rev), sort(v; alg=MergeSort, rev=rev)))
            end
        end

        # by= and lt= stability parity
        pairs_v = [(i % 5, i) for i in 1:200]
        for rev in (false, true)
            @test sort(pairs_v; by=first, rev=rev) == sort(pairs_v; alg=InsertionSort, by=first, rev=rev)
            @test pairs_v[sortperm(pairs_v; by=first, rev=rev)] == sort(pairs_v; alg=InsertionSort, by=first, rev=rev)
        end
        @test sort([3, 1, 2]; lt=(>)) == [3, 2, 1]

        # Offset SubArray in-place sort!
        let base_a = [9.0, NaN, -0.0, 0.0, -1.0, 2.0]
            ov = view(base_a, Base.IdentityUnitRange(2:6))
            sort!(ov)
            @test issorted(ov) && all(isequal.(collect(ov), [-1.0, -0.0, 0.0, 2.0, NaN]))
        end

        # searchsorted* & insorted against linear spec
        for v in Any[
            [-Inf, -1.0, -0.0, -0.0, 0.0, 0.0, 1.0, Inf, NaN, NaN],
            Union{Missing,Float64}[-1.0, -0.0, 0.0, 1.0, NaN, missing, missing],
            [1, 2, 2, 3, 5],
            BitVector([false, false, true, true]),
        ]
            for rev in (false, true)
                sv = sort(v; rev=rev)
                for q in Any[-Inf, -1.0, -0.0, 0.0, 1.0, Inf, NaN, 2]
                    @test law_searchsorted_linear_spec(sv, q, rev)
                end
            end
        end
    end

    @testset "6. BitSet vs Set{Int} Equivalence" begin
        for (xs, ys) in Any[
            (Int[], Int[]),
            ([0], [0]),
            ([-100, -64, -1, 0, 1, 63, 64, 65, 100], [-65, -1, 0, 64, 128]),
            ([typemin(Int), typemin(Int) + 1, typemin(Int) + 64], [typemin(Int), typemin(Int) + 63]),
            ([typemax(Int) - 64, typemax(Int) - 1, typemax(Int)], [typemax(Int) - 1, typemax(Int)]),
            ([typemin(Int)], [typemax(Int)]),
            ([typemin(Int)], Int[]),
            (Int[], [typemax(Int)]),
        ]
            @test law_bitset_vs_set_parity(xs, ys)
        end
    end

    @testset "7. Wave 7D Live-Verified Bug Probes (10 newly discovered non-duplicate bugs)" begin
        # Bug 1: hash(WeakRef(:a)) != hash(:a) despite isequal(WeakRef(:a), :a) === true, breaking WeakKeyDict{Symbol}
        @test isequal(WeakRef(:a), :a) === true && isequal(:a, WeakRef(:a)) === true
        @test hash(WeakRef(:a)) != hash(:a)
        let w = WeakKeyDict(:a => 1, :b => 2), d = Dict(:a => 1, :b => 2)
            @test haskey(w, :a) === false
            @test_throws KeyError w[:a]
            @test ((:a => 1) in w) === false
            @test (w == d) === true && (d == w) === false
            @test isequal(w, d) === true && isequal(d, w) === false
            delete!(w, :a)
            @test length(w) == 2
        end

        # Bug 2: searchsorted* / insorted on empty AbstractRange and sub-ULP float ranges
        @test isempty(0:-1:1) && insorted(0, 0:-1:1) === true && searchsorted(0:-1:1, 0) == 1:1
        @test isempty(1:0) && insorted(1, 1:0; rev=true) === true && searchsortedfirst(1:0, 0; rev=true) == 2
        @test_throws BoundsError searchsortedfirst(0.0:-1.0:1.0, 0.5)
        @test_throws BoundsError insorted(0.5, 0.0:-1.0:1.0)
        @test_throws BoundsError insorted(0.5, LinRange(0.0, 1.0, 0))
        @test_throws BoundsError insorted(0.5, 1.0:1.0:0.0; rev=true)
        let r = LinRange(1.0, nextfloat(1.0), 5)
            @test searchsorted(r, 1.0) == 1:1 && searchsorted(collect(r), 1.0) == 1:3
            @test searchsorted(r, nextfloat(1.0)) == 5:5 && searchsorted(collect(r), nextfloat(1.0)) == 4:5
        end

        # Bug 3: unique / allunique / allequal on floating-point AbstractRange (InexactError + underflow/NaN/Inf)
        @test_throws InexactError unique(StepRangeLen(Inf, 0.0, 3))
        @test_throws InexactError unique(StepRangeLen(NaN, 0.0, 3))
        let r = StepRangeLen(1.0, 1e-20, 4)
            @test collect(r) == [1.0, 1.0, 1.0, 1.0]
            @test allunique(r) === true && allunique(collect(r)) === false
            @test allequal(r) === false && allequal(collect(r)) === true
            @test length(unique(r)) == 4 && length(unique(collect(r))) == 1
        end
        let r = LinRange(1.0, nextfloat(1.0), 5)
            @test allunique(r) === true && allunique(collect(r)) === false
            @test length(unique(r)) == 5 && length(unique(collect(r))) == 2
        end
        let r = StepRangeLen(NaN, 1.0, 3)
            @test allunique(r) === true && allequal(r) === false && length(unique(r)) == 3
        end

        # Bug 4: replace(Set{Union{T, Missing/Nothing}}, missing => 0) crashes trying to insert missing into Set{T}
        @test replace(Union{Int,Missing}[1, missing], missing => 0) == [1, 0]
        @test_throws MethodError replace(Set{Union{Int,Missing}}([1, missing]), missing => 0)
        @test_throws MethodError replace(Set{Union{Int,Nothing}}([1, nothing]), nothing => 0)
        @test_throws TypeError replace(IdSet{Union{Int,Missing}}([1, missing]), missing => 0)

        # Bug 5: BitSet union/setdiff/delete!/pop! non-commutativity & MethodError/wrong return type vs Set{Int}
        @test_throws MethodError union(BitSet([1, 2]), Set([1.0, 4.0]))
        @test union(Set([1.0, 4.0]), BitSet([1, 2])) == Set([1.0, 2.0, 4.0])
        @test_throws MethodError delete!(BitSet([1, 2]), 1.0)
        @test_throws MethodError delete!(BitSet([1, 2]), "a")
        @test_throws MethodError pop!(BitSet([1, 2]), "a", :def)
        @test_throws MethodError setdiff(BitSet([1, 2]), [1.0, 2.5])
        @test pop!(BitSet([1, 2]), Int8(1)) isa Int8 && pop!(Set([1, 2]), Int8(1)) isa Int

        # Bug 6: Iterators.countfrom(Bool / Complex{Bool}) unsound eltype -> InexactError on collect
        let it = Iterators.countfrom(true)
            @test eltype(it) === Bool && Base.IteratorEltype(it) === Base.HasEltype()
            @test_throws InexactError collect(Iterators.take(it, 3))
            @test_throws InexactError collect(Iterators.take(Iterators.countfrom(Complex{Bool}(true, false)), 3))
        end

        # Bug 7: last() on empty Iterators.product / enumerate / cycle returns bogus elements
        @test isempty(Iterators.product(1:2, 1:0)) && last(Iterators.product(1:2, 1:0)) == (2, 0)
        @test isempty(enumerate(1:0)) && last(enumerate(1:0)) == (0, 0)
        @test isempty(Iterators.cycle(1:0)) && last(Iterators.cycle(1:0)) == 0

        # Bug 8: findfirst/findlast/findnext/findprev on BitArray eagerly evaluate f(false) and f(true)
        @test findfirst(==(missing), Bool[]) === nothing
        @test_throws MethodError findfirst(==(missing), BitVector())
        @test_throws MethodError findlast(==(missing), BitVector())
        @test findfirst(x -> x ? true : missing, fill(true, 5)) == 1
        @test_throws MethodError findfirst(x -> x ? true : missing, trues(5))

        # Bug 9: Iterators.takewhile / dropwhile over-constrain P <: Function, rejecting Types & callable structs
        @test collect(Iterators.filter(Bool, [1, 1, 0, 1])) == [1, 1, 1]
        @test_throws MethodError Iterators.takewhile(Bool, [1, 1, 0, 1])
        @test_throws MethodError Iterators.dropwhile(Bool, [1, 1, 0, 1])

        # Bug 10: map!(f, values(wkd::WeakKeyDict)) returns internal Dict ValueIterator, skips lock, visits GC'd entries
        let k = [1, 2], wkd = WeakKeyDict(k => 10)
            vs = values(wkd)
            res = map!(x -> x + 1, vs)
            @test res !== vs && res isa Base.ValueIterator{Dict{WeakRef, Int}}
            GC.@preserve k nothing
        end
    end

end
