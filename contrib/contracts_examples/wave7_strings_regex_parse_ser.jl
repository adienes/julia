# This file is a part of Julia. License is MIT: https://julialang.org/license

# Wave 7C Formalization Example: Strings, Unicode, Regex/PCRE, Parsers,
# Serialization, Base64 & SHA — Static Z3 Contracts & Relational Laws
#
# Expresses both:
#   1. Z3-verified `@contract` kernels (`Base.Experimental.Contracts.verify` /
#      `Compiler.ContractsVerifier.verify` & `Compiler.ContractsPass`) on
#      string/byte/UTF-8/SubString/Base64/SHA index arithmetic helpers,
#      disjoint buffer framing (`@modifies`, `@old`, `!==`), and zero-`@inbounds`
#      `@boundscheck` folding + dual-entry handoff.
#   2. Multi-function relational & roundtrip `@contract` laws covering:
#      - Base Strings & Unicode (`String` vs `SubString` vs `GenericString` vs
#        `StringView` vs `LazyString` on empty, multibyte UTF-8, astral plane,
#        invalid UTF-8, and non-1-based `SubString`s)
#      - Regex / PCRE (`occursin`/`match`, `eachmatch`, `findall`, `count`,
#        `replace` with backreferences/captures/SubString/count, `split`)
#      - `parse` / `tryparse` totality, `parse`/`tryparse` equivalence, and
#        `parse(T, string(x)) == x` roundtrips across integer, float, `BigInt`,
#        `BigFloat`, and `Complex` types
#      - `Serialization` roundtrips on exotic public Julia values
#      - `Base64` and `SHA` streaming vs one-shot equivalence
#
# Run with:
#   JULIA_DEPOT_PATH=/tmp/julia_depot ./usr/bin/julia --startup-file=no --project=Compiler \
#       contrib/contracts_examples/wave7_strings_regex_parse_ser.jl

using Test
using InteractiveUtils: @activate

include(joinpath(@__DIR__, "..", "..", "Compiler", "test", "setup_Compiler.jl"))

if !isdefined(Base.Experimental, :Contracts)
    Base.include(Base.Experimental, joinpath(@__DIR__, "..", "..", "base", "contracts.jl"))
end
using Base.Experimental.Contracts
Base.Experimental.Contracts.set_verifier_module!(Compiler.ContractsVerifier)

using Unicode
using Serialization
using Base64
using SHA
using UUIDs
using StyledStrings
using Base: StringView, AnnotatedString, AnnotatedChar

function all_proved(rep)
    return !isempty(rep.obligations) && all(o -> o.status === :proved, rep.obligations)
end

# ============================================================================
# Part 1: Z3-Verified `@contract` Kernels (String / Byte / Buffer Index Math)
# ============================================================================

# 1A. UTF-8 codeunit length classification (lead byte -> 1..4 bytes)
function utf8_lead_byte_len(b::Int)
    if b < 128
        return 1
    elseif b < 192
        return 1 # continuation byte (treated as 1-byte invalid unit in Julia)
    elseif b < 224
        return 2
    elseif b < 240
        return 3
    else
        return 4
    end
end
@contract utf8_lead_byte_len(b::Int) begin
    @requires 0 <= b && b <= 255
    @ensures result -> 1 <= result && result <= 4
end

# 1B. SubString slicing offset & length arithmetic (prevents overflow / OOB)
function substring_child_offset(parent_offset::Int, parent_ncu::Int, i::Int)
    return parent_offset + (i - 1)
end
@contract substring_child_offset(parent_offset::Int, parent_ncu::Int, i::Int) begin
    @requires 0 <= parent_offset
    @requires 0 <= parent_ncu
    @requires parent_offset <= 1_000_000_000
    @requires parent_ncu <= 1_000_000_000
    @requires 1 <= i && i <= parent_ncu + 1
    @ensures result -> parent_offset <= result
    @ensures result -> result <= parent_offset + parent_ncu
end

function substring_slice_len(ncu::Int, i::Int, j_end::Int)
    if j_end < i
        return 0
    end
    return j_end - i + 1
end
@contract substring_slice_len(ncu::Int, i::Int, j_end::Int) begin
    @requires 0 <= ncu && ncu <= 1_000_000_000
    @requires 1 <= i && i <= ncu + 1
    @requires 0 <= j_end && j_end <= ncu
    @ensures result -> 0 <= result && result <= ncu
    @ensures result -> result == 0 || (i - 1 + result <= ncu)
end

# 1C. Safe clamped `nextind` / `prevind` step within [0, ncu + 1]
function clamped_next_byte(ncu::Int, i::Int, step::Int)
    nxt = i + step
    return nxt > ncu + 1 ? ncu + 1 : nxt
end
@contract clamped_next_byte(ncu::Int, i::Int, step::Int) begin
    @requires 0 <= ncu && ncu <= 1_000_000_000
    @requires 0 <= i && i <= ncu
    @requires 1 <= step && step <= 4
    @ensures result -> i < result && result <= ncu + 1
end

function clamped_prev_byte(ncu::Int, i::Int, step::Int)
    prv = i - step
    return prv < 0 ? 0 : prv
end
@contract clamped_prev_byte(ncu::Int, i::Int, step::Int) begin
    @requires 0 <= ncu && ncu <= 1_000_000_000
    @requires 1 <= i && i <= ncu + 1
    @requires 1 <= step && step <= 4
    @ensures result -> 0 <= result && result < i
end

# 1D. String search window bounds (needle of length n inside haystack of length m)
function search_window_last(m::Int, n::Int, start::Int)
    return start + n - 1
end
@contract search_window_last(m::Int, n::Int, start::Int) begin
    @requires 0 <= m && m <= 1_000_000_000
    @requires 1 <= n && n <= m
    @requires 1 <= start && start <= m - n + 1
    @ensures result -> start <= result && result <= m
end

# 1E. Base64 output length & triplet block arithmetic
function base64_encoded_nbytes(n::Int)
    full = div(n, 3)
    rem = n - 3 * full
    return rem == 0 ? 4 * full : 4 * (full + 1)
end
@contract base64_encoded_nbytes(n::Int) begin
    @requires 0 <= n && n <= 100_000_000
    @ensures result -> 0 <= result
    @ensures result -> result >= n
    @ensures result -> result <= 4 * n + 4
end

# 1F. SHA block-buffer fill arithmetic: bytes to copy into partial block
function sha_block_take(blocklen::Int, usedspace::Int, remaining::Int)
    space = blocklen - usedspace
    return remaining < space ? remaining : space
end
@contract sha_block_take(blocklen::Int, usedspace::Int, remaining::Int) begin
    @requires 1 <= blocklen && blocklen <= 256
    @requires 0 <= usedspace && usedspace < blocklen
    @requires 0 <= remaining && remaining <= 1_000_000_000
    @ensures result -> 0 <= result
    @ensures result -> usedspace + result <= blocklen
    @ensures result -> result <= remaining
end

# 1G. Modular `@modifies` / `@old` / `!==` framing on byte buffers (encode/decode pipe model)
# Note: `@noinline` is required so the verifier applies callee contracts modularly rather
# than inlining `push!` into exponential CFG diamonds.
@noinline function w7_push_byte!(buf::Vector{UInt8}, b::UInt8)
    push!(buf, b)
    return length(buf)
end
@contract w7_push_byte!(buf::Vector{UInt8}, b::UInt8) begin
    @modifies buf
    @ensures length(buf) == @old(length(buf)) + 1
    @ensures result -> result == length(buf)
end

@noinline function w7_pop_byte!(buf::Vector{UInt8})
    return pop!(buf)
end
@axiom w7_pop_byte!(buf::Vector{UInt8}) begin
    @requires !isempty(buf)
    @modifies buf
    @ensures length(buf) == @old(length(buf)) - 1
end

function w7_transfer_triplet!(src::Vector{UInt8}, dst::Vector{UInt8}, b1::UInt8, b2::UInt8, b3::UInt8)
    w7_push_byte!(src, b1)
    w7_push_byte!(src, b2)
    w7_push_byte!(src, b3)
    x3 = w7_pop_byte!(src)
    w7_push_byte!(dst, x3)
    x2 = w7_pop_byte!(src)
    w7_push_byte!(dst, x2)
    x1 = w7_pop_byte!(src)
    w7_push_byte!(dst, x1)
    return nothing
end
@contract w7_transfer_triplet!(src::Vector{UInt8}, dst::Vector{UInt8}, b1::UInt8, b2::UInt8, b3::UInt8) begin
    @requires src !== dst
    @ensures length(src) == @old(length(src))
    @ensures length(dst) == @old(length(dst)) + 3
end

# Negative soundness check: missing `src !== dst` MUST fail verification!
function w7_transfer_aliased!(src::Vector{UInt8}, dst::Vector{UInt8}, b1::UInt8)
    w7_push_byte!(src, b1)
    x = w7_pop_byte!(src)
    w7_push_byte!(dst, x)
    return nothing
end
@contract w7_transfer_aliased!(src::Vector{UInt8}, dst::Vector{UInt8}, b1::UInt8) begin
    @ensures length(src) == @old(length(src))
    @ensures length(dst) == @old(length(dst)) + 1
end

# 1H. `@inbounds` byte-array kernels proved safe via Z3 (`@boundscheck` obligations)
function w7_ascii_toupper!(dst::Vector{UInt8}, src::Vector{UInt8})
    for i in eachindex(dst, src)
        b = @inbounds src[i]
        @inbounds dst[i] = (0x61 <= b && b <= 0x7a) ? (b - 0x20) : b
    end
    return dst
end
@contract w7_ascii_toupper!(dst::Vector{UInt8}, src::Vector{UInt8}) begin
    @requires length(dst) == length(src)
end

function w7_guarded_ascii_toupper!(dst::Vector{UInt8}, src::Vector{UInt8})
    length(dst) == length(src) || throw(DimensionMismatch("buffer length mismatch"))
    return w7_ascii_toupper!(dst, src)
end

function w7_hex_encode_bytes!(out::Vector{UInt8}, src::Vector{UInt8}, lut::Vector{UInt8})
    n = length(src)
    for i in 1:n
        b = @inbounds src[i]
        hi = Int(b >> 4) + 1
        lo = Int(b & 0x0f) + 1
        @inbounds out[2 * i - 1] = lut[hi]
        @inbounds out[2 * i] = lut[lo]
    end
    return out
end
@contract w7_hex_encode_bytes!(out::Vector{UInt8}, src::Vector{UInt8}, lut::Vector{UInt8}) begin
    @requires length(lut) == 16
    @requires length(src) <= 1_000_000_000
    @requires length(out) == 2 * length(src)
end

function w7_guarded_hex_encode_bytes!(out::Vector{UInt8}, src::Vector{UInt8}, lut::Vector{UInt8})
    length(lut) == 16 || throw(ArgumentError("lut must have length 16"))
    length(src) <= 1_000_000_000 || throw(ArgumentError("src too large"))
    length(out) == 2 * length(src) || throw(DimensionMismatch("out must have length 2 * length(src)"))
    return w7_hex_encode_bytes!(out, src, lut)
end

function w7_base64_encode_triplet!(out::Vector{UInt8}, out_pos::Int,
                                   src::Vector{UInt8}, src_pos::Int,
                                   lut::Vector{UInt8})
    b1 = @inbounds src[src_pos]
    b2 = @inbounds src[src_pos + 1]
    b3 = @inbounds src[src_pos + 2]
    i1 = Int((b1 >> 2) & 0x3f) + 1
    i2 = Int(((b1 << 4) | (b2 >> 4)) & 0x3f) + 1
    i3 = Int(((b2 << 2) | (b3 >> 6)) & 0x3f) + 1
    i4 = Int(b3 & 0x3f) + 1
    @inbounds out[out_pos]     = lut[i1]
    @inbounds out[out_pos + 1] = lut[i2]
    @inbounds out[out_pos + 2] = lut[i3]
    @inbounds out[out_pos + 3] = lut[i4]
    return out_pos + 4
end
@contract w7_base64_encode_triplet!(out::Vector{UInt8}, out_pos::Int,
                                    src::Vector{UInt8}, src_pos::Int,
                                    lut::Vector{UInt8}) begin
    @requires length(lut) == 64
    @requires 1 <= src_pos && src_pos <= length(src) - 2
    @requires 1 <= out_pos && out_pos <= length(out) - 3
    @ensures result -> result == out_pos + 4
end

# ============================================================================
# Part 2: Relational & Roundtrip `@contract` Law Helpers
# ============================================================================

function law_string_type_equivalence(s::String, v::AbstractString)
    eq_ok = (v == s) && (s == v) && isequal(v, s) && isequal(s, v) &&
            (hash(v) == hash(s)) && (cmp(v, s) == 0) && (cmp(s, v) == 0) &&
            (length(v) == length(s)) && (ncodeunits(v) == ncodeunits(s)) &&
            (isvalid(v) == isvalid(s))
    eq_ok || return false

    # Index navigation equivalence across 0 .. ncodeunits(s)+1
    for i in 0:(ncodeunits(s) + 1)
        isvalid(v, i) == isvalid(s, i) || return false
        if i <= ncodeunits(s)
            nextind(v, i) == nextind(s, i) || return false
        end
        if i >= 1
            prevind(v, i) == prevind(s, i) || return false
        end
        thisind(v, i) == thisind(s, i) || return false
    end

    # Unary transformations (both valid and invalid UTF-8)
    for fn in (strip, lstrip, rstrip, chomp, chop, x -> chop(x; head=1, tail=1))
        String(fn(v)) == String(fn(s)) || return false
    end
    for fn in (uppercase, lowercase, titlecase, uppercasefirst, lowercasefirst)
        if isvalid(s)
            String(fn(v)) == String(fn(s)) || return false
        else
            r1 = try (:ok, String(fn(s))) catch e; (:err, typeof(e)) end
            r2 = try (:ok, String(fn(v))) catch e; (:err, typeof(e)) end
            r1 == r2 || return false
        end
    end
    if !(v isa SubString{Test.GenericString}) && !(v isa LazyString)
        String(reverse(v)) == reverse(s) || return false
    end
    return true
end
@contract law_string_type_equivalence(s::String, v::AbstractString) begin
    @requires String(v) == s
    @ensures result -> result == true
end

function law_string_search_split_replace_equiv(s::String, v::AbstractString, pat)
    if !(pat isa Function)
        occursin(pat, v) == occursin(pat, s) || return false
        startswith(v, pat) == startswith(s, pat) || return false
        endswith(v, pat) == endswith(s, pat) || return false
        String(chopprefix(v, pat)) == String(chopprefix(s, pat)) || return false
        String(chopsuffix(v, pat)) == String(chopsuffix(s, pat)) || return false
    end
    findfirst(pat, v) == findfirst(pat, s) || return false
    findlast(pat, v) == findlast(pat, s) || return false
    String.(split(v, pat; keepempty=true)) == String.(split(s, pat; keepempty=true)) || return false
    String.(split(v, pat; keepempty=false)) == String.(split(s, pat; keepempty=false)) || return false
    String.(split(v, pat; limit=2, keepempty=true)) == String.(split(s, pat; limit=2, keepempty=true)) || return false
    String.(rsplit(v, pat; keepempty=true)) == String.(rsplit(s, pat; keepempty=true)) || return false
    if !(isempty(s) && pat == "")
        String.(rsplit(v, pat; keepempty=false)) == String.(rsplit(s, pat; keepempty=false)) || return false
    end
    String.(rsplit(v, pat; limit=2, keepempty=true)) == String.(rsplit(s, pat; limit=2, keepempty=true)) || return false
    if pat isa AbstractString
        replace(v, pat => "X") == replace(s, pat => "X") || return false
        replace(v, pat => "X"; count=1) == replace(s, pat => "X"; count=1) || return false
    end
    return true
end
@contract law_string_search_split_replace_equiv(s::String, v::AbstractString, pat) begin
    @requires String(v) == s
    @ensures result -> result == true
end

function law_regex_consistency(r::Regex, s::String, ss::SubString{String})
    # occursin(r, x) == !isnothing(match(r, x))
    (occursin(r, s) == !isnothing(match(r, s))) || return false
    (occursin(r, ss) == !isnothing(match(r, ss))) || return false
    (occursin(r, s) == occursin(r, ss)) || return false

    # match String vs non-1-based SubString
    m1, m2 = match(r, s), match(r, ss)
    (isnothing(m1) == isnothing(m2)) || return false
    if !isnothing(m1)
        (String(m1.match) == String(m2.match) && m1.offset == m2.offset) || return false
    end

    # eachmatch / findall / count consistency on valid UTF-8 strings
    for ov in (false, true)
        em1 = [(String(m.match), m.offset) for m in eachmatch(r, s; overlap=ov)]
        em2 = [(String(m.match), m.offset) for m in eachmatch(r, ss; overlap=ov)]
        em1 == em2 || return false
        fa1 = findall(r, s; overlap=ov)
        fa2 = findall(r, ss; overlap=ov)
        fa1 == fa2 || return false
        if isvalid(s)
            length(fa1) == length(em1) || return false
            count(r, s; overlap=ov) == length(fa1) || return false
            for (rng, (mt, _)) in zip(fa1, em1)
                s[rng] == mt || return false
            end
        end
    end

    # split & replace equivalence between String and offset SubString
    String.(split(s, r; keepempty=true)) == String.(split(ss, r; keepempty=true)) || return false
    String.(split(s, r; keepempty=false)) == String.(split(ss, r; keepempty=false)) || return false
    String.(split(s, r; limit=2, keepempty=true)) == String.(split(ss, r; limit=2, keepempty=true)) || return false
    replace(s, r => "X") == replace(ss, r => "X") || return false
    replace(s, r => s"[\0]") == replace(ss, r => s"[\0]") || return false
    replace(s, r => "X"; count=1) == replace(ss, r => "X"; count=1) || return false
    return true
end
@contract law_regex_consistency(r::Regex, s::String, ss::SubString{String}) begin
    @requires String(ss) == s
    @ensures result -> result == true
end

function law_tryparse_totality_and_parse_agreement(::Type{T}, s::AbstractString, base=nothing) where {T}
    tp = base === nothing ? tryparse(T, s) : tryparse(T, s; base=base)
    if tp === nothing
        try
            if base === nothing
                parse(T, s)
            else
                parse(T, s; base=base)
            end
            return false # parse succeeded when tryparse returned nothing!
        catch e
            return (e isa ArgumentError) || (e isa OverflowError)
        end
    else
        p = base === nothing ? parse(T, s) : parse(T, s; base=base)
        return isequal(p, tp) && typeof(p) === typeof(tp)
    end
end
@contract law_tryparse_totality_and_parse_agreement(::Type{T}, s::AbstractString, base) where {T} begin
    @ensures result -> result == true
end

function law_parse_string_roundtrip(x)
    T = typeof(x)
    s = string(x)
    p = parse(T, s)
    tp = tryparse(T, s)
    return isequal(p, x) && isequal(tp, x)
end
@contract law_parse_string_roundtrip(x) begin
    @ensures result -> result == true
end

function law_serialization_roundtrip(x)
    io = IOBuffer()
    serialize(io, x)
    seekstart(io)
    y = deserialize(io)
    typeof(y) == typeof(x) || return false
    if x isa BigFloat
        return isequal(y, x) && precision(y) == precision(x) && signbit(y) == signbit(x)
    elseif x isa AbstractFloat
        return reinterpret(Unsigned, y) === reinterpret(Unsigned, x)
    elseif x isa Type
        return y === x
    elseif x isa RegexMatch
        return y.match == x.match && y.offset == x.offset && y.captures == x.captures && y.offsets == x.offsets
    else
        return isequal(y, x)
    end
end
@contract law_serialization_roundtrip(x) begin
    @ensures result -> result == true
end

function law_base64_streaming_vs_oneshot(data::Vector{UInt8}, chunksize::Int)
    enc = base64encode(data)
    dec = base64decode(enc)
    dec == data || return false

    # Streaming encode
    io = IOBuffer()
    ep = Base64EncodePipe(io)
    i = 1
    while i <= length(data)
        j = min(length(data), i + chunksize - 1)
        write(ep, @view data[i:j])
        i = j + 1
    end
    close(ep)
    enc_stream = takestring!(io)
    enc_stream == enc || return false

    # Streaming decode
    dp = Base64DecodePipe(IOBuffer(enc_stream))
    out = UInt8[]
    buf = Vector{UInt8}(undef, chunksize)
    while !eof(dp)
        n = readbytes!(dp, buf, chunksize)
        append!(out, @view buf[1:n])
    end
    close(dp)
    return out == data
end
@contract law_base64_streaming_vs_oneshot(data::Vector{UInt8}, chunksize::Int) begin
    @requires chunksize >= 1
    @ensures result -> result == true
end

function law_sha_streaming_vs_oneshot(oneshot, CTX, data::Vector{UInt8}, chunksize::Int)
    ref = oneshot(data)
    oneshot(IOBuffer(data)) == ref || return false
    s = String(copy(data))
    oneshot(s) == ref || return false
    padded = "😀!" * s * "!🚀"
    off = ncodeunits("😀!")
    j = isempty(s) ? off : off + lastindex(s)
    oneshot(SubString(padded, off + 1, j)) == ref || return false

    ctx = CTX()
    i = 1
    ctx_mid = nothing
    mid_next = 0
    while i <= length(data)
        k = min(length(data), i + chunksize - 1)
        SHA.update!(ctx, @view data[i:k])
        if ctx_mid === nothing && k >= length(data) ÷ 2
            ctx_mid = copy(ctx)
            mid_next = k + 1
        end
        i = k + 1
    end
    SHA.digest!(ctx) == ref || return false
    if ctx_mid !== nothing
        if mid_next <= length(data)
            SHA.update!(ctx_mid, @view data[mid_next:end])
        end
        SHA.digest!(ctx_mid) == ref || return false
    end
    return true
end
@contract law_sha_streaming_vs_oneshot(oneshot, CTX, data::Vector{UInt8}, chunksize::Int) begin
    @requires chunksize >= 1
    @ensures result -> result == true
end

# ============================================================================
# Part 3: Executable Verification & Test Suite
# ============================================================================

@testset "Wave 7C: Strings, Unicode, Regex, Parse, Serialization, Base64 & SHA" begin

    @testset "1. Z3 Static Verification (`Compiler.ContractsVerifier.verify`)" begin
        # 1a. Pure arithmetic & bounds helpers proved via Z3
        @test all_proved(verify(utf8_lead_byte_len, (Int,)))
        @test all_proved(verify(substring_child_offset, (Int, Int, Int)))
        @test all_proved(verify(substring_slice_len, (Int, Int, Int)))
        @test all_proved(verify(clamped_next_byte, (Int, Int, Int)))
        @test all_proved(verify(clamped_prev_byte, (Int, Int, Int)))
        @test all_proved(verify(search_window_last, (Int, Int, Int)))
        @test all_proved(verify(base64_encoded_nbytes, (Int,)))
        @test all_proved(verify(sha_block_take, (Int, Int, Int)))

        # Runtime sanity of verified arithmetic helpers
        @test utf8_lead_byte_len(Int(0x41)) == 1
        @test utf8_lead_byte_len(Int(0xc3)) == 2
        @test utf8_lead_byte_len(Int(0xe2)) == 3
        @test utf8_lead_byte_len(Int(0xf0)) == 4
        @test substring_child_offset(4, 10, 3) == 6
        @test substring_slice_len(10, 3, 7) == 5
        @test substring_slice_len(10, 5, 4) == 0
        @test clamped_next_byte(5, 4, 4) == 6
        @test clamped_prev_byte(5, 2, 4) == 0
        @test search_window_last(10, 3, 8) == 10
        @test base64_encoded_nbytes(0) == 0 && base64_encoded_nbytes(1) == 4 && base64_encoded_nbytes(5) == 8
        @test sha_block_take(64, 60, 100) == 4 && sha_block_take(64, 60, 2) == 2

        # 1b. Modular framing (`@modifies`, `@old`, `!==`) & negative soundness check
        @test all_proved(verify(w7_push_byte!, (Vector{UInt8}, UInt8)))
        @test all_proved(verify(w7_transfer_triplet!, (Vector{UInt8}, Vector{UInt8}, UInt8, UInt8, UInt8)))
        @test any(o -> o.kind === :ensures && o.status !== :proved,
                  verify(w7_transfer_aliased!, (Vector{UInt8}, Vector{UInt8}, UInt8)).obligations)

        let src = UInt8[0x01], dst = UInt8[]
            w7_transfer_triplet!(src, dst, 0x41, 0x42, 0x43)
            @test src == UInt8[0x01] && dst == UInt8[0x43, 0x42, 0x41]
        end

        # 1c. Z3 verification of `@inbounds` byte-array kernels (`@boundscheck` + `@requires` + `@ensures`)
        @test all_proved(verify(w7_ascii_toupper!, (Vector{UInt8}, Vector{UInt8})))
        @test all_proved(verify(w7_hex_encode_bytes!, (Vector{UInt8}, Vector{UInt8}, Vector{UInt8})))
        @test all_proved(verify(w7_base64_encode_triplet!, (Vector{UInt8}, Int, Vector{UInt8}, Int, Vector{UInt8})))

        let src = Vector{UInt8}(codeunits("Hello, Julia 1.15!")), dst = similar(src)
            @test String(w7_guarded_ascii_toupper!(dst, src)) == "HELLO, JULIA 1.15!"
            @test_throws DimensionMismatch w7_guarded_ascii_toupper!(UInt8[], src)
        end
        let lut = Vector{UInt8}(codeunits("0123456789abcdef")),
            src = UInt8[0xde, 0xad, 0xbe, 0xef], out = Vector{UInt8}(undef, 8)
            @test String(w7_guarded_hex_encode_bytes!(out, src, lut)) == "deadbeef"
            @test_throws DimensionMismatch w7_guarded_hex_encode_bytes!(UInt8[], src, lut)
        end
        let lut64 = copy(Base64.BASE64_ENCODE),
            src = Vector{UInt8}(codeunits("Man")), out = Vector{UInt8}(undef, 4)
            @test w7_base64_encode_triplet!(out, 1, src, 1, lut64) == 5
            @test String(out) == base64encode("Man")
        end
    end

    @testset "2. Base Strings & Unicode Relational Laws" begin
        corpus = [
            "", "a", "hello world", "  \t\n\u00a0hello\u3000  ",
            "café", "cafe\u0301", "αβγδε", "😀😎🚀🎉", "a😀bαc\0d",
            "ß", "İiIı", "a\r\nb\nc\r", "aaa",
            String(UInt8[0x80]), String(UInt8[0xff]), String(UInt8[0xc2]),
            String(UInt8[0x61, 0x80, 0x62]), String(UInt8[0xc0, 0x80]),
            String(UInt8[0xed, 0xa0, 0x80]), String(UInt8[0xf4, 0x90, 0x80, 0x80]),
        ]
        for s in corpus
            prefix = "😀α!"
            padded = prefix * s * "!β🚀"
            off = ncodeunits(prefix)
            j = isempty(s) ? off : off + lastindex(s)
            variants = Any[
                SubString(s),
                SubString(padded, off + 1, j),
                Test.GenericString(s),
                SubString(Test.GenericString(padded), off + 1, j),
                StringView(Vector{UInt8}(codeunits(s))),
                LazyString(s),
            ]
            for v in variants
                @test law_string_type_equivalence(s, v)
            end
            for pat in ("", "a", "α", "😀", 'a', 'α', isspace)
                for v in variants[1:4]
                    @test law_string_search_split_replace_equiv(s, v, pat)
                end
            end
        end

        # escape_string / unescape_string roundtrip
        for s in ("", "abc", "\0\a\b\t\n\v\f\r\"'\\\$", "αβγ😀", "\x80\xff", "a\x80b")
            @test unescape_string(escape_string(s)) == s
        end

        # Unicode.graphemes(s, m:n) == join(collect(graphemes(s))[m:n])
        for s in ("café", "cafe\u0301", "🇺🇸🇫🇷", "👨‍👩‍👧‍👦a", "a\u0301b", "\r\na", "a\x80b")
            gs = collect(graphemes(s))
            @test length(graphemes(s)) == length(gs)
            for m in 1:length(gs), n in m:length(gs)
                @test String(graphemes(s, m:n)) == join(gs[m:n])
            end
        end

        # Documented Wave 7C Base.Strings bug regressions (live-verified bugs)
        # UTF-8 boundary-splitting raw byte search in DenseUTF8String
        @test findfirst("\xb1\xce", "αβ") == 2:3
        @test_throws StringIndexError ("αβ")[findfirst("\xb1\xce", "αβ")]
        @test findfirst(Test.GenericString("\xb1\xce"), "αβ") === nothing
        @test split("αβ", "\xb1\xce") == ["α", ""]
        @test replace("αβ", "\xb1\xce" => "X") == "\xceX"
        @test findfirst("a\xce", "aα") == 1:2 && ("aα")[1:2] == "aα" != "a\xce"
        # findprev OOB / invalid-index inconsistency
        @test findprev("ab", "ababa", 100) == 3:4
        @test_throws BoundsError findprev("ab", Test.GenericString("ababa"), 100)
        @test findprev("ab", "ababa", 6) == 3:4 && findprev("a", "ababa", 6) === nothing
        # AnnotatedChar invalid-UTF8 crash
        @test_throws Base.InvalidCharError isvalid(AnnotatedChar('\x80'))
        @test_throws Base.InvalidCharError collect(graphemes(AnnotatedString("a\x80b")))
        # Multi-pattern replace dropping zero-width match after non-empty match
        @test replace("a\nb", "a" => "X", r"$"m => "!") == "X\nb!"
        @test replace("ab", r"(?=b)" => "|", "b" => "Y") == "a|b"
        # startswith(IO, ...) EOFError & UTF-8 split
        @test_throws EOFError startswith(IOBuffer(""), 'a')
        @test startswith(IOBuffer("α"), "\xce") == true && startswith("α", "\xce") == false
        # hex2bytes / bytes2hex edge crashes
        @test_throws InexactError hex2bytes(SubString("αβ"))
        @test_throws MethodError bytes2hex(Iterators.filter(>(0x00), UInt8[0x00, 0xab, 0xcd]))
    end

    @testset "3. Regex / PCRE Laws" begin
        regexes = [r"", r"a", r"a*", r"a+", r"^a", r"a$", r"\b", r"(?=a)", r"(a)(b)?",
                   r"(?<foo>a+)", r"α+", r"😀", r"."s, r"a"i, r"\w+", r"(?m)^.*$"]
        for s in ("", "a", "aaa", "aba", "a\nb\na", "αβγ", "aαb😀c", "café", "cafe\u0301")
            prefix = "😀α!"
            padded = prefix * s * "!β🚀"
            off = ncodeunits(prefix)
            j = isempty(s) ? off : off + lastindex(s)
            ss = SubString(padded, off + 1, j)
            for r in regexes
                @test law_regex_consistency(r, s, ss)
            end
        end

        # Backreference & named capture substitutions on String and offset SubString
        for (s, r, sub, expected) in [
            ("abc", r"(a)(b)", s"\2-\1-\0", "b-a-abc"),
            ("ac", r"(a)(b)?", s"\1[\2]", "a[]c"),
            ("abc", r"(?<x>a)(?<y>b)", s"\g<y>\g<x>", "bac"),
            ("αβγ", r"(α)(β)", s"\2\1", "βαγ"),
        ]
            padded = "😀!" * s * "!🚀"
            off = ncodeunits("😀!")
            ss = SubString(padded, off + 1, off + lastindex(s))
            @test replace(s, r => sub) == expected
            @test replace(ss, r => sub) == expected
        end

        # Documented Wave 7C Regex bug regressions (live-verified bugs)
        # PCRE2 MATCH_INVALID_UTF + ANCHORED/ENDANCHORED segment jumping
        @test startswith("hello\x80world", r"world") == true
        @test occursin(r"^world", "hello\x80world") == false
        @test endswith("world\x80hello", r"world") == true
        @test occursin(r"world$", "world\x80hello") == false
        @test chopprefix("hello\x80world", r"world") == "\x80world"
        @test_throws StringIndexError chopprefix("α\x80b", r"b")
        @test chopsuffix("world\x80hello", r"world") == ""
        @test length(collect(eachmatch(r"", "a\x80a"))) == 3 && length(findall(r"", "a\x80a")) == 4
        # chopprefix with \K
        @test_throws StringIndexError chopprefix("αb", r"α\Kb")
        @test chopprefix("abc", r"a\Kb") == "bc"
        # Negative regex repetition
        let n = -1
            @test r"a"^n == r"(?:a){-1}"
            @test occursin(r"a"^n, "a{-1}") == true
        end
        # match on AnnotatedString{SubString{String}}
        @test_throws MethodError match(r"d", AnnotatedString(SubString("abcdef", 4, 6)))
    end

    @testset "4. parse / tryparse Totality, Agreement & Roundtrip Laws" begin
        weird = [
            "", " ", "\t\n\r", "0", "-0", "+0", "-0.0", "1", "-1", "+1", "++1", "--1",
            "1_000", "0x10", "-0x10", "0b101", "0o77", "0x", "0x1p0", "0x1.fp+10",
            "1e100000000000000000000", "1e-100000000000000000000",
            "9"^200, "-" * "9"^200, "NaN", "-NaN", "Inf", "-Inf", "true", "false",
            "1+2im", "1-2im", "1.5-2.5im", "1\0", "123\0abc", "😀", "α",
            String(UInt8[0x80]), String(UInt8[0x31, 0x80]),
        ]
        for T in (Bool, Int8, Int16, Int32, Int64, Int128,
                  UInt8, UInt16, UInt32, UInt64, UInt128,
                  BigInt, Float16, Float32, Float64, BigFloat,
                  Complex{Int}, Complex{Float64})
            for s in weird
                padded = "99!" * s * "!99"
                ss = SubString(padded, 4, isempty(s) ? 3 : 3 + lastindex(s))
                @test law_tryparse_totality_and_parse_agreement(T, s)
                @test law_tryparse_totality_and_parse_agreement(T, ss)
                @test law_tryparse_totality_and_parse_agreement(T, Test.GenericString(s))
            end
        end
        # Bases 2..62
        for T in (Int8, Int64, Int128, UInt8, UInt64, UInt128, BigInt)
            for b in (2, 8, 10, 16, 36, 37, 62)
                for s in ("0", "1", "10", "ff", "ZZ", "zz", "-1", "", " ")
                    @test law_tryparse_totality_and_parse_agreement(T, s, b)
                end
            end
        end
        # Roundtrip parse(T, string(x)) == x
        for x in Any[
            true, false,
            typemin(Int8), typemax(Int8), typemin(Int16), typemax(Int16),
            typemin(Int32), typemax(Int32), typemin(Int64), typemax(Int64),
            typemin(Int128), typemax(Int128),
            typemin(UInt8), typemax(UInt8), typemin(UInt16), typemax(UInt16),
            typemin(UInt32), typemax(UInt32), typemin(UInt64), typemax(UInt64),
            typemin(UInt128), typemax(UInt128),
            big(0), big(-1), big(10)^80, -big(10)^80,
            Float16(0.0), Float16(-0.0), Float16(NaN), Float16(Inf), floatmin(Float16), floatmax(Float16), nextfloat(Float16(0.0)),
            Float32(0.0), Float32(-0.0), Float32(NaN), Float32(-Inf), floatmin(Float32), floatmax(Float32), nextfloat(Float32(0.0)),
            0.0, -0.0, NaN, Inf, -Inf, floatmin(Float64), floatmax(Float64), nextfloat(0.0),
            big(0.0), big(-0.0), big(NaN), big(Inf), big(pi),
            Complex{Int}(1, -2), Complex{Int}(typemin(Int), typemax(Int)),
            Complex{Float64}(1.5, -2.5), Complex{Float64}(-0.0, -0.0),
            Complex{BigInt}(big(10)^30, -big(10)^30),
        ]
            @test law_parse_string_roundtrip(x)
        end

        # Documented Wave 7C Parse bug regressions (live-verified bugs)
        @test tryparse(Bool, "1 ") === true && tryparse(Bool, " 1") === nothing
        @test tryparse(Complex{Bool}, "true+falseim") === nothing && tryparse(Complex{Bool}, "true + falseim") == Complex(true, false)
        @test tryparse(ComplexF64, string(1.0 + Inf*im)) === nothing
        @test tryparse(ComplexF32, string(1.5f0 + 2.5f0im)) === nothing
        @test tryparse(Complex{Int}, "1--2im") == 1 + 2im
        @test tryparse(BigFloat, "1.5\u00a0") == BigFloat(1.5) && tryparse(BigFloat, "\u00a01.5") === nothing
        @test_throws TypeError parse(BigFloat, "1.5"; rounding=RoundUp)
    end

    @testset "5. Serialization Roundtrip Laws" begin
        A_mat = collect(reshape(1:24, 4, 6))
        for obj in Any[
            Memory{Int}([1, 2, 3]), Memory{Int}(),
            Memory{Union{Int, Nothing}}([1, nothing, 3]),
            view(A_mat, 2:3, 1:2:5),
            view(Memory{Int}([10, 20, 30, 40]), 2:3),
            reinterpret(Float32, Int32[1, 2, 3, 4]),
            reinterpret(reshape, UInt8, UInt16[0x0102, 0x0304]),
            NamedTuple(), (a=1, b="hi", c=(d=3.0,)),
            Vector, Dict{K, Vector{K}} where K<:Integer,
            Union{Int, String, Missing}, Union{}, Any, DataType,
            Core.TypeEgal, Core.TypeEgal{Int}, Core.TypeEgal{Vector{T} where T},
            BitArray([true false; false true]), BitArray(undef, 0, 3), BitArray(undef, ()),
            r"foo\d+"im, match(r"(a+)(b+)?", "aaa"),
            fill(42), Int[], Matrix{Float64}(undef, 0, 5),
            big(10)^100, setprecision(BigFloat, 512) do; big(1.0) / big(3.0); end,
            Dict{Any, Any}(NaN => 1, missing => 2, -0.0 => 3, 0.0 => 4),
            Set([1, 2, 3]), BitSet([1, 100, 1000]),
            String(UInt8[0x80, 0xff, 0xc2]),
            SubString("😀hello🚀", 5, 9),
            StringView(UInt8[0x61, 0x62, 0x63]),
            styled"{red:hello}", LazyString("a", 1),
            -0.0, reinterpret(Float64, 0xfff8000000000123),
        ]
            @test law_serialization_roundtrip(obj)
        end

        # Circular structures & WeakKeyDict / IdDict / #undef
        let
            cv = Any[]; push!(cv, cv)
            io = IOBuffer(); serialize(io, cv); seekstart(io); cv2 = deserialize(io)
            @test cv2[1] === cv2

            cm = Memory{Any}(undef, 1); cm[1] = cm
            io = IOBuffer(); serialize(io, cm); seekstart(io); cm2 = deserialize(io)
            @test cm2[1] === cm2

            idd = IdDict{Any, Any}(); idd[idd] = idd
            io = IOBuffer(); serialize(io, idd); seekstart(io); idd2 = deserialize(io)
            @test idd2[idd2] === idd2

            k = [1, 2, 3]; wkd = WeakKeyDict(k => "val")
            io = IOBuffer(); serialize(io, (k, wkd)); seekstart(io)
            (k2, wkd2) = deserialize(io)
            @test wkd2 isa WeakKeyDict && wkd2[k2] == "val"

            au = Vector{Any}(undef, 3); au[2] = "hi"
            io = IOBuffer(); serialize(io, au); seekstart(io); au2 = deserialize(io)
            @test !isassigned(au2, 1) && au2[2] == "hi" && !isassigned(au2, 3)
        end

        # Documented Wave 7C Serialization bug regressions (live-verified bugs)
        let v = Vector{Any}(undef, 3); v[2] = "hi"
            @test_throws UndefRefError serialize(IOBuffer(), view(v, 1:3))
        end
        let u = UnionAll(Pair.body.var, UnionAll(Pair.var, Pair.body.body))
            io = IOBuffer(); serialize(io, u); seekstart(io); u2 = deserialize(io)
            @test u{Int} == (Pair{A, Int} where A) && u2{Int} == (Pair{Int, B} where B)
            @test u{Int} != u2{Int}
        end
    end

    @testset "6. Base64 & SHA Streaming vs One-Shot Laws" begin
        for data in (UInt8[], UInt8[0x00], UInt8[1, 2], UInt8[1, 2, 3], collect(0x00:0xff))
            for cs in (1, 2, 3, 4, 17, 64)
                @test law_base64_streaming_vs_oneshot(data, cs)
            end
        end

        payloads = (UInt8[], UInt8[0x61, 0x62, 0x63], Vector{UInt8}(codeunits("a"^64)), collect(0x00:0xff))
        for (fn, CTX) in (
            (sha1, SHA1_CTX), (sha224, SHA224_CTX), (sha256, SHA256_CTX),
            (sha384, SHA384_CTX), (sha512, SHA512_CTX),
            (sha3_224, SHA3_224_CTX), (sha3_256, SHA3_256_CTX),
            (sha3_384, SHA3_384_CTX), (sha3_512, SHA3_512_CTX),
        )
            for p in payloads, cs in (1, 17, 64, 136)
                @test law_sha_streaming_vs_oneshot(fn, CTX, p, cs)
            end
        end

        # HMAC streaming vs one-shot
        for (fn, CTX) in ((hmac_sha1, SHA1_CTX), (hmac_sha256, SHA256_CTX),
                          (hmac_sha512, SHA512_CTX), (hmac_sha3_256, SHA3_256_CTX))
            for k in (UInt8[], Vector{UInt8}(codeunits("secret")), Vector{UInt8}(codeunits("k"^140)))
                p = Vector{UInt8}(codeunits("Wave 7C HMAC streaming payload"))
                ref = fn(k, p)
                @test fn(k, IOBuffer(p)) == ref
                @test fn(k, String(copy(p))) == ref
                ctx = HMAC_CTX(CTX(), k)
                for b in p; update!(ctx, UInt8[b]); end
                @test digest!(ctx) == ref
            end
        end

        # Documented Wave 7C Base64 & SHA bug regressions (live-verified bugs)
        @test_throws MethodError read(Base64DecodePipe(Base64DecodePipe(IOBuffer(base64encode(base64encode("hello"))))))
        @test_throws MethodError bytesavailable(Base64DecodePipe(IOBuffer("SGVsbG8=")))
        let ctx = SHAKE_256_CTX()
            update!(ctx, b"abc")
            d = digest!(ctx)
            @test d == sha3_256(b"abc") && d != shake256(b"abc", UInt(32))
        end
        @test_throws MethodError copy(HMAC_CTX(SHA256_CTX(), Vector{UInt8}(b"key")))
    end

end

println("\nWave 7C strings/regex/parse/serialization/base64/SHA formalization suite completed successfully.")
