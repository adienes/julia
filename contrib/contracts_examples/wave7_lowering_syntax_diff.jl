# Wave 7E Formalization & Differential Correctness Suite:
#   JuliaLowering (`JuliaLowering/src/`) & JuliaSyntax (`JuliaSyntax/src/`)
#
# Combines:
#   1. Z3-verified `@contract` kernels (`Base.Experimental.Contracts.verify` /
#      `@test_verified` backed by `Compiler.ContractsVerifier`) on token, span,
#      SourceByteTable width, and scope-depth stack helpers, plus verifier
#      friction diagnostics.
#   2. Differential `@contract` laws comparing:
#      - In-tree `JuliaLowering` (`JL_OLD_EDITION`) vs `flisp` (`JULIA_USE_FLISP_LOWERING=1`),
#      - `JuliaLowering.JL_OLD_EDITION` vs `JuliaLowering.JL_NEW_EDITION`,
#      - `JuliaSyntax.parseall(Expr, ...)` vs `Base.Syntax` vs `SyntaxNode` -> `Expr`
#        vs `GreenNode` span conservation vs `tokenize`/`untokenize` roundtrip.
#   3. Non-crashing witnesses for newly discovered Wave 7E bugs (see `/tmp/wave7e_bugs.json`).
#
# Run with:
#   JULIA_DEPOT_PATH=/tmp/julia_depot ./usr/bin/julia --startup-file=no --project=Compiler \
#       contrib/contracts_examples/wave7_lowering_syntax_diff.jl

using Test
using Serialization

if !isdefined(Base.Experimental, :Contracts)
    Base.include(Base.Experimental, joinpath(@__DIR__, "..", "..", "base", "contracts.jl"))
end
using Base.Experimental.Contracts
using Compiler

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
pushfirst!(LOAD_PATH, joinpath(REPO_ROOT, "JuliaLowering"), joinpath(REPO_ROOT, "JuliaSyntax"))
using JuliaLowering
using JuliaSyntax

const JL = JuliaLowering
const JS = JuliaSyntax

# ============================================================================
# Section 1: Z3-Verified `@contract` Kernels on Token / Span / Scope Helpers
# ============================================================================

# 1a. Non-negative token span width (mirrors `JS.span` / `SourceRef` byte range).
#     Requires `last_byte <= typemax(Int) - 1` so Z3 proves no Int64 wraparound.
function token_span_width(first_byte::Int, last_byte::Int)
    return (last_byte - first_byte) + 1
end
@contract token_span_width(first_byte::Int, last_byte::Int) begin
    @requires 1 <= first_byte
    @requires first_byte <= last_byte + 1
    @requires last_byte <= typemax(Int) - 1
    @ensures r -> r >= 0
    @ensures r -> r == (last_byte - first_byte) + 1
end

# 1b. Byte-offset clamping for `SourceFile` / `ParseStream` cursor positions.
function clamp_byte_offset(pos::Int, nbytes::Int)
    if pos < 1
        return 1
    elseif pos > nbytes + 1
        return nbytes + 1
    else
        return pos
    end
end
@contract clamp_byte_offset(pos::Int, nbytes::Int) begin
    @requires 0 <= nbytes
    @requires nbytes <= typemax(Int) - 1
    @ensures r -> 1 <= r
    @ensures r -> r <= nbytes + 1
end

# 1c. SourceByteTable encoded byte-width selector (mirrors `JL._encoded_len`).
function sbt_encoded_byte_width(max_val::Int)
    if max_val == 0
        return 0
    elseif max_val < 255
        return 1
    elseif max_val < 65535
        return 2
    else
        return 4
    end
end
@contract sbt_encoded_byte_width(max_val::Int) begin
    @requires max_val >= 0
    @ensures r -> r == 0 || r == 1 || r == 2 || r == 4
    @ensures r -> (max_val == 0) == (r == 0)
end

# 1d. Pure scope-depth enter/leave helpers (models `ScopeAnalysis` / `MacroExpansion` depth).
function scope_depth_enter(depth::Int)
    return depth + 1
end
@contract scope_depth_enter(depth::Int) begin
    @requires 0 <= depth
    @requires depth < typemax(Int)
    @ensures r -> r == depth + 1
    @ensures r -> r >= 1
end

function scope_depth_leave(depth::Int)
    return depth - 1
end
@contract scope_depth_leave(depth::Int) begin
    @requires 1 <= depth
    @ensures r -> r == depth - 1
    @ensures r -> r >= 0
end

function scope_depth_roundtrip(depth::Int)
    d1 = scope_depth_enter(depth)
    return scope_depth_leave(d1)
end
@contract scope_depth_roundtrip(depth::Int) begin
    @requires 0 <= depth
    @requires depth < typemax(Int)
    @ensures r -> r == depth
end

# 1e. Modular scope/span stack framing (`@modifies`, `@old`, `@axiom`, `!==`).
@noinline function push_scope_frame!(frames::Vector{Int}, kind_tag::Int)
    push!(frames, kind_tag)
    return nothing
end
@contract push_scope_frame!(frames::Vector{Int}, kind_tag::Int) begin
    @modifies frames
    @ensures length(frames) == @old(length(frames)) + 1
    @ensures !isempty(frames)
end

@noinline function pop_scope_frame!(frames::Vector{Int})
    return pop!(frames)
end
@axiom pop_scope_frame!(frames::Vector{Int}) begin
    @requires !isempty(frames)
    @modifies frames
    @ensures length(frames) == @old(length(frames)) - 1
end

function roundtrip_scope_frame!(frames::Vector{Int}, kind_tag::Int)
    push_scope_frame!(frames, kind_tag)
    return pop_scope_frame!(frames)
end
@contract roundtrip_scope_frame!(frames::Vector{Int}, kind_tag::Int) begin
    @ensures length(frames) == @old(length(frames))
end

function transfer_token_span!(dst::Vector{Int}, src::Vector{Int}, span::Int)
    push_scope_frame!(src, span)
    push_scope_frame!(dst, span)
    return pop_scope_frame!(src)
end
@contract transfer_token_span!(dst::Vector{Int}, src::Vector{Int}, span::Int) begin
    @requires dst !== src
    @ensures length(src) == @old(length(src))
    @ensures length(dst) == @old(length(dst)) + 1
end

# Negative framing test: mutating `src` when `@modifies dst` must fail closed.
function bad_scope_frame!(dst::Vector{Int}, src::Vector{Int}, tag::Int)
    push_scope_frame!(src, tag)
    return nothing
end
@contract bad_scope_frame!(dst::Vector{Int}, src::Vector{Int}, tag::Int) begin
    @modifies dst
end

# 1f. Valid token span counter with `@boundscheck`-eliminable indexed reads.
@noinline function count_valid_token_spans(starts::Vector{Int}, stops::Vector{Int}, nbytes::Int)
    n = 0
    for i in eachindex(starts, stops)
        lo = starts[i]
        hi = stops[i]
        if 1 <= lo && lo <= hi && hi <= nbytes
            n += 1
        end
    end
    return n
end
@contract count_valid_token_spans(starts::Vector{Int}, stops::Vector{Int}, nbytes::Int) begin
    @requires length(starts) == length(stops)
    @requires nbytes >= 0
    @ensures r -> r >= 0
end

# 1g. Verifier precision / friction probe: without an upper bound on `depth`,
#     Z3 catches exact Int64 wraparound (`depth = typemax(Int)` -> `typemin(Int)`).
function unchecked_scope_enter(depth::Int)
    return depth + 1
end
@contract unchecked_scope_enter(depth::Int) begin
    @requires depth >= 0
    @ensures r -> r >= 1
end

# Real in-tree helper contract (`JL._encoded_len(::Int32)`).
@contract JL._encoded_len(max_v::Int32) begin
    @requires max_v >= Int32(0)
    @ensures r -> r == Int32(0) || r == Int32(1) || r == Int32(2) || r == Int32(4)
end

# ============================================================================
# Section 2: Differential Law Helpers (JuliaLowering vs Flisp, Editions, Syntax)
# ============================================================================

function _strip_lnns(x)
    if x isa Expr
        args = Any[_strip_lnns(a) for a in x.args if !(a isa LineNumberNode)]
        return Expr(x.head, args...)
    end
    return x
end

function _green_spans_conserved(node)
    cs = JS.children(node)
    if cs !== nothing && !isempty(cs)
        sum(JS.span, cs) == JS.span(node) || return false
        for c in cs
            _green_spans_conserved(c) || return false
        end
    end
    return true
end

function _eval_jl(code::String; edition=JL.JL_OLD_EDITION)
    m = Module(gensym(:W7JL))
    Base.set_syntax_version(m, edition)
    try
        return (:ok, repr(JL.include_string(m, code)))
    catch e
        return (:err, string(typeof(e)), sprint(showerror, e))
    end
end

# Normalize anonymous module names in repr strings (e.g. `Main.var"##W7JL#123".A` -> `<MOD>.A`)
_norm_repr(s::String) = replace(s, r"Main\.var\"##W7[A-Za-z0-9#]+\"" => "<MOD>")

function _run_flisp_batch(cases::Vector{Tuple{String, String}})
    cases_path = tempname() * ".jls"
    out_path = tempname() * ".jls"
    serialize(cases_path, cases)
    script = """
    using Serialization
    cases = deserialize($(repr(cases_path)))
    out = Dict{String, Any}()
    for (name, code) in cases
        m = Module(gensym(:W7FL))
        Base.set_syntax_version(m, (1, 14))
        out[name] = try
            (:ok, repr(Base.include_string(m, code)))
        catch e
            (:err, string(typeof(e)), sprint(showerror, e))
        end
    end
    serialize($(repr(out_path)), out)
    """
    julia_bin = joinpath(REPO_ROOT, "usr", "bin", "julia")
    cmd = addenv(`$julia_bin --startup-file=no -e $script`,
                 "JULIA_USE_FLISP_LOWERING" => "1")
    run(cmd)
    res = deserialize(out_path)::Dict{String, Any}
    rm(cases_path; force=true)
    rm(out_path; force=true)
    return res
end

# Named differential law functions (callable & contract-annotated)
function law_jl_flisp_value_parity(jl_res::Tuple, fl_res::Tuple)
    if jl_res[1] === :ok && fl_res[1] === :ok
        return _norm_repr(jl_res[2]) == _norm_repr(fl_res[2])
    elseif jl_res[1] === :err && fl_res[1] === :err
        return true
    else
        return false
    end
end
@contract law_jl_flisp_value_parity(jl_res::Tuple, fl_res::Tuple) begin
    @ensures r -> r isa Bool
end

function law_tokenize_untokenize_roundtrip(code::String)
    toks = JS.tokenize(code)
    return join(JS.untokenize.(toks, Ref(code))) == code
end
@contract law_tokenize_untokenize_roundtrip(code::String) begin
    @ensures r -> r == true
end

function law_green_span_conservation(code::String)
    gn = JS.parseall(JS.GreenNode, code; version=v"1.15", ignore_errors=true)
    return JS.span(gn) == ncodeunits(code) && _green_spans_conserved(gn)
end
@contract law_green_span_conservation(code::String) begin
    @ensures r -> r == true
end

function law_expr_vs_base_syntax_parity(code::String)
    e1 = JS.parseall(Expr, code; version=v"1.15")
    e2 = Base.syntax_to_expr(JS.parseall(Base.Syntax, code; version=v"1.15"))
    return _strip_lnns(e1) == _strip_lnns(e2)
end
@contract law_expr_vs_base_syntax_parity(code::String) begin
    @ensures r -> r == true
end

function law_expr_vs_syntaxnode_parity(code::String)
    e1 = JS.parseall(Expr, code; version=v"1.15")
    e2 = Expr(JS.parseall(JS.SyntaxNode, code; version=v"1.15"))
    return _strip_lnns(e1) == _strip_lnns(e2)
end
@contract law_expr_vs_syntaxnode_parity(code::String) begin
    @ensures r -> r == true
end

# ============================================================================
# Section 3: Differential Case Corpora Across All Target Domains
# ============================================================================

const LOWERING_DIFF_CASES = Tuple{String, String}[
    # --- 3a. typegroup & structs ---
    ("tg_mutual_basic", """
        typegroup
            struct A; b::Union{Nothing, B}; end
            struct B; a::Union{Nothing, A}; end
        end
        a = A(nothing); b = B(a); (a.b, b.a === a)
    """),
    ("tg_param_mutual", """
        typegroup
            struct A{T}; b::Union{Nothing, B{T}}; end
            struct B{T}; a::Union{Nothing, A{T}}; end
        end
        a = A{Int}(nothing); b = B{Int}(a); (typeof(a) == A{Int}, b.a === a)
    """),
    ("tg_inner_ctors_where", """
        typegroup
            struct A{T}
                b::Union{Nothing, B{T}}
                A{T}() where {T} = new{T}(nothing)
                A{T}(b::B{T}) where {T} = new{T}(b)
            end
            struct B{T}
                a::A{T}
                B{T}(a::A{T}) where {T} = new{T}(a)
            end
        end
        a = A{Int}(); b = B{Int}(a); a2 = A{Int}(b); (a2.b === b, b.a === a)
    """),
    ("tg_doc_and_field_docs", """
        typegroup
            "doc A"
            struct A
                "field x"
                x::Int
                b::Union{Nothing, B}
            end
            "doc B"
            struct B; a::Union{Nothing, A}; end
        end
        (fieldnames(A), fieldnames(B))
    """),
    ("tg_local_let_scope", """
        let
            typegroup
                struct N; x::Int; end
                struct E; f::N; end
            end
            E(N(7)).f.x
        end
    """),
    ("tg_in_func_rejected", """
        function f()
            typegroup
                struct A; x::Int; end
            end
        end
        f()
    """),
    ("struct_in_func_rejected", """
        function f()
            struct LocalS; x::Int; end
        end
        f()
    """),
    ("tg_mutable_const_atomic", """
        typegroup
            mutable struct A
                const x::Int
                @atomic b::Union{Nothing, B}
            end
            struct B; a::A; end
        end
        a = A(1, nothing); b = B(a); @atomic a.b = b; (a.x, a.b === b)
    """),

    # --- 3b. try / catch / else / finally / ScopedValue ---
    ("try_catch_else_finally_order", """
        function f(doerr)
            log = Symbol[]
            val = try
                push!(log, :try)
                doerr && error("e")
                10
            catch e
                push!(log, :catch)
                20
            else
                push!(log, :else)
                30
            finally
                push!(log, :finally)
                40
            end
            (val, log)
        end
        (f(false), f(true))
    """),
    ("try_finally_return_and_break_override", """
        function f()
            x = 0
            for i in 1:4
                try
                    x = i
                    return 99
                finally
                    break
                end
            end
            x
        end
        f()
    """),
    ("try_nested_finally_continue_break", """
        function f()
            log = Symbol[]
            for i in 1:2
                try
                    try
                        push!(log, :inner_try)
                        i == 1 ? continue : break
                    finally
                        push!(log, :inner_fin)
                    end
                finally
                    push!(log, :outer_fin)
                end
            end
            log
        end
        f()
    """),
    ("try_nested_rethrow", """
        function f()
            try
                error("outer_err")
            catch e1
                try
                    error("inner_err")
                catch e2
                end
                rethrow()
            end
        end
        try f() catch e; e.msg end
    """),
    ("try_goto_within_try_finally", """
        function f()
            log = Symbol[]
            try
                push!(log, :a)
                @goto inside
                push!(log, :bad)
                @label inside
                push!(log, :b)
            finally
                push!(log, :fin)
            end
            log
        end
        f()
    """),
    ("try_goto_into_try_rejected", """
        function f()
            @goto into
            try
                @label into
                1
            finally
                2
            end
        end
        f()
    """),
    ("try_labeled_break_continue_finally", """
        function f()
            log = Any[]
            v = @label outer for i in 1:2
                for j in 1:2
                    try
                        push!(log, (i, j))
                        i == 1 ? continue outer : break outer 77
                    finally
                        push!(log, :fin)
                    end
                end
            end
            (v, log)
        end
        f()
    """),
    ("try_scopedvalue_with_return_and_error", """
        const SV = Base.ScopedValues.ScopedValue(0)
        function g()
            Base.ScopedValues.@with SV => 10 begin
                Base.ScopedValues.@with SV => 20 begin
                    return SV[]
                end
            end
        end
        r1 = g()
        r2 = try
            Base.ScopedValues.@with SV => 30 begin
                error("boom")
            end
        catch
            SV[]
        end
        (r1, r2, SV[])
    """),

    # --- 3c. Closures, TypeVars, @nospecialize, typed locals, globals/consts, kwargs ---
    ("closure_typevar_chain_where", """
        function f(x::A, y::B, z::C) where {A, B<:AbstractVector{A}, C<:AbstractVector{B}}
            h = () -> (A, B, C)
            h()
        end
        f(1, [1], [[1]])
    """),
    ("closure_nospecialize_read_and_mutate", """
        function f(@nospecialize(x))
            g(y) = (x = y)
            g(10)
            x
        end
        f(1)
    """),
    ("closure_typed_local_undef_and_set", """
        function f(flag)
            local x::Float64
            g() = @isdefined(x) ? x : -1.0
            r1 = g()
            if flag
                x = 5
            end
            (r1, g())
        end
        (f(false), f(true))
    """),
    ("closure_global_and_const", """
        const CG = 42
        G = 10
        function f()
            g1 = () -> (global G; G + CG)
            G = 20
            g2 = () -> G
            (g1(), g2())
        end
        f()
    """),
    ("kw_defaults_vararg_destructure_where", """
        function f((a, b)::Tuple{T, S}, (c, d) = (10, 20), rest::Vararg{Int, N};
                   k::Int = c + d, kw...) where {T, S, N}
            (T, S, N, a, b, c, d, rest, k, length(kw))
        end
        (f((1, "x")), f((1, "x"), (3, 4), 5, 6; k=99, z=0))
    """),
    ("kw_callable_struct_and_default_capture", """
        struct Adder{T}; base::T; end
        function (a::Adder{T})(x::S; step::Int=1, cb = () -> step) where {T, S}
            step += 1
            (a.base + x) * cb()
        end
        Adder(10)(5; step=2)
    """),

    # --- 3d. Comprehensions, generators, for loops, outer, filters, destructuring ---
    ("comp_multi_iter_filter_destructure", """
        [(a, b, c, d) for ((a, b), (; c)) in [((1, 2), (c=10,)), ((3, 4), (c=20,))]
                      if a + b > 3 for d in 1:2 if iseven(c + d)]
    """),
    ("comp_typed_typevar_and_filter", """
        function f(::Type{T}) where {T}
            T[x + y for x in 1:3, y in 1:3 if iseven(x + y)]
        end
        f(Float64)
    """),
    ("for_outer_single_nested_typed_captured", """
        function f()
            local x::Float64 = 0.0
            y = 0
            fs = Function[]
            for outer x in 1:3
                for outer y in 1:Int(x)
                end
                push!(fs, () -> x)
            end
            (x, typeof(x), y, [g() for g in fs])
        end
        f()
    """),
    ("for_destructure_tuple_prop_slurp", """
        function f()
            out = Any[]
            for ((a, bs..., c), (; k)) in [((1, 2, 3, 4), (k=10,)), ((5, 6), (k=20,))]
                push!(out, (a, bs, c, k))
            end
            out
        end
        f()
    """),
    ("for_outer_missing_local_rejected", """
        function f()
            for outer x in 1:3
            end
            x
        end
        f()
    """),

    # --- 3e. Macros, hygiene, esc, hygienic-scope, toplevel, module, @generated, ccall, cfunction, cglobal, GC.@preserve, @opaque ---
    ("macro_hygiene_esc_and_hygienic_scope", """
        module M1; const V = 11; end
        module M2; const V = 22; end
        const V = 33
        macro m()
            Expr(:tuple,
                Expr(Symbol("hygienic-scope"), :V, M1, LineNumberNode(1)),
                Expr(Symbol("hygienic-scope"), :V, M2, LineNumberNode(1)),
                esc(:V))
        end
        @m()
    """),
    ("macro_returns_toplevel_and_module", """
        macro mkall()
            esc(Expr(:toplevel,
                :(const A = 10),
                :(module Sub; const B = 20; end)))
        end
        @mkall
        (A, Sub.B)
    """),
    ("generated_where_kw_and_if_generated", """
        @generated function g1(x::T, ys::Vararg{Int, N}; k::Int=1) where {T, N}
            :( (T, N, x, ys, k) )
        end
        function g2(x)
            if @generated
                :(x * 2)
            else
                x * 3
            end
        end
        (g1("hi", 1, 2; k=9), g2(5))
    """),
    ("ccall_cfunction_cglobal_gc_preserve", """
        r_ccall = ccall(:abs, Cint, (Cint,), Cint(-7))
        mycb(x::Cint) = Cint(x * 3)
        p_cf = @cfunction(mycb, Cint, (Cint,))
        r_cf = ccall(p_cf, Cint, (Cint,), Cint(4))
        p_cg = cglobal(:jl_main_module, Cvoid)
        arr = [10, 20, 30]
        r_gc = GC.@preserve arr begin
            unsafe_load(pointer(arr, 2))
        end
        (r_ccall, r_cf, p_cg != C_NULL, r_gc)
    """),
    ("opaque_closure_typed_and_capture", """
        function f(x::T) where {T}
            s = 0
            oc = Base.Experimental.@opaque Tuple{T}->Tuple{T, Int} (y) -> (s += 1; (y, s))
            (oc(x), oc(x), s)
        end
        f(42)
    """),
]

# Edition-invariant subset for JL_OLD_EDITION vs JL_NEW_EDITION parity
const EDITION_INVARIANT_CASES = Tuple{String, String}[
    ("ed_tg_mutual", """
        typegroup
            struct A; b::Union{Nothing, B}; end
            struct B; a::Union{Nothing, A}; end
        end
        B(A(nothing)).a isa A
    """),
    ("ed_try_finally", """
        function f()
            log = Symbol[]
            v = @label blk begin
                try
                    push!(log, :try)
                    break blk 123
                finally
                    push!(log, :fin)
                end
            end
            (v, log)
        end
        f()
    """),
    ("ed_closure_typevar_kw", """
        function f(x::T; k::Int=2) where {T}
            g = () -> (T, x * k)
            g()
        end
        f(21)
    """),
    ("ed_comp_filter_destructure", """
        [(a, b) for (; a, b) in [(a=1, b=2), (a=3, b=4)] if a + b > 3]
    """),
]

# JuliaSyntax edge-case corpus
const SYNTAX_ROUNDTRIP_CASES = String[
    # Operators & precedence
    "a + b * c", "a .+= b", "1 .< x .<= 2", "a => b => c", "a <: b <: c",
    "a ∘ b", "a ∈ b", "a ∉ b", "a in b", "a isa b", "a′", "a''", "a'",
    "~x", "!x", "¬x", "√x", "−2^2", "a .&& b .|| c", "a ≔ b", "a ⩴ b", "a ≕ b",
    "Base.:+", "Base.:..", "Base.:...", "Base.:(:)", "Base.:(::)", "Base.:(=>)",
    # Unicode identifiers & var""
    "α_1′ = 1", "x̂ = 1", "∀(x) = x", "var\"foo\" = 1", "var\"\" = 1",
    "var\"a b\\n\\\"c\" = 1", "M.var\"foo\"", "@var\"foo\" 1",
    # Strings, triple-quoted strings, cmds, interpolation
    "\"\"", "\"a\$b\"", "\"a\$(b + c)\"", "\"a\$b.c\"", "\"\"\"\n  a\n    b\n  \"\"\"",
    "\"\"\"\n  \$x\n  y\n  \"\"\"", "raw\"a\\nb\\\"c\\\\\"", "r\"a+b\"imsx",
    "`echo \$x`", "`echo \$(x + 1)`", "```echo\n  \$x\n  ```", "'\\U0001f600'",
    # Numbers & hex floats
    "0x1p0", "0x1p+0", "0x1p-0", "0x1.0p0", "0x.8p1", "0x1.p0", "0x1_0.a_bp-1_0",
    "0b101_010", "0o777_000", "1_000.2_5e-1_0", "1.0f-3", ".5f0", "2(x + 1)",
    # import / using paths
    "using A, B", "using .A, ..B, ...C", "using A.B: c as d, + as plus",
    "import A.B as C", "import A: +, :, =>, <:, >:, @m",
    "public a, b, @m, +", "export a, b, @m, +",
    # do blocks
    "f() do; 1; end", "f(x; k=1) do (a, b)::Tuple{Int,Int}; a + b; end",
    "f(x) do (; a, b); a + b; end", "f(g(x) do y; y end) do z; z end",
    # where precedence
    "A where B where C", "A{T} where Int <: T <: Number",
    "f(x::T)::T where T = x", "Tuple{T} where T <: AbstractVector{S} where S",
    "A <: B where T", "A where T <: B", "x::T where T", "x::(T where T)",
]

# ============================================================================
# Section 4: Test Execution & Wave 7E Novel Bug Witnesses
# ============================================================================

@testset "Wave 7E: JuliaLowering & JuliaSyntax Contracts + Differential Laws" begin

    @testset "1. Z3-Verified `@contract` Kernels (`Compiler.ContractsVerifier`)" begin
        r_span = @test_verified token_span_width(Int, Int)
        @test all(o -> o.status === :proved, r_span.obligations)

        r_clamp = @test_verified clamp_byte_offset(Int, Int)
        @test all(o -> o.status === :proved, r_clamp.obligations)

        r_sbt = @test_verified sbt_encoded_byte_width(Int)
        @test all(o -> o.status === :proved, r_sbt.obligations)

        r_enter = @test_verified scope_depth_enter(Int)
        @test all(o -> o.status === :proved, r_enter.obligations)

        r_leave = @test_verified scope_depth_leave(Int)
        @test all(o -> o.status === :proved, r_leave.obligations)

        r_rt_depth = @test_verified scope_depth_roundtrip(Int)
        @test all(o -> o.status === :proved, r_rt_depth.obligations)

        r_push = @test_verified push_scope_frame!(Vector{Int}, Int)
        @test all(o -> o.status === :proved, r_push.obligations)

        r_rt_frame = @test_verified roundtrip_scope_frame!(Vector{Int}, Int)
        @test all(o -> o.status === :proved, r_rt_frame.obligations)

        r_xfer = @test_verified transfer_token_span!(Vector{Int}, Vector{Int}, Int)
        @test all(o -> o.status === :proved, r_xfer.obligations)

        r_cnt = @test_verified count_valid_token_spans(Vector{Int}, Vector{Int}, Int)
        @test all(o -> o.status === :proved, r_cnt.obligations)

        # Real in-tree `JuliaLowering._encoded_len(::Int32)`
        r_real = @test_verified JL._encoded_len(Int32)
        @test all(o -> o.status === :proved, r_real.obligations)

        # Negative framing test: must fail closed (not proved)
        r_bad = verify(bad_scope_frame!, (Vector{Int}, Vector{Int}, Int))
        @test any(o -> o.status !== :proved, r_bad.obligations)

        # Verifier precision / friction check: without upper bound on `depth`,
        # Z3 catches exact Int64 wraparound (`depth = typemax(Int)`).
        r_wrap = verify(unchecked_scope_enter, (Int,))
        @test any(o -> o.status === :failed, r_wrap.obligations)
    end

    @testset "2. Differential Law: In-Tree `JuliaLowering` vs `flisp`" begin
        flisp_results = _run_flisp_batch(LOWERING_DIFF_CASES)
        for (name, code) in LOWERING_DIFF_CASES
            jl_res = _eval_jl(code; edition=JL.JL_OLD_EDITION)
            fl_res = flisp_results[name]
            @test law_jl_flisp_value_parity(jl_res, fl_res)
        end
    end

    @testset "3. Differential Law: `JL_OLD_EDITION` vs `JL_NEW_EDITION`" begin
        for (name, code) in EDITION_INVARIANT_CASES
            r_old = _eval_jl(code; edition=JL.JL_OLD_EDITION)
            r_new = _eval_jl(code; edition=JL.JL_NEW_EDITION)
            @test r_old[1] === :ok && r_new[1] === :ok
            @test _norm_repr(r_old[2]) == _norm_repr(r_new[2])
        end
        # Edition >1.14 enforces that newly defined macros return `Syntax`, not `Expr`
        mac_code = "macro id_m(x); esc(x); end; @id_m(42)"
        r_old_m = _eval_jl(mac_code; edition=JL.JL_OLD_EDITION)
        r_new_m = _eval_jl(mac_code; edition=JL.JL_NEW_EDITION)
        @test r_old_m == (:ok, "42")
        @test r_new_m[1] === :err && occursin("expected `Syntax`", r_new_m[3])
    end

    @testset "4. `JuliaSyntax` Tokenize / GreenNode / Expr / Base.Syntax / SyntaxNode Laws" begin
        for code in SYNTAX_ROUNDTRIP_CASES
            @test law_tokenize_untokenize_roundtrip(code)
            @test law_green_span_conservation(code)
            @test law_expr_vs_base_syntax_parity(code)
            @test law_expr_vs_syntaxnode_parity(code)
        end
    end

    @testset "5. Wave 7E Novel Bug Witnesses (Non-Crashing)" begin
        # W7E-1: `@generated` returning closure/generator capturing static param `T`
        #        crashes `JuliaLowering` with uncaught internal `KeyError`.
        r1 = _eval_jl("""
            @generated function g(x::T) where {T}
                :(let f = () -> T; (f(), x) end)
            end
            g(10)
        """)
        @test r1[1] === :err && r1[2] == "KeyError"

        # W7E-2: `Base.Experimental.@opaque` silently drops `::Int` on vararg when
        #        `argt` is also specified (`Tuple{Vararg{String}}->Any (x::Int...) -> x`).
        r2 = _eval_jl("""
            oc = Base.Experimental.@opaque Tuple{Vararg{String}}->Any (x::Int...) -> x
            oc("hello")
        """)
        @test r2 == (:ok, "(\"hello\",)")

        # W7E-3: `Base.Experimental.@opaque function (xs...) ... end` rejected by JL
        #        with `expected -> expression` (works in flisp).
        r3 = _eval_jl("""
            oc = Base.Experimental.@opaque function (xs...)
                length(xs)
            end
            oc(1, 2, 3)
        """)
        @test r3[1] === :err && occursin("expected `->` expression", r3[3])

        # W7E-4: Issue #50563 regression: splatted default on final optional positional
        #        param before vararg rejected by JL (works in flisp).
        r4 = _eval_jl("""
            function f(x = (1, 2)..., ys...)
                (x, ys)
            end
            f()
        """)
        @test r4[1] === :err && occursin("splat only allowed on final positional default arg", r4[3])

        # W7E-5: Unnamed keyword params accepted by JL, exposing bogus `#arg#` kwarg name.
        r5 = _eval_jl("""
            function f(; ::Int)
                42
            end
            f(; var"#arg#" = 1)
        """)
        @test r5 == (:ok, "42")

        # W7E-6: `Expr(parseall(SyntaxNode, ...))` corrupts parenthesized dot-operators
        #        and interpolated literal strings (`keep_parens=false`).
        @test !law_expr_vs_syntaxnode_parity("(.+) === (.+)")
        @test !law_expr_vs_syntaxnode_parity(":(.+)")
        @test !law_expr_vs_syntaxnode_parity("\"\$(\"str\")\"")

        # W7E-7: `@label` / `@goto` and labeled blocks/loops fail inside `finally`.
        r7 = _eval_jl("""
            function f()
                try
                    1
                finally
                    @goto skip
                    @label skip
                end
            end
        """)
        @test r7[1] === :err && occursin("defined multiple times", r7[3])

        # W7E-8: Valued `break` rejected in statement position (leaking `loop-exit`).
        r8 = _eval_jl("""
            function f()
                @label begin
                    break _ 42
                end
                return 1
            end
        """)
        @test r8[1] === :err && occursin("break with value not allowed for label `loop-exit`", r8[3])

        # W7E-9: `@__FUNCTION__` inside `Base.Experimental.@opaque` leaks internal
        #        captures tuple containing mutable `Core.Box`.
        r9 = _eval_jl("""
            function f()
                a = 1
                oc = Base.Experimental.@opaque (x) -> (a += x; @__FUNCTION__)
                r = oc(1)
                (typeof(r), r === oc)
            end
            f()
        """)
        @test r9 == (:ok, "(Tuple{Core.Box}, false)")

        # W7E-10: `vst1_typesig` allows reserved `ccall`/`cglobal` as struct/type names.
        r10 = _eval_jl("""
            struct ccall; x::Int; end
            fieldnames(ccall)
        """)
        @test r10 == (:ok, "(:x,)")

        # W7E-11: Duplicate struct names in `typegroup` attach dead struct's inner ctor
        #         to the overwriting struct, causing runtime `invalid struct allocation`.
        r11 = _eval_jl("""
            typegroup
                struct A
                    x::String
                    A() = new("hi")
                end
                struct A
                    y::String
                    z::String
                end
            end
            A()
        """)
        @test r11[1] === :err && occursin("invalid struct allocation", r11[3])
    end

end
