# This file is a part of Julia. License is MIT: https://julialang.org/license

# Z3 SMT-LIB2 subprocess backend (one persistent session per verified function).

function _find_z3()
    env_p = get(ENV, "JULIA_Z3_PATH", "")
    if !isempty(env_p) && isfile(env_p)
        return env_p
    end
    w = Sys.which("z3")
    w !== nothing && return w
    for candidate in ("/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3")
        isfile(candidate) && return candidate
    end
    error("Z3 SMT solver not found; install `z3` or set `ENV[\"JULIA_Z3_PATH\"]`")
end

mutable struct Z3Session
    proc::Base.Process
    closed::Bool
end

const _Z3_PRELUDE = """
(set-option :produce-models true)
(define-fun wrap64  ((x Int)) Int (- (mod (+ x 9223372036854775808) 18446744073709551616) 9223372036854775808))
(define-fun wrap32  ((x Int)) Int (- (mod (+ x 2147483648) 4294967296) 2147483648))
(define-fun wrap16  ((x Int)) Int (- (mod (+ x 32768) 65536) 32768))
(define-fun wrap8   ((x Int)) Int (- (mod (+ x 128) 256) 128))
(define-fun uwrap64 ((x Int)) Int (mod x 18446744073709551616))
(define-fun uwrap32 ((x Int)) Int (mod x 4294967296))
(define-fun uwrap16 ((x Int)) Int (mod x 65536))
(define-fun uwrap8  ((x Int)) Int (mod x 256))
(define-fun u64 ((x Int)) Int (ite (>= x 0) x (+ x 18446744073709551616)))
(define-fun u32 ((x Int)) Int (ite (>= x 0) x (+ x 4294967296)))
(define-fun u16 ((x Int)) Int (ite (>= x 0) x (+ x 65536)))
(define-fun u8  ((x Int)) Int (ite (>= x 0) x (+ x 256)))
(define-fun s64 ((x Int)) Int (ite (< x 9223372036854775808) x (- x 18446744073709551616)))
(define-fun s32 ((x Int)) Int (ite (< x 2147483648) x (- x 4294967296)))
(define-fun s16 ((x Int)) Int (ite (< x 32768) x (- x 65536)))
(define-fun s8  ((x Int)) Int (ite (< x 128) x (- x 256)))
(define-fun sdiv_t ((a Int) (b Int)) Int (ite (>= a 0) (ite (>= b 0) (div a b) (- (div a (- b)))) (ite (>= b 0) (- (div (- a) b)) (div (- a) (- b)))))
(declare-fun mem_len (Int) Int)
(declare-fun mem_ptr (Int) Int)
(declare-fun mem_fresh (Int) Bool)
(declare-fun bvand_u (Int Int) Int)
(declare-fun bvor_u (Int Int) Int)
(declare-fun bvxor_u (Int Int) Int)
(declare-fun bvshl_u_64 (Int Int) Int)
(declare-fun bvshl_u_32 (Int Int) Int)
(declare-fun bvshl_u_16 (Int Int) Int)
(declare-fun bvshl_u_8  (Int Int) Int)
(declare-fun bvlshr_u_64 (Int Int) Int)
(declare-fun bvlshr_u_32 (Int Int) Int)
(declare-fun bvlshr_u_16 (Int Int) Int)
(declare-fun bvlshr_u_8  (Int Int) Int)
(declare-fun bvashr_u_64 (Int Int) Int)
(declare-fun bvashr_u_32 (Int Int) Int)
(declare-fun bvashr_u_16 (Int Int) Int)
(declare-fun bvashr_u_8  (Int Int) Int)
"""

function Z3Session(z3_path::String, timeout_ms::Int)
    proc = open(`$z3_path -smt2 -in`, "r+")
    s = Z3Session(proc, false)
    write(s.proc, _Z3_PRELUDE)
    z3_send!(s, "(set-option :timeout $timeout_ms)")
    return s
end

function z3_send!(s::Z3Session, cmd::AbstractString)
    write(s.proc, cmd)
    write(s.proc, '\n')
    return nothing
end

function Base.close(s::Z3Session)
    s.closed && return nothing
    s.closed = true
    try
        write(s.proc, "(exit)\n")
        flush(s.proc)
    catch
    end
    try
        close(s.proc)
    catch
    end
    return nothing
end

function _z3_read_sexp(io::IO)
    buf = IOBuffer()
    depth = 0
    started = false
    while !eof(io)
        line = readline(io)
        sline = strip(line)
        isempty(sline) && !started && continue
        if !started && !startswith(sline, "(")
            return sline
        end
        started = true
        write(buf, line)
        write(buf, ' ')
        for c in line
            if c == '('
                depth += 1
            elseif c == ')'
                depth -= 1
            end
        end
        depth <= 0 && break
    end
    return strip(String(take!(buf)))
end

function _parse_z3_int(tok::AbstractString)
    s = strip(tok)
    if startswith(s, "(- ") && endswith(s, ")")
        inner = strip(s[4:end-1])
        v = tryparse(Int128, inner)
        v !== nothing && return -v
    end
    v = tryparse(Int128, s)
    return v !== nothing ? v : s
end

function _z3_parse_get_value(sexp::AbstractString)
    out = Vector{Tuple{String, String}}()
    s = strip(sexp)
    (startswith(s, "(") && endswith(s, ")")) || return out
    inner = strip(s[2:end-1])
    i = firstindex(inner)
    last_i = lastindex(inner)
    while i <= last_i
        while i <= last_i && isspace(inner[i])
            i = nextind(inner, i)
        end
        i > last_i && break
        inner[i] != '(' && break
        depth = 0
        start_p = i
        while i <= last_i
            c = inner[i]
            if c == '('
                depth += 1
            elseif c == ')'
                depth -= 1
                if depth == 0
                    pair_str = strip(inner[nextind(inner, start_p):prevind(inner, i)])
                    pi = firstindex(pair_str)
                    if pair_str[pi] == '('
                        pd = 0
                        while pi <= lastindex(pair_str)
                            if pair_str[pi] == '('
                                pd += 1
                            elseif pair_str[pi] == ')'
                                pd -= 1
                                pd == 0 && break
                            end
                            pi = nextind(pair_str, pi)
                        end
                        expr_part = strip(pair_str[1:pi])
                        val_part = strip(pair_str[nextind(pair_str, pi):end])
                    else
                        sp = findfirst(isspace, pair_str)
                        if sp !== nothing
                            expr_part = strip(pair_str[1:prevind(pair_str, sp)])
                            val_part = strip(pair_str[nextind(pair_str, sp):end])
                        else
                            expr_part = pair_str
                            val_part = ""
                        end
                    end
                    push!(out, (expr_part, val_part))
                    i = nextind(inner, i)
                    break
                end
            end
            i = nextind(inner, i)
        end
    end
    return out
end

function z3_check_sat!(s::Z3Session, query::AbstractString;
                       model_exprs::Vector{Tuple{String, String, Int}}=Tuple{String, String, Int}[])
    z3_send!(s, "(push 1)")
    z3_send!(s, "(assert $query)")
    z3_send!(s, "(check-sat)")
    flush(s.proc)
    res_line = _z3_read_sexp(s.proc)
    if startswith(res_line, "(error")
        z3_send!(s, "(pop 1)")
        error("Z3 error on query: $res_line")
    end
    status = res_line == "unsat" ? :unsat :
             res_line == "sat"   ? :sat : :unknown
    model = Dict{String, Any}()
    if status === :sat && !isempty(model_exprs)
        expr_list = join((e[2] for e in model_exprs), " ")
        z3_send!(s, "(get-value ($expr_list))")
        flush(s.proc)
        val_sexp = _z3_read_sexp(s.proc)
        if !startswith(val_sexp, "(error")
            pairs = _z3_parse_get_value(val_sexp)
            for (idx, (_, raw_val)) in enumerate(pairs)
                idx > length(model_exprs) && break
                lbl, _, bits = model_exprs[idx]
                model[lbl] = bits > 0 ? _parse_z3_int(raw_val) : raw_val
            end
        end
    end
    z3_send!(s, "(pop 1)")
    return status, model
end
