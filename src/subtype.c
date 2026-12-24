// This file is a part of Julia. License is MIT: https://julialang.org/license

/*
  subtyping predicate

  Uses the algorithm described in section 4.2.2 of https://github.com/JeffBezanson/phdthesis/
  This code adds the following features to the core algorithm:

  - Type variables can be restricted to range over only concrete types.
    This is done by returning false if such a variable's lower bound is not concrete.
  - Diagonal rule: a type variable is concrete if it occurs more than once in
    covariant position, and never in invariant position. This sounds like a syntactic
    property, but actually isn't since it depends on which occurrences of a type
    variable the algorithm actually uses.
  - Unconstrained type vars (Bottom<:T<:Any) can match non-type values.
  - Vararg types have an int-valued length parameter N (in `Vararg{T,N}`).
  - Type{T}<:S if isa(T,S). Existing code assumes this, but it's not strictly
    correct since a type can equal `T` without having the same representation.
  - Free type variables are tolerated. This can hopefully be removed after a
    deprecation period.
*/
#include <stdlib.h>
#include <string.h>
#ifdef _OS_WINDOWS_
#include <malloc.h>
#endif
#include "julia.h"
#include "julia_internal.h"
#include "julia_assert.h"

#ifdef __cplusplus
extern "C" {
#endif

// stack of bits to keep track of which combination of Union components we are
// looking at (0 for Union.a, 1 for Union.b). forall_exists_subtype and
// exists_subtype loop over all combinations by updating a binary count in
// this structure.
// Union type decision points are discovered while the algorithm works.
// If a new Union decision is encountered, the `more` flag is set to tell
// the forall/exists loop to grow the stack.

typedef struct jl_bits_stack_t {
    uint32_t data[16];
    struct jl_bits_stack_t *next;
} jl_bits_stack_t;

typedef struct {
    int16_t depth;
    int16_t more;
    int16_t used;
    jl_bits_stack_t stack;
} jl_unionstate_t;

typedef struct {
    int16_t depth;
    int16_t more;
    int16_t used;
    uint8_t *stack;
} jl_saved_unionstate_t;

// How certain a lower-bound contribution to an existential variable is, for
// the purposes of the `envout` it computes (#61323). Context transitions only
// ever lower the channel (see `jl_stenv_t.bound_channel`); per-variable, the
// strongest contribution wins (see `jl_varbinding_t.lb_certainty`).
typedef enum {
    BOUND_NONE  = 0, // no (non-Bottom) lower-bound contribution yet
    BOUND_PROXY = 1, // derives from another variable's declared bounds: a
                     // `==`-equal rep of the query need not bind this var at all
    BOUND_EQ    = 2, // derives from a query value reached through an `==`
                     // equality wrapper (`Type{A}`): every `==`-equal rep of the
                     // query also binds this var, but only to an `==`-equal value
    BOUND_EGAL  = 3, // derives from an egality-pinned position (`TypeEgal`/type
                     // tag): the value is `===`-certain
} jl_bound_certainty_t;

// Linked list storing the type variable environment. A new jl_varbinding_t
// is pushed for each UnionAll type we encounter. `lb` and `ub` are updated
// during the computation.
// Most of the complexity is due to the "diagonal rule", requiring us to
// identify which type vars range over only concrete types.
typedef struct jl_varbinding_t {
    jl_tvar_t *var; // store NULL to "delete" this from env (temporarily)
    jl_value_t *JL_NONNULL lb;
    jl_value_t *JL_NONNULL ub;
    int8_t existential; // whether this variable should be treated as existential
    int8_t occurs;      // occurs in any position
    int8_t occurs_inv;  // occurs in invariant position
    int8_t pinned;      // an invariant occurrence matched a term free of existential vars
    int8_t occurs_cov;  // # of occurrences in covariant position within the
                        // current consistency-check scope (reset on entry to
                        // `subtype_ccheck` / `intersect_aside`, restored on
                        // exit). Saturates at 2. Covariant occurrences inside
                        // nested Tuple{} accumulate into this counter as long
                        // as no consistency check is entered.
    int8_t cov_diag;    // max value `occurs_cov` reached in any (already-closed)
                        // consistency-check scope. The diagonal-rule test is
                        // `max(occurs_cov, cov_diag) > 1`, so a variable is
                        // diagonal iff it occurred >= 2 times in some single
                        // scope (the outer scope or any consistency check),
                        // rather than summed across consistency checks.
    int8_t concrete;    // 1 if another variable has a constraint forcing this one to be concrete
    int8_t min_length;  // for the length of a tail: the least one possible (up to MAX_SPELLED_TAIL)
    int from;           // for the length of a tail: another branch looks at the lengths below this
    // constraintkind: in covariant position, we try three different ways to compute var ∩ type:
    // let ub = var.ub ∩ type
    // 0 - var.ub <: type ? var : ub
    // 1 - var.ub = ub; return var
    // 2 - var.lb = lb; return ub
    int8_t constraintkind;
    int8_t constraint_used; // `constraintkind` decided how this variable was intersected
    int8_t intvalued; // intvalued: must be integer-valued; i.e. occurs as N in Vararg{_,N}
    int8_t limited;
    int8_t widened_to_kind;   // Type{X} was widened to a union of kinds
    int8_t lb_certainty; // strongest channel (jl_bound_certainty_t) through which a
                         // lower-bound contribution arrived; a type-valued binding
                         // below BOUND_EGAL is only known up to `==` (#61323) and is
                         // wrapped as an uncertainty marker in `envout`, with the
                         // marker `constrained` (defined for every `==`-equal query
                         // rep) iff the channel is at least BOUND_EQ
    int8_t lb_required;  // a lower-bound contribution came from a covariant tuple
                         // element that is present in every concrete member of
                         // the current left-side branch
    int8_t lb_spell;     // spelling authority (`jl_stenv_t.spell_channel`) of the
                         // contribution that supplied the current `lb` OBJECT.
                         // Among `==`-equal spellings the runtime binding takes
                         // whichever object won the join, so a spelling recorded
                         // through an equality wrapper (a bare argument value,
                         // `==`-authoritative only) must not displace a canonical
                         // type-tag-derived spelling: that keeps the binding agreed
                         // between by-type queries and the runtime MethodInstances
                         // they cover (#61323)
    int8_t tainted_inner; // 1 if this var's bounds reference a TypeVar from a vb that
                          // was pushed at depth0 *strictly greater* than this var's
                          // depth0 and has since been popped. Such "inner" tvars
                          // would not be substituted by going to a more concrete LHS
                          // (they live inside Type{...}/etc value positions), so the
                          // binding is leaky regardless of what `constrained` says.
    int8_t body_occurs_inv; // cached `var_occurs_invariant(u->body, u->var)` — the
                            // static "occurs invariantly" check used by the diagonal
                            // rule (since #34272). Unlike the dynamic `occurs_inv`
                            // counter, this is a pure structural property of the
                            // UnionAll body and does not change during traversal.
                            // -1 until computed from `ua` (see `vb_body_occurs_inv`).
    int16_t depth0;         // # of invariant constructors nested around the UnionAll type for this var
    // array of typevars that our bounds depend on, whose UnionAlls need to be
    // moved outside ours.
    jl_array_t *innervars;
    jl_array_t *lengths;    // only of the outermost variable: names of lengths (see `named_length`)
    int aside;              // # of nested bound checks that the UnionAll was opened in
    jl_unionall_t *ua;      // the UnionAll that binds this variable
    struct jl_varbinding_t *prev;
} jl_varbinding_t;

typedef struct jl_ivarbinding_t {
    jl_tvar_t **var;
    jl_value_t **lb;
    jl_value_t **ub;
    // NULL if var/lb/ub point to stack slots.  Otherwise, this is the GC object
    // through they are rooted, and we need a write barrier when writing to
    // them.
    jl_value_t *owner;
    jl_varbinding_t *root;
    struct jl_ivarbinding_t *next;
} jl_ivarbinding_t;

static void set_ivar_slot(jl_ivarbinding_t *b, void *slot, jl_value_t *val) JL_NOTSAFEPOINT
{
    if (b->owner)
        jl_gc_wb(b->owner, slot, val);
    *(jl_value_t**)slot = val;
}

// subtype algorithm state
typedef struct JL_GC_TRACKED_TYPE jl_stenv_t {
    // N.B.: varbindings are created on the stack and rooted there
    jl_varbinding_t *vars;    // type variable environment
    jl_unionstate_t Lunions;  // union state for unions on the left of A <: B
    jl_unionstate_t Runions;  // union state for unions on the right
    // N.B.: envout is gc-rooted
    jl_value_t **envout;      // for passing caller the computed bounds of right-side variables
    int envsz;                // length of envout
    int envidx;               // current index in envout
    int invdepth;             // current number of invariant constructors we're nested in
    int bound_channel;        // certainty (jl_bound_certainty_t) of lower-bound
                              // contributions recorded in the current context;
                              // starts at BOUND_EGAL and is only ever lowered:
                              // to BOUND_EQ inside an x-side equality wrapper
                              // (`Type{A}` matched by `==`), to BOUND_PROXY inside
                              // a bounds-consistency check on a typevar-containing
                              // x-term (whose bindings derive from another var's
                              // declared bounds rather than from a query value)
    int value_descent;        // true inside a bounds-consistency check on a closed
                              // x-term: the x-term is then a concrete type OBJECT
                              // (a candidate variable bound), so structural descent
                              // into it preserves the identity certainty carried by
                              // `bound_channel` and the covariant equality-wrapper
                              // demotion (which encodes that an argument-slot
                              // *spelling* only pins the runtime value up to `==`)
                              // does not apply
    int spell_channel;        // authority (jl_bound_certainty_t) of the *spelling*
                              // a lower-bound contribution carries in the current
                              // context. Mirrors `bound_channel`, but is also
                              // lowered to BOUND_EQ when descending from an
                              // egality-pinned value into an equality wrapper
                              // (`TypeEgal{A} <: Type{B}`): the value `A` is
                              // egal-known, yet `Type{B}` constrains `B` only up
                              // to `==`, so `A`'s spelling must not displace a
                              // canonical (type-tag-derived) spelling of the same
                              // binding (see `jl_varbinding_t.lb_spell`)
    int intersection;         // true iff subtype is being called from intersection
    int nested;               // true inside a comparison of variable bounds or invariant parameters
    int for_all;              // true if the answer has to hold for every value of the variables
    int triangular;           // when intersecting Ref{X} with Ref{<:Y}
    int ignore_lb_required;   // true while checking a variable's declared bound
    int closed_inputs;        // true iff the top-level inputs have no free typevars, so a
                              // UnionAll var can only alias one already in `vars`;
                              // -1 until computed from `inputs` (see `may_capture_free_var`)
    jl_value_t *inputs[2];    // the top-level inputs (rooted by the caller)
    jl_typeenv_t *intersecting; // (var, type) pairs whose bound intersection is in progress
    // Nesting depth of Vararg element intersections, where disjoint types admit empty tuples.
    // Each intersect_all starts a new scope.
    int vararg_elements;
    int state_more;           // deepest untried union choice whose arm changed `vars`
    int basedepth;            // `invdepth` where the current intersection started
    jl_array_t *marks;        // pairs of a variable and `jl_true` if it is closed and an earlier part of the
                              // result mentions it, or `jl_false` if it is used where no input uses it
    jl_array_t *stale;        // variables closed during an earlier pass of one that is being repeated
    int aside;                // # of nested bound checks (`intersect_aside`) at the current position
} jl_stenv_t;

// state manipulation utilities

// look up a type variable in an environment
static int array_ptr_contains(jl_array_t *a, jl_value_t *v) JL_NOTSAFEPOINT
{
    for (size_t i = 0; i < jl_array_nrows(a); i++) {
        if (jl_array_ptr_ref(a, i) == v)
            return 1;
    }
    return 0;
}

// The names of the lengths that are more or less than that of a variable: each name is followed by that variable
// and by how many more it is.
static jl_array_t **length_names(jl_stenv_t *e) JL_NOTSAFEPOINT
{
    jl_varbinding_t *v = e->vars;
    while (v != NULL && v->prev != NULL)
        v = v->prev;
    return v == NULL ? NULL : &v->lengths;
}

// The variable that `n` is a name for a length of, which is `*plus` more, or `n` itself.
static jl_value_t *named_length(jl_value_t *n, ssize_t *plus, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    jl_array_t **names = length_names(e);
    *plus = 0;
    for (size_t i = 0; names != NULL && *names != NULL && i < jl_array_nrows(*names); i += 3) {
        if (jl_array_ptr_ref(*names, i) == n) {
            *plus = jl_unbox_long(jl_array_ptr_ref(*names, i + 2));
            return jl_array_ptr_ref(*names, i + 1);
        }
    }
    return n;
}

static int binding_has_innervar(jl_varbinding_t *b, jl_tvar_t *v) JL_NOTSAFEPOINT
{
    return b->innervars != NULL && array_ptr_contains(b->innervars, (jl_value_t*)v);
}

// `innervars` arrays are replaced, never changed in place
static jl_array_t *innervars_resized(jl_array_t *old, size_t n) JL_CANSAFEPOINT
{
    jl_array_t *a = jl_alloc_array_1d(jl_array_any_type, n);
    size_t len = old == NULL ? 0 : jl_array_nrows(old);
    for (size_t i = 0; i < n && i < len; i++)
        jl_array_ptr_set(a, i, jl_array_ptr_ref(old, i));
    return a;
}

static void append_innervar(jl_varbinding_t *b, jl_value_t *v) JL_CANSAFEPOINT
{
    size_t len = b->innervars == NULL ? 0 : jl_array_nrows(b->innervars);
    JL_GC_PUSH1(&v);
    jl_array_t *a = innervars_resized(b->innervars, len + 1);
    jl_array_ptr_set(a, len, v);
    b->innervars = a;
    JL_GC_POP();
}

static void push_innervar(jl_varbinding_t *b, jl_value_t *v) JL_CANSAFEPOINT
{
    assert(jl_is_typevar(v));
    if (binding_has_innervar(b, (jl_tvar_t*)v))
        return;
    append_innervar(b, v);
}

#ifndef __clang_gcanalyzer__
static jl_varbinding_t *lookup_binding(jl_stenv_t *e, jl_tvar_t *v, int *innervar) JL_GLOBALLY_ROOTED JL_NOTSAFEPOINT
{
    jl_varbinding_t *b = e->vars;
    while (b != NULL) {
        if (b->var == v) {
            if (innervar)
                *innervar = 0;
            return b;
        }
        b = b->prev;
    }
    if (innervar) {
        b = e->vars;
        while (b != NULL) {
            if (binding_has_innervar(b, v)) {
                *innervar = 1;
                return NULL;
            }
            b = b->prev;
        }
        ssize_t plus;
        *innervar = named_length((jl_value_t*)v, &plus, e) != (jl_value_t*)v;
    }
    return NULL;
}
#else
extern jl_varbinding_t *lookup_binding(jl_stenv_t *e, jl_tvar_t *v, int *innervar) JL_GLOBALLY_ROOTED JL_NOTSAFEPOINT;
#endif
jl_varbinding_t *lookup_binding(jl_stenv_t *e, jl_tvar_t *v, int *innervar) JL_GLOBALLY_ROOTED JL_NOTSAFEPOINT;

static jl_varbinding_t *lookup(jl_stenv_t *e, jl_tvar_t *v) JL_GLOBALLY_ROOTED JL_NOTSAFEPOINT
{
    return lookup_binding(e, v, NULL);
}

// union-stack tools

static int statestack_get(jl_unionstate_t *st, int i) JL_NOTSAFEPOINT
{
    assert(i >= 0 && i < 32767); // limited by the depth bit.
    // get the `i`th bit in an array of 32-bit words
    jl_bits_stack_t *stack = &st->stack;
    while (i >= sizeof(stack->data) * 8) {
        // We should have set this bit.
        assert(stack->next);
        stack = stack->next;
        i -= sizeof(stack->data) * 8;
    }
    return (stack->data[i>>5] & (1u<<(i&31))) != 0;
}

static void statestack_set(jl_unionstate_t *st, int i, int val) JL_NOTSAFEPOINT
{
    assert(i >= 0 && i < 32767); // limited by the depth bit.
    jl_bits_stack_t *stack = &st->stack;
    while (i >= sizeof(stack->data) * 8) {
        if (__unlikely(stack->next == NULL)) {
            stack->next = (jl_bits_stack_t *)malloc(sizeof(jl_bits_stack_t));
            stack->next->next = NULL;
        }
        stack = stack->next;
        i -= sizeof(stack->data) * 8;
    }
    if (val)
        stack->data[i>>5] |= (1u<<(i&31));
    else
        stack->data[i>>5] &= ~(1u<<(i&31));
}

#define has_next_union_state(e, R) ((((R) ? &(e)->Runions : &(e)->Lunions)->more) != 0)

static int next_union_state(jl_stenv_t *e, int8_t R) JL_NOTSAFEPOINT
{
    jl_unionstate_t *state = R ? &e->Runions : &e->Lunions;
    if (state->more == 0)
        return 0;
    // reset `used` and let `pick_union_decision` clean the stack.
    state->used = state->more;
    statestack_set(state, state->used - 1, 1);
    return 1;
}

static int pick_union_decision(jl_stenv_t *e, int8_t R) JL_NOTSAFEPOINT
{
    jl_unionstate_t *state = R ? &e->Runions : &e->Lunions;
    if (state->depth >= state->used) {
        statestack_set(state, state->used, 0);
        state->used++;
    }
    int ui = statestack_get(state, state->depth);
    state->depth++;
    if (ui == 0)
        state->more = state->depth; // memorize that this was the deepest available choice
    return ui;
}

static jl_value_t *pick_union_element(jl_value_t *u JL_PROPAGATES_ROOT, jl_stenv_t *e, int8_t R) JL_NOTSAFEPOINT
{
    do {
        if (pick_union_decision(e, R))
            u = ((jl_uniontype_t*)u)->b;
        else
            u = ((jl_uniontype_t*)u)->a;
    } while (jl_is_uniontype(u));
    return u;
}

#define push_unionstate(saved, src)                                  \
    do {                                                             \
        (saved)->depth = (src)->depth;                               \
        (saved)->more = (src)->more;                                 \
        (saved)->used = (src)->used;                                 \
        jl_bits_stack_t *srcstack = &(src)->stack;                   \
        int pushbits = ((saved)->used+7)/8;                          \
        (saved)->stack = (uint8_t *)alloca(pushbits);                \
        for (int n = 0; n < pushbits; n += sizeof(srcstack->data)) { \
            assert(srcstack != NULL);                                \
            int rest = pushbits - n;                                 \
            if (rest > sizeof(srcstack->data))                       \
                rest = sizeof(srcstack->data);                       \
            memcpy(&(saved)->stack[n], &srcstack->data, rest);       \
            srcstack = srcstack->next;                               \
        }                                                            \
    } while (0);

#define pop_unionstate(dst, saved)                                  \
    do {                                                            \
        (dst)->depth = (saved)->depth;                              \
        (dst)->more = (saved)->more;                                \
        (dst)->used = (saved)->used;                                \
        jl_bits_stack_t *dststack = &(dst)->stack;                  \
        int popbits = ((saved)->used+7)/8;                          \
        for (int n = 0; n < popbits; n += sizeof(dststack->data)) { \
            assert(dststack != NULL);                               \
            int rest = popbits - n;                                 \
            if (rest > sizeof(dststack->data))                      \
                rest = sizeof(dststack->data);                      \
            memcpy(&dststack->data, &(saved)->stack[n], rest);      \
            dststack = dststack->next;                              \
        }                                                           \
    } while (0);

// how many copies of an element of a tail, besides the rest, are spelled out at most because of what other tails show about its length
#define MAX_SPELLED_TAIL 32

static int current_env_length(jl_stenv_t *e)
{
    jl_varbinding_t *v = e->vars;
    int len = 0;
    while (v) {
        len++;
        v = v->prev;
    }
    return len;
}

// The state of a variable that `save_env` keeps besides its bounds.
typedef struct {
    int8_t occurs;
    int8_t occurs_inv;
    int8_t occurs_cov;
    int8_t cov_diag;
    int8_t min_length;
    int8_t lb_certainty;
    int8_t lb_required;
    int8_t lb_spell;
    int8_t pinned;
    int8_t concrete; // `restore_env` does not reset this
    int from;
} jl_savedvar_t;

// Combined covariance count used for diagonal-rule decisions: the max of the
// counter for the current consistency-check scope and the largest count
// observed in any already-closed scope. A variable is diagonal iff
// `cov_count(vb) > 1`.
static inline int8_t cov_count(const jl_varbinding_t *vb) JL_NOTSAFEPOINT
{
    return vb->occurs_cov > vb->cov_diag ? vb->occurs_cov : vb->cov_diag;
}

typedef struct {
    jl_savedvar_t *vars;
    int rdepth;
    jl_savedvar_t _space[8];
    jl_gcframe_t gcframe;
    jl_value_t *roots[24]; // == 8 * 3 (lb, ub, innervars)
} jl_savedenv_t;

// Position of a subtype/intersect call within a type's structure. Determines
// whether (and how) a typevar occurrence at this position counts toward the
// diagonal rule (see record_var_occurrence).
typedef enum {
    PARAM_NONE      = 0,  // not inside a covariant/invariant context (top-level
                          // entry, UnionAll body before any constructor, or
                          // bound consistency recheck) — no occurrence recorded
    PARAM_COVARIANT = 1,  // inside a covariant parameter (Tuple/Vararg element)
    PARAM_INVARIANT = 2,  // inside an invariant parameter (most DataType
                          // parameters, Vararg length)
} jl_param_pos_t;

// When sv is non-NULL, we're writing into a heap svec that needs a barrier.
static void set_env_root(jl_svec_t *sv, jl_value_t **slot, jl_value_t *val) JL_NOTSAFEPOINT
{
    if (sv)
        jl_gc_wb(sv, slot, val);
    *slot = val;
}

static void re_save_env(jl_stenv_t *e, jl_savedenv_t *se, int root)
{
    jl_value_t **roots = NULL;
    jl_svec_t *sv = NULL;
    int nroots = 0;
    if (root) {
        if (se->gcframe.nroots == JL_GC_ENCODE_PUSHARGS(1)) {
            sv = (jl_svec_t*)se->roots[0];
            assert(jl_is_svec(sv));
            roots = jl_svec_data(sv);
            nroots = jl_svec_len(sv);
        }
        else {
            roots = se->roots;
            nroots = JL_GC_DECODE_NROOTS(se->gcframe.nroots);
        }
    }
    jl_varbinding_t *v = e->vars;
    jl_savedvar_t *s = se->vars;
    int i = 0;
    while (v != NULL) {
        if (root) {
            set_env_root(sv, &roots[i++], v->lb);
            set_env_root(sv, &roots[i++], v->ub);
            set_env_root(sv, &roots[i++], (jl_value_t*)v->innervars);
        }
        s->occurs = v->occurs;
        s->occurs_inv = v->occurs_inv;
        s->occurs_cov = v->occurs_cov;
        s->cov_diag = v->cov_diag;
        s->min_length = v->min_length;
        s->from = v->from;
        s->lb_certainty = v->lb_certainty;
        s->lb_required = v->lb_required;
        s->lb_spell = v->lb_spell;
        s->pinned = v->pinned;
        s->concrete = v->concrete;
        v = v->prev;
        s++;
    }
    assert(i == nroots); (void)nroots;
    se->rdepth = e->Runions.depth;
}

static void alloc_env(jl_stenv_t *e, jl_savedenv_t *se, int root) JL_CANSAFEPOINT
{
    jl_task_t *ct = jl_current_task;
    int len = current_env_length(e);
    se->gcframe.nroots = 0;
    se->gcframe.prev = NULL;
    se->roots[0] = NULL;
    if (len > 8) {
        if (root) {
            se->gcframe.nroots = JL_GC_ENCODE_PUSHARGS(1);
            se->gcframe.prev = ct->gcstack;
            ct->gcstack = &se->gcframe;
            jl_svec_t *sv = jl_alloc_svec(len * 3);
            se->roots[0] = (jl_value_t*)sv;
        }
    }
    else {
        if (root && len) {
            for (int i = 0; i < len * 3; i++)
                se->roots[i] = NULL;
            se->gcframe.nroots = JL_GC_ENCODE_PUSHARGS(len * 3);
            se->gcframe.prev = ct->gcstack;
            ct->gcstack = &se->gcframe;
        }
    }
    se->vars = (len > 8 ? (jl_savedvar_t*)malloc_s(len * sizeof(jl_savedvar_t)) : se->_space);
#ifdef __clang_gcanalyzer__
    memset(se->vars, 0, len * sizeof(jl_savedvar_t));
#endif
}

static void save_env(jl_stenv_t *e, jl_savedenv_t *se, int root) JL_CANSAFEPOINT
{
    alloc_env(e, se, root);
    re_save_env(e, se, root);
}

static void free_env(jl_savedenv_t *se) JL_NOTSAFEPOINT
{
    if (se->gcframe.nroots) {
        assert(jl_current_task->gcstack == &se->gcframe);
#ifndef __clang_gcanalyzer__
        // `alloc_env` pushes this frame by hand rather than with JL_GC_PUSH*,
        // and the GC analyzer models only the macros, so it never sees that
        // push. Hide the matching pop from it as well.
        JL_GC_POP();
#endif
    }
    if (se->vars != se->_space)
        free(se->vars);
    se->vars = NULL;
    se->gcframe.nroots = 0;
}

static void free_stenv(jl_stenv_t *e) JL_NOTSAFEPOINT
{
    for (int R = 0; R < 2; R++) {
        jl_bits_stack_t *temp = R ? e->Runions.stack.next : e->Lunions.stack.next;
        while (temp != NULL) {
            jl_bits_stack_t *next = temp->next;
            free(temp);
            temp = next;
        }
    }
}

static void restore_env(jl_stenv_t *e, jl_savedenv_t *se, int root) JL_NOTSAFEPOINT
{
    jl_value_t *JL_NONNULL *roots = NULL;
    int nroots = 0;
    if (root) {
        if (se->gcframe.nroots == JL_GC_ENCODE_PUSHARGS(1)) {
            jl_svec_t *sv = (jl_svec_t*)se->roots[0];
            assert(jl_is_svec(sv));
            roots = jl_svec_data(sv);
            nroots = jl_svec_len(sv);
        }
        else {
            roots = se->roots;
            nroots = JL_GC_DECODE_NROOTS(se->gcframe.nroots);
        }
    }
    jl_varbinding_t *v = e->vars;
    jl_savedvar_t *s = se->vars;
    int i = 0;
    while (v != NULL) {
        if (root) {
            v->lb = roots[i++];
            v->ub = roots[i++];
            v->innervars = (jl_array_t*)roots[i++];
            v->min_length = s->min_length;
            v->from = s->from;
        }
        v->occurs = s->occurs;
        v->occurs_inv = s->occurs_inv;
        v->occurs_cov = s->occurs_cov;
        v->cov_diag = s->cov_diag;
        v->lb_certainty = s->lb_certainty;
        v->lb_required = s->lb_required;
        v->lb_spell = s->lb_spell;
        v->pinned = s->pinned;
        v = v->prev;
        s++;
    }
    assert(i == nroots); (void)nroots;
    e->Runions.depth = se->rdepth;
    if (e->envout && e->envidx < e->envsz)
        memset(&e->envout[e->envidx], 0, (e->envsz - e->envidx)*sizeof(void*));
}

// type utilities

// Return true if `T == Union{}`
static int is_bottom_bound(jl_value_t *T) JL_NOTSAFEPOINT
{
    while (1) {
        if (jl_is_typevar(T)) {
            T = ((jl_tvar_t*)T)->ub;
        }
        else if (jl_is_uniontype(T)) {
            if (!is_bottom_bound(((jl_uniontype_t*)T)->a))
                return 0;
            T = ((jl_uniontype_t*)T)->b;
        }
        else {
            return T == jl_bottom_type;
        }
    }
}

// Return true if `t == TypeofBottom`
static int is_typeofbottom_typealias(jl_value_t *t) JL_NOTSAFEPOINT
{
    if (t == NULL)
        return 0;
    if (jl_typeofbottom_type == NULL)
        return 0;
    if (t == (jl_value_t*)jl_typeofbottom_type)
        return 1;
    return jl_is_typeeq(t) && is_bottom_bound(jl_typeeq_T(t));
}

static jl_value_t *normalize_typeofbottom_typealias(jl_value_t *t) JL_NOTSAFEPOINT
{
    return is_typeofbottom_typealias(t) ? (jl_value_t*)jl_typeofbottom_type : t;
}

// quickly test that two types are identical (egal, `===`)
static int obviously_egal(jl_value_t *a, jl_value_t *b) JL_NOTSAFEPOINT
{
    if (a == b) return 1;
    // NB: do NOT normalize the `Type{Union{}}`/`TypeofBottom` typealias here.
    // Those two are `==` but not `===`, so conflating them is unsound for an
    // egality test — in particular for egality-keyed `TypeEgal{...}` slots,
    // where `TypeEgal{Type{Union{}}}` and `TypeEgal{TypeofBottom}` are distinct
    // types with different subtype behavior (#61323). (`obviously_unequal`
    // keeps the normalization: under `==` the pair is equal, hence not unequal.)
    if (jl_typeof(a) != jl_typeof(b)) return 0;
    if (jl_is_datatype(a)) {
        jl_datatype_t *ad = (jl_datatype_t*)a;
        jl_datatype_t *bd = (jl_datatype_t*)b;
        if (ad->name != bd->name) return 0;
        if (ad->isconcretetype || bd->isconcretetype) return 0;
        size_t i, np = jl_nparams(ad);
        if (np != jl_nparams(bd)) return 0;
        for (i = 0; i < np; i++) {
            if (!obviously_egal(jl_tparam(ad,i), jl_tparam(bd,i)))
                return 0;
        }
        return 1;
    }
    if (jl_is_uniontype(a) || jl_is_intersecttype(a)) {
        return obviously_egal(((jl_uniontype_t*)a)->a, ((jl_uniontype_t*)b)->a) &&
            obviously_egal(((jl_uniontype_t*)a)->b, ((jl_uniontype_t*)b)->b);
    }
    if (jl_is_unionall(a)) {
        return ((jl_unionall_t*)a)->var == ((jl_unionall_t*)b)->var &&
            obviously_egal(((jl_unionall_t*)a)->body, ((jl_unionall_t*)b)->body);
    }
    if (jl_is_vararg(a)) {
        jl_vararg_t *vma = (jl_vararg_t *)a;
        jl_vararg_t *vmb = (jl_vararg_t *)b;
        return obviously_egal(jl_unwrap_vararg(vma), jl_unwrap_vararg(vmb)) &&
            ((!vma->N && !vmb->N) || (vma->N && vmb->N && obviously_egal(vma->N, vmb->N)));
    }
    if (jl_is_some_Type(a))
        return obviously_egal(jl_some_Type_T(a), jl_some_Type_T(b));
    if (jl_is_typevar(a)) return 0;
    return !jl_is_type(a) && jl_egal(a,b);
}

static int obviously_unequal(jl_value_t *a, jl_value_t *b) JL_NOTSAFEPOINT
{
    if (a == b)
        return 0;
    a = normalize_typeofbottom_typealias(a);
    b = normalize_typeofbottom_typealias(b);
    if (a == b)
        return 0;
    if (jl_is_unionall(a))
        a = jl_unwrap_unionall(a);
    if (jl_is_unionall(b))
        b = jl_unwrap_unionall(b);
    if (jl_is_datatype(a)) {
        if (b == jl_bottom_type)
            return 1;
        if (jl_is_datatype(b)) {
            jl_datatype_t *ad = (jl_datatype_t*)a;
            jl_datatype_t *bd = (jl_datatype_t*)b;
            if (ad->name != bd->name)
                return 1;
            int istuple = (ad->name == jl_tuple_typename);
            if (jl_type_equality_is_identity(a, b))
                return 1;
            size_t i, np;
            if (istuple) {
                size_t na = jl_nparams(ad), nb = jl_nparams(bd);
                if (jl_is_va_tuple(ad)) {
                    na -= 1;
                    if (jl_is_va_tuple(bd))
                        nb -= 1;
                }
                else if (jl_is_va_tuple(bd)) {
                    nb -= 1;
                }
                else if (na != nb) {
                    return 1;
                }
                np = na < nb ? na : nb;
            }
            else {
                np = jl_nparams(ad);
                if (np != jl_nparams(bd))
                    return 1;
            }
            for (i = 0; i < np; i++) {
                if (obviously_unequal(jl_tparam(ad, i), jl_tparam(bd, i)))
                    return 1;
            }
        }
    }
    else if (a == jl_bottom_type && jl_is_datatype(b)) {
        return 1;
    }
    // `Type{X}` is invariant in `X`: its instances are the types `== X`, so
    // `Type{X} == Type{Y}` only if `X == Y`. `Type{Union{}}` was normalized to
    // `TypeofBottom` above: compare that as `Type{Union{}}`.
    if (jl_is_typeeq(a) && jl_is_typeeq(b))
        return obviously_unequal(jl_typeeq_T(a), jl_typeeq_T(b));
    if (a == (jl_value_t*)jl_typeofbottom_type && jl_is_typeeq(b))
        return obviously_unequal(jl_bottom_type, jl_typeeq_T(b));
    if (jl_is_typeeq(a) && b == (jl_value_t*)jl_typeofbottom_type)
        return obviously_unequal(jl_typeeq_T(a), jl_bottom_type);
    if (jl_is_typeegal(a) && jl_is_typeegal(b))
        return obviously_unequal(jl_typeegal_T(a), jl_typeegal_T(b));
    if (jl_is_typevar(a) && jl_is_typevar(b) && obviously_unequal(((jl_tvar_t*)a)->ub, ((jl_tvar_t*)b)->ub))
        return 1;
    if (jl_is_long(a)) {
        if (jl_is_long(b) && jl_unbox_long(a) != jl_unbox_long(b))
            return 1;
    }
    else if (jl_is_long(b)) {
        return 1;
    }
    if ((jl_is_symbol(a) || jl_is_symbol(b)) && a != b)
        return 1;
    return 0;
}

JL_DLLEXPORT int jl_obviously_unequal(jl_value_t *a, jl_value_t *b)
{
    return obviously_unequal(a, b);
}

static int in_union(jl_value_t *u, jl_value_t *x) JL_NOTSAFEPOINT
{
    if (u == x) return 1;
    if (!jl_is_uniontype(u)) return 0;
    return in_union(((jl_uniontype_t*)u)->a, x) || in_union(((jl_uniontype_t*)u)->b, x);
}

static int obviously_in_union(jl_value_t *u, jl_value_t *x)
{
    jl_value_t *a = NULL, *b = NULL;
    if (jl_is_uniontype(x)) {
        a = ((jl_uniontype_t*)x)->a;
        b = ((jl_uniontype_t*)x)->b;
        JL_GC_PUSH2(&a, &b);
        int res = obviously_in_union(u, a) && obviously_in_union(u, b);
        JL_GC_POP();
        return res;
    }
    if (jl_is_uniontype(u)) {
        a = ((jl_uniontype_t*)u)->a;
        b = ((jl_uniontype_t*)u)->b;
        JL_GC_PUSH2(&a, &b);
        int res = obviously_in_union(a, x) || obviously_in_union(b, x);
        JL_GC_POP();
        return res;
    }
    return obviously_egal(u, x);
}

// the types whose instances are all themselves types: the concrete kinds plus the
// abstract kind `AnyType` (`== Type`, though not `===`)
STATIC_INLINE int is_kind_or_anytype(jl_value_t *t) JL_NOTSAFEPOINT
{
    return jl_is_kind(t) || t == (jl_value_t*)jl_anytype_type;
}

// whether instances of `d` may be type objects, i.e. `d` is `Any` or at or below `AnyType`
static int datatype_may_contain_types(jl_datatype_t *d) JL_NOTSAFEPOINT
{
    if (d == jl_any_type)
        return 1;
    while (d != jl_any_type) {
        if (d == jl_anytype_type)
            return 1;
        d = jl_typename_super(d->name);
        if (d == NULL)
            return 1; // definition in progress
    }
    return 0;
}

// the supertype of `dt` named `name`, or `Any`; NULL if a definition is in
// progress. A lazy supertype is computed, so the answer does not depend on
// which supertypes have been demanded already, unless only the type-names
// are needed (`names`)
static jl_datatype_t *super_named(jl_datatype_t *dt JL_PROPAGATES_ROOT, jl_typename_t *name, int names) JL_CANSAFEPOINT
{
    while (dt != jl_any_type && dt->name != name) {
        dt = names ? jl_typename_super(dt->name) : jl_get_super(dt);
        if (dt == NULL)
            return NULL;
    }
    return dt;
}

// A datatype in `t` must have a supertype (possibly itself) named by some
// member of `ub`. Only reject if the names rule out every such member.
static int never_below_by_name(jl_value_t *t, jl_value_t *ub) JL_CANSAFEPOINT
{
    t = jl_unwrap_unionall(t);
    while (jl_is_typevar(ub))
        ub = ((jl_tvar_t*)ub)->ub;
    ub = jl_unwrap_unionall(ub);
    if (ub == (jl_value_t*)jl_any_type)
        return 0;
    if (jl_is_uniontype(t))
        return never_below_by_name(((jl_uniontype_t*)t)->a, ub) ||
               never_below_by_name(((jl_uniontype_t*)t)->b, ub);
    if (jl_is_uniontype(ub))
        return never_below_by_name(t, ((jl_uniontype_t*)ub)->a) &&
               never_below_by_name(t, ((jl_uniontype_t*)ub)->b);
    if (!jl_is_datatype(t) || !jl_is_datatype(ub) || t == (jl_value_t*)jl_any_type)
        return 0;
    jl_datatype_t *dt = (jl_datatype_t*)t, *du = (jl_datatype_t*)ub;
    return dt->name != du->name && super_named(dt, du->name, 1) == jl_any_type;
}

// Whether the names alone rule out equality in an invariant position.
static int params_never_equal(jl_value_t *x, jl_value_t *y) JL_CANSAFEPOINT
{
    int tvx = jl_is_typevar(x), tvy = jl_is_typevar(y);
    if (tvx && tvy)
        return 0;
    if (tvx || tvy) {
        if (!jl_is_type(tvx ? y : x))
            return 0; // a typevar may stand for a value
        return tvx ? never_below_by_name(y, ((jl_tvar_t*)x)->ub) :
                     never_below_by_name(x, ((jl_tvar_t*)y)->ub);
    }
    x = jl_unwrap_unionall(x);
    y = jl_unwrap_unionall(y);
    if (!jl_is_datatype(x) || !jl_is_datatype(y) || x == (jl_value_t*)jl_any_type || y == (jl_value_t*)jl_any_type)
        return 0;
    jl_datatype_t *dx = (jl_datatype_t*)x, *dy = (jl_datatype_t*)y;
    return dx->name != dy->name && super_named(dx, dy->name, 1) == jl_any_type &&
           super_named(dy, dx->name, 1) == jl_any_type;
}

// `covariant`: `a` and `b` are compared as sets of values (not as invariant parameters),
// so a typevar admits only the values of its upper bound
static int obviously_disjoint_(jl_value_t *a, jl_value_t *b, int specificity, int covariant) JL_CANSAFEPOINT
{
    if (covariant) {
        while (jl_is_typevar(a))
            a = ((jl_tvar_t*)a)->ub;
        while (jl_is_typevar(b))
            b = ((jl_tvar_t*)b)->ub;
    }
    if (a == b || a == (jl_value_t*)jl_any_type || b == (jl_value_t*)jl_any_type)
        return 0;
    if (specificity && a == (jl_value_t*)jl_typeofbottom_type)
        return 0;
    if (jl_is_concrete_type(a) && jl_is_concrete_type(b) && jl_type_equality_is_identity(a, b))
        return 1;
    if (jl_is_unionall(a)) a = jl_unwrap_unionall(a);
    if (jl_is_unionall(b)) b = jl_unwrap_unionall(b);
    if (jl_is_uniontype(a))
        return obviously_disjoint_(((jl_uniontype_t *)a)->a, b, specificity, covariant) &&
               obviously_disjoint_(((jl_uniontype_t *)a)->b, b, specificity, covariant);
    if (jl_is_uniontype(b))
        return obviously_disjoint_(a, ((jl_uniontype_t *)b)->a, specificity, covariant) &&
               obviously_disjoint_(a, ((jl_uniontype_t *)b)->b, specificity, covariant);
    if (!specificity && (jl_is_some_Type(a) || jl_is_some_Type(b))) {
        if (jl_is_some_Type(a) && jl_is_some_Type(b)) {
            // the members are the types `==` to each parameter; a concrete type is never
            // `==` to a type it is disjoint from
            jl_value_t *ta = jl_some_Type_T(a), *tb = jl_some_Type_T(b);
            if (jl_has_free_typevars(ta) || jl_has_free_typevars(tb))
                return params_never_equal(ta, tb);
            return ((jl_is_concrete_type(ta) || jl_is_concrete_type(tb)) && obviously_disjoint_(ta, tb, 0, 0)) ||
                   params_never_equal(ta, tb);
        }
        // the members are type objects, which only a supertype of some kind can hold
        jl_value_t *d = jl_is_some_Type(a) ? b : a;
        return jl_is_datatype(d) && !datatype_may_contain_types((jl_datatype_t*)d);
    }
    if (jl_is_datatype(a) && jl_is_datatype(b)) {
        jl_datatype_t *ad = (jl_datatype_t*)a, *bd = (jl_datatype_t*)b;
        if (ad->name != bd->name) {
            // specificity only needs the names: declared subtypes take priority
            // (issue #21710)
            jl_datatype_t *temp = super_named(ad, bd->name, specificity);
            if (temp == NULL)
                return 0; // definition in progress
            if (temp == jl_any_type) {
                temp = super_named(bd, ad->name, specificity);
                if (temp == NULL)
                    return 0; // definition in progress
                if (temp == jl_any_type)
                    return 1;
                bd = temp;
            }
            else {
                ad = temp;
            }
            if (specificity)
                return 0;
        }
        int istuple = (ad->name == jl_tuple_typename);
        size_t np;
        if (istuple) {
            size_t na = jl_nparams(ad), nb = jl_nparams(bd);
            if (jl_is_va_tuple(ad)) {
                na -= 1;
                if (jl_is_va_tuple(bd))
                    nb -= 1;
            }
            else if (jl_is_va_tuple(bd)) {
                nb -= 1;
            }
            else if (!specificity && na != nb) {
                // note: some disjoint types (e.g. tuples of different lengths) can be more specific
                return 1;
            }
            np = na < nb ? na : nb;
        }
        else {
            np = jl_nparams(ad);
        }
        size_t i;
        for (i = 0; i < np; i++) {
            jl_value_t *ai = jl_tparam(ad, i);
            jl_value_t *bi = jl_tparam(bd, i);
            if (istuple && covariant) {
                while (jl_is_typevar(ai))
                    ai = ((jl_tvar_t*)ai)->ub;
                while (jl_is_typevar(bi))
                    bi = ((jl_tvar_t*)bi)->ub;
            }
            if (jl_is_typevar(ai) || jl_is_typevar(bi)) {
                // it's possible that Union{} is in this intersection
                if (!specificity && !istuple && params_never_equal(ai, bi))
                    return 1;
                continue;
            }
            if (jl_is_type(ai)) {
                if (jl_is_type(bi)) {
                    if (istuple && (ai == jl_bottom_type || bi == jl_bottom_type))
                        ; // TODO: this can return 1 if and when Tuple{Union{}} === Union{}
                    else if (obviously_disjoint_(ai, bi, specificity, istuple && covariant))
                        return 1;
                }
                else if (ai != (jl_value_t*)jl_any_type) {
                    return 1;
                }
            }
            else if (jl_is_type(bi)) {
                if (bi != (jl_value_t*)jl_any_type)
                    return 1;
            }
            else if (!jl_egal(ai, bi)) {
                return 1;
            }
        }
    }
    else if (a == jl_bottom_type || b == jl_bottom_type) {
        return 1;
    }
    return 0;
}

int obviously_disjoint(jl_value_t *a, jl_value_t *b, int specificity) JL_CANSAFEPOINT
{
    return obviously_disjoint_(a, b, specificity, !specificity);
}

// compute a least upper bound of `a` and `b`
static jl_value_t *simple_join(jl_value_t *a, jl_value_t *b) JL_CANSAFEPOINT
{
    if (a == jl_bottom_type || b == (jl_value_t*)jl_any_type || obviously_egal(a, b))
        return b;
    if (b == jl_bottom_type || a == (jl_value_t*)jl_any_type)
        return a;
    if (!(jl_is_type(a) || jl_is_typevar(a)) || !(jl_is_type(b) || jl_is_typevar(b)))
        return (jl_value_t*)jl_any_type;
    // a kind absorbs a `TypeEgal{T}` with that tag (its sole member is `T`
    // itself) and `Type{Union{}}` (`== TypeofBottom`); it does not absorb other
    // `Type{T}`s, whose members straddle several kinds (#33136)
    if (jl_is_kind(a) && jl_is_typeegal(b) && jl_typeof(jl_typeegal_T(b)) == a)
        return a;
    if (jl_is_kind(b) && jl_is_typeegal(a) && jl_typeof(jl_typeegal_T(a)) == b)
        return b;
    if (a == (jl_value_t*)jl_typeofbottom_type && jl_is_typeeq(b) && jl_typeeq_T(b) == jl_bottom_type)
        return a;
    if (b == (jl_value_t*)jl_typeofbottom_type && jl_is_typeeq(a) && jl_typeeq_T(a) == jl_bottom_type)
        return b;
    if (jl_is_typevar(a) && obviously_egal(b, ((jl_tvar_t*)a)->lb))
        return a;
    if (jl_is_typevar(b) && obviously_egal(a, ((jl_tvar_t*)b)->lb))
        return b;
    return simple_union(a, b);
}

// Compute a greatest lower bound of `a` and `b`
// For the subtype path, we need to over-estimate this by returning `b` in many cases.
// But for `merge_env`, we'd better under-estimate and return a `Union{}`
static jl_value_t *simple_meet(jl_value_t *a, jl_value_t *b, int overesi) JL_CANSAFEPOINT
{
    if (a == (jl_value_t*)jl_any_type || b == jl_bottom_type || obviously_egal(a,b))
        return b;
    if (b == (jl_value_t*)jl_any_type || a == jl_bottom_type)
        return a;
    if (overesi == 1 && (jl_is_intersecttype(a) || jl_is_intersecttype(b)))
        // one operand is already an internal `Intersect` meet node.
        // Represent the combined meet exactly by nesting.
        return jl_new_struct(jl_intersect_type, a, b);
    if (!(jl_is_type(a) || jl_is_typevar(a)) || !(jl_is_type(b) || jl_is_typevar(b)))
        return jl_bottom_type;
    // as in `simple_join`: a kind contains a `TypeEgal{T}` with that tag and
    // `Type{Union{}}` (`== TypeofBottom`), but not other `Type{T}`s (#33136)
    if (jl_is_kind(a) && jl_is_typeegal(b) && jl_typeof(jl_typeegal_T(b)) == a)
        return b;
    if (jl_is_kind(b) && jl_is_typeegal(a) && jl_typeof(jl_typeegal_T(a)) == b)
        return a;
    if (a == (jl_value_t*)jl_typeofbottom_type && jl_is_typeeq(b) && jl_typeeq_T(b) == jl_bottom_type)
        return b;
    if (b == (jl_value_t*)jl_typeofbottom_type && jl_is_typeeq(a) && jl_typeeq_T(a) == jl_bottom_type)
        return a;
    if (jl_is_typevar(a) && obviously_egal(b, ((jl_tvar_t*)a)->ub))
        return a;
    if (jl_is_typevar(b) && obviously_egal(a, ((jl_tvar_t*)b)->ub))
        return b;
    return simple_intersect(a, b, overesi);
}

// Over-approximate an internal `Intersect` meet node (see #61917) by a real
// type, so it cannot escape subtyping into a result type or static parameter.
// An `Intersect` only ever occurs as the top layer of a varbinding's `ub`
// (possibly as a spine of nested `Intersect`s, but never under another type
// constructor), so it suffices to peel that spine here. `Intersect{a, b}`
// denotes `a ∩ b`, which `simple_meet` with `overesi==2` over-approximates by a
// real supertype. `typeintersect` may over-approximate, so this is sound.
static jl_value_t *widen_intersect(jl_value_t *t) JL_CANSAFEPOINT
{
    if (t == NULL || !jl_is_intersecttype(t))
        return t;
    jl_value_t *a = NULL, *b = NULL, *res = NULL;
    JL_GC_PUSH2(&a, &b);
    a = widen_intersect(((jl_intersecttype_t*)t)->a);
    b = widen_intersect(((jl_intersecttype_t*)t)->b);
    res = simple_meet(a, b, 2);
    JL_GC_POP();
    return res;
}

// main subtyping algorithm

static int subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT;

static int local_forall_exists_subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param, int limit_slow) JL_CANSAFEPOINT;

static int is_leaf_typevar(jl_tvar_t *v) JL_NOTSAFEPOINT;

// Check whether env (variable bounds & diagonality) changed compared to saved env.
static int vb_body_occurs_inv(jl_varbinding_t *vb) JL_NOTSAFEPOINT;

static int env_unchanged(jl_stenv_t *e, jl_savedenv_t *se) JL_NOTSAFEPOINT
{
    jl_value_t **roots = NULL;
    if (se->gcframe.nroots == JL_GC_ENCODE_PUSHARGS(1)) {
        jl_svec_t *sv = (jl_svec_t*)se->roots[0];
        assert(jl_is_svec(sv));
        roots = jl_svec_data(sv);
    }
    else if (se->gcframe.nroots) {
        roots = se->roots;
    }
    jl_varbinding_t *v = e->vars;
    jl_savedvar_t *s = se->vars;
    int i = 0;
    while (v != NULL) {
        assert(roots != NULL);
        if (v->existential) {
            if (v->lb != roots[i] || v->ub != roots[i + 1])
                return 0; // check if bounds changed
            if (v->min_length != s->min_length)
                return 0; // check if something was learned about a length
            int8_t saved_max = s->occurs_cov > s->cov_diag ? s->occurs_cov : s->cov_diag;
            if (cov_count(v) > saved_max && saved_max <= 1 && is_leaf_typevar(v->var) && !vb_body_occurs_inv(v))
                return 0; // check if a variable came closer to being diagonal
            if (v->lb_required != s->lb_required)
                return 0; // check if envout constrainedness changed
        }
        i += 3; // lb, ub, innervars
        s++;
        v = v->prev;
    }
    return 1;
}

static int push_consistency_scope(jl_varbinding_t *v, int8_t *saved) JL_NOTSAFEPOINT;
static void pop_consistency_scope(jl_varbinding_t *v, const int8_t *saved, int nsaved) JL_NOTSAFEPOINT;

// subtype for variable bounds consistency check. needs its own forall/exists environment.
static int subtype_ccheck(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (jl_is_long(x) && jl_is_long(y))
        return jl_unbox_long(x) == jl_unbox_long(y);
    if (x == y)
        return 1;
    if (x == jl_bottom_type && jl_is_type(y))
        return 1;
    if (y == (jl_value_t*)jl_any_type && jl_is_type(x))
        return 1;
    if (jl_is_uniontype(x) && jl_egal(x, y))
        return 1;
    if (x == (jl_value_t*)jl_any_type && jl_is_datatype(y))
        return 0;
    if (obviously_in_union(y, x))
        return 1;
    // Consistency check for a typevar bound: covariant occurrences inside this
    // call should not accumulate into the surrounding scope's diagonality
    // counter. Save & reset the counters, then fold the local max into
    // cov_diag on exit.
    int8_t *saved_cov = (int8_t*)alloca(current_env_length(e));
    int nsaved_cov = push_consistency_scope(e->vars, saved_cov);
    // A check on a closed x-term checks an actual value of the query, so bounds
    // recorded inside keep the current certainty channel; descent into that
    // value is structural (`value_descent`), so it also preserves identity
    // across equality wrappers. A typevar-containing x checks a typevar bound
    // proxy, whose bindings need not exist for every call. NOTE: tuple-prefix
    // `lb_required` marking stays active here on purpose — a var reached only
    // through another var's declared tuple bound (e.g. `E` via
    // `S <: Tuple{Vararg{E}}`) is pinned by every member exactly when the
    // x-term supplies a fixed prefix element (see `mark_required_tuple_element`).
    int saved_channel = e->bound_channel;
    int saved_spell = e->spell_channel;
    int saved_descent = e->value_descent;
    if (jl_has_free_typevars(x)) {
        if (e->bound_channel > BOUND_PROXY)
            e->bound_channel = BOUND_PROXY;
        if (e->spell_channel > BOUND_PROXY)
            e->spell_channel = BOUND_PROXY;
    }
    else {
        e->value_descent = 1;
    }
    int sub = local_forall_exists_subtype(x, y, e, PARAM_COVARIANT, 1);
    e->bound_channel = saved_channel;
    e->spell_channel = saved_spell;
    e->value_descent = saved_descent;
    pop_consistency_scope(e->vars, saved_cov, nsaved_cov);
    return sub;
}

static int subtype_left_var(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT
{
    if (jl_is_long(x) && jl_is_long(y))
        return jl_unbox_long(x) == jl_unbox_long(y);
    if (x == y && !(jl_is_unionall(y)))
        return 1;
    if (x == jl_bottom_type && jl_is_type(y))
        return 1;
    if (y == (jl_value_t*)jl_any_type && jl_is_type(x))
        return 1;
    if (jl_is_uniontype(x) && jl_egal(x, y))
        return 1;
    if (x == (jl_value_t*)jl_any_type && jl_is_datatype(y))
        return 0;
    return subtype(x, y, e, param);
}

// use the current context to record where a variable occurred, for the purpose
// of determining whether the variable is concrete.
static int has_existential_typevar(jl_value_t *x, jl_stenv_t *e) JL_NOTSAFEPOINT;

static void record_var_pin(jl_varbinding_t *vb, jl_value_t *a, jl_stenv_t *e, jl_param_pos_t param) JL_NOTSAFEPOINT
{
    if (e->envsz > 0 && param == PARAM_INVARIANT && e->invdepth > vb->depth0 && !vb->pinned &&
        (!jl_has_free_typevars(a) || !has_existential_typevar(a, e)))
        vb->pinned = 1;
}

static void record_var_occurrence(jl_varbinding_t *vb, jl_stenv_t *e, jl_param_pos_t param) JL_NOTSAFEPOINT
{
    if (vb != NULL) {
        // saturate counters at 2; we don't need values bigger than that
        if (vb->occurs < 2)
            vb->occurs++;
        if (param == PARAM_INVARIANT && e->invdepth > vb->depth0) {
            if (vb->occurs_inv < 2)
                vb->occurs_inv++;
        }
        else if (param != PARAM_NONE) {
            // an invariant position no deeper than the var's binder is
            // covariant for the var (`Ref{Tuple{T,T} where T}`)
            if (vb->occurs_cov < 2)
                vb->occurs_cov++;
        }
    }
}

// Scope the diagonal-rule's covariance counter to the surrounding
// covariant-position context, so that occurrences inside a consistency check
// (`subtype_ccheck` / `intersect_aside`) of a typevar's bound do not
// contaminate the outer covariance count. Covariant positions in covariant
// position tuples within the same scope still accumulate as before.
//
// `push_consistency_scope` saves the current `occurs_cov` of every live var
// into `saved` and resets it to 0; `pop_consistency_scope` folds the in-scope
// value into `cov_diag` (via max) and restores `occurs_cov` from `saved`.
// The diagonal-rule test then becomes `max(occurs_cov, cov_diag) > 1`: a
// variable is diagonal iff it occurred >= 2 times in some single scope (the
// outer scope or any consistency check), rather than summed across all
// consistency checks.
static int push_consistency_scope(jl_varbinding_t *v, int8_t *saved) JL_NOTSAFEPOINT
{
    int i = 0;
    while (v != NULL) {
        saved[i++] = v->occurs_cov;
        v->occurs_cov = 0;
        v = v->prev;
    }
    return i;
}

static void pop_consistency_scope(jl_varbinding_t *v, const int8_t *saved, int nsaved) JL_NOTSAFEPOINT
{
    int i = 0;
    while (v != NULL && i < nsaved) {
        if (v->occurs_cov > v->cov_diag)
            v->cov_diag = v->occurs_cov;
        v->occurs_cov = saved[i++];
        v = v->prev;
    }
}

// When expanding a universal variable's declared upper/lower bound during
// `var_lt` / `var_gt`, occurrences contributed by the expanded bound (which
// can only mention forall-side vars) must not combine with occurrences in the
// enclosing tuple body. We push a separate evidence frame for forall vars
// only: their counts are reset before the recursive subtype call and folded
// into `cov_diag` afterward, while exists-side vars continue accumulating in
// the current scope (their occurrences in the call's right-hand structure are
// still part of the surrounding pattern).
static int push_forall_bound_scope(jl_stenv_t *e, int8_t *saved) JL_NOTSAFEPOINT
{
    jl_varbinding_t *v = e->vars;
    int i = 0;
    while (v != NULL) {
        saved[i++] = v->occurs_cov;
        if (!v->existential)
            v->occurs_cov = 0;
        v = v->prev;
    }
    return i;
}

static void pop_forall_bound_scope(jl_stenv_t *e, const int8_t *saved, int nsaved) JL_NOTSAFEPOINT
{
    jl_varbinding_t *v = e->vars;
    int i = 0;
    while (v != NULL && i < nsaved) {
        if (!v->existential) {
            if (v->occurs_cov > v->cov_diag)
                v->cov_diag = v->occurs_cov;
            v->occurs_cov = saved[i];
        }
        i++;
        v = v->prev;
    }
}

static void get_occurs_cov(jl_stenv_t *e, int8_t *buf) JL_NOTSAFEPOINT
{
    int i = 0;
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev)
        buf[i++] = v->occurs_cov;
}

static void set_occurs_cov(jl_stenv_t *e, const int8_t *buf) JL_NOTSAFEPOINT
{
    int i = 0;
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev)
        v->occurs_cov = buf[i++];
}

static void max_occurs_cov(jl_stenv_t *e, int8_t *buf) JL_NOTSAFEPOINT
{
    int i = 0;
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev, i++) {
        if (v->occurs_cov > buf[i])
            buf[i] = v->occurs_cov;
    }
}

// A length: that of the variable `var` and `plus` more, or just `plus` if `var` is NULL.
typedef struct {
    jl_value_t *var;
    jl_varbinding_t *vb; // the binding of `var`, or NULL if it is closed or free
    ssize_t plus;
} jl_length_t;

// The length `n` in terms of a variable without a value. In an intersection, one that has the name of a closed
// variable counts as such.
static jl_length_t length_of(jl_value_t *n, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    jl_length_t len = { n, NULL, 0 };
    while (1) {
        ssize_t plus;
        n = named_length(n, &plus, e);
        plus += len.plus;
        if (jl_is_long(n)) {
            len.var = NULL;
            len.vb = NULL;
            len.plus = plus + jl_unbox_long(n);
            return len;
        }
        int innervar = 0;
        jl_varbinding_t *vb = lookup_binding(e, (jl_tvar_t*)n, &innervar);
        if (vb == NULL && innervar && len.vb != NULL && e->intersection)
            return len;
        len.var = n;
        len.vb = vb;
        len.plus = plus;
        if (vb == NULL || vb->lb != vb->ub || !(jl_is_typevar(vb->lb) || jl_is_long(vb->lb)))
            return len;
        n = vb->lb;
    }
}

// The length `n` and `more` more, or NULL if that is negative.
static jl_value_t *length_plus(jl_value_t *n, ssize_t more, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (jl_is_long(n)) {
        more += jl_unbox_long(n);
        return more < 0 ? NULL : jl_box_long(more);
    }
    ssize_t plus;
    n = named_length(n, &plus, e);
    more += plus;
    if (more == 0)
        return n;
    jl_array_t **names = length_names(e);
    for (size_t i = 0; *names != NULL && i < jl_array_nrows(*names); i += 3) {
        if (jl_array_ptr_ref(*names, i + 1) == n && jl_unbox_long(jl_array_ptr_ref(*names, i + 2)) == more)
            return jl_array_ptr_ref(*names, i);
    }
    jl_value_t *name = NULL, *boxed = NULL;
    JL_GC_PUSH3(&n, &name, &boxed);
    if (*names == NULL)
        *names = jl_alloc_vec_any(0);
    boxed = jl_box_long(more);
    name = (jl_value_t*)jl_new_typevar(((jl_tvar_t*)n)->name, jl_bottom_type, (jl_value_t*)jl_any_type);
    jl_array_ptr_1d_push(*names, name);
    jl_array_ptr_1d_push(*names, n);
    jl_array_ptr_1d_push(*names, boxed);
    JL_GC_POP();
    return name;
}

// Let the names of lengths of `v`, which is closed, be of `to`, or drop them if `to` is NULL.
static void close_length_names(jl_tvar_t *v, jl_value_t *to, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_array_t **names = length_names(e);
    if (names == NULL || *names == NULL)
        return;
    size_t n = 0;
    for (size_t i = 0; i < jl_array_nrows(*names); i += 3) {
        jl_value_t *var = jl_array_ptr_ref(*names, i + 1);
        if (var == (jl_value_t*)v) {
            if (to == NULL)
                continue;
            var = to;
        }
        jl_array_ptr_set(*names, n, jl_array_ptr_ref(*names, i));
        jl_array_ptr_set(*names, n + 1, var);
        jl_array_ptr_set(*names, n + 2, jl_array_ptr_ref(*names, i + 2));
        n += 3;
    }
    jl_array_del_end(*names, jl_array_nrows(*names) - n);
}

// Whether something is known about the length `n`, which has the binding `vb` or none, that bounds do not tell.
static int is_length(jl_value_t *n, jl_varbinding_t *vb, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (vb != NULL) {
        if (vb->lb != vb->ub || !jl_is_typevar(vb->lb))
            return vb->min_length > 0;
        n = vb->lb;
    }
    ssize_t plus;
    return named_length(n, &plus, e) != n;
}

static int subtype_lengths(jl_value_t *x, jl_value_t *y, ssize_t more, jl_stenv_t *e) JL_CANSAFEPOINT;

// is var x's quantifier outside y's in nesting order
static int var_outside(jl_stenv_t *e, jl_tvar_t *x, jl_tvar_t *y)
{
    jl_varbinding_t *btemp = e->vars;
    while (btemp != NULL) {
        if (btemp->var == x) return 0;
        if (btemp->var == y) return 1;
        btemp = btemp->prev;
    }
    return 0;
}

// Whether no bound tells what the length of `vb` is, which has no other value than the name of a closed variable.
static int has_open_length(jl_varbinding_t *vb) JL_NOTSAFEPOINT
{
    return vb->lb == vb->ub ? jl_is_typevar(vb->lb) : vb->lb == jl_bottom_type && vb->ub == (jl_value_t*)jl_any_type;
}

// Record that the length `len` is at least `n`. Returns whether that is possible.
static int length_at_least(jl_length_t len, ssize_t n, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    n -= len.plus;
    if (len.var == NULL)
        return n <= 0;
    if (len.vb == NULL)
        return n <= 0 || e->intersection;
    if (n <= len.vb->min_length)
        return 1;
    if (!len.vb->existential && !e->intersection)
        return 0;
    len.vb->min_length = n > MAX_SPELLED_TAIL ? MAX_SPELLED_TAIL : n;
    return 1;
}

// Let the length of `x`, which has no value yet, be `y`. Returns whether that is possible.
static int set_length(jl_varbinding_t *x, jl_length_t y, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (!has_open_length(x))
        return 0;
    if ((y.var != NULL || x->min_length > 0) && !length_at_least(y, x->min_length, e))
        return 0;
    if (y.var != NULL && y.plus != 0)
        x->intvalued = 1;
    if (y.vb != NULL) {
        if (x->intvalued)
            y.vb->intvalued = 1;
        if (y.vb->from < x->from - y.plus)
            y.vb->from = x->from - y.plus;
    }
    x->min_length = x->from = 0;
    x->lb = x->ub = y.var == NULL ? jl_box_long(y.plus) : length_plus(y.var, y.plus, e);
    return 1;
}

static void mark_shared_uses(jl_value_t *x, jl_value_t *y, jl_value_t *t, jl_stenv_t *e) JL_CANSAFEPOINT;

static jl_value_t *intersect_aside(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int depth) JL_CANSAFEPOINT;

static int reachable_var(jl_value_t *x, jl_tvar_t *y, jl_stenv_t *e) JL_NOTSAFEPOINT;
static int set_upper_bound(jl_varbinding_t *bb, jl_value_t *ub JL_MAYBE_UNROOTED, jl_stenv_t *e) JL_CANSAFEPOINT;

static int singleton_typevar_subtype(jl_tvar_t *v, jl_value_t *a) JL_NOTSAFEPOINT
{
    if (a == (jl_value_t*)v || a == (jl_value_t*)jl_any_type)
        return 1;
    if (jl_is_uniontype(a))
        return singleton_typevar_subtype(v, ((jl_uniontype_t*)a)->a) ||
               singleton_typevar_subtype(v, ((jl_uniontype_t*)a)->b);
    return 0;
}

static int subtype_singleton_typevar(jl_value_t *a, jl_tvar_t *v) JL_NOTSAFEPOINT
{
    if (a == (jl_value_t*)v || a == jl_bottom_type)
        return 1;
    if (jl_is_uniontype(a))
        return subtype_singleton_typevar(((jl_uniontype_t*)a)->a, v) &&
               subtype_singleton_typevar(((jl_uniontype_t*)a)->b, v);
    return 0;
}

// check that type var `b` is <: `a`, and update b's upper bound.
static int var_lt(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, jl_param_pos_t param, jl_varbinding_t *bb, int innervar) JL_CANSAFEPOINT
{
    if (bb == NULL) {
        if (innervar && e->intersection && !e->for_all)
            return 1;
        if (innervar)
            return subtype_left_var(b->ub, a, e, param);
        return singleton_typevar_subtype(b, a);
    }
    record_var_occurrence(bb, e, param);
    if (!bb->existential) {  // check ∀b . b<:a
        // The expanded bound `bb->ub` lives in the forall-side context;
        // its covariant typevar occurrences must not combine with the
        // surrounding tuple body's occurrences.
        int8_t *saved_fb = (int8_t*)alloca(current_env_length(e));
        int nsaved_fb = push_forall_bound_scope(e, saved_fb);
        int sub = subtype_left_var(bb->ub, a, e, param);
        pop_forall_bound_scope(e, saved_fb, nsaved_fb);
        return sub;
    }
    record_var_pin(bb, a, e, param);
    if (obviously_egal(bb->ub, a))
        return 1;
    if (!((bb->lb == jl_bottom_type && !jl_is_type(a) && !jl_is_typevar(a)) || subtype_ccheck(bb->lb, a, e)))
        return 0;
    // for this to work we need to compute issub(left,right) before issub(right,left),
    // since otherwise the issub(a, bb.ub) check in var_gt becomes vacuous.
    if (e->intersection) {
        jl_value_t *ub = intersect_aside(a, bb->ub, e, bb->depth0);
        JL_GC_PUSH1(&ub);
        int ok = set_upper_bound(bb, ub, e);
        JL_GC_POP();
        if (!ok)
            return 0;
    }
    else {
        // `simple_meet` resolves the greatest-lower-bound of `bb->ub` and `a`
        // precisely when one operand subsumes the other (or they are disjoint);
        // otherwise it now returns an exact `Intersect{bb->ub, a}` meet node
        // rather than over-approximating to one side, which would let `b` escape
        // its declared range (e.g. equating `∃b<:Foo` with an outer `∀a<:Bar`
        // even though `Bar ⊄ Foo`). See #61917.
        bb->ub = simple_meet(bb->ub, a, 1);
    }
    assert(bb->ub != (jl_value_t*)b);
    return 1;
}

// check that type var `b` is >: `a`, and update b's lower bound.
static int var_gt(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, jl_param_pos_t param, jl_varbinding_t *bb, int innervar) JL_CANSAFEPOINT
{
    if (bb == NULL) {
        if (innervar && e->intersection && !e->for_all)
            return 1;
        if (innervar)
            return subtype_left_var(a, b->lb, e, param);
        return subtype_singleton_typevar(a, b);
    }
    record_var_occurrence(bb, e, param);
    if (!bb->existential) {  // check ∀b . b>:a
        // Symmetric to var_lt: scope forall-side occurrences from the expanded
        // lower bound away from the enclosing tuple body.
        int8_t *saved_fb = (int8_t*)alloca(current_env_length(e));
        int nsaved_fb = push_forall_bound_scope(e, saved_fb);
        int sub = subtype_left_var(a, bb->lb, e, param);
        pop_forall_bound_scope(e, saved_fb, nsaved_fb);
        return sub;
    }
    record_var_pin(bb, a, e, param);
    if (a != jl_bottom_type && bb->lb_certainty < e->bound_channel)
        bb->lb_certainty = e->bound_channel;
    if (obviously_egal(bb->lb, a)) {
        if (bb->lb_spell < e->spell_channel)
            bb->lb_spell = e->spell_channel;
        return 1;
    }
    if (!(bb->ub == (jl_value_t*)jl_any_type && !jl_is_type(a) && !jl_is_typevar(a))) {
        int saved = e->ignore_lb_required;
        e->ignore_lb_required = 1;
        int ub_ok = subtype_ccheck(a, bb->ub, e);
        e->ignore_lb_required = saved;
        if (!ub_ok)
            return 0;
    }
    // when the var is pinned (`lb === ub`), `a <= ub` was just checked and a
    // join picking `a` proves `lb <= a`, i.e. `a` respells the same type: keep
    // the existing spelling unless `a`'s is more authoritative (see `lb_spell`)
    int pinned = (bb->lb == bb->ub && bb->lb != jl_bottom_type);
    jl_value_t *lb = simple_join(bb->lb, a);
    JL_GC_PUSH1(&lb);
    if (pinned && lb == a && e->spell_channel <= bb->lb_spell) {
        // keep bb->lb (and bb->ub) as-is
    }
    else if (!e->intersection || !reachable_var(lb, b, e)) {
        if (bb->lb != lb) {
            bb->lb = lb;
            bb->lb_spell = e->spell_channel;
        }
    }
    JL_GC_POP();
    // this bound should not be directly circular
    assert(bb->lb != (jl_value_t*)b);
    return 1;
}

static int subtype_var(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, int R, jl_param_pos_t param, jl_varbinding_t *bb, int innervar) JL_CANSAFEPOINT
{
    if (is_length((jl_value_t*)b, bb, e))
        return a == (R ? jl_bottom_type : (jl_value_t*)jl_any_type) || subtype_lengths((jl_value_t*)b, a, 0, e);
    if (e->intersection) {
        jl_value_t *bub = bb ? bb->ub : innervar ? ((jl_tvar_t*)b)->ub : (jl_value_t*)b;
        jl_value_t *blb = bb ? bb->lb : innervar ? ((jl_tvar_t*)b)->lb : (jl_value_t*)b;
        if (bub == blb && jl_is_typevar(bub) && bub != (jl_value_t*)b) {
            int bubinner = 0;
            jl_varbinding_t *bubb = lookup_binding(e, (jl_tvar_t*)bub, &bubinner);
            int sub = subtype_var((jl_tvar_t *)bub, a, e, R, param, bubb, bubinner);
            return sub;
        }
    }
    return R ? var_gt(b, a, e, param, bb, innervar) : var_lt(b, a, e, param, bb, innervar);
}

// check that a type is concrete or quasi-concrete (Type{T}).
// this is used to check concrete typevars:
// issubtype is false if the lower bound of a concrete type var is not concrete.
int is_leaf_bound(jl_value_t *v) JL_NOTSAFEPOINT
{
    if (v == jl_bottom_type)
        return 1;
    if (jl_is_intersecttype(v)) // internal meet node (see #61917), not a concrete leaf
        return 0;
    if (jl_is_some_Type(v))
        return 1;
    if (jl_is_datatype(v)) {
        if (((jl_datatype_t*)v)->name->abstract) {
            return 0;
        }
        return ((jl_datatype_t*)v)->isconcretetype;
    }
    return !jl_is_type(v) && !jl_is_typevar(v);
}

static int is_leaf_typevar(jl_tvar_t *v) JL_NOTSAFEPOINT
{
    return is_leaf_bound(v->lb);
}

typedef struct _typeeq_varctx_t {
    jl_tvar_t *var;
    int pinned; // lb === ub: occurrences behave like that closed bound
    struct _typeeq_varctx_t *prev;
} typeeq_varctx_t;

static typeeq_varctx_t *typeeq_lookup_var(typeeq_varctx_t *env, jl_tvar_t *v) JL_NOTSAFEPOINT
{
    while (env != NULL) {
        if (env->var == v)
            return env;
        env = env->prev;
    }
    return NULL;
}

static int typeeq_vars_bound_in_env(jl_value_t *t, jl_stenv_t *e, typeeq_varctx_t *wenv) JL_NOTSAFEPOINT;
static int typeeq_kind_mask(jl_value_t *t) JL_NOTSAFEPOINT;
static int typeeq_mask_le(int mask, jl_value_t *y) JL_NOTSAFEPOINT;

// The concrete tag containing `t` when `t` pins one object: `typeof(T)` for a
// `TypeEgal{T}` (sole member `T`), for `Type{Union{}}` (`== TypeofBottom`),
// and for a dangling-var dispatch key (see `typeeq_vars_bound_in_env`). Any
// other `Type{T}` has members of several tags and no concrete supertype, so
// there is nothing to widen to (#33136).
static jl_value_t *widen_pinned_Type(jl_value_t *t JL_PROPAGATES_ROOT, jl_stenv_t *e, typeeq_varctx_t *wenv) JL_NOTSAFEPOINT
{
    if (jl_is_typeegal(t))
        return jl_typeof(jl_typeegal_T(t));
    if (jl_is_typeeq(t) && !jl_is_typevar(jl_typeeq_T(t))) {
        jl_value_t *T = jl_typeeq_T(t);
        if (T == jl_bottom_type)
            return (jl_value_t*)jl_typeofbottom_type;
        if (jl_has_free_typevars(T) && !typeeq_vars_bound_in_env(T, e, wenv))
            return jl_typeof(T);
    }
    return NULL;
}

// Widen a `Type{X}` lower bound to a type tag for the diagonal-concreteness
// check. In the universal (subtype) direction this is only valid when the tag
// really contains all of `Type{X}` -- a pinned single object, or a class whose
// whole kind cover is that one tag (`Type{Vector} <: UnionAll`). In the
// existential (intersection) direction the tag instead selects the (nonempty)
// tag-homogeneous slice of the members as the witness for the diagonal
// variable, so the unconditional tag is a valid choice there.
static jl_value_t *widen_Type_if_concrete(jl_value_t *t JL_PROPAGATES_ROOT, jl_stenv_t *e, typeeq_varctx_t *wenv, int existential) JL_NOTSAFEPOINT
{
    jl_value_t *w = widen_pinned_Type(t, e, wenv);
    if (w == NULL && jl_is_typeeq(t) && !jl_is_typevar(jl_typeeq_T(t))) {
        jl_value_t *tag = jl_typeof(jl_typeeq_T(t));
        if (existential || typeeq_mask_le(typeeq_kind_mask(jl_typeeq_T(t)), tag))
            w = tag;
    }
    if (w != NULL)
        return w;
    if (jl_is_uniontype(t)) {
        jl_value_t *a = widen_Type_if_concrete(((jl_uniontype_t*)t)->a, e, wenv, existential);
        jl_value_t *b = widen_Type_if_concrete(((jl_uniontype_t*)t)->b, e, wenv, existential);
        if (a == b)
            return a;
    }
    if (jl_is_unionall(t)) {
        // vars bound by binders we walk past are not dangling
        jl_unionall_t *u = (jl_unionall_t*)t;
        typeeq_varctx_t ctx = { u->var, 0, wenv };
        jl_value_t *body = widen_Type_if_concrete(u->body, e, &ctx, existential);
        if (body != u->body && !jl_has_typevar(body, u->var))
            return body;
    }
    return t;
}

static int try_subtype_in_env_existential(jl_value_t *a, jl_value_t *b, jl_stenv_t *e) JL_CANSAFEPOINT;

static int has_union_choice(jl_value_t *x, jl_stenv_t *e) JL_NOTSAFEPOINT;
static int below_closed_member(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT;

// Map Type{X} to kind type (DataType, UnionAll, Union, TypeofBottom) over union
// only if the widened kind satisfies `bound` , otherwise leave unchanged
static jl_value_t *widen_Type_to_union(jl_value_t *t, jl_value_t *bound, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (jl_is_some_Type(t) && !jl_is_typevar(jl_some_Type_T(t))) {
        // This runs in the existential (intersection) direction only, where
        // the tag selects the (nonempty) tag-homogeneous slice of `Type{X}`'s
        // members as the witness for the variable, so widening the bound to
        // the tag remains a valid choice under `==`-class semantics (#33136);
        // the result may then under-represent members of other tags, as
        // intersection always could for diagonal variables.
        jl_value_t *w = jl_typeof(jl_some_Type_T(t));
        if (!try_subtype_in_env_existential(w, bound, e))
            return t;
        return w;
    }
    if (jl_is_uniontype(t)) {
        jl_value_t *wa = NULL, *wb = NULL;
        JL_GC_PUSH2(&wa, &wb);
        wa = widen_Type_to_union(((jl_uniontype_t*)t)->a, bound, e);
        wb = widen_Type_to_union(((jl_uniontype_t*)t)->b, bound, e);
        if (wa != ((jl_uniontype_t*)t)->a || wb != ((jl_uniontype_t*)t)->b)
            wa = simple_join(wa, wb);
        else
            wa = t;
        JL_GC_POP();
        return wa;
    }
    if (jl_is_unionall(t)) {
        jl_unionall_t *u = (jl_unionall_t*)t;
        jl_value_t *body = NULL;
        JL_GC_PUSH1(&body);
        body = widen_Type_to_union(u->body, bound, e);
        if (body != u->body && !jl_has_typevar(body, u->var)) {
            JL_GC_POP();
            return body;
        }
        JL_GC_POP();
    }
    return t;
}

static int var_occurs_inside(jl_value_t *v, jl_tvar_t *var, int want_inv) JL_NOTSAFEPOINT;

// wrap a TypeVar env entry as svec(tvar, constrained): preserves TypeVar
// identity while carrying the "constrained by any concrete subtype" bit.
// `tvar` is the uncertain value (something with has_free_typevars)
// `constrained` is 1 if all concrete subtypes of the LHS will pin this var to a definite value.
static jl_value_t *wrap_tvar_env(jl_value_t *tvar, int constrained) JL_CANSAFEPOINT
{
    return (jl_value_t*)jl_svec2(tvar, constrained ? jl_true : jl_false);
}

// See `Core.Compiler.pin_grade`: is `v` pinned to a `typeof`-produced argument
// type (concrete, in particular not `Union{}`) by every call matching `t`?
// True for a required covariant argument slot (directly, under nested
// `Tuple`s, or in all arms of a `Union`), or as the sole upper bound of
// another variable in such a slot. A false return is always conservative.
static int pins_typeof_static(jl_tvar_t *v, jl_value_t *t) JL_NOTSAFEPOINT
{
    if (t == (jl_value_t*)v)
        return 1;
    while (jl_is_unionall(t)) {
        jl_unionall_t *ua = (jl_unionall_t*)t;
        if (ua->var->ub == (jl_value_t*)v && ua->var->lb == jl_bottom_type &&
            pins_typeof_static(ua->var, ua->body))
            // the least solution for `v` is the other variable's value
            return 1;
        if (ua->var == v)
            return 0; // `v` is rebound
        t = ua->body;
    }
    if (jl_is_uniontype(t)) {
        return pins_typeof_static(v, ((jl_uniontype_t*)t)->a) &&
               pins_typeof_static(v, ((jl_uniontype_t*)t)->b);
    }
    if (!jl_is_datatype(t) || jl_is_abstracttype(t))
        return 0;
    jl_datatype_t *dt = (jl_datatype_t*)t;
    if (dt->name == jl_tuple_typename) {
        size_t fc = jl_nparams(dt);
        for (size_t i = 0; i < fc; i++) {
            jl_value_t *p = jl_tparam(dt, i);
            // a `Vararg` tail may match zero arguments
            if (!jl_is_vararg(p) && pins_typeof_static(v, p))
                return 1;
        }
    }
    return 0;
}

// Static check mirroring a conservative subset of
// Core.Compiler.constrains_var: is `var` guaranteed to be pinned by any
// concrete leaftype subtype of `typ`? A false return is always safe; a true
// return must also hold under `constrains_var`. Used where a path-independent
// answer is wanted: the env-copy fast paths in `jl_subtype_env`/`intersect`,
// which have no dynamic varbinding state to draw from, and
// `mark_required_tuple_element`, whose answer must not depend on the
// in-progress dynamic bounds even though `e->vars` is available there.
static int constrains_param_static(jl_tvar_t *var, jl_value_t *typ, int covariant) JL_NOTSAFEPOINT
{
    if (typ == (jl_value_t*)var)
        // a covariant occurrence contributes `typeof` of an argument as a
        // lower bound, which determines the least solution only when the
        // declared lower bound does not also union into it
        return !covariant || var->lb == jl_bottom_type;
    while (jl_is_unionall(typ)) {
        jl_unionall_t *ua = (jl_unionall_t*)typ;
        // occurrences in the inner variable's declared bound pin `var` only
        // when every call pins that variable to a `typeof`-produced argument
        // type, satisfying its bounds without constraining them.
        if (covariant && ua->var->lb == jl_bottom_type &&
            jl_has_typevar(ua->var->ub, var) &&
            pins_typeof_static(ua->var, ua->body) &&
            constrains_param_static(var, ua->var->ub, 1))
            return 1;
        if (ua->var == var) // `var` is rebound
            return 0;
        typ = ua->body;
    }
    if (jl_is_uniontype(typ)) {
        // conservatively, both alternatives must constrain var
        return constrains_param_static(var, ((jl_uniontype_t*)typ)->a, covariant) &&
               constrains_param_static(var, ((jl_uniontype_t*)typ)->b, covariant);
    }
    else if (jl_is_typeeq(typ)) {
        return constrains_param_static(var, jl_typeeq_T(typ), 0);
    }
    else if (jl_is_datatype(typ)) {
        jl_datatype_t *dt = (jl_datatype_t*)typ;
        size_t fc = jl_nparams(dt);
        if (fc > 0) {
            if (dt->name == jl_tuple_typename) {
                for (size_t i = 0; i < fc - 1; i++) {
                    if (constrains_param_static(var, jl_tparam(dt, i), covariant))
                        return 1;
                }
                jl_value_t *lastp = jl_tparam(dt, fc - 1);
                jl_value_t *vararg = jl_unwrap_unionall(lastp);
                if (jl_is_vararg(vararg)) {
                    jl_value_t *vN = jl_unwrap_vararg_num(vararg);
                    if (vN) {
                        if (constrains_param_static(var, vN, covariant))
                            return 1;
                    }
                    else if (constrains_param_static(var, lastp, covariant)) {
                        return 1;
                    }
                }
                else if (constrains_param_static(var, lastp, covariant)) {
                    return 1;
                }
            }
            else {
                for (size_t i = 0; i < fc; i++) {
                    if (constrains_param_static(var, jl_tparam(dt, i), 0))
                        return 1;
                }
            }
        }
    }
    return 0;
}

static void mark_required_tuple_element(jl_stenv_t *e, jl_value_t *rhs) JL_NOTSAFEPOINT
{
    if (e->ignore_lb_required)
        return;
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev) {
        if (v->existential && v->lb != jl_bottom_type && !v->lb_required &&
            constrains_param_static(v->var, rhs, 1))
            v->lb_required = 1;
    }
}

typedef int (*tvar_callback)(void*, int8_t, jl_stenv_t *, int);

static int var_occurs_invariant(jl_value_t *v, jl_tvar_t *var) JL_NOTSAFEPOINT
{
    return var_occurs_inside(v, var, 1);
}

// `var_occurs_invariant(u->body, u->var)`, memoized in `u->flags`
static int unionall_body_occurs_inv(jl_unionall_t *u) JL_NOTSAFEPOINT
{
    int r = jl_unionall_flag(u, JL_UNIONALL_OCCURSINV_KNOWN, JL_UNIONALL_OCCURSINV);
    if (r >= 0)
        return r;
    return jl_unionall_set_flag(u, JL_UNIONALL_OCCURSINV_KNOWN, JL_UNIONALL_OCCURSINV,
                                var_occurs_invariant(u->body, u->var));
}

static int vb_body_occurs_inv(jl_varbinding_t *vb) JL_NOTSAFEPOINT
{
    if (vb->body_occurs_inv < 0)
        vb->body_occurs_inv = unionall_body_occurs_inv(vb->ua);
    return vb->body_occurs_inv;
}

// Whether `se` holds `var` among its inner variables.
static int saved_innervars_contain(jl_savedenv_t *se, jl_tvar_t *var) JL_NOTSAFEPOINT
{
    jl_value_t **roots = NULL;
    int nroots = 0;
    if (se->gcframe.nroots == JL_GC_ENCODE_PUSHARGS(1)) {
        jl_svec_t *sv = (jl_svec_t*)se->roots[0];
        assert(jl_is_svec(sv));
        roots = jl_svec_data(sv);
        nroots = jl_svec_len(sv);
    }
    else if (se->gcframe.nroots) {
        roots = se->roots;
        nroots = JL_GC_DECODE_NROOTS(se->gcframe.nroots);
    }
    for (int i = 2; i < nroots; i += 3) {
        jl_array_t *innervars = (jl_array_t*)roots[i];
        if (innervars == NULL)
            continue;
        for (size_t j = 0; j < jl_array_nrows(innervars); j++) {
            if (jl_array_ptr_ref(innervars, j) == (jl_value_t*)var)
                return 1;
        }
    }
    return 0;
}

static jl_unionall_t *unalias_unionall(jl_unionall_t *u, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_varbinding_t *btemp = e->vars;
    // if the var for this unionall (based on identity) already appears somewhere
    // in the environment, rename to get a fresh var.
    JL_GC_PUSH1(&u);
    while (btemp != NULL) {
        int aliased = btemp->var == u->var ||
            // outer var can only refer to inner var if bounds changed (mainly for subtyping path)
            (btemp->lb != btemp->var->lb && jl_has_typevar(btemp->lb, u->var)) ||
            (btemp->ub != btemp->var->ub && jl_has_typevar(btemp->ub, u->var));
        if (!aliased && btemp->innervars != NULL) {
            for (size_t i = 0; i < jl_array_len(btemp->innervars); i++) {
                jl_tvar_t *ivar = (jl_tvar_t*)jl_array_ptr_ref(btemp->innervars, i);
                if (ivar == u->var) {
                    aliased = 1;
                    break;
                }
            }
        }
        if (aliased) {
            u = jl_rename_unionall(u);
            break;
        }
        btemp = btemp->prev;
    }
    JL_GC_POP();
    return u;
}

static int has_existential_typevar(jl_value_t *x, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    jl_typeenv_t *env = NULL;
    jl_varbinding_t *v = e->vars;
    while (v != NULL) {
        if (v->existential) {
            jl_typeenv_t *newenv = (jl_typeenv_t*)alloca(sizeof(jl_typeenv_t));
            newenv->var = v->var;
            newenv->val = NULL;
            newenv->prev = env;
            env = newenv;
        }
        v = v->prev;
    }
    return env != NULL && jl_has_bound_typevars(x, env);
}

static int has_universal_typevar(jl_value_t *x, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    jl_typeenv_t *env = NULL;
    jl_varbinding_t *v = e->vars;
    while (v != NULL) {
        if (!v->existential) {
            jl_typeenv_t *newenv = (jl_typeenv_t*)alloca(sizeof(jl_typeenv_t));
            newenv->var = v->var;
            newenv->val = NULL;
            newenv->prev = env;
            env = newenv;
        }
        if (v->innervars != NULL) {
            for (size_t i = 0; i < jl_array_len(v->innervars); i++) {
                jl_typeenv_t *newenv = (jl_typeenv_t*)alloca(sizeof(jl_typeenv_t));
                newenv->var = (jl_tvar_t*)jl_array_ptr_ref(v->innervars, i);
                newenv->val = NULL;
                newenv->prev = env;
                env = newenv;
            }
        }
        v = v->prev;
    }
    return env != NULL && jl_has_bound_typevars(x, env);
}

static int has_env_typevar(jl_value_t *x, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    return jl_has_free_typevars(x) &&
        (has_universal_typevar(x, e) || has_existential_typevar(x, e));
}

// Helper for the hoisted union-split of a `∀` variable's upper bound in
// `subtype_unionall` below.
// Test whether every occurrence of `var` in `t` is covariant, where covariant
// means reachable purely through Tuple parameters, Union components, and
// Vararg element types. An occurrence under a non-Tuple datatype parameter,
// in a Vararg length, or anywhere inside an inner UnionAll (bounds or body)
// is not covariant. Returns 1 if `var` does not occur at all.
static int var_occurs_noncovariant_visit(jl_value_t *t, int pos, jl_typeenv_t *binders, void *var) JL_NOTSAFEPOINT
{
    if (t == (jl_value_t*)var)
        return (pos & (JL_WALK_INVARIANT | JL_WALK_UNIONALL)) != 0;
    if (jl_is_unionall(t) && ((jl_unionall_t*)t)->var == (jl_tvar_t*)var)
        return -1; // shadowed
    // conservative for internal nodes (TypeApp, Intersect)
    if (jl_is_typeapp(t) || jl_is_intersecttype(t))
        return jl_has_typevar(t, (jl_tvar_t*)var) ? 1 : -1;
    if (jl_is_known_closed(t))
        return -1;
    return 0;
}

JL_TYPE_WALKER(var_occurs_noncovariant, var_occurs_noncovariant_visit)

static int var_occurs_covariant_only(jl_value_t *t, jl_tvar_t *var) JL_NOTSAFEPOINT
{
    return !var_occurs_noncovariant(t, 0, NULL, var);
}

// A (closed) type value bound only through equality (`Type{X}`) positions is
// only known up to `==` (#61323); record it as a pinned (lb == ub) typevar
// marker. A BOUND_EQ channel still marks it defined (constrained) for every
// `==`-equal call. Returns NULL for other values: free-typevar values keep the
// legacy plain binding (#61242), egality-certain values stay unwrapped.
static jl_value_t *eq_pinned_envout_marker(jl_unionall_t *u, jl_varbinding_t *vb, jl_value_t *lb,
                                           jl_value_t **new_tvar JL_REQUIRE_ROOTED_SLOT,
                                           int constrained) JL_CANSAFEPOINT
{
    if (jl_is_type(lb) && lb != jl_bottom_type && vb->lb_certainty < BOUND_EGAL &&
        !jl_has_free_typevars(lb)) {
        *new_tvar = (jl_value_t*)jl_new_typevar(u->var->name, lb, lb);
        return wrap_tvar_env(*new_tvar, constrained || vb->lb_certainty == BOUND_EQ);
    }
    return NULL;
}

static jl_value_t *subtype_unionall_envout_value(jl_value_t *t, jl_unionall_t *u, jl_stenv_t *e,
                                                 jl_varbinding_t *vb, jl_value_t *lb,
                                                 jl_value_t **new_tvar JL_REQUIRE_ROOTED_SLOT,
                                                 int constrained) JL_CANSAFEPOINT
{
    if (vb->intvalued && lb == (jl_value_t*)jl_any_type)
        return (jl_value_t*)jl_wrap_vararg(NULL, NULL, 0, 0); // special token result that represents N::Int in the envout
    if (!vb->pinned && lb != jl_bottom_type) {
        if (vb->occurs_inv && (vb->tainted_inner || has_env_typevar(lb, e)))
            return wrap_tvar_env(lb, constrained && !has_existential_typevar(lb, e));
        if (is_leaf_bound(lb) && !has_env_typevar(lb, e)) {
            jl_value_t *marker = eq_pinned_envout_marker(u, vb, lb, new_tvar, constrained);
            if (marker)
                return marker;
            return lb;
        }
        if (constrained && !jl_has_free_typevars(t) && !jl_has_free_typevars(lb) &&
            (jl_is_concrete_type(t) ||
             (jl_is_datatype(t) && ((jl_datatype_t*)t)->isdispatchtuple))) {
            // If the LHS is concrete, e.g. Type{Tuple{Ref}} vs Type{Tuple{S}} where {S<:T}, we'd like to still
            // choose the least solution like below, so that our `constrained` logic below is correct.
            // Also accept dispatchtuples, which cover singleton-like LHSes such as
            // `Tuple{typeof(f), Type{X}}` where the Type{} parameter pins to one runtime value.
            // Refuse when `lb` references universally-quantified vars from the
            // current subtype environment: exposing it directly would leak sibling
            // `where`-bound typevars (e.g. `where {S, T>:S}` would expose `S`).
            return lb;
        }
        if (jl_is_typevar(lb)) {
            // The path below would produce `T_new <: T`. This is redundant for bounds purposes,
            // although it could affect diagonality in downstream uses. However, it is problematic
            // to introduce a new tvar for safety here, because intersection can blow up on that
            // pattern.
            return wrap_tvar_env(lb, constrained);
        }
        *new_tvar = (jl_value_t*)jl_new_typevar(u->var->name, jl_bottom_type, lb);
        return wrap_tvar_env(*new_tvar, constrained);
    }
    if (lb == vb->ub || lb != jl_bottom_type) {
        // TODO (lb != jl_bottom_type): for now return the least solution, which is what
        // method parameters expect.
        if (vb->tainted_inner || has_env_typevar(lb, e))
            return wrap_tvar_env(lb, constrained && !has_existential_typevar(lb, e));
        jl_value_t *marker = eq_pinned_envout_marker(u, vb, lb, new_tvar, constrained);
        if (marker)
            return marker;
        return lb;
    }
    if (lb == u->var->lb && vb->ub == u->var->ub && !*new_tvar)
        return wrap_tvar_env((jl_value_t*)u->var, constrained);
    if (!*new_tvar) {
        *new_tvar = (jl_value_t*)jl_new_typevar(u->var->name, vb->lb, vb->ub);
        return wrap_tvar_env(*new_tvar, constrained);
    }
    return wrap_tvar_env(*new_tvar, constrained);
}

// Whether `t` may contain `v` as a free input typevar, which is not in `e->vars`
// and so is invisible to `unalias_unionall`. Closed inputs have no such
// occurrences; that is only computed once a non-trivial `t` is seen.
static int may_capture_free_var(jl_value_t *t, jl_tvar_t *v, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (jl_is_datatype(t) && !((jl_datatype_t*)t)->hasfreetypevars)
        return 0;
    if (e->closed_inputs < 0)
        e->closed_inputs = !jl_has_free_typevars(e->inputs[0]) && !jl_has_free_typevars(e->inputs[1]);
    return !e->closed_inputs && jl_has_typevar(t, v);
}

static int subtype_unionall(jl_value_t *t, jl_unionall_t *u, jl_stenv_t *e, int8_t R, jl_param_pos_t param) JL_CANSAFEPOINT
{
    u = unalias_unionall(u, e);
    jl_value_t *new_tvar = NULL;
    jl_varbinding_t vb;
    memset(&vb, 0, sizeof(vb));
    vb.existential = R;
    vb.depth0 = e->invdepth;
    vb.prev = e->vars;
    JL_GC_PUSH5(&u, &vb.lb, &vb.ub, &vb.innervars, &new_tvar);
    // a free input typevar sharing `u->var`'s identity is not in `e->vars`, so
    // `unalias_unionall` cannot see it; closed inputs have no such occurrences
    if (may_capture_free_var(t, u->var, e))
        u = jl_rename_unionall(u);
    vb.var = u->var;
    vb.lb = u->var->lb;
    vb.ub = u->var->ub;
    vb.body_occurs_inv = -1;
    vb.ua = u;
    e->vars = &vb;
    int ans;
    if (R) {
        e->envidx++;
        ans = subtype(t, u->body, e, param);
        e->envidx--;
    }
    else {
        // ∀ path: a variable with a trivial lower bound, a union upper bound,
        // and only covariant occurrences in the body ranges over each arm of
        // its upper bound independently, i.e. the UnionAll distributes over
        // the arms:
        //   (Tuple{T,T} where T<:Union{A,B}) ==
        //       Union{Tuple{T,T} where T<:A, Tuple{T,T} where T<:B}
        // (diagonality, if any, is preserved: each value of the variable is
        // concrete and therefore lies entirely within a single arm).
        // Split the bound here by registering one ordinary left-union decision
        // per Union node, so that the enclosing ∀∃ loop enumerates all arms.
        if (!e->intersection && vb.lb == jl_bottom_type && jl_is_uniontype(vb.ub) &&
            !vb_body_occurs_inv(&vb) && var_occurs_covariant_only(u->body, u->var))
            vb.ub = pick_union_element(vb.ub, e, 0);
        ans = subtype(u->body, t, e, param);
    }

    // handle the "diagonal dispatch" rule, which says that a type var occurring more
    // than once, and only in covariant position, is constrained to concrete types. E.g.
    //  ( Tuple{Int, Int}    <: Tuple{T, T} where T) but
    // !( Tuple{Int, String} <: Tuple{T, T} where T)
    // Then check concreteness by checking that the lower bound is not an abstract type.
    int diagonal = cov_count(&vb) > 1 && !vb_body_occurs_inv(&vb);
    // Widen Type{x} to typeof(x) for ordinary argument-slot occurrences and
    // diagonal constraints, but not invariant matches. This is only a local
    // view for checks and envout; keep `vb.lb` structurally precise.
    int widen_lb = !vb.occurs_inv && (diagonal || (vb.occurs_cov == 1 && vb.cov_diag == 0));
    jl_value_t *widened_lb = widen_lb ? widen_Type_if_concrete(vb.lb, e, NULL, e->intersection) : vb.lb;
    if (ans && (vb.concrete || (diagonal && is_leaf_typevar(u->var)))) {
        jl_value_t *concrete_lb = diagonal ? widened_lb : vb.lb;
        if (vb.concrete && !diagonal && !is_leaf_bound(vb.ub)) {
            // a non-diagonal var can only be a subtype of a diagonal var if its
            // upper bound is concrete.
            ans = 0;
        }
        else if (jl_is_typevar(vb.lb)) {
            jl_tvar_t *v = (jl_tvar_t*)vb.lb;
            jl_varbinding_t *vlb = lookup(e, v);
            if (vlb)
                vlb->concrete = 1;
        }
        else if (!is_leaf_bound(concrete_lb)) {
            ans = 0;
        }
    }
    e->vars = vb.prev;

    if (!ans) {
        close_length_names(vb.var, NULL, e);
        JL_GC_POP();
        return 0;
    }

    // An internal `Intersect` meet node (see #61917) is exact for subtyping but
    // must not appear in a result type or static parameter (it is not a real
    // type). It only ever occurs as the top layer of `vb.ub`; over-approximate
    // it now, before `vb.ub` is used to build any result typevar below.
    vb.ub = widen_intersect(vb.ub);

    // If this variable was resolved to something concrete, just use that value for the
    // substitution below.
    if (vb.lb == vb.ub) {
        new_tvar = vb.lb;
    }

    // It is possible for bounds of outer existential vars to refer to universally qualified
    // inner vars. In this case, we should treat this variable as universally qualified over
    // the bounds at this point in future subtype queries. However, we need to do some work
    // to keep track that this situation happened to distinguish it from the case where
    // we have a free typevar in the input.
    jl_varbinding_t *outermost = NULL;
    for (jl_varbinding_t *btemp = vb.prev; btemp; btemp = btemp->prev)
        outermost = btemp;
    for (jl_varbinding_t *btemp = vb.prev; btemp; btemp = btemp->prev) {
        // a value that names the length of this variable, which then must be the only one
        ssize_t plus;
        int follows = btemp->lb == btemp->ub && jl_is_typevar(btemp->lb) && btemp->lb != (jl_value_t*)vb.var &&
                      named_length(btemp->lb, &plus, e) == (jl_value_t*)vb.var;
        if (!btemp->existential && !follows)
            continue;

        // TODO: This takes significant time
        int ub_has_var = jl_has_typevar(btemp->ub, vb.var);
        int lb_has_var = jl_has_typevar(btemp->lb, vb.var);

        jl_tvar_t *old_tvar = vb.var;
        // Rooted by `u` in `vb`'s frame
        JL_GC_PROMISE_ROOTED(old_tvar);
        if (ub_has_var || lb_has_var || follows) {
            if (btemp->depth0 != vb.depth0) {
                // If we've passed through an invariant constructor, the bounds of the outer var can never
                // be satisfied. Consider (ignoring normalization) Ref{T where T} <: Ref{S} where S. This ends
                // up as T<:S<:T. Since `T` is universally qualified over its bounds, this would require `S` to
                // take the full range. However, the `∃` qualifier needs a single value, so unless `T` is similarly
                // constrained, this is unsatisfiable.
                if (vb.lb != vb.ub) {
                    close_length_names(vb.var, NULL, e);
                    JL_GC_POP();
                    return 0;
                }
            }
            btemp->tainted_inner = 1;

            // We need to rename the typevar to prevent confusion. Ordinarily typevar identity conflicts
            // are taken care of by jl_rename_unionall, but of course if the tvar is not in the environment
            // anymore, that code path does not know that it needs to do any renaming.
            if (!new_tvar) {
                new_tvar = (jl_value_t*)jl_new_typevar(vb.var->name, vb.lb, vb.ub);
                if (outermost != NULL)
                    push_innervar(outermost, new_tvar);
            }
            if (ub_has_var)
                btemp->ub = jl_substitute_var(btemp->ub, old_tvar, (jl_value_t*)new_tvar);
            if (lb_has_var)
                btemp->lb = jl_substitute_var(btemp->lb, old_tvar, (jl_value_t*)new_tvar);
            if (follows && outermost != NULL)
                push_innervar(outermost, btemp->lb);
        }

        if (new_tvar && btemp->innervars != NULL) {
            jl_array_t *innervars = btemp->innervars;
            JL_GC_PUSH1(&innervars);
            for (size_t i = 0; i < jl_array_nrows(innervars); i++) {
                jl_tvar_t *ivar = (jl_tvar_t*)jl_array_ptr_ref(innervars, i);
                jl_value_t *lb = NULL;
                jl_value_t *ub = NULL;
                JL_GC_PUSH2(&lb, &ub);
                if (jl_has_typevar(ivar->lb, old_tvar)) {
                    lb = ivar->lb;
                    lb = jl_substitute_var(lb, old_tvar, (jl_value_t*)new_tvar);
                    jl_gc_write((jl_value_t*)ivar, ivar->lb, jl_value_t, lb);
                }
                if (jl_has_typevar(ivar->ub, old_tvar)) {
                    ub = ivar->ub;
                    ub = jl_substitute_var(ub, old_tvar, (jl_value_t*)new_tvar);
                    jl_gc_write((jl_value_t*)ivar, ivar->ub, jl_value_t, ub);
                }
                JL_GC_POP();
            }
            JL_GC_POP();
        }
    }

    close_length_names(vb.var, new_tvar, e);

    // fill variable values into `envout` up to `envsz`
    if (R && ans && e->envidx < e->envsz) {
        jl_value_t *lb = widened_lb;
        if (vb.pinned && has_existential_typevar(vb.lb, e) && !has_env_typevar(vb.ub, e))
            lb = vb.ub;
        // A var bound only through another variable's declared bounds (BOUND_PROXY)
        // need not be pinned by every call: matching `Type{<:Tuple{Vararg{E}}}`
        // against `Type{S} where S<:NInt` reaches `E` through `S`'s bound, but the
        // `S = Tuple{}` member leaves `E` unbound. So its retained covariant
        // occurrence count must not mark it defined. A fixed prefix on the left,
        // however, is present in every concrete member even when the tuple tail
        // length is free, so a statically constraining right-side element at that
        // position records `lb_required` while matching that tuple element.
        int eff_constrained = (vb.occurs_inv ||
            (cov_count(&vb) && u->var->lb == jl_bottom_type &&
             (vb.lb_certainty > BOUND_PROXY || vb.lb_required)));
        jl_value_t *val = subtype_unionall_envout_value(t, u, e, &vb, lb, &new_tvar,
                                                        eff_constrained);
        jl_value_t *oldval = e->envout[e->envidx];
        // if we try to assign different variable values (due to checking
        // multiple union members), consider the value unknown. Use AND
        // semantics on the `constrained` flag across iterations: the var is
        // constrained only if every iteration (i.e., every LHS union branch)
        // pinned it.
        if (oldval && !jl_egal(oldval, val)) {
            // Distinct spellings may still pin the same value: a plain value in
            // one branch, a pinned uncertainty marker (with its own fresh
            // typevar) in another. When both branches pin egal values, keep
            // the weaker (`==`-pinned marker) spelling rather than degrading
            // the variable to unbound.
            jl_value_t *oldrep = jl_sparam_defined_value(oldval);
            jl_value_t *newrep = jl_sparam_defined_value(val);
            if (oldrep != NULL && newrep != NULL && jl_egal(oldrep, newrep)) {
                if (!jl_is_svec(oldval))
                    e->envout[e->envidx] = val;
                // else keep oldval, which is already the marker spelling
            }
            else {
                int old_iter_constrained;
                if (jl_is_svec(oldval) && jl_svec_len((jl_svec_t*)oldval) == 2)
                    old_iter_constrained = jl_svecref(oldval, 1) == jl_true;
                else
                    old_iter_constrained = 1; // oldval is a concrete value: iter pinned var
                int new_iter_constrained;
                if (jl_is_svec(val) && jl_svec_len((jl_svec_t*)val) == 2)
                    new_iter_constrained = jl_svecref(val, 1) == jl_true;
                else
                    new_iter_constrained = 1;
                e->envout[e->envidx] = wrap_tvar_env((jl_value_t*)u->var,
                                                     old_iter_constrained && new_iter_constrained);
            }
        }
        else
            e->envout[e->envidx] = val;
        // TODO: substitute the value (if any) of this variable into previous envout entries
    }

    JL_GC_POP();
    return ans;
}

// check n <: (length of vararg type v)
static int check_vararg_length(jl_value_t *v, ssize_t n, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_value_t *N = jl_unwrap_vararg_num(v);
    // only do the check if N is free in the tuple type's last parameter
    if (N) {
        jl_value_t *nn = jl_box_long(n);
        JL_GC_PUSH1(&nn);
        e->invdepth++;
        int ans = subtype(nn, N, e, PARAM_INVARIANT) && subtype(N, nn, e, PARAM_NONE);
        e->invdepth--;
        JL_GC_POP();
        if (!ans)
            return 0;
    }
    return 1;
}

static int forall_exists_equal(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT;

// Whether the length `x` can be `more` more than the length `y`, whatever those are that are not existential.
static int subtype_lengths(jl_value_t *x, jl_value_t *y, ssize_t more, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (!(jl_is_typevar(x) || jl_is_long(x)) || !(jl_is_typevar(y) || jl_is_long(y)))
        return 0;
    int xinner = 0, yinner = 0;
    if (jl_is_typevar(x))
        record_var_occurrence(lookup(e, (jl_tvar_t*)x), e, PARAM_INVARIANT);
    if (jl_is_typevar(y))
        record_var_occurrence(lookup(e, (jl_tvar_t*)y), e, PARAM_INVARIANT);
    jl_length_t a = length_of(x, e), b = length_of(y, e);
    a.plus -= more;
    if (a.var == b.var)
        return a.plus == b.plus;
    if (a.var != NULL && a.vb == NULL)
        lookup_binding(e, (jl_tvar_t*)a.var, &xinner);
    if (b.var != NULL && b.vb == NULL)
        lookup_binding(e, (jl_tvar_t*)b.var, &yinner);
    // skip the check for closed variables during intersection, like var_lt and var_gt
    if ((xinner || yinner) && e->intersection && !e->for_all)
        return 1;
    int setx = a.vb != NULL && a.vb->existential, sety = b.vb != NULL && b.vb->existential;
    if (!setx && !sety)
        return 0;
    if (a.vb != NULL && b.vb != NULL && ((setx && sety) || e->intersection))
        setx = !var_outside(e, (jl_tvar_t*)a.var, (jl_tvar_t*)b.var);
    ssize_t plus = b.plus - a.plus;
    a.plus = -plus;
    b.plus = plus;
    return setx ? set_length(a.vb, b, e) : set_length(b.vb, a, e);
}

// The number of elements of `tail` without the first `skip`.
static jl_length_t elements_after(jl_value_t *tail, ssize_t skip, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    jl_length_t len = { NULL, NULL, 0 };
    jl_value_t *n = jl_unwrap_vararg_num(tail);
    if (n != NULL)
        len = length_of(n, e);
    len.plus -= skip > 0 ? skip : 0;
    return len;
}

// Whether two tails go on where both have started: in no case (0), in all that this branch looks at (1), or this is open (-1).
static int tails_go_on(jl_value_t *xi, jl_value_t *yi, ssize_t offset, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    int known = -1;
    for (int R = 0; R < 2; R++) {
        jl_value_t *tail = R ? yi : xi;
        if (jl_unwrap_vararg_num(tail) == NULL)
            continue;
        jl_length_t len = elements_after(tail, R ? -offset : offset, e);
        if (len.var == NULL)
            return len.plus > 0;
        if (len.vb != NULL && (len.vb->min_length > -len.plus || len.vb->from > -len.plus))
            known = 1;
    }
    return known;
}

static int subtype_tuple_varargs(
    jl_vararg_t *vtx, jl_vararg_t *vty,
    jl_value_t *lastx, jl_value_t *lasty,
    size_t vx, size_t vy, size_t x_reps,
    jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT
{
    jl_value_t *xp0 = jl_unwrap_vararg(vtx); jl_value_t *xp1 = jl_unwrap_vararg_num(vtx);
    jl_value_t *yp0 = jl_unwrap_vararg(vty); jl_value_t *yp1 = jl_unwrap_vararg_num(vty);

    jl_length_t xl = { NULL, NULL, 0 }, yl = { NULL, NULL, 0 };
    if (xp1)
        xl = length_of(xp1, e);
    if (yp1)
        yl = length_of(yp1, e);

    if (!xp1) {
        // Unconstrained on the left, constrained on the right
        if (yp1 && yl.var == NULL)
            return 0;
    }
    else if (xl.var == NULL && xl.plus + 1 == vx) {
        // LHS is exhausted. We're a subtype if the RHS is either
        // exhausted as well or unbounded (in which case we need to
        // set it to 0).
        if (yp1 && yl.var == NULL)
            return yl.plus + 1 == vy;
        // We can skip the subtype check, but we still
        // need to make sure to constrain the length of y
        // to 0.
        goto constrain_length;
    }
    if (e->intersection && xl.vb != NULL && xl.vb->existential) {
        int known = tails_go_on((jl_value_t*)vtx, (jl_value_t*)vty, (ssize_t)vx - (ssize_t)vy, e);
        int closed = !jl_has_free_typevars(xp0) && !jl_has_free_typevars(yp0);
        int empty = !known;
        if (known < 0)
            empty = closed ? !jl_subtype(xp0, yp0) : pick_union_decision(e, 1);
        if (empty)
            return check_vararg_length((jl_value_t*)vtx, vx - 1, e) && check_vararg_length((jl_value_t*)vty, vy - 1, e);
    }
    {
        int x_same = vx > 1 || (lastx && obviously_egal(xp0, lastx));
        int y_same = vy > 1 || (lasty && obviously_egal(yp0, lasty));
        // keep track of number of consecutive identical subtyping
        x_reps = y_same && x_same ? x_reps + 1 : 1;
        if (x_reps > 2) {
            // an identical type on the left doesn't need to be compared to the same
            // element type on the right more than twice.
        }
        else if (x_same && e->Runions.depth == 0 && y_same &&
            !jl_has_free_typevars(xp0) && !jl_has_free_typevars(yp0)) {
            // fast path for repeated elements
        }
        else if ((e->Runions.depth == 0 ? !jl_has_free_typevars(xp0) : jl_is_concrete_type(xp0)) && !jl_has_free_typevars(yp0)) {
            // fast path for separable sub-formulas
            if (!jl_subtype(xp0, yp0))
                return 0;
        }
        else {
            // in Vararg{T1} <: Vararg{T2}, need to check subtype twice to
            // simulate the possibility of multiple arguments, which is needed
            // to implement the diagonal rule correctly.
            if (!subtype(xp0, yp0, e, param)) return 0;
            if (x_reps < 2 && !subtype(xp0, yp0, e, PARAM_COVARIANT)) return 0;
        }
    }
constrain_length:
    if (!yp1) {
        return 1;
    }
    if (!xp1) {
        // this could have changed as a result of the subtype call above
        yl = length_of(yp1, e);
        if (yl.var == NULL) {
            // The length of the x tuple is unconstrained, but the
            // length of the y tuple is now fixed
            return 0;
        }

        jl_varbinding_t *ylv = jl_is_typevar(yp1) ? lookup(e, (jl_tvar_t*)yp1) : NULL;
        if (ylv) {
            if (ylv->depth0 != e->invdepth ||
                ylv->lb != jl_bottom_type ||
                ylv->ub != (jl_value_t *)jl_any_type)
                return 0;
            ylv->intvalued = 1;
        }
        // set lb to Any. Since `intvalued` is set, we'll interpret that
        // appropriately.
        e->invdepth++;
        int ans = subtype((jl_value_t*)jl_any_type, yp1, e, PARAM_INVARIANT);
        e->invdepth--;
        return ans;
    }

    // Vararg{T,N} <: Vararg{T2,N2}; equate N and N2
    e->invdepth++;
    JL_GC_PUSH2(&xp1, &yp1);
    int ans;
    jl_varbinding_t *bxp1 = jl_is_typevar(xp1) ? lookup(e, (jl_tvar_t *)xp1) : NULL;
    jl_varbinding_t *byp1 = jl_is_typevar(yp1) ? lookup(e, (jl_tvar_t *)yp1) : NULL;
    if (bxp1)
        bxp1->intvalued = 1;
    if (byp1)
        byp1->intvalued = 1;
    // this could have changed as a result of the subtype calls above
    xl = length_of(xp1, e);
    yl = length_of(yp1, e);
    if (xl.var == NULL && yl.var == NULL)
        ans = xl.plus - (ssize_t)vx == yl.plus - (ssize_t)vy;
    else if (xl.var == NULL && xl.plus + (ssize_t)vy < (ssize_t)vx)
        ans = 0;
    else if (yl.var == NULL && yl.plus + (ssize_t)vx < (ssize_t)vy)
        ans = 0;
    else if (xl.var == NULL)
        ans = forall_exists_equal(xp1 = jl_box_long(xl.plus + vy - vx), yp1, e);
    else if (yl.var == NULL)
        ans = forall_exists_equal(xp1, yp1 = jl_box_long(yl.plus + vx - vy), e);
    else if (vx == vy)
        ans = forall_exists_equal(xp1, yp1, e);
    else
        ans = subtype_lengths(xp1, yp1, (ssize_t)vx - (ssize_t)vy, e);
    JL_GC_POP();
    e->invdepth--;
    return ans;
}

static int subtype_tuple_tail(jl_datatype_t *xd, jl_datatype_t *yd, int8_t R, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT
{
    size_t lx = jl_nparams(xd);
    size_t ly = jl_nparams(yd);
    size_t i = 0, j = 0, vx = 0, vy = 0, x_reps = 1;
    jl_value_t *lastx = NULL, *lasty = NULL;
    jl_value_t *xi = NULL, *yi = NULL;

    for (;;) {
        if (i < lx) {
            xi = jl_tparam(xd, i);
            if (i == lx-1 && (vx || jl_is_vararg(xi))) {
                vx += 1;
            }
        }

        if (j < ly) {
            yi = jl_tparam(yd, j);
            if (j == ly-1 && (vy || jl_is_vararg(yi))) {
                vy += 1;
            }
        }

        if (i >= lx)
            break;

        int all_varargs = vx && vy;
        if (!all_varargs && vy == 1) {
            if (jl_unwrap_vararg(yi) == (jl_value_t*)jl_any_type) {
                // Tuple{...} <: Tuple{..., Vararg{Any, _}}
                // fast path all the type checks away
                xi = jl_tparam(xd, lx-1);
                if (jl_is_vararg(xi)) {
                    all_varargs = 1;
                    // count up to lx-2 rather than lx-1.
                    vy += lx - i - 1;
                    vx = 1;
                } else {
                    break;
                }
            }
        }

        if (all_varargs) {
            // Tuple{..., Vararg{xi, _}} <: Tuple{..., Vararg{yi, _}}
            return subtype_tuple_varargs(
                (jl_vararg_t*)xi,
                (jl_vararg_t*)yi,
                lastx, lasty,
                vx, vy, x_reps, e, param);
        }

        if (j >= ly)
            return !!vx;

        xi = vx ? jl_unwrap_vararg(xi) : xi;
        yi = vy ? jl_unwrap_vararg(yi) : yi;
        int required_lhs_element = !vx && param == PARAM_COVARIANT;
        int x_same = vx > 1 || (lastx && obviously_egal(xi, lastx));
        int y_same = vy > 1 || (lasty && obviously_egal(yi, lasty));
        // keep track of number of consecutive identical subtyping
        x_reps = y_same && x_same ? x_reps + 1 : 1;
        if (x_reps > 2) {
            // an identical type on the left doesn't need to be compared to the same
            // element type on the right more than twice.
        }
        else if (x_same && e->Runions.depth == 0 &&
            ((y_same && !jl_has_free_typevars(xi) && !jl_has_free_typevars(yi)) ||
             (yi == lastx && !vx && vy && jl_is_concrete_type(xi)))) {
            // fast path for repeated elements
        }
        else if ((e->Runions.depth == 0 ? !jl_has_free_typevars(xi) : jl_is_concrete_type(xi)) && !jl_has_free_typevars(yi)) {
            // fast path for separable sub-formulas
            int sub = jl_subtype(xi, yi);
            if (!sub)
                return 0;
        }
        else {
            int sub = subtype(xi, yi, e, param);
            if (!sub)
                return 0;
        }
        if (required_lhs_element)
            mark_required_tuple_element(e, yi);
        lastx = xi; lasty = yi;
        if (i < lx-1 || !vx)
            i++;
        if (j < ly-1 || !vy)
            j++;
    }

    if (vy && !vx && lx+1 >= ly) {
        // in Tuple{...,tn} <: Tuple{...,Vararg{T,N}}, check (lx+1-ly) <: N
        if (!check_vararg_length(yi, lx+1-ly, e))
            return 0;
    }
    assert((lx + vx == ly + vy) || (vy && (lx >= (vx ? ly : (ly-1)))));
    return 1;
}

static int subtype_tuple(jl_datatype_t *xd, jl_datatype_t *yd, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT
{
    // Check tuple compatibility based on tuple length only (fastpath)
    size_t lx = jl_nparams(xd);
    size_t ly = jl_nparams(yd);

    if (lx == 0 && ly == 0)
        return 1;

    jl_vararg_kind_t vvx = JL_VARARG_NONE;
    jl_vararg_kind_t vvy = JL_VARARG_NONE;
    jl_varbinding_t *xbb = NULL;
    jl_value_t *xva = NULL, *yva = NULL;
    if (lx > 0) {
        xva = jl_tparam(xd, lx-1);
        vvx = jl_vararg_kind(xva);
        if (vvx == JL_VARARG_BOUND)
            xbb = lookup(e, (jl_tvar_t *)jl_unwrap_vararg_num(xva));
    }
    if (ly > 0) {
        yva = jl_tparam(yd, ly-1);
        vvy = jl_vararg_kind(yva);
    }
    if (vvx != JL_VARARG_NONE && vvx != JL_VARARG_INT &&
        (!xbb || !jl_is_long(xbb->lb))) {
        if (vvx == JL_VARARG_UNBOUND || (xbb && !xbb->existential)) {
            // Unbounded on the LHS, bounded on the RHS
            if (vvy == JL_VARARG_NONE || vvy == JL_VARARG_INT)
                return 0;
            else if (lx < ly) // Unbounded includes N == 0
                return 0;
        }
        else if (vvy == JL_VARARG_NONE && !check_vararg_length(xva, ly+1-lx, e)) {
            return 0;
        }
    }
    else {
        size_t nx = lx;
        if (vvx == JL_VARARG_INT)
            nx += jl_vararg_length(xva) - 1;
        else if (xbb && jl_is_long(xbb->lb))
            nx += jl_unbox_long(xbb->lb) - 1;
        else
            assert(vvx == JL_VARARG_NONE);
        size_t ny = ly;
        if (vvy == JL_VARARG_INT)
            ny += jl_vararg_length(yva) - 1;
        else if (vvy != JL_VARARG_NONE)
            ny -= 1;
        if (vvy == JL_VARARG_NONE || vvy == JL_VARARG_INT) {
            if (nx != ny)
                return 0;
        }
        else {
            if (ny > nx)
                return 0;
        }
    }

    if (param == PARAM_NONE) param = PARAM_COVARIANT;
    int ans = subtype_tuple_tail(xd, yd, 0, e, param);
    return ans;
}

static int try_subtype_by_bounds(jl_value_t *a, jl_value_t *b, jl_stenv_t *e);
static int subtype_by_bounds(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_NOTSAFEPOINT;

// --- kind cover of a `Type{T}` (`TypeEq`) parameter -------------------------
//
// `Type{T}` denotes every type `U` with `U == T` (mutual subtyping), lifted
// into the type domain, so `Type{T} <: S` iff `isa(U, S)` for every such `U`
// (#33136, #62141). Distinct representatives of the same `==`-class generally
// carry different type tags: `Tuple{S} where S<:Int == Tuple{Int}` is a
// `UnionAll`, `Union{Tuple{Int},Tuple{String}} == Tuple{Union{Int,String}}` is
// a `Union`, and bound-pinned spellings like `Vector{S} where Int<:S<:Int`
// exist for every class (whether a particular constructor normalizes them away
// is incidental, so we treat `UnionAll` representatives as present in every
// class). `typeeq_kind_mask` computes a superset of the type tags of the
// members of `T`'s `==`-class; `Type{T} <: y` then requires every kind in the
// mask to be a subtype of `y`.
//
// The one exemption is `Union{}` itself: the runtime globally normalizes every
// spelling of the empty bottom type to the unique bottom object (`Tuple` types
// with `Union{}` parameters collapse, `T where T<:S` returns its bound, union
// components absorb), so `{U : U == Union{}}` is `{Union{}}` exactly and
// `Type{Union{}} == TypeofBottom` remains true. Consequently `TypeofBottom`
// and `Type{Union{}}` are two spellings of one class, and each one's tag
// appears in the mask of the other.
//
// The mask over-approximates: a spurious kind only makes `Type{T} <: y`
// (soundly) fail more often. For exotic spellings this can reject subtypings
// that hold for the canonical spelling of the same class; subtyping was
// already incomplete for such spellings.

#define TYPEEQ_KIND_BOTTOM   1  // TypeofBottom
#define TYPEEQ_KIND_DATATYPE 2
#define TYPEEQ_KIND_UNION    4
#define TYPEEQ_KIND_UNIONALL 8
#define TYPEEQ_KIND_TYPEEQ   16
#define TYPEEQ_KIND_TYPEEGAL 32
#define TYPEEQ_KIND_ALL      63

static int count_occurs(jl_value_t *t, jl_tvar_t *v) JL_NOTSAFEPOINT;

// typevars bound by unionalls inside the parameter itself, as opposed to free
// typevars from the outer environment (which range over instantiations)
// may a value of covariant position `p` be `==` to a union of multiple
// incomparable components, so that a `Tuple` around it splits into a `Union`
// (`Tuple{Union{Int,String}} == Union{Tuple{Int},Tuple{String}}`)?
static int typeeq_splittable(jl_value_t *p, typeeq_varctx_t *env) JL_NOTSAFEPOINT
{
    if (jl_is_uniontype(p))
        return 1;
    if (jl_is_vararg(p))
        // `Tuple{Vararg{T}} == Union{Tuple{}, Tuple{T, Vararg{T}}}` (a length
        // split); fixed-length varargs were expanded at construction time
        return 1;
    if (jl_is_typevar(p)) {
        typeeq_varctx_t *ctx = typeeq_lookup_var(env, (jl_tvar_t*)p);
        if (ctx != NULL && ctx->pinned)
            return typeeq_splittable(((jl_tvar_t*)p)->lb, env);
        jl_value_t *ub = ((jl_tvar_t*)p)->ub;
        // a var can range over (or instantiate to) union values unless its
        // upper bound is concrete
        if (jl_has_free_typevars(ub) || !jl_is_concrete_type(ub))
            return 1;
        return typeeq_splittable(ub, env);
    }
    if (jl_is_unionall(p)) {
        jl_unionall_t *u = (jl_unionall_t*)p;
        typeeq_varctx_t ctx = { u->var, u->var->lb == u->var->ub, env };
        return typeeq_splittable(u->body, &ctx);
    }
    if (jl_is_datatype(p)) {
        if (((jl_datatype_t*)p)->name == jl_tuple_typename) {
            size_t i, np = jl_nparams(p);
            for (i = 0; i < np; i++) {
                if (typeeq_splittable(jl_tparam(p, i), env))
                    return 1;
            }
        }
        return 0;
    }
    // `TypeEq`/`TypeEgal` wrappers are invariant in their parameter; remaining
    // values (numbers, symbols) are not types
    return 0;
}

// may some instantiation of `p` be the empty bottom type? Only typevars from
// the outer environment can cause this: a `Union{}` instantiation of a
// parameter-local existential var contributes an empty piece to a fixed type
// rather than changing which type it is.
static int typeeq_bottomable(jl_value_t *p, typeeq_varctx_t *env) JL_NOTSAFEPOINT
{
    if (p == jl_bottom_type)
        return 1;
    if (jl_is_typevar(p)) {
        typeeq_varctx_t *ctx = typeeq_lookup_var(env, (jl_tvar_t*)p);
        if (ctx != NULL)
            return ctx->pinned ? typeeq_bottomable(((jl_tvar_t*)p)->lb, env) : 0;
        jl_value_t *lb = ((jl_tvar_t*)p)->lb;
        return lb == jl_bottom_type || jl_is_typevar(lb);
    }
    if (jl_is_uniontype(p)) {
        return typeeq_bottomable(((jl_uniontype_t*)p)->a, env) &&
               typeeq_bottomable(((jl_uniontype_t*)p)->b, env);
    }
    if (jl_is_unionall(p)) {
        jl_unionall_t *u = (jl_unionall_t*)p;
        typeeq_varctx_t ctx = { u->var, u->var->lb == u->var->ub, env };
        return typeeq_bottomable(u->body, &ctx);
    }
    if (jl_is_datatype(p) && ((jl_datatype_t*)p)->name == jl_tuple_typename) {
        size_t i, np = jl_nparams(p);
        for (i = 0; i < np; i++) {
            jl_value_t *pi = jl_tparam(p, i);
            // a `Union{}` instantiation of a `Vararg` element admits length 0
            // instead of collapsing the tuple
            if (!jl_is_vararg(pi) && typeeq_bottomable(pi, env))
                return 1;
        }
    }
    return 0;
}

// are all components of `t` (a union) datatypes or `Type` wrappers? A typevar
// or unionall component absorbs differently per instantiation, making the
// class of the union too unstable to bound (e.g. `Union{Int,String,T}` is
// `==` to the DataType `Any` when `T == Any`).
static int typeeq_union_arms_stable(jl_value_t *t) JL_NOTSAFEPOINT
{
    if (jl_is_uniontype(t))
        return typeeq_union_arms_stable(((jl_uniontype_t*)t)->a) &&
               typeeq_union_arms_stable(((jl_uniontype_t*)t)->b);
    return jl_is_datatype(t) || jl_is_typeeq(t) || jl_is_typeegal(t);
}

// do all components of `t` (a union) unwrap to `Tuple` datatypes? Unions of
// tuples may refold into a single `Tuple` DataType representative
// (`Union{Tuple{Int},Tuple{String}} == Tuple{Union{Int,String}}`).
static int typeeq_all_tuplish(jl_value_t *t) JL_NOTSAFEPOINT
{
    while (jl_is_unionall(t))
        t = ((jl_unionall_t*)t)->body;
    if (jl_is_uniontype(t))
        return typeeq_all_tuplish(((jl_uniontype_t*)t)->a) &&
               typeeq_all_tuplish(((jl_uniontype_t*)t)->b);
    return jl_is_datatype(t) && ((jl_datatype_t*)t)->name == jl_tuple_typename;
}

static int typeeq_kind_mask1(jl_value_t *t, typeeq_varctx_t *env) JL_NOTSAFEPOINT
{
    if (t == jl_bottom_type)
        return TYPEEQ_KIND_BOTTOM;
    if (jl_is_typevar(t)) {
        typeeq_varctx_t *ctx = typeeq_lookup_var(env, (jl_tvar_t*)t);
        if (ctx != NULL) {
            if (ctx->pinned)
                return typeeq_kind_mask1(((jl_tvar_t*)t)->lb, env);
            // a parameter-local `S where lb<:S<:ub` with a bare-var body
            // denotes the class of `ub`
            return typeeq_kind_mask1(((jl_tvar_t*)t)->ub, env);
        }
        // a bare environment var is handled by the typevar rules instead
        return TYPEEQ_KIND_ALL;
    }
    if (jl_is_typeeq(t)) {
        // members are `Type{X}` objects; if the parameter can instantiate to
        // `Union{}`, the class also contains the `TypeofBottom` DataType
        // (`Type{Union{}} == TypeofBottom`, the bottom object being unique).
        // A typevar parameter additionally admits the nominal `AnyType`
        // DataType: `(Type{S} where S) == AnyType` when `S` spans all types.
        int mask = TYPEEQ_KIND_TYPEEQ;
        jl_value_t *tp = jl_typeeq_T(t);
        if (jl_is_typevar(tp) || typeeq_bottomable(tp, env))
            mask |= TYPEEQ_KIND_DATATYPE;
        return mask;
    }
    if (jl_is_typeegal(t))
        return TYPEEQ_KIND_TYPEEGAL;
    if (jl_is_datatype(t)) {
        jl_datatype_t *dt = (jl_datatype_t*)t;
        if (dt == jl_typeofbottom_type)
            // `TypeofBottom == Type{Union{}}`, whose object is `TypeEq`-kinded
            return TYPEEQ_KIND_DATATYPE | TYPEEQ_KIND_TYPEEQ;
        int mask = TYPEEQ_KIND_DATATYPE;
        if (dt->name == jl_tuple_typename) {
            size_t i, np = jl_nparams(t);
            for (i = 0; i < np; i++) {
                jl_value_t *pi = jl_tparam(t, i);
                if (typeeq_splittable(pi, env))
                    mask |= TYPEEQ_KIND_UNION;
                if (!jl_is_vararg(pi) && typeeq_bottomable(pi, env))
                    mask |= TYPEEQ_KIND_BOTTOM;
            }
        }
        return mask;
    }
    if (jl_is_uniontype(t)) {
        jl_uniontype_t *u = (jl_uniontype_t*)t;
        if (!typeeq_union_arms_stable(t))
            return TYPEEQ_KIND_ALL;
        int mask = TYPEEQ_KIND_UNION;
        if (typeeq_all_tuplish(t))
            mask |= TYPEEQ_KIND_DATATYPE;
        // instantiating a free var can collapse the union: a component may
        // become empty or absorb into another (`Union{Ref{T},Ref{Int}}` is the
        // DataType `Ref{Int}` when `T == Int`), leaving the class of any
        // subset of the components (of `Union{}` itself if all become empty)
        int collapse = jl_has_free_typevars(t);
        int abot = typeeq_bottomable(u->a, env);
        int bbot = typeeq_bottomable(u->b, env);
        if (abot || collapse)
            mask |= typeeq_kind_mask1(u->b, env);
        if (bbot || collapse)
            mask |= typeeq_kind_mask1(u->a, env);
        if (abot && bbot)
            mask |= TYPEEQ_KIND_BOTTOM;
        return mask;
    }
    if (jl_is_unionall(t)) {
        jl_unionall_t *u = (jl_unionall_t*)t;
        if (u->var->lb == u->var->ub) {
            // a pinned var is equivalent to substituting its bound
            typeeq_varctx_t ctx = { u->var, 1, env };
            return typeeq_kind_mask1(u->body, &ctx);
        }
        // Try the "wrapper-like" shape: every non-pinned var has `lb === Union{}`
        // and closed bounds and occurs exactly once, directly as a parameter of
        // a nominal (non-Tuple) core -- e.g. `Vector` = `Array{T,1} where T`.
        // No `DataType` or `Union` can be `==` to such a type: a mutual-subtype
        // candidate would have to match that invariant parameter for every
        // instantiation of a var that ranges over at least two distinct
        // classes. Its class then consists of `UnionAll` representatives only.
        jl_value_t *core = t;
        int wrapperlike = 1;
        while (jl_is_unionall(core)) {
            jl_tvar_t *v = ((jl_unionall_t*)core)->var;
            jl_value_t *body = ((jl_unionall_t*)core)->body;
            if (v->lb != v->ub &&
                (v->lb != jl_bottom_type || jl_has_free_typevars(v->ub) ||
                 count_occurs(body, v) != 1)) {
                wrapperlike = 0;
                break;
            }
            core = body;
        }
        if (wrapperlike && jl_is_datatype(core) &&
            ((jl_datatype_t*)core)->name != jl_tuple_typename &&
            (jl_datatype_t*)core != jl_typeofbottom_type) {
            // each non-pinned var must appear directly as a parameter of the core
            jl_value_t *w = t;
            size_t i, np = jl_nparams(core);
            while (jl_is_unionall(w)) {
                jl_tvar_t *v = ((jl_unionall_t*)w)->var;
                if (v->lb != v->ub) {
                    for (i = 0; i < np; i++) {
                        if (jl_tparam(core, i) == (jl_value_t*)v)
                            break;
                    }
                    if (i == np) {
                        wrapperlike = 0;
                        break;
                    }
                }
                w = ((jl_unionall_t*)w)->body;
            }
            if (wrapperlike)
                return 0; // `UnionAll` representatives only
        }
        // conservative: analyze the body with the var ranging over its bounds
        typeeq_varctx_t ctx = { u->var, 0, env };
        return typeeq_kind_mask1(u->body, &ctx);
    }
    return TYPEEQ_KIND_ALL; // non-type (defensive)
}

// superset of the type tags (kinds) of the members of the `==`-class of `t`,
// the parameter of a `Type{t}`; free typevars of `t` range over their
// instantiations, but `t` itself must not be a bare typevar
static int typeeq_kind_mask(jl_value_t *t) JL_NOTSAFEPOINT
{
    if (t == jl_bottom_type)
        return TYPEEQ_KIND_BOTTOM; // the bottom object is unique (see above)
    return TYPEEQ_KIND_UNIONALL | typeeq_kind_mask1(t, NULL);
}

// is the kind datatype `k` (whose supertype chain is `k <: AnyType <: Any` and
// which has no parameters or subtypes) a subtype of the datatype `y`?
static int typeeq_kind_le(jl_datatype_t *k, jl_value_t *y) JL_NOTSAFEPOINT
{
    if (!jl_is_datatype(y))
        return 0;
    jl_datatype_t *yd = (jl_datatype_t*)y;
    while (k != jl_any_type) {
        if (k == yd)
            return 1;
        k = jl_atomic_load_relaxed(&k->super);
    }
    return yd == jl_any_type;
}

static const int typeeq_kind_bits[6] = {
    TYPEEQ_KIND_BOTTOM, TYPEEQ_KIND_DATATYPE, TYPEEQ_KIND_UNION,
    TYPEEQ_KIND_UNIONALL, TYPEEQ_KIND_TYPEEQ, TYPEEQ_KIND_TYPEEGAL
};

static jl_datatype_t *typeeq_kind_datatype(int bit) JL_NOTSAFEPOINT
{
    switch (bit) {
    case TYPEEQ_KIND_BOTTOM:   return jl_typeofbottom_type;
    case TYPEEQ_KIND_DATATYPE: return jl_datatype_type;
    case TYPEEQ_KIND_UNION:    return jl_uniontype_type;
    case TYPEEQ_KIND_UNIONALL: return jl_unionall_type;
    case TYPEEQ_KIND_TYPEEQ:   return jl_typeeq_type;
    default:                   assert(bit == TYPEEQ_KIND_TYPEEGAL);
                               return jl_typeegal_type;
    }
}

// Resolve a `Type{T}` typevar parameter whose bounds pin it to a single
// `==`-class: `T where lb<:T<:ub` with `lb == ub` ranges over exactly the
// class of `lb`, so `Type{T} where DataType<:T<:DataType` answers like
// `Type{DataType}` (the pair from #33136). Bounds equal only up to `==` (not
// `===`) pin just the same. A genuinely non-collapsing range instead admits
// `Union` values strictly between the bounds, so nothing sharper than the
// conservative all-kinds answer is sound for it.
static jl_value_t *typeeq_unpin_tvar(jl_value_t *tp0 JL_PROPAGATES_ROOT) JL_CANSAFEPOINT
{
    while (jl_is_typevar(tp0)) {
        jl_value_t *lb = ((jl_tvar_t*)tp0)->lb;
        jl_value_t *ub = ((jl_tvar_t*)tp0)->ub;
        if (lb != ub) {
            if (jl_has_free_typevars(lb) || jl_has_free_typevars(ub) ||
                !jl_types_equal(lb, ub))
                break;
        }
        tp0 = lb;
    }
    return tp0;
}

// do all kinds in `mask` lie in the datatype `y`? (the `Type{T} <: y` rule)
static int typeeq_mask_le(int mask, jl_value_t *y) JL_NOTSAFEPOINT
{
    int i;
    for (i = 0; i < 6; i++) {
        if ((mask & typeeq_kind_bits[i]) &&
            !typeeq_kind_le(typeeq_kind_datatype(typeeq_kind_bits[i]), y))
            return 0;
    }
    return 1;
}

// does some kind in `mask` lie in `y`? (`Type{T} ∩ y` nonemptiness)
static int typeeq_mask_meets(int mask, jl_value_t *y) JL_NOTSAFEPOINT
{
    int i;
    for (i = 0; i < 6; i++) {
        if ((mask & typeeq_kind_bits[i]) &&
            typeeq_kind_le(typeeq_kind_datatype(typeeq_kind_bits[i]), y))
            return 1;
    }
    return 0;
}

// collect the components of the union `y` that have no free typevars;
// components beyond `cap` are dropped (making the caller's check conservative)
static void typeeq_collect_closed_components(jl_value_t *y, jl_value_t **out, size_t *n, size_t cap) JL_NOTSAFEPOINT
{
    if (jl_is_uniontype(y)) {
        typeeq_collect_closed_components(((jl_uniontype_t*)y)->a, out, n, cap);
        typeeq_collect_closed_components(((jl_uniontype_t*)y)->b, out, n, cap);
        return;
    }
    if (*n < cap && !jl_has_free_typevars(y))
        out[(*n)++] = y;
}

// `Type{tp0} <: y` for a union `y`: check the kind cover against the union of
// the closed components of `y`. The members of a `Type{T}` straddle several
// kinds, so a subtyping like `Type{Int} <: Union{DataType,UnionAll}` can hold
// without holding for any single branch. Components with free typevars are
// left out: the cover holding over the closed components alone proves the
// subtyping without constraining any variable, just as the per-branch
// decomposition proves it by choosing a var-free branch.
static int typeeq_subtype_kind_cover(jl_value_t *tp0, jl_value_t *y) JL_CANSAFEPOINT
{
    int mask = typeeq_kind_mask(tp0);
    jl_value_t *kinds[6];
    size_t n = 0;
    int i;
    for (i = 0; i < 6; i++) {
        if (mask & typeeq_kind_bits[i])
            kinds[n++] = (jl_value_t*)typeeq_kind_datatype(typeeq_kind_bits[i]);
    }
    jl_value_t *closed[32];
    size_t nc = 0;
    typeeq_collect_closed_components(y, closed, &nc, sizeof(closed) / sizeof(closed[0]));
    if (nc == 0)
        return 0;
    jl_value_t *cover = NULL, *target = NULL;
    JL_GC_PUSH2(&cover, &target);
    cover = jl_type_union(kinds, n);
    target = jl_type_union(closed, nc);
    int ans = jl_subtype(cover, target);
    JL_GC_POP();
    return ans;
}

// quick scan: does the union `y` contain a kind (or `AnyType`) component, so
// that the kind-cover check above can possibly succeed?
static int union_has_kind_component(jl_value_t *y) JL_NOTSAFEPOINT
{
    if (jl_is_uniontype(y))
        return union_has_kind_component(((jl_uniontype_t*)y)->a) ||
               union_has_kind_component(((jl_uniontype_t*)y)->b);
    return is_kind_or_anytype(y);
}

// Does `t` contain a typevar with a binding in the environment `e` (i.e. one
// introduced by a `where` enclosing this query)? A `Type{T}` parameter whose
// free typevars are all dangling instead is a dispatch key for one specific
// (open) type object (`jl_inst_arg_tuple_type` keys type values by egality
// these days, but such a key can still be spelled directly) and is matched
// like that value: pinned to its type tag, `==`-compared as a `Type` (the same
// hybrid `typekeyvalue_eq` uses). Method signatures always bind their vars, so
// they still get the sound `==`-class semantics.
typedef struct {
    jl_stenv_t *e;
    typeeq_varctx_t *wenv;
} typeeq_vars_bound_ctx_t;

static int typeeq_var_bound_visit(jl_value_t *t, int pos, jl_typeenv_t *binders, void *ctx_) JL_NOTSAFEPOINT
{
    typeeq_vars_bound_ctx_t *ctx = (typeeq_vars_bound_ctx_t*)ctx_;
    if (jl_is_typevar(t)) {
        int inner = 0;
        return lookup_binding(ctx->e, (jl_tvar_t*)t, &inner) != NULL || inner ||
               typeeq_lookup_var(ctx->wenv, (jl_tvar_t*)t) != NULL;
    }
    // not `jl_is_known_closed`: inner binders count here, so skipping a closed
    // UnionAll would make the answer depend on whether its memo is set
    if (jl_is_datatype(t) && !((jl_datatype_t*)t)->hasfreetypevars)
        return -1;
    return 0;
}

JL_TYPE_WALKER(typeeq_vars_bound_walk, typeeq_var_bound_visit)

static int typeeq_vars_bound_in_env(jl_value_t *t, jl_stenv_t *e, typeeq_varctx_t *wenv) JL_NOTSAFEPOINT
{
    typeeq_vars_bound_ctx_t ctx = { e, wenv };
    return typeeq_vars_bound_walk(t, 0, NULL, &ctx);
}

// is `t` an internal single-object dispatch key: an open type whose free
// typevars are all dangling in this query (see `typeeq_vars_bound_in_env`)?
static int typeeq_is_dangling_key(jl_value_t *t, jl_stenv_t *e, typeeq_varctx_t *wenv) JL_NOTSAFEPOINT
{
    return jl_has_free_typevars(t) && !typeeq_vars_bound_in_env(t, e, wenv);
}

static int subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param)
{
    if (jl_is_uniontype(x)) {
        if (obviously_egal(x, y))
            return 1;
        if (e->Runions.depth == 0 && jl_is_typevar(y) && !jl_has_free_typevars(x)) {
            // Similar to fast path for repeated elements: if there have been no outer
            // unions on the right, and the right side is a typevar, then we can handle the
            // typevar first before picking a union element, under the theory that it may
            // be easy to match or reject this whole union in comparing and setting the lb
            // and ub of the variable binding, without needing to examine each element.
            // However, if x contains any free typevars, then each element with a free
            // typevar must be handled separately from the union of all elements without
            // free typevars, since the typevars presence might lead to those elements
            // getting eliminated (omit_bad_union) or degenerate (Union{Ptr{T}, Ptr}) or
            // combined (Union{T, S} where {T, S <: T}).
            jl_tvar_t *yvar = (jl_tvar_t *)y;
            int yinner = 0;
            jl_varbinding_t *yb = lookup_binding(e, yvar, &yinner);
            while (e->intersection && yb != NULL && yb->lb == yb->ub && jl_is_typevar(yb->lb)) {
                yvar = (jl_tvar_t *)yb->lb;
                yb = lookup_binding(e, yvar, &yinner);
            }
            // Note: `x <: ∃y` performs a local ∀-∃ check between `x` and `yb->ub`.
            // We need to ensure that there's no ∃ typevar as otherwise that check
            // might cause false alarm due to the accumulated env change.
            if (yb == NULL || !yb->existential || !has_existential_typevar(yb->ub, e))
                return subtype_var(yvar, x, e, 1, param, yb, yinner);
        }
        x = pick_union_element(x, e, 0);
    }
    if (jl_is_uniontype(y)) {
        if (obviously_in_union(y, x))
            return 1;
        if (e->nested && has_existential_typevar(y, e) && !has_existential_typevar(x, e) &&
            !has_union_choice(x, e) && below_closed_member(x, y, e))
            return 1;
        // The members of a `Type{T}` straddle several kinds, so e.g.
        // `Type{Int} <: Union{DataType,UnionAll}` holds without holding for
        // either branch alone; check the kind cover against the whole union
        // first. This is a closed side query (the cover and `y` have no free
        // vars), so no bindings are recorded and free vars of `T` are not
        // descended into -- matching the kind leaf rule below; a `Type{T'}`
        // branch with `T' == T` -- which covers all of `Type{T}` or nothing --
        // is still found by the per-branch decomposition below.
        if (jl_is_typeeq(x) && union_has_kind_component(y)) {
            jl_value_t *xp0 = typeeq_unpin_tvar(jl_typeeq_T(x));
            // a dangling-var dispatch key has a single tag, found by the
            // per-branch decomposition instead
            if (!jl_is_typevar(xp0) && !typeeq_is_dangling_key(xp0, e, NULL) &&
                typeeq_subtype_kind_cover(xp0, y))
                return 1;
        }
        if (jl_is_unionall(x))
            return subtype_unionall(y, (jl_unionall_t*)x, e, 0, param);
        int ui = 1;
        if (jl_is_typevar(x)) {
            // The `convert(Type{T},T)` pattern, where T is a Union, required changing priority
            // of unions and vars: if matching `typevar <: union`, first try to match the whole
            // union against the variable before trying to take it apart to see if there are any
            // variables lurking inside.
            // note: for forall var, there's no need to split y if it has no free typevars.
            jl_varbinding_t *xx = lookup(e, (jl_tvar_t *)x);
            ui = ((xx && xx->existential) || jl_has_free_typevars(y)) && pick_union_decision(e, 1);
        }
        if (ui == 1)
            y = pick_union_element(y, e, 1);
    }
    // An internal `Intersect` meet node is only ever produced as an existential
    // upper bound, so it can appear on the right (`x <: a ∩ b`) but never on the
    // left. Handling the left case (`a ∩ b <: y`) precisely needs the
    // intersection machinery, so for now we assert it does not arise.
    assert(!jl_is_intersecttype(x));
    if (jl_is_intersecttype(y)) {
        // `x <: a ∩ b`  iff  `x <: a` and `x <: b` (dual to `Union` on the left).
        jl_intersecttype_t *iy = (jl_intersecttype_t*)y;
        return subtype(x, iy->a, e, param) && subtype(x, iy->b, e, param);
    }
    if (jl_is_typevar(x)) {
        if (jl_is_typevar(y)) {
            if (x == y) return 1;
            int xinner = 0, yinner = 0;
            jl_varbinding_t *xx = lookup_binding(e, (jl_tvar_t*)x, &xinner);
            jl_varbinding_t *yy = lookup_binding(e, (jl_tvar_t*)y, &yinner);
            int xfree_singleton = xx == NULL && !xinner;
            int yfree_singleton = yy == NULL && !yinner;
            if (xfree_singleton && yfree_singleton)
                return 0;
            if (is_length(x, xx, e) || is_length(y, yy, e))
                return subtype_lengths(x, y, 0, e);
            jl_value_t *xub = xx ? xx->ub : xinner ? ((jl_tvar_t*)x)->ub : x;
            jl_value_t *ylb = yy ? yy->lb : yinner ? ((jl_tvar_t*)y)->lb : y;
            if (e->intersection) {
                jl_value_t *xlb = xx ? xx->lb : xinner ? ((jl_tvar_t*)x)->lb : x;
                jl_value_t *yub = yy ? yy->ub : yinner ? ((jl_tvar_t*)y)->ub : y;
                // find equivalence class for typevars during intersection
                if (xub != x && ((jl_is_typevar(xub) && xub == xlb) ||
                                  (!jl_is_type(xub) && !jl_is_typevar(xub))))
                    return subtype(xub, y, e, param);
                if (yub != y && ((jl_is_typevar(yub) && yub == ylb) ||
                                  (!jl_is_type(yub) && !jl_is_typevar(yub))))
                    return subtype(x, yub, e, param);
                // known already
                if (subtype_by_bounds(x, y, e))
                    return 1;
            }
            int xr = xx && xx->existential;  // treat free variables as "forall" (left)
            int yr = yy && yy->existential;
            if (xr) {
                if (yr) {
                    // TODO: Why is this sound?
                    if (e->intersection && try_subtype_by_bounds(xx->lb, yy->ub, e))
                        return 1;

                    // Both variables are existential. We need to annotate the constraint
                    // on the inner-most variable, so check which one that is.
                    if (var_outside(e, (jl_tvar_t*)x, (jl_tvar_t*)y)) {
                        record_var_occurrence(xx, e, param);
                        return var_gt((jl_tvar_t*)y, x, e, param, yy, yinner);
                    }
                }
                if (yy) {
                    record_var_occurrence(yy, e, param);
                    // An outer existential var below an inner forall var must lie below
                    // every value of it, so it is bounded by its lower bound.
                    if (!yr && xx->depth0 < yy->depth0)
                        return var_lt((jl_tvar_t*)x, yy->lb, e, param, xx, xinner);
                }
                return var_lt((jl_tvar_t*)x, y, e, param, xx, xinner);
            }
            else if (yr) {
                if (xx) {
                    record_var_occurrence(xx, e, param);
                    // This encodes the following:
                    //
                    // When we have `∀A ∃B, A <: B`, then the existence of
                    // `B` depends on every particular choice of `A`
                    // (in particular each choice of `A` may have a different
                    // choice of `B`. We encode this as `B->lb = A`.
                    //
                    // However, `∃B ∀A` is different: This requires a single `B`
                    // that works for all `A`. We encode this as `B->lb = A->ub`
                    // (note that A's ub cannot change during the course of the
                    // algorithm). Semantically, at each invariant depth, we push
                    // all universal quantifiers before all existential qualifiers,
                    // so asking which of these cases we're in is equivalent to
                    // asking whether `B`'s depth is greater than `A`'s depth.
                    if (yy && yy->depth0 < xx->depth0)
                        return var_gt((jl_tvar_t*)y, xx->ub, e, param, yy, yinner);
                }
                return var_gt((jl_tvar_t*)y, x, e, param, yy, yinner);
            }
            // check ∀x,y . x<:y
            if (xfree_singleton)
                return singleton_typevar_subtype((jl_tvar_t*)x, y);
            if (yfree_singleton)
                return subtype_singleton_typevar(xub, (jl_tvar_t*)y);
            // skip <: check during intersection if we meet 2 inner vars,
            // just like var_lt/var_gt.
            if (xinner && yinner && e->intersection && !e->for_all)
                return 1;
            jl_savedenv_t se;
            save_env(e, &se, 1);
            int sub = subtype(xub, y, e, param);
            if (!sub) {
                restore_env(e, &se, 1);
                sub = subtype(x, ylb, e, param);
            }
            free_env(&se);
            return sub;
        }
        int xinner = 0;
        jl_varbinding_t *xb = lookup_binding(e, (jl_tvar_t*)x, &xinner);
        if (jl_is_unionall(y)) {
            jl_value_t *xub = xb == NULL ? (xinner ? ((jl_tvar_t *)x)->ub : x) : xb->ub;
            if ((xb == NULL ? !xinner || !e->intersection : !xb->existential) && xub != y) {
                // We'd better unwrap `y::UnionAll` eagerly if `x` isa ∀-var.
                // This makes sure the following cases work correct:
                // 1) `∀T <: Union{∃S, SomeType{P}} where {P}`: `S == Any` ==> `S >: T`
                // 2) `∀T <: Union{∀T, SomeType{P}} where {P}`:
                // note: if xub == y we'd better try `subtype_var` as `subtype_left_var`
                // hit `==` based fast path.
                return subtype_unionall(x, (jl_unionall_t*)y, e, 1, param);
            }
        }
        return subtype_var((jl_tvar_t*)x, y, e, 0, param, xb, xinner);
    }
    if (jl_is_typevar(y)) {
        int yinner = 0;
        jl_varbinding_t *yb = lookup_binding(e, (jl_tvar_t*)y, &yinner);
        return subtype_var((jl_tvar_t*)y, x, e, 1, param, yb, yinner);
    }
    if (y == (jl_value_t*)jl_any_type && !jl_has_free_typevars(x))
        return 1;
    if (x == jl_bottom_type && !jl_has_free_typevars(y))
        return 1;
    jl_value_t *ux = jl_unwrap_unionall(x);
    jl_value_t *uy = jl_unwrap_unionall(y);
    if ((x != ux || y != uy) && y != (jl_value_t*)jl_any_type && jl_is_datatype(ux) && jl_is_datatype(uy) &&
        !jl_is_typeeq(ux)) {
        assert(ux);
        if (uy == (jl_value_t*)jl_any_type)
            return 1;
        jl_datatype_t *xd = (jl_datatype_t*)ux, *yd = (jl_datatype_t*)uy;
        while (xd != NULL && xd != jl_any_type && xd->name != yd->name) {
            xd = jl_get_super(xd);
        }
        if (xd == jl_any_type)
            return 0;
    }
    // handle forall ("left") vars first
    if (jl_is_unionall(x)) {
        if (x == y && !(e->envidx < e->envsz))
            return 1;
        return subtype_unionall(y, (jl_unionall_t*)x, e, 0, param);
    }
    // fast path: every member of a closed `Type{T}`/`TypeEgal{T}` is a type,
    // so bare `Type` (`Type{T} where T`) on the right always holds -- without
    // opening `Type`'s var. Only when no envout slot remains to be filled
    // (`Type` as the top-level RHS of `jl_subtype_env` must still bind its
    // var into the environment) and `x` is closed (nothing to record).
    if (y == (jl_value_t*)jl_type_type && !(e->envidx < e->envsz) &&
        jl_is_some_Type(x) && !jl_has_free_typevars((jl_value_t*)x))
        return 1;
    if (jl_is_unionall(y))
        return subtype_unionall(x, (jl_unionall_t*)y, e, 1, param);
    if (jl_is_typeegal(x)) {
        // the sole (closed) instance `A` lies in `y` iff `A === B` for `TypeEgal{B}`,
        // iff `A == B` for `Type{B}` (egal implies equal), and otherwise iff the
        // singleton `typeof(A)` is a subtype of `y`
        jl_value_t *A = jl_typeegal_T(x);
        if (jl_is_typeegal(y))
            return jl_egal(A, jl_typeegal_T(y));
        if (jl_is_typeeq(y)) {
            // `A` is egal-known, but `Type{B}` constrains `B` only up to `==`:
            // bindings keep their certainty (the descent of the one object `A`
            // is deterministic), while `A`'s spelling is only `==`-authoritative
            int saved_spell = e->spell_channel;
            if (e->spell_channel > BOUND_EQ)
                e->spell_channel = BOUND_EQ;
            e->invdepth++;
            int ans = forall_exists_equal(A, jl_typeeq_T(y), e);
            e->invdepth--;
            e->spell_channel = saved_spell;
            return ans;
        }
        return subtype(jl_typeof(A), y, e, param);
    }
    if (jl_is_typeegal(y)) {
        // nothing else (besides `Union{}`, already handled) is a subset of `{B}`
        return 0;
    }
    if (x == (jl_value_t*)jl_typeofbottom_type && jl_is_typeeq(y)) {
        jl_value_t *tp0 = jl_typeeq_T(y);
        e->invdepth++;
        int ans = forall_exists_equal(jl_bottom_type, tp0, e);
        e->invdepth--;
        return ans;
    }
    if (jl_is_typeeq(x) && jl_is_typeeq(y)) {
        // Bounds recorded under a covariant (argument-slot) x-side equality wrapper
        // only pin variables up to `==` (an egality-pinned slot arrives as `TypeEgal`
        // above instead). An invariant occurrence is a parameter of a type tag, whose
        // identity pins its parameters exactly, and inside a bounds-consistency
        // check on a closed x-term (`value_descent`) the x-side is a concrete
        // type object rather than an argument-slot spelling, so descent keeps
        // the incoming certainty.
        int saved_channel = e->bound_channel;
        int saved_spell = e->spell_channel;
        if (param != PARAM_INVARIANT && !e->value_descent && e->bound_channel > BOUND_EQ)
            e->bound_channel = BOUND_EQ;
        if (param != PARAM_INVARIANT && !e->value_descent && e->spell_channel > BOUND_EQ)
            e->spell_channel = BOUND_EQ;
        e->invdepth++;
        int ans = forall_exists_equal(jl_typeeq_T(x), jl_typeeq_T(y), e);
        e->invdepth--;
        e->bound_channel = saved_channel;
        e->spell_channel = saved_spell;
        return ans;
    }
    if (jl_is_typeeq(x) && jl_is_datatype(y)) {
        // fast path: every member of a `Type{T}` is a type, so `AnyType` (and
        // `Any`, reachable here when `T` has free vars) need no classification
        if (y == (jl_value_t*)jl_anytype_type || y == (jl_value_t*)jl_any_type)
            return 1;
        jl_value_t *tp0 = typeeq_unpin_tvar(jl_typeeq_T(x));
        if (!jl_is_typevar(tp0)) {
            // a dispatch key for one specific open type object (dangling free
            // typevars, see `typeeq_vars_bound_in_env`) is pinned to that
            // object's type tag
            if (typeeq_is_dangling_key(tp0, e, NULL))
                return subtype(jl_typeof(tp0), y, e, param);
            // `Type{T} <: y` iff `isa(U, y)` for every `U == T`, i.e. iff every
            // possible type tag of such members lies in `y` (#33136, #62141).
            // For example `Type{Int} <: Union{DataType,UnionAll}` but
            // `Type{Int} <: DataType` does not hold: spellings like
            // `Union{Int,S} where Int<:S<:Int` are `==` to `Int` but are not
            // `DataType`s.
            return typeeq_mask_le(typeeq_kind_mask(tp0), y);
        }
        // `TypeEq(T)` for a free typevar `T` is the kind of all types matching
        // `T`'s bounds; every such instance is itself a type, i.e. a `Kind`. So
        // `Type{T} <: y` reduces to `Kind <: y` (in particular `Type === Kind`).
        return subtype((jl_value_t*)jl_anytype_type, y, e, param);
    }
    if (jl_is_datatype(x) && jl_is_typeeq(y) && x != (jl_value_t*)jl_typeofbottom_type) {
        jl_value_t *tp0 = jl_typeeq_T(y);
        if (jl_is_typevar(tp0)) {
            // kinds and `AnyType` are subtypes of `Type` but of no narrower `Type{T'}`,
            // and no `TypeEq` appears in their supertype chains to derive this from; so
            // answer as for `Type <: Type{T}`, at the depth where `Type{T}` occurs (the
            // depth of `x` doesn't matter: it doesn't contain the variable)
            if (!is_kind_or_anytype(x))
                return 0;
            return subtype((jl_value_t*)jl_type_type, y, e, param);
        }
        // `Type{Type{T}}` with an unbounded existential `T` contains every `Type{X}` value
        // (among others), so a kind contained in `TypeEq` is a subtype. A free or
        // forall-bound `T` stands for one type, so `Type{Type{T}}` then holds one value.
        if (jl_is_typeeq(tp0)) {
            jl_value_t *inner = jl_typeeq_T(tp0);
            jl_varbinding_t *vb = jl_is_typevar(inner) ? lookup(e, (jl_tvar_t*)inner) : NULL;
            if (vb && vb->existential && vb->lb == jl_bottom_type &&
                    vb->ub == (jl_value_t*)jl_any_type)
                return subtype(x, (jl_value_t*)jl_typeeq_type, e, param);
        }
        return 0;
    }
    if (jl_is_datatype(x) && jl_is_datatype(y)) {
        if (x == y) return 1;
        if (y == (jl_value_t*)jl_any_type) return 1;
        jl_datatype_t *xd = (jl_datatype_t*)x, *yd = (jl_datatype_t*)y;
        while (xd != jl_any_type && xd->name != yd->name) {
            jl_datatype_t *xsuper = jl_get_super(xd);
            if (xsuper == NULL) {
                // not known yet (being defined or computed): the names differ
                // and every supertype is abstract, so a concrete `yd` is not one
                if (!yd->name->abstract)
                    return 0;
                // a lazy supertype bears the type-names declared for the wrapper:
                // a chain that reaches `Any` without `yd->name` needs nothing more
                jl_datatype_t *nsuper = jl_typename_super(xd->name);
                while (nsuper != NULL && nsuper != jl_any_type && nsuper->name != yd->name)
                    nsuper = jl_typename_super(nsuper->name);
                if (nsuper == jl_any_type)
                    return 0;
                assert(xd->parameters && jl_is_typename(xd->name));
                jl_errorf("circular type parameter constraint in definition of %s", jl_symbol_name(xd->name->name));
            }
            xd = xsuper;
        }
        if (xd == jl_any_type) return 0;
        if (xd->name == jl_tuple_typename)
            return subtype_tuple(xd, yd, e, param);
        size_t i, np = jl_nparams(xd);
        int ans = 1;
        e->invdepth++;
        for (i=0; i < np; i++) {
            jl_value_t *xi = jl_tparam(xd, i), *yi = jl_tparam(yd, i);
            if (!(xi == yi || forall_exists_equal(xi, yi, e))) {
                ans = 0; break;
            }
        }
        e->invdepth--;
        return ans;
    }
    if (jl_is_type(y))
        return x == jl_bottom_type;
    if (jl_is_long(x) && jl_is_long(y))
        return jl_unbox_long(x) == jl_unbox_long(y);
    return jl_egal(x, y);
}

static int is_indefinite_length_tuple_type(jl_value_t *x)
{
    x = jl_unwrap_unionall(x);
    if (!jl_is_tuple_type(x))
        return 0;
    size_t n = jl_nparams(x);
    return n > 0 && jl_vararg_kind(jl_tparam(x, n-1)) == JL_VARARG_UNBOUND;
}

static int is_definite_length_tuple_type(jl_value_t *x)
{
    if (jl_is_typevar(x))
        x = ((jl_tvar_t*)x)->ub;
    x = jl_unwrap_unionall(x);
    if (!jl_is_tuple_type(x))
        return 0;
    size_t n = jl_nparams(x);
    if (n == 0)
        return 1;
    jl_vararg_kind_t k = jl_vararg_kind(jl_tparam(x, n-1));
    return k == JL_VARARG_NONE || k == JL_VARARG_INT;
}

static int is_existential_typevar(jl_value_t *x, jl_stenv_t *e)
{
    if (!jl_is_typevar(x))
        return 0;
    jl_varbinding_t *vb = lookup(e, (jl_tvar_t *)x);
    return vb && vb->existential;
}

static int forall_exists_subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT;

// Whether `x <: y` for every choice of the unions on the left; the caller's own choices are kept.
static int local_forall_exists_subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param, int limit_slow)
{
    int16_t oldRmore = e->Runions.more;
    int sub;
    // fast-path for #49857
    if (obviously_in_union(y, x))
        return 1;
    int kindx = !jl_has_free_typevars(x);
    int kindy = !jl_has_free_typevars(y);
    if (kindx && kindy)
        return jl_subtype(x, y);
    int has_exists = (!kindx && has_existential_typevar(x, e)) ||
                     (!kindy && has_existential_typevar(y, e));
    jl_saved_unionstate_t oldLunions; push_unionstate(&oldLunions, &e->Lunions);
    int nested = e->nested;
    e->nested = 1;
    if (!has_exists) {
        // We can use ∀_∃_subtype safely for ∃ free inputs.
        // This helps to save some bits in union stack.
        jl_saved_unionstate_t oldRunions; push_unionstate(&oldRunions, &e->Runions);
        e->Lunions.used = e->Runions.used = 0;
        e->Lunions.depth = e->Runions.depth = 0;
        e->Lunions.more = e->Runions.more = 0;
        sub = forall_exists_subtype(x, y, e, param);
        pop_unionstate(&e->Runions, &oldRunions);
        e->nested = nested;
        pop_unionstate(&e->Lunions, &oldLunions);
        return sub;
    }
    if (is_existential_typevar(x, e) != is_existential_typevar(y, e)) {
        int nvars = current_env_length(e);
        int8_t *cov_entry = (int8_t*)alloca(2 * nvars);
        int8_t *cov_max = cov_entry + nvars;
        get_occurs_cov(e, cov_entry);
        memcpy(cov_max, cov_entry, nvars);
        e->Lunions.used = 0;
        while (1) {
            e->Lunions.more = 0;
            e->Lunions.depth = 0;
            set_occurs_cov(e, cov_entry);
            sub = subtype(x, y, e, param);
            max_occurs_cov(e, cov_max);
            if (!sub || !next_union_state(e, 0))
                break;
        }
        if (sub)
            set_occurs_cov(e, cov_max);
        e->nested = nested;
        pop_unionstate(&e->Lunions, &oldLunions);
        return sub;
    }
    if (limit_slow == -1)
        limit_slow = kindx || kindy;
    jl_savedenv_t se, sb;
    save_env(e, &se, 1);
    int branch_saved = 0;
    int nvars = current_env_length(e);
    int8_t *cov_entry = (int8_t*)alloca(2 * nvars);
    int8_t *cov_max = cov_entry + nvars;
    get_occurs_cov(e, cov_entry);
    int count, limited = 0, ini_count = 0;
    jl_saved_unionstate_t latestLunions = {0, 0, 0, NULL};
    while (1) {
        jl_savedenv_t *start = &se; // `e` where the current ∀ branch began
        count = ini_count;
        get_occurs_cov(e, cov_max);
        if (ini_count == 0)
            e->Lunions.used = 0;
        else
            pop_unionstate(&e->Lunions, &latestLunions);
        while (1) {
            int16_t more = e->Runions.more;
            e->Lunions.more = 0;
            e->Lunions.depth = 0;
            if (count < 4) count++;
            set_occurs_cov(e, cov_entry);
            sub = subtype(x, y, e, param);
            max_occurs_cov(e, cov_max);
            // drop the other ∃ choices of a branch that left the env as it was
            if (sub && e->Runions.more > more && env_unchanged(e, start))
                e->Runions.more = more;
            if (limit_slow && count == 4)
                limited = 1;
            if (!sub || !next_union_state(e, 0))
                break;
            if (limited || e->Runions.more == oldRmore) {
                // re-save env and freeze the ∃decision for previous ∀Union
                ini_count = count;
                push_unionstate(&latestLunions, &e->Lunions);
                set_occurs_cov(e, cov_max);
                re_save_env(e, &se, 1);
                e->Runions.more = oldRmore;
                start = &se;
            }
            else {
                if (branch_saved)
                    re_save_env(e, &sb, 1);
                else
                    save_env(e, &sb, 1);
                branch_saved = 1;
                start = &sb;
            }
        }
        if (sub || e->Runions.more == oldRmore)
            break;
        assert(e->Runions.more > oldRmore);
        next_union_state(e, 1);
        restore_env(e, &se, 1); // also restore Rdepth here
        e->Runions.more = oldRmore;
    }
    if (sub)
        set_occurs_cov(e, cov_max);
    if (!sub)
        assert(e->Runions.more == oldRmore);
    else if (e->Runions.more > oldRmore && (limited || env_unchanged(e, &se)))
        // Ignore the rest ∃Union decisions if env is unchanged/limited.
        // As otherwise it might cause combinatorial explosion without making any difference to the result.
        e->Runions.more = oldRmore;
    if (branch_saved)
        free_env(&sb);
    free_env(&se);
    e->nested = nested;
    pop_unionstate(&e->Lunions, &oldLunions);
    return sub;
}

static int equal_var(jl_tvar_t *v, jl_value_t *x, jl_stenv_t *e) JL_CANSAFEPOINT
{
    assert(jl_is_typevar(x) || jl_is_type(x));
    // Theoretically bounds change would be merged for union inputs.
    // But intersection is not happy as splitting helps to avoid circular env.
    assert(!e->intersection || !jl_is_uniontype(x));
    if ((jl_value_t*)v == x)
        return 1;
    int innervar = 0;
    jl_varbinding_t *vb = lookup_binding(e, v, &innervar);
    if (is_length((jl_value_t*)v, vb, e))
        return subtype_lengths((jl_value_t*)v, x, 0, e);
    if (e->intersection && vb != NULL && vb->lb == vb->ub && jl_is_typevar(vb->lb))
        return equal_var((jl_tvar_t *)vb->lb, x, e);
    record_var_occurrence(vb, e, PARAM_INVARIANT);
    if (vb == NULL) {
        if (innervar && e->intersection && !e->for_all)
            return 1;
        if (innervar)
            return local_forall_exists_subtype(x, v->lb, e, PARAM_INVARIANT, !jl_has_free_typevars(x)) &&
                   local_forall_exists_subtype(v->ub, x, e, PARAM_NONE, 0);
        return x == (jl_value_t*)v;
    }
    if (!vb->existential)
        return local_forall_exists_subtype(x, vb->lb, e, PARAM_INVARIANT, !jl_has_free_typevars(x)) &&
               local_forall_exists_subtype(vb->ub, x, e, PARAM_NONE, 0);
    record_var_pin(vb, x, e, PARAM_INVARIANT);
    if (x != jl_bottom_type && vb->lb_certainty < e->bound_channel)
        vb->lb_certainty = e->bound_channel;
    if (vb->lb == x) {
        if (vb->lb_spell < e->spell_channel)
            vb->lb_spell = e->spell_channel;
        return var_lt(v, x, e, PARAM_NONE, vb, innervar);
    }
    int saved_ignore = e->ignore_lb_required;
    if (jl_is_typevar(x))
        e->ignore_lb_required = 1;
    int ub_ok = subtype_ccheck(x, vb->ub, e);
    e->ignore_lb_required = saved_ignore;
    if (!ub_ok)
        return 0;
    if (vb->ub != x && !subtype_ccheck(vb->lb, x, e))
        return 0;
    int pinned = (vb->lb == vb->ub && vb->lb != jl_bottom_type);
    jl_value_t *lb = vb->ub == x ? simple_join(vb->lb, x) : x;
    JL_GC_PUSH1(&lb);
    if (pinned && lb == x && e->spell_channel <= vb->lb_spell) {
        // keep vb->lb (and vb->ub) as-is
    }
    else if (!e->intersection || !reachable_var(lb, v, e)) {
        if (vb->lb != lb) {
            vb->lb = lb;
            vb->lb_spell = e->spell_channel;
        }
    }
    JL_GC_POP();
    if (!e->intersection || !reachable_var(x, v, e))
        vb->ub = x;
    assert((vb->lb != (jl_value_t*)v) && (vb->ub != (jl_value_t*)v));
    return 1;
}

static int forall_exists_equal(jl_value_t *x, jl_value_t *y, jl_stenv_t *e)
{
    if (obviously_egal(x, y)) return 1;

    if ((is_indefinite_length_tuple_type(x) && is_definite_length_tuple_type(y)) ||
        (is_definite_length_tuple_type(x) && is_indefinite_length_tuple_type(y)))
        return 0;

    if (jl_is_datatype(x) && jl_is_datatype(y)) {
        // Fastpath for nested constructor. Skip the unneeded `>:` check.
        // Note: since there is no changes to the environment or union stack implied by `x` or `y`, this will simply forward to calling
        // `forall_exists_equal(xi, yi, e)` on each parameter `(xi, yi)` of `(x, y)`,
        // which means this subtype call will give the same result for `subtype(x, y)` and `subtype(y, x)`.
        jl_datatype_t *xd = (jl_datatype_t*)x, *yd = (jl_datatype_t*)y;
        if (xd->name != yd->name)
            return 0;
        if (xd->name != jl_tuple_typename)
            return subtype(x, y, e, PARAM_INVARIANT);
    }

    if ((jl_is_uniontype(x) && jl_is_uniontype(y))) {
        // For 2 unions, first try a more efficient greedy algorithm that compares the unions
        // componentwise. If failed, `exists_subtype` would memorize that this branch should be skipped.
        // Note: this is valid because the normal path checks `>:` locally.
        if (pick_union_decision(e, 1) == 0) {
            return forall_exists_equal(((jl_uniontype_t *)x)->a, ((jl_uniontype_t *)y)->a, e) &&
                   forall_exists_equal(((jl_uniontype_t *)x)->b, ((jl_uniontype_t *)y)->b, e);
        }
    }

    if (jl_is_typevar(y) && jl_is_type(x) && (!e->intersection || !jl_is_uniontype(x))) {
        // Fastpath for Type == TypeVar.
        // Avoid duplicated `<:` check between adjacent `var_gt` and `var_lt`
        return equal_var((jl_tvar_t *)y, x, e);
    }

    if (jl_is_typevar(x) && jl_is_typevar(y)) {
        int xinner = 0, yinner = 0;
        jl_varbinding_t *xx = lookup_binding(e, (jl_tvar_t*)x, &xinner);
        jl_varbinding_t *yy = lookup_binding(e, (jl_tvar_t*)y, &yinner);
        if (xx && !xx->existential && yy && yy->existential && yy->depth0 >= xx->depth0) {
            record_var_occurrence(xx, e, PARAM_INVARIANT);
            record_var_occurrence(xx, e, PARAM_NONE);
            return equal_var((jl_tvar_t *)y, x, e);
        }
    }

    int sub = local_forall_exists_subtype(x, y, e, PARAM_INVARIANT, -1);
    if (sub) {
        sub = local_forall_exists_subtype(y, x, e, PARAM_NONE, 0);
    }
    return sub;
}

static int exists_subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_savedenv_t *se, jl_param_pos_t param) JL_CANSAFEPOINT
{
    e->Runions.used = 0;
    while (1) {
        e->Runions.depth = 0;
        e->Runions.more = 0;
        e->Lunions.depth = 0;
        e->Lunions.more = 0;
        if (subtype(x, y, e, param))
            return 1;
        if (next_union_state(e, 1)) {
            // We preserve `envout` here as `subtype_unionall` needs previous assigned env values.
            int oldidx = e->envidx;
            e->envidx = e->envsz;
            restore_env(e, se, 1);
            e->envidx = oldidx;
        }
        else {
            restore_env(e, se, 1);
            return 0;
        }
    }
}

static int forall_exists_subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param)
{
    // The depth recursion has the following shape, after simplification:
    // ∀₁
    //   ∃₁
    assert(e->Runions.depth == 0);
    assert(e->Lunions.depth == 0);
    jl_savedenv_t se;
    save_env(e, &se, 1);

    e->Lunions.used = 0;
    int sub;
    while (1) {
        sub = exists_subtype(x, y, e, &se, param);
        if (!sub || !next_union_state(e, 0))
            break;
        re_save_env(e, &se, 1);
    }

    free_env(&se);
    return sub;
}

static void init_stenv(jl_stenv_t *e, jl_value_t **env, int envsz)
{
    e->vars = NULL;
    e->envsz = envsz;
    e->envout = env;
    if (envsz) {
        assert(env != NULL);
        memset(env, 0, envsz*sizeof(void*));
    }
    e->envidx = 0;
    e->invdepth = 0;
    e->bound_channel = BOUND_EGAL;
    e->spell_channel = BOUND_EGAL;
    e->value_descent = 0;
    e->intersection = 0;
    e->nested = 0;
    e->for_all = 0;
    e->triangular = 0;
    e->ignore_lb_required = 0;
    e->closed_inputs = 0;
    e->inputs[0] = e->inputs[1] = NULL;
    e->intersecting = NULL;
    e->vararg_elements = 0;
    e->aside = 0;
    e->state_more = 0;
    e->basedepth = 0;
    e->marks = NULL;
    e->stale = NULL;
    e->Lunions.depth = 0;      e->Runions.depth = 0;
    e->Lunions.more = 0;       e->Runions.more = 0;
    e->Lunions.used = 0;       e->Runions.used = 0;
    e->Lunions.stack.next = NULL;
    e->Runions.stack.next = NULL;
}

// subtyping entry points

JL_DLLEXPORT int jl_subtype_env_size(jl_value_t *t)
{
    int sz = 0;
    while (jl_is_unionall(t)) {
        sz++;
        t = ((jl_unionall_t*)t)->body;
    }
    return sz;
}

// compute the minimum bound on the number of concrete types that are subtypes of `t`
// returns 0, 1, or many (2+)
static int concrete_min(jl_value_t *t)
{
    if (jl_is_unionall(t))
        t = jl_unwrap_unionall(t);
    if (t == (jl_value_t*)jl_bottom_type)
        return 1;
    if (jl_is_some_Type(t))
        return 0; // Type{T}/TypeEgal{T} may have the concrete supertype `typeof(T)`, so don't try to handle them here
    if (jl_is_datatype(t)) {
        if (jl_is_concrete_type(t))
            return 1;
        if (jl_is_tuple_type(t)) {
            // covariant, so an element with a concrete supertype may give the tuple one
            int count = 1;
            size_t i, np = jl_nparams(t);
            for (i = 0; i < np; i++) {
                int n = concrete_min(jl_tparam(t, i));
                if (n > 1)
                    return n;
                if (n == 0)
                    count = 0;
            }
            return count;
        }
        return 2;
    }
    if (jl_is_vararg(t))
        return 0;
    if (jl_is_typevar(t))
        return 0; // could be 0 or more, since we didn't track if it was unbound
    if (jl_is_uniontype(t)) {
        int count = concrete_min(((jl_uniontype_t*)t)->a);
        if (count > 1)
            return count;
        return count + concrete_min(((jl_uniontype_t*)t)->b);
    }
    assert(!jl_is_kind(t));
    return 1; // a non-Type is also considered concrete
}

static jl_value_t *find_var_body(jl_value_t *t, jl_tvar_t *v) JL_NOTSAFEPOINT
{
    if (jl_is_unionall(t)) {
        if (((jl_unionall_t*)t)->var == v)
            return ((jl_unionall_t*)t)->body;
        jl_value_t *b = find_var_body(((jl_unionall_t*)t)->var->lb, v);
        if (b) return b;
        b = find_var_body(((jl_unionall_t*)t)->var->ub, v);
        if (b) return b;
        return find_var_body(((jl_unionall_t*)t)->body, v);
    }
    else if (jl_is_uniontype(t)) {
        jl_value_t *b = find_var_body(((jl_uniontype_t*)t)->a, v);
        if (b) return b;
        return find_var_body(((jl_uniontype_t*)t)->b, v);
    }
    else if (jl_is_vararg(t)) {
        jl_vararg_t *vm = (jl_vararg_t *)t;
        if (vm->T) {
            jl_value_t *b = find_var_body(vm->T, v);
            if (b) return b;
            if (vm->N) {
                return find_var_body(vm->N, v);
            }
        }
    }
    else if (jl_is_datatype(t)) {
        size_t i;
        for (i=0; i < jl_nparams(t); i++) {
            jl_value_t *b = find_var_body(jl_tparam(t, i), v);
            if (b)
                return b;
        }
    }
    return NULL;
}

// quickly compute if x seems like a possible subtype of y
// especially optimized for x isa concrete type
// returns true if it could be easily determined, with the result in subtype
// the approximation widens typevar bounds under the assumption they are bound
// in the immediate caller--the caller must be conservative in handling the result
static int obvious_subtype(jl_value_t *x, jl_value_t *y, jl_value_t *y0, int *subtype) JL_CANSAFEPOINT
{
    if (x == y || y == (jl_value_t*)jl_any_type) {
        *subtype = 1;
        return 1;
    }
    while (jl_is_unionall(x)) {
        if (!jl_is_unionall(y)) {
            if (obvious_subtype(jl_unwrap_unionall(x), y, y0, subtype) && !*subtype)
                return 1;
            return 0;
        }
        x = ((jl_unionall_t*)x)->body;
        y = ((jl_unionall_t*)y)->body;
    }
    if (jl_is_unionall(y))
        y = jl_unwrap_unionall(y);
    if (is_typeofbottom_typealias(x))
        x = (jl_value_t*)jl_typeofbottom_type;
    if (is_typeofbottom_typealias(y))
        y = (jl_value_t*)jl_typeofbottom_type;
    if (x == y || y == (jl_value_t*)jl_any_type) {
        *subtype = 1;
        return 1;
    }
    if (jl_is_typevar(x)) {
        return 0;
    }
    if (jl_is_typevar(y)) {
        return 0;
    }
    if (x == (jl_value_t*)jl_bottom_type) {
        *subtype = 1;
        return 1;
    }
    if (y == (jl_value_t*)jl_bottom_type) {
        *subtype = 0;
        return 1;
    }
    if (jl_is_vararg(x)) {
        if (!jl_is_vararg(y)) {
            *subtype = 0;
            return 1;
        }
        return 0;
    }
    // `Intersect` is an internal meet node, not a real type tag. Handle it
    // before the non-type fallback, which would otherwise treat it as egal-only.
    if (jl_is_intersecttype(y)) {
        jl_intersecttype_t *iy = (jl_intersecttype_t*)y;
        int sub_a, sub_b;
        int known_a = obvious_subtype(x, iy->a, y0, &sub_a);
        if (known_a && !sub_a) {
            *subtype = 0;
            return 1;
        }
        int known_b = obvious_subtype(x, iy->b, y0, &sub_b);
        if (known_b && !sub_b) {
            *subtype = 0;
            return 1;
        }
        if (known_a && sub_a && known_b && sub_b) {
            *subtype = 1;
            return 1;
        }
        return 0;
    }
    if (jl_is_intersecttype(x))
        return 0;
    if (!jl_is_type(x) || !jl_is_type(y)) {
        *subtype = jl_egal(x, y);
        return 1;
    }
    if (jl_is_typeegal(x)) {
        jl_value_t *A = jl_typeegal_T(x);
        if (jl_is_typeegal(y)) {
            *subtype = jl_egal(A, jl_typeegal_T(y)); // `TypeEgal{A} <: TypeEgal{B}` iff `A === B`
            return 1;
        }
        // `Type{B}` (equality) and unions are left for the full subtype check
        if (jl_is_datatype(y))
            return obvious_subtype(jl_typeof(A), y, y0, subtype);
        return 0;
    }
    if (jl_is_typeegal(y)) {
        // nothing but `Union{}` (handled above) and egal `TypeEgal`s is a subtype
        *subtype = 0;
        return 1;
    }
    if (jl_is_uniontype(x)) {
        // TODO: consider handling more LHS unions, being wary of covariance
        jl_value_t *xa = ((jl_uniontype_t*)x)->a;
        jl_value_t *xb = ((jl_uniontype_t*)x)->b;
        if (obvious_subtype(xa, y, y0, subtype) && *subtype) {
            if (obvious_subtype(xb, y, y0, subtype) && *subtype)
                return 1;
        }
        //if (obvious_subtype(((jl_uniontype_t*)x)->a, y, y0, subtype)) {
        //    if (!*subtype)
        //        return 1;
        //    if (obvious_subtype(((jl_uniontype_t*)x)->b, y, y0, subtype))
        //        return 1;
        //}
        //else if (obvious_subtype(((jl_uniontype_t*)x)->b, y, y0, subtype)) {
        //    if (!*subtype)
        //        return 1;
        //}
        return 0;
    }
    if (jl_is_uniontype(y)) {
        jl_value_t *ya = ((jl_uniontype_t*)y)->a;
        jl_value_t *yb = ((jl_uniontype_t*)y)->b;
        if (obvious_subtype(x, ya, y0, subtype)) {
            if (*subtype)
                return 1;
            if (obvious_subtype(x, yb, y0, subtype))
                return 1;
        }
        else if (obvious_subtype(x, yb, y0, subtype)) {
            if (*subtype)
                return 1;
        }
        return 0;
    }
    if (x == (jl_value_t*)jl_any_type) {
        *subtype = 0;
        return 1;
    }
    // `Type{T}` is a `TypeEq`, not a `DataType`, so the `jl_is_datatype` cases
    // below miss it; decide the obvious `X <: Type{T}` rejections here.
    if (jl_is_typeeq(y) && !jl_is_typeeq(x) && jl_is_datatype(x) &&
            x != (jl_value_t*)jl_typeofbottom_type) {
        jl_value_t *t0 = jl_typeeq_T(y);
        if (jl_is_typevar(t0)) {
            if (!is_kind_or_anytype(x)) {
                *subtype = 0;    // an ordinary type value is never a subtype of `Type{T}`
                return 1;
            }
            return 0;            // a kind may be: `Type <: Type{T}` is handled by `subtype`
        }
        if (!jl_is_typeeq(t0)) {
            *subtype = 0;        // `X <: Type{ConcreteType}` (X not a `Type{}`) is never true
            return 1;
        }
        // `Type{Type{...}}`: leave to `subtype`
    }
    if (jl_is_datatype(y)) {
        int istuple = (((jl_datatype_t*)y)->name == jl_tuple_typename);
        int iscov = istuple;
        // TODO: this would be a nice fast-path to have, unfortunately,
        //       datatype allocation fails to correctly hash-cons them
        //       and the subtyping tests include tests for this case
        //if (!iscov && ((jl_datatype_t*)y)->isconcretetype && !jl_is_typeeq(x)) {
        //    *subtype = 0;
        //    return 1;
        //}
        if (jl_is_datatype(x)) {
            // Weaker version of above, but runs into the same problem
            //if (((jl_datatype_t*)x)->isconcretetype && ((jl_datatype_t*)y)->isconcretetype && (!istuple || !istuple_x)) {
            //    *subtype = 0;
            //    return 1;
            //}
            int uncertain = 0;
            if (((jl_datatype_t*)x)->name != ((jl_datatype_t*)y)->name) {
                jl_datatype_t *temp = (jl_datatype_t*)x;
                while (temp->name != ((jl_datatype_t*)y)->name) {
                    temp = jl_get_super(temp);
                    if (temp == NULL)
                        return 0; // definition in progress
                    if (temp == jl_any_type) {
                        *subtype = 0;
                        return 1;
                    }
                }
                if (obvious_subtype((jl_value_t*)temp, y, y0, subtype) && *subtype)
                    return 1;
                return 0;
            }
            if (!iscov && !((jl_datatype_t*)x)->hasfreetypevars) {
                // by transitivity, if `wrapper <: y`, then `x <: y` if x is a leaf type of its name
                jl_value_t *wrapper = ((jl_datatype_t*)x)->name->wrapper;
                int wrapper_sub = 0;
                JL_GC_PUSH1(&wrapper);
                wrapper_sub = obvious_subtype(wrapper, y, y0, subtype);
                JL_GC_POP();
                if (wrapper_sub && *subtype)
                    return 1;
            }
            int i, npx = jl_nparams(x), npy = jl_nparams(y);
            jl_vararg_kind_t vx = JL_VARARG_NONE;
            jl_vararg_kind_t vy = JL_VARARG_NONE;
            jl_value_t *vxt = NULL;
            int nparams_expanded_x = npx;
            int nparams_expanded_y = npy;
            if (istuple) {
                if (npx > 0) {
                    jl_value_t *xva = jl_tparam(x, npx - 1);
                    vx = jl_vararg_kind(xva);
                    if (vx != JL_VARARG_NONE) {
                        vxt = jl_unwrap_vararg(xva);
                        nparams_expanded_x -= 1;
                        if (vx == JL_VARARG_INT)
                            nparams_expanded_x += jl_vararg_length(xva);
                    }
                }
                if (npy > 0) {
                    jl_value_t *yva = jl_tparam(y, npy - 1);
                    vy = jl_vararg_kind(yva);
                    if (vy != JL_VARARG_NONE) {
                        nparams_expanded_y -= 1;
                        if (vy == JL_VARARG_INT)
                            nparams_expanded_y += jl_vararg_length(yva);
                    }
                }
                // if the nparams aren't equal, or at least one of them is a typevar (uncertain), they may be obviously disjoint
                if (nparams_expanded_x != nparams_expanded_y || (vx != JL_VARARG_NONE && vx != JL_VARARG_INT) || (vy != JL_VARARG_NONE && vy != JL_VARARG_INT)) {
                    // we have a stronger bound on x if:
                    if (vy == JL_VARARG_NONE || vy == JL_VARARG_INT) { // the bound on y is certain
                        if (vx == JL_VARARG_NONE || vx == JL_VARARG_INT || vx == JL_VARARG_UNBOUND || // and the bound on x is also certain
                            nparams_expanded_x > nparams_expanded_y || npx > nparams_expanded_y) { // or x is unknown, but definitely longer than y
                            *subtype = 0;
                            return 1; // number of fixed parameters in x are more than declared in y
                        }
                    }
                    if (nparams_expanded_x < nparams_expanded_y) {
                        *subtype = 0;
                        return 1; // number of fixed parameters in x could be fewer than in y
                    }
                    uncertain = 1;
                }
            }
            else if (npx != npy) {
                *subtype = 0;
                return 1;
            }

            // inspect the fixed parameters in y against x
            for (i = 0; i < npy - (vy == JL_VARARG_NONE ? 0 : 1); i++) {
                jl_value_t *a;
                if (i >= (npx - (vx == JL_VARARG_NONE ? 0 : 1))) {
                    a = vxt;
                    assert(a != NULL);
                }
                else {
                    a = jl_tparam(x, i);
                }
                jl_value_t *b = jl_tparam(y, i);
                if (iscov || jl_is_typevar(b)) {
                    if (obvious_subtype(a, b, y0, subtype)) {
                        if (!*subtype)
                            return 1;
                        if (jl_has_free_typevars(b)) // b is actually more constrained that this
                            uncertain = 1;
                    }
                    else {
                        uncertain = 1;
                    }
                }
                else {
                    if (!obviously_egal(a, b)) {
                        if (obvious_subtype(a, b, y0, subtype)) {
                            if (!*subtype)
                                return 1;
                            if (jl_has_free_typevars(b)) // b is actually more constrained that this
                                uncertain = 1;
                        }
                        else {
                            uncertain = 1;
                        }
                        if (!jl_has_free_typevars(b) && obvious_subtype(b, a, y0, subtype)) {
                            if (!*subtype)
                                return 1;
                            if (jl_has_free_typevars(a)) // a is actually more constrained that this
                                uncertain = 1;
                        }
                        else {
                            uncertain = 1;
                        }
                    }
                }
            }
            if (i < nparams_expanded_x) {
                // there are elements left in x (possibly just a Vararg), check them against the Vararg tail of y too
                assert(vy != JL_VARARG_NONE && istuple && iscov);
                jl_value_t *a1 = (vx != JL_VARARG_NONE && i >= npx - 1) ? vxt : jl_tparam(x, i);
                jl_value_t *b = jl_unwrap_vararg(jl_tparam(y, i));
                if (jl_is_typevar(b)) {
                    jl_value_t *body = find_var_body(y0, (jl_tvar_t*)b);
                    if (body == NULL)
                        body = y0;
                    if (var_occurs_invariant(body, (jl_tvar_t*)b))
                        return 0;
                }
                if (nparams_expanded_x > npy && jl_is_typevar(b) && is_leaf_typevar((jl_tvar_t *)b) && concrete_min(a1) > 1) {
                    // diagonal rule for 2 or more elements: they must all be concrete on the LHS
                    *subtype = 0;
                    return 1;
                }
                jl_value_t *a1u = jl_unwrap_unionall(a1);
                // `typeof(T)` is the one concrete supertype of a `TypeEgal{T}` (a
                // tag-exact singleton) or `Type{Union{}}` (`== TypeofBottom`) element
                if (jl_is_typeegal(a1u) ||
                    (jl_is_typeeq(a1u) && jl_typeeq_T(a1u) == jl_bottom_type)) {
                    a1 = jl_typeof(jl_some_Type_T(a1u));
                }
                for (; i < nparams_expanded_x; i++) {
                    jl_value_t *a = (vx != JL_VARARG_NONE && i >= npx - 1) ? vxt : jl_tparam(x, i);
                    if (i > npy && jl_is_typevar(b) && is_leaf_typevar((jl_tvar_t *)b)) { // i == npy implies a == a1
                        // diagonal rule: a concrete element is the type of the var, so all
                        // others are subtypes of it; two that are not concrete (`Type{T}`,
                        // a `Union` of `TypeEgal`s) can share one without being related
                        jl_value_t *a2 = a;
                        jl_value_t *au = jl_unwrap_unionall(a);
                        if (jl_is_typeegal(au) ||
                            (jl_is_typeeq(au) && jl_typeeq_T(au) == jl_bottom_type)) {
                            a2 = jl_typeof(jl_some_Type_T(au));
                        }
                        if (!obviously_egal(a1, a2)) {
                            if ((jl_is_concrete_type(a1) && obvious_subtype(a2, a1, y0, subtype) && !*subtype) ||
                                (jl_is_concrete_type(a2) && obvious_subtype(a1, a2, y0, subtype) && !*subtype))
                                return 1;
                            uncertain = 1;
                        }
                    }
                    if (obvious_subtype(a, b, y0, subtype)) {
                        if (!*subtype)
                            return 1;
                        if (jl_has_free_typevars(b)) // b is actually more constrained that this
                            uncertain = 1;
                    }
                    else {
                        uncertain = 1;
                    }
                }
            }
            if (uncertain)
                return 0;
            *subtype = 1;
            return 1;
        }
    }
    return 0;
}

JL_DLLEXPORT int jl_obvious_subtype(jl_value_t *x, jl_value_t *y, int *subtype) JL_CANSAFEPOINT
{
    return obvious_subtype(x, y, y, subtype);
}

// `env` is NULL if no typevar information is requested, or otherwise
// points to a rooted array of length `jl_subtype_env_size(y)`.
// This will be populated with the values of variables from unionall
// types at the outer level of `y`.
JL_DLLEXPORT int jl_subtype_env(jl_value_t *x, jl_value_t *y, jl_value_t **env, int envsz)
{
    jl_stenv_t e;
    if (y == (jl_value_t*)jl_any_type || x == jl_bottom_type)
        return 1;
    if (x == y ||
        (jl_typeof(x) == jl_typeof(y) &&
         (jl_is_unionall(y) || jl_is_uniontype(y) || jl_is_some_Type(y)) &&
         jl_types_struct_equiv(x, y))) {
        if (envsz != 0) { // quickly copy env from x
            jl_unionall_t *ua = (jl_unionall_t*)x;
            int i;
            for (i = 0; i < envsz; i++) {
                assert(jl_is_unionall(ua));
                int constrained = constrains_param_static(ua->var, ua->body, 1);
                env[i] = wrap_tvar_env((jl_value_t*)ua->var, constrained);
                ua = (jl_unionall_t*)ua->body;
            }
        }
        return 1;
    }
    if (jl_is_typeapp(x) || jl_is_typeapp(y))
        jl_error("internal error: TypeApp in subtyping");
    int obvious_subtype = 2;
    if (jl_obvious_subtype(x, y, &obvious_subtype)) {
#ifdef NDEBUG
        if (obvious_subtype == 0)
            return obvious_subtype;
        else if (envsz == 0)
            return obvious_subtype;
#endif
    }
    else {
        obvious_subtype = 3;
    }
    init_stenv(&e, env, envsz);
    e.closed_inputs = -1;
    e.inputs[0] = x;
    e.inputs[1] = y;
    int subtype = forall_exists_subtype(x, y, &e, PARAM_NONE);
    free_stenv(&e);
    assert(obvious_subtype == 3 || obvious_subtype == subtype || jl_has_free_typevars(x) || jl_has_free_typevars(y));
#ifndef NDEBUG
    if (obvious_subtype == 0 || (obvious_subtype == 1 && envsz == 0))
        subtype = obvious_subtype; // this ensures that running in a debugger doesn't change the result
#endif
    return subtype;
}

static int subtype_in_env(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_stenv_t e2;
    init_stenv(&e2, NULL, 0);
    e2.vars = e->vars;
    e2.intersection = e->intersection;
    e2.for_all = e->for_all;
    e2.invdepth = e->invdepth;
    e2.envsz = e->envsz;
    e2.envout = e->envout;
    e2.envidx = e->envidx;
    e2.ignore_lb_required = e->ignore_lb_required;
    e2.closed_inputs = e->closed_inputs;
    e2.inputs[0] = e->inputs[0];
    e2.inputs[1] = e->inputs[1];
    return forall_exists_subtype(x, y, &e2, PARAM_NONE);
}

JL_DLLEXPORT int jl_subtype(jl_value_t *x, jl_value_t *y)
{
    return jl_subtype_env(x, y, NULL, 0);
}

JL_DLLEXPORT int jl_types_equal(jl_value_t *a, jl_value_t *b)
{
    if (a == b)
        return 1;
    if (jl_typeof(a) == jl_typeof(b) && jl_types_struct_equiv(a, b))
        return 1;
    if (obviously_unequal(a, b))
        return 0;
    // the following is an interleaved version of:
    //   return jl_subtype(a, b) && jl_subtype(b, a)
    // where we try to do the fast checks before the expensive ones
    if (jl_is_datatype(a) && !jl_is_concrete_type(b)) {
        // if one type looks simpler, check it on the right
        // first in order to reject more quickly.
        jl_value_t *temp = a;
        a = b;
        b = temp;
    }
    // first check if a <: b has an obvious answer
    int subtype_ab = 2;
    if (b == (jl_value_t*)jl_any_type || a == jl_bottom_type) {
        subtype_ab = 1;
    }
    else if (jl_obvious_subtype(a, b, &subtype_ab)) {
#ifdef NDEBUG
        if (subtype_ab == 0)
            return 0;
#endif
    }
    else {
        subtype_ab = 3;
    }
    // next check if b <: a has an obvious answer
    int subtype_ba = 2;
    if (a == (jl_value_t*)jl_any_type || b == jl_bottom_type) {
        subtype_ba = 1;
    }
    else if (jl_obvious_subtype(b, a, &subtype_ba)) {
#ifdef NDEBUG
        if (subtype_ba == 0)
            return 0;
#endif
    }
    else {
        subtype_ba = 3;
    }
    // finally, do full subtyping for any inconclusive test
    // with assertions, every obvious answer is still checked, but a test whose answer
    // is not needed is skipped: a lazy supertype in progress may leave it unanswerable
    jl_stenv_t e;
#ifdef NDEBUG
    if (subtype_ab != 1)
#else
    if (subtype_ab != 3 || subtype_ba != 0)
#endif
    {
        init_stenv(&e, NULL, 0);
        int subtype = forall_exists_subtype(a, b, &e, PARAM_NONE);
        free_stenv(&e);
        assert(subtype_ab == 3 || subtype_ab == subtype || jl_has_free_typevars(a) || jl_has_free_typevars(b));
#ifndef NDEBUG
        if (subtype_ab != 0 && subtype_ab != 1) // ensures that running in a debugger doesn't change the result
#endif
        subtype_ab = subtype;
#ifdef NDEBUG
        if (subtype_ab == 0)
            return 0;
#endif
    }
#ifdef NDEBUG
    if (subtype_ba != 1)
#else
    if (subtype_ba != 3 || subtype_ab != 0)
#endif
    {
        init_stenv(&e, NULL, 0);
        int subtype = forall_exists_subtype(b, a, &e, PARAM_NONE);
        free_stenv(&e);
        assert(subtype_ba == 3 || subtype_ba == subtype || jl_has_free_typevars(a) || jl_has_free_typevars(b));
#ifndef NDEBUG
        if (subtype_ba != 0 && subtype_ba != 1) // ensures that running in a debugger doesn't change the result
#endif
        subtype_ba = subtype;
    }
    // all tests successful
    return subtype_ab && subtype_ba;
}

JL_DLLEXPORT int jl_is_not_broken_subtype(jl_value_t *a, jl_value_t *b)
{
    // TODO: the final commented out check here isn't correct; it should be closer to the
    // `issingletype` check used by `isnotbrokensubtype` in `base/compiler/typeutils.jl`
    return !jl_is_kind(b) || !jl_is_some_Type(a); // || jl_is_datatype_singleton((jl_datatype_t*)jl_tparam0(a));
}

int jl_tuple1_isa(jl_value_t *child1, jl_value_t **child, size_t cl, jl_datatype_t *pdt)
{
    if (jl_is_tuple_type(pdt) && !jl_is_va_tuple(pdt)) {
        if (cl != jl_nparams(pdt))
            return 0;
        size_t i;
        if (!jl_isa(child1, jl_tparam(pdt, 0)))
            return 0;
        for (i = 1; i < cl; i++) {
            if (!jl_isa(child[i - 1], jl_tparam(pdt, i)))
                return 0;
        }
        return 1;
    }
    jl_value_t *tu = (jl_value_t*)arg_type_tuple(child1, child, cl);
    int ans;
    JL_GC_PUSH1(&tu);
    ans = jl_subtype(tu, (jl_value_t*)pdt);
    JL_GC_POP();
    return ans;
}

int jl_tuple_isa(jl_value_t **child, size_t cl, jl_datatype_t *pdt)
{
    if (cl == 0) {
        if (pdt == jl_emptytuple_type)
            return 1;
        if (jl_is_tuple_type(pdt) && (jl_nparams(pdt) != 1 || !jl_is_va_tuple(pdt)))
            return 0;
        return jl_isa(jl_emptytuple, (jl_value_t*)pdt);
    }
    return jl_tuple1_isa(child[0], &child[1], cl, pdt);
}

// Return true if `t` may meet a type object by its identity (a `TypeEq{...}` or
// `TypeEgal{...}` component), rather than only through a kind it contains in full;
// if false, `isa(x, t)` can instead simply check for `typeof(x) <: t`
int jl_has_intersect_type_not_kind(jl_value_t *t)
{
    t = jl_unwrap_unionall(t);
    if (t == (jl_value_t*)jl_any_type)
        return 1;
    assert(!jl_is_vararg(t));
    if (jl_is_uniontype(t))
        return jl_has_intersect_type_not_kind(((jl_uniontype_t*)t)->a) ||
               jl_has_intersect_type_not_kind(((jl_uniontype_t*)t)->b);
    if (jl_is_some_Type(t))
        return 1;
    if (jl_is_typevar(t))
        return jl_has_intersect_type_not_kind(((jl_tvar_t*)t)->ub);
    return 0;
}


JL_DLLEXPORT int jl_isa(jl_value_t *x, jl_value_t *t)
{
    if (t == (jl_value_t*)jl_any_type || jl_typetagis(x,t))
        return 1;
    if (jl_typetagof(x) < (jl_max_tags << 4) && jl_is_datatype(t) && jl_typetagis(x,((jl_datatype_t*)t)->smalltag << 4))
        return 1;
    // every instance of a type is an instance of its wrapper
    if (jl_is_unionall(t) && !jl_is_type(x) && ((jl_datatype_t*)jl_typeof(x))->name->wrapper == t)
        return 1;
    if (jl_is_typeapp(t))
        jl_error("internal error: TypeApp in jl_isa");
    if (t == (jl_value_t*)jl_anytype_type) // its subtypes are the kinds and `Intersect`
        return jl_is_type(x) || jl_is_intersecttype(x);
    if (jl_is_type(x)) {
        if (t == (jl_value_t*)jl_type_type)
            return 1;
        // a type value (open or closed) is an instance of `TypeEgal{x}` (its
        // `Core.Typeof`), of `Type{B}` iff it equals `B`, and otherwise of
        // whatever `TypeEgal{x}` is a subtype of, the same question dispatch
        // answers for its `jl_inst_arg_tuple_type` key
        if (jl_is_concrete_type(t))
            return 0;
        if (jl_is_typeeq(t))
            return jl_types_equal(x, jl_typeeq_T(t));
        if (jl_is_typeegal(t))
            return jl_egal(x, jl_typeegal_T(t));
        jl_value_t *t2 = jl_unwrap_unionall(t);
        if (jl_is_typeeq(t2)) {
            jl_value_t *tp = jl_typeeq_T(t2);
            if (jl_is_typevar(tp)) {
                if (((jl_tvar_t*)tp)->lb == jl_bottom_type) {
                    while (jl_is_typevar(tp))
                        tp = ((jl_tvar_t*)tp)->ub;
                    if (!jl_has_free_typevars(tp))
                        return jl_subtype(x, tp);
                }
                else if (((jl_tvar_t*)tp)->ub == (jl_value_t*)jl_any_type) {
                    while (jl_is_typevar(tp))
                        tp = ((jl_tvar_t*)tp)->lb;
                    if (!jl_has_free_typevars(tp))
                        return jl_subtype(tp, x);
                }
            }
        }
        else if (jl_is_datatype(t2)) {
            return jl_subtype(jl_typeof(x), t);
        }
        if (jl_subtype(jl_typeof(x), t))
            return 1;
        if (jl_has_intersect_type_not_kind(t2)) {
            // wrap as the egality kind: `TypeEgal{x} <: Type{B}` also holds
            // whenever `x == B`, so this covers both wrapper kinds in `t`
            jl_value_t *wrapped = jl_wrap_TypeEgal(x);  // TODO jb/subtype avoid jl_wrap_TypeEgal
            JL_GC_PUSH1(&wrapped);
            int ans = jl_subtype(wrapped, t);
            JL_GC_POP();
            return ans;
        }
        return 0;
    }
    if (jl_is_concrete_type(t))
        return 0;
    return jl_subtype(jl_typeof(x), t);
}

// type intersection

static jl_value_t *intersect(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT;

static jl_value_t *intersect_all(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int emptiness_only) JL_CANSAFEPOINT;

// intersect in nested union environment, similar to subtype_ccheck
static jl_value_t *intersect_aside(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int depth)
{
    // band-aid for #30335
    if (x == (jl_value_t*)jl_any_type && !jl_is_typevar(y))
        return y;
    if (y == (jl_value_t*)jl_any_type && !jl_is_typevar(x))
        return x;
    // band-aid for #46736 #56040
    if (obviously_in_union(x, y))
        return y;
    if (obviously_in_union(y, x))
        return x;

    // Consistency check for a typevar bound: covariant occurrences inside this
    // call should not accumulate into the surrounding scope's diagonality
    // counter. Save & reset the counters before any env truncation so all
    // vars are captured, and restore after the env is put back.
    int8_t *saved_cov = (int8_t*)alloca(current_env_length(e));
    int nsaved_cov = push_consistency_scope(e->vars, saved_cov);

    jl_varbinding_t *vars = NULL;
    jl_varbinding_t *bbprev = NULL;
    int xinner = 0, yinner = 0;
    jl_varbinding_t *xb = jl_is_typevar(x) ? lookup_binding(e, (jl_tvar_t *)x, &xinner) : NULL;
    jl_varbinding_t *yb = jl_is_typevar(y) ? lookup_binding(e, (jl_tvar_t *)y, &yinner) : NULL;
    int simple_x = jl_is_typevar(x) ? (xb ? !xb->intvalued && !jl_has_free_typevars(xb->ub) : !xinner) : !jl_has_free_typevars(x);
    int simple_y = jl_is_typevar(y) ? (yb ? !yb->intvalued && !jl_has_free_typevars(yb->ub) : !yinner) : !jl_has_free_typevars(y);
    if (simple_x && simple_y && !(xb && yb)) {
        vars = e->vars;
        e->vars = xb ? xb : yb;
        if (e->vars != NULL) {
            bbprev = e->vars->prev;
            e->vars->prev = NULL;
        }
    }
    jl_saved_unionstate_t oldRunions; push_unionstate(&oldRunions, &e->Runions);
    int savedepth = e->invdepth, savebase = e->basedepth;
    e->invdepth = e->basedepth = depth;
    e->aside++;
    jl_value_t *res = intersect_all(x, y, e, 0);
    e->aside--;
    e->invdepth = savedepth;
    e->basedepth = savebase;
    pop_unionstate(&e->Runions, &oldRunions);
    if (bbprev) e->vars->prev = bbprev;
    if (vars) e->vars = vars;
    if (res != jl_bottom_type && res != x && res != y) {
        JL_GC_PUSH1(&res);
        mark_shared_uses(x, y, res, e);
        JL_GC_POP();
    }

    pop_consistency_scope(e->vars, saved_cov, nsaved_cov);
    return res;
}

// Whether no type but `ub` itself and `Union{}` is below `ub`, so that all values under it are concrete.
static int has_one_value_below(jl_value_t *ub) JL_NOTSAFEPOINT
{
    return jl_is_concrete_type(ub) && !jl_is_kind(ub);
}

// Whether every variable is as `se` saved it, apart from the lengths given by `skip1` and `skip2`.
static int env_is_as_saved(jl_stenv_t *e, jl_savedenv_t *se, jl_varbinding_t *skip1, jl_varbinding_t *skip2) JL_NOTSAFEPOINT
{
    jl_value_t **roots = se->roots;
    if (se->gcframe.nroots == JL_GC_ENCODE_PUSHARGS(1))
        roots = jl_svec_data((jl_svec_t*)se->roots[0]);
    jl_savedvar_t *s = se->vars;
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev, roots += 3, s++) {
        jl_varbinding_t *length = v->intvalued ? length_of((jl_value_t*)v->var, e).vb : NULL;
        if (length != NULL && (length == skip1 || length == skip2))
            continue;
        if (v->lb != roots[0] || v->ub != roots[1] || (jl_value_t*)v->innervars != roots[2] ||
            v->min_length != s->min_length || v->from != s->from)
            return 0;
        if (has_one_value_below(v->ub) && v->occurs_inv == s->occurs_inv)
            continue;
        if ((!(v->intvalued && !cov_count(v)) && (v->occurs != s->occurs || v->occurs_inv != s->occurs_inv)) ||
            v->occurs_cov != s->occurs_cov || v->cov_diag != s->cov_diag || v->concrete != s->concrete)
            return 0;
    }
    return 1;
}

static jl_value_t *intersect_union(jl_value_t *x, jl_uniontype_t *u, jl_stenv_t *e, int8_t R, jl_param_pos_t param) JL_CANSAFEPOINT
{
    int no_free = !jl_has_free_typevars(x) && !jl_has_free_typevars((jl_value_t*)u);
    if (param == PARAM_INVARIANT || no_free) {
        jl_value_t *a=NULL, *b=NULL;
        JL_GC_PUSH2(&a, &b);
        jl_varbinding_t *vars = NULL;
        if (no_free) {
            vars = e->vars;
            e->vars = NULL;
        }
        jl_saved_unionstate_t oldRunions; push_unionstate(&oldRunions, &e->Runions);
        a = R ? intersect_all(x, u->a, e, 0) : intersect_all(u->a, x, e, 0);
        b = R ? intersect_all(x, u->b, e, 0) : intersect_all(u->b, x, e, 0);
        pop_unionstate(&e->Runions, &oldRunions);
        if (vars) e->vars = vars;
        jl_value_t *i = simple_join(a,b);
        JL_GC_POP();
        return i;
    }
    jl_value_t *choice;
    if (e->vararg_elements) {
        choice = pick_union_element((jl_value_t*)u, e, 1);
    }
    else {
        // Disjoint branches empty this intersect_all iteration. Skip them without recording
        // choices that would repeat the surrounding work. Decisions depend only on x and u.
        if (obviously_disjoint(x, (jl_value_t*)u, 0))
            return jl_bottom_type;
        // Every subtree walked into is known to overlap x, so a disjoint arm implies the
        // other one overlaps.
        choice = (jl_value_t*)u;
        do {
            jl_uniontype_t *uc = (jl_uniontype_t*)choice;
            if (obviously_disjoint(x, uc->a, 0))
                choice = uc->b;
            else if (obviously_disjoint(x, uc->b, 0))
                choice = uc->a;
            else
                choice = pick_union_decision(e, 1) ? uc->b : uc->a;
        } while (jl_is_uniontype(choice));
    }
    // try all possible choices in covariant position; union them all together at the top level
    if (e->vars == NULL)
        return R ? intersect(x, choice, e, param) : intersect(choice, x, e, param);
    jl_savedenv_t se;
    save_env(e, &se, 1);
    jl_value_t *res = R ? intersect(x, choice, e, param) : intersect(choice, x, e, param);
    if (e->Runions.more > e->state_more && !env_is_as_saved(e, &se, NULL, NULL))
        e->state_more = e->Runions.more;
    free_env(&se);
    return res;
}

static int relate_lengths(jl_value_t *x, jl_value_t *y, ssize_t more, jl_stenv_t *e) JL_CANSAFEPOINT;

// set a variable to a non-type constant
static jl_value_t *set_var_to_const(jl_varbinding_t *bb, jl_value_t *v JL_MAYBE_UNROOTED, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (jl_is_long(v)) {
        JL_GC_PUSH1(&v);
        int related = relate_lengths((jl_value_t*)bb->var, v, 0, e);
        JL_GC_POP();
        return related ? v : jl_bottom_type;
    }
    if (bb->lb == jl_bottom_type && bb->ub == (jl_value_t*)jl_any_type)
        bb->lb = bb->ub = v;
    else if (!jl_egal(v, bb->lb))
        return jl_bottom_type;
    return v;
}

// similar to `subtype_by_bounds`, used to avoid stack-overflow caused by circular constraints.
static int try_subtype_by_bounds(jl_value_t *a, jl_value_t *b, jl_stenv_t *e)
{
    if (jl_is_uniontype(a))
        return try_subtype_by_bounds(((jl_uniontype_t *)a)->a, b, e) &&
               try_subtype_by_bounds(((jl_uniontype_t *)a)->b, b, e);
    else if (jl_is_uniontype(b))
        return try_subtype_by_bounds(a, ((jl_uniontype_t *)b)->a, e) ||
               try_subtype_by_bounds(a, ((jl_uniontype_t *)b)->b, e);
    else if (a == jl_bottom_type || b == (jl_value_t *)jl_any_type || obviously_egal(a, b))
        return 1;
    else if (!jl_is_typevar(b))
        return 0;
    else if (jl_is_typevar(a) && subtype_by_bounds(a, b, e))
        return 1;
    // check if `Union{a, ...} <: b`.
    int innervar = 0;
    jl_varbinding_t *vb = lookup_binding(e, (jl_tvar_t *)b, &innervar);
    if (vb == NULL && !innervar)
        return subtype_singleton_typevar(a, (jl_tvar_t*)b);
    jl_value_t *blb = vb ? vb->lb : ((jl_tvar_t *)b)->lb;
    return obviously_in_union(a, blb);
}

static int subtype_in_env_existential(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT;

static int try_subtype_in_env_existential(jl_value_t *a, jl_value_t *b, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (try_subtype_by_bounds(a, b, e))
        return 1;
    jl_savedenv_t se;
    save_env(e, &se, 1);
    int ret = subtype_in_env_existential(a, b, e);
    restore_env(e, &se, 1);
    free_env(&se);
    return ret;
}

static int subtype_in_env_nonexistential(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT;

static int try_subtype_in_env_nonexistential(jl_value_t *a, jl_value_t *b, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (try_subtype_by_bounds(a, b, e))
        return 1;
    jl_savedenv_t se;
    save_env(e, &se, 0); // Set root=0 as this is a nonexistential subtype check (no bounds change in env)
    int ret = subtype_in_env_nonexistential(a, b, e);
    restore_env(e, &se, 0);
    free_env(&se);
    return ret;
}

// Whether a comparison may have to go through the members of a union in `x`.
static int has_union_choice(jl_value_t *x, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (jl_is_uniontype(x))
        return 1;
    if (jl_is_unionall(x))
        return has_union_choice(((jl_unionall_t*)x)->var->ub, e) || has_union_choice(((jl_unionall_t*)x)->body, e);
    if (jl_is_vararg(x))
        return has_union_choice(jl_unwrap_vararg(x), e);
    if (jl_is_typevar(x)) {
        jl_varbinding_t *vb = lookup(e, (jl_tvar_t*)x);
        jl_value_t *ub = vb == NULL ? ((jl_tvar_t*)x)->ub : vb->ub;
        return jl_has_free_typevars(ub) || has_union_choice(ub, e);
    }
    for (size_t i = 0; jl_is_tuple_type(x) && i < jl_nparams(x); i++) {
        if (has_union_choice(jl_tparam(x, i), e))
            return 1;
    }
    return 0;
}

// Whether `x` is below a member of the union `y` that has no existential variable.
static int below_closed_member(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (jl_is_uniontype(y))
        return below_closed_member(x, ((jl_uniontype_t*)y)->a, e) ||
               below_closed_member(x, ((jl_uniontype_t*)y)->b, e);
    return !has_existential_typevar(y, e) && try_subtype_in_env_nonexistential(x, y, e);
}

// subtype, treating all vars as existential
static int subtype_in_env_existential(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (x == jl_bottom_type || y == (jl_value_t*)jl_any_type || obviously_in_union(y, x))
        return 1;
    int8_t *rs = (int8_t*)alloca(current_env_length(e));
    jl_varbinding_t *v = e->vars;
    int n = 0;
    while (v != NULL) {
        rs[n++] = v->existential;
        v->existential = 1;
        v = v->prev;
    }
    int issub = subtype_in_env(x, y, e);
    n = 0; v = e->vars;
    while (v != NULL) {
        v->existential = rs[n++];
        v = v->prev;
    }
    return issub;
}

// subtype, treating all vars as nonexistential
static int subtype_in_env_nonexistential(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (x == jl_bottom_type || y == (jl_value_t*)jl_any_type || obviously_in_union(y, x))
        return 1;
    int8_t *rs = (int8_t*)alloca(current_env_length(e));
    jl_varbinding_t *v = e->vars;
    int n = 0;
    while (v != NULL) {
        rs[n++] = v->existential;
        v->existential = 0;
        v = v->prev;
    }
    int for_all = e->for_all;
    e->for_all = 1;
    int issub = subtype_in_env(x, y, e);
    e->for_all = for_all;
    n = 0; v = e->vars;
    while (v != NULL) {
        v->existential = rs[n++];
        v = v->prev;
    }
    return issub;
}

// Whether `x` mentions `y`, directly or through the bounds of the variables it mentions.
static int reachable_var_(jl_value_t *x, jl_tvar_t *y, jl_stenv_t *e, int8_t *seen) JL_NOTSAFEPOINT
{
    if (!jl_has_free_typevars(x))
        return 0;
    if (jl_has_typevar(x, y))
        return 1;
    size_t i = 0;
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev) {
        size_t n = v->innervars == NULL ? 0 : jl_array_nrows(v->innervars);
        for (size_t j = 0; j <= n; j++, i++) {
            jl_tvar_t *w = j == n ? v->var : (jl_tvar_t*)jl_array_ptr_ref(v->innervars, j);
            if (seen[i] || !jl_has_typevar(x, w))
                continue;
            seen[i] = 1;
            if (reachable_var_(j == n ? v->lb : w->lb, y, e, seen) ||
                reachable_var_(j == n ? v->ub : w->ub, y, e, seen))
                return 1;
        }
    }
    return 0;
}

// During an intersection no variable may be reached from its own bounds.
static int reachable_var(jl_value_t *x, jl_tvar_t *y, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (!jl_has_free_typevars(x))
        return 0;
    size_t n = 0;
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev)
        n += 1 + (v->innervars == NULL ? 0 : jl_array_nrows(v->innervars));
    int8_t *seen = (int8_t*)alloca(n);
    memset(seen, 0, n);
    return reachable_var_(x, y, e, seen);
}

static int never_below_by_name(jl_value_t *t, jl_value_t *ub) JL_CANSAFEPOINT;

// The member of the union `u` that may be above `t` judging by the names, if there is only one.
static jl_value_t *only_member_above(jl_value_t *t, jl_value_t *u JL_PROPAGATES_ROOT, int *count) JL_CANSAFEPOINT
{
    if (jl_is_uniontype(u)) {
        jl_value_t *a = only_member_above(t, ((jl_uniontype_t*)u)->a, count);
        jl_value_t *b = only_member_above(t, ((jl_uniontype_t*)u)->b, count);
        return *count == 1 ? (a ? a : b) : NULL;
    }
    if (never_below_by_name(t, u))
        return NULL;
    (*count)++;
    return u;
}

static int part_of_itself(jl_value_t *t, jl_tvar_t *v, jl_value_t *val, int equal, int inside, jl_stenv_t *e) JL_CANSAFEPOINT;

// `part_of_itself` for the members `t` of the union `u` that no other member may contain.
static int member_part_of_itself(jl_value_t *t, jl_value_t *u, jl_tvar_t *v, jl_value_t *val, int inside, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (jl_is_uniontype(t))
        return member_part_of_itself(((jl_uniontype_t*)t)->a, u, v, val, inside, e) ||
               member_part_of_itself(((jl_uniontype_t*)t)->b, u, v, val, inside, e);
    int count = 0;
    return part_of_itself(t, v, val, 1, inside, e) &&
           only_member_above(t == (jl_value_t*)v ? val : t, u, &count) == t;
}

// Whether `v == t`, or only `v <: t` if `equal` is 0, would make `v` a part of itself, which no
// type is. `val` is what `v` equals and `inside` tells whether `t` is already a part of it.
static int part_of_itself(jl_value_t *t, jl_tvar_t *v, jl_value_t *val, int equal, int inside, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (t == (jl_value_t*)v)
        return inside;
    if (!reachable_var(t, v, e))
        return 0;
    if (jl_is_typevar(t)) {
        jl_varbinding_t *vb = lookup(e, (jl_tvar_t*)t);
        jl_value_t *lb = vb ? vb->lb : ((jl_tvar_t*)t)->lb, *ub = vb ? vb->ub : ((jl_tvar_t*)t)->ub;
        return (!equal || lb == ub) && part_of_itself(ub, v, val, equal, inside, e);
    }
    if (jl_is_unionall(t)) {
        jl_unionall_t *u = unalias_unionall((jl_unionall_t*)t, e);
        JL_GC_PUSH1(&u);
        int part = part_of_itself(u->body, v, val, equal, inside, e);
        JL_GC_POP();
        return part;
    }
    if (jl_is_uniontype(t))
        return equal && member_part_of_itself(t, t, v, val, inside, e);
    if (jl_is_typeeq(t))
        return equal && part_of_itself(jl_typeeq_T(t), v, val, equal, 1, e);
    // only a tuple type passes on that it is above another type
    if (!jl_is_datatype(t) || !(equal || jl_is_tuple_type(t)))
        return 0;
    for (size_t i = 0; i < jl_nparams(t); i++) {
        jl_value_t *p = jl_tparam(t, i);
        if (jl_is_vararg(p)) {
            if (!equal || jl_unwrap_vararg_num(p) != NULL)
                continue; // the tail may be empty
            p = jl_unwrap_vararg(p);
        }
        if (part_of_itself(p, v, val, equal, 1, e))
            return 1;
    }
    return 0;
}

static jl_value_t *bind_var(jl_value_t *t, jl_tvar_t *var, int may_be_diagonal, jl_stenv_t *e) JL_CANSAFEPOINT;

// Record that the variable of `bb` is below `ub`. Returns 0 if no type is.
static int set_upper_bound(jl_varbinding_t *bb, jl_value_t *ub JL_MAYBE_UNROOTED, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_tvar_t *v = bb->var;
    if (!reachable_var(ub, v, e)) {
        bb->ub = ub;
        return 1;
    }
    int ok = 1;
    JL_GC_PUSH1(&ub);
    if (part_of_itself(ub, v, ub, 0, 0, e) ||
        (jl_is_datatype(ub) && !jl_is_abstracttype(ub) && !jl_is_tuple_type(ub) && part_of_itself(ub, v, ub, 1, 0, e))) {
        // only `Union{}` is below `ub` then
        bb->ub = jl_bottom_type;
        ok = bb->lb == jl_bottom_type || jl_is_typevar(bb->lb);
    }
    else if (!in_union(ub, (jl_value_t*)v)) {
        ub = bind_var(ub, v, 0, e);
        for (jl_varbinding_t *w = e->vars; w != NULL; w = w->prev) {
            int below = reachable_var(w->ub, v, e);
            if (w != bb && jl_has_typevar(ub, w->var) && (below || reachable_var(w->lb, v, e))) {
                jl_tvar_t *any = jl_new_typevar(w->var->name, jl_bottom_type, below ? (jl_value_t*)jl_any_type : w->ub);
                JL_GC_PUSH1(&any);
                ub = jl_substitute_var(ub, w->var, (jl_value_t*)any);
                ub = bind_var(ub, any, 0, e);
                JL_GC_POP();
            }
        }
        if (!reachable_var(ub, v, e))
            bb->ub = ub;
    }
    JL_GC_POP();
    return ok;
}

// The variable of `bb`, now below `ub`, or `Union{}` if it has no other value.
static jl_value_t *var_below(jl_varbinding_t *bb, jl_value_t *ub JL_MAYBE_UNROOTED, jl_stenv_t *e) JL_CANSAFEPOINT
{
    return set_upper_bound(bb, ub, e) && bb->ub != jl_bottom_type ? (jl_value_t*)bb->var : jl_bottom_type;
}

static void forget_bounds(jl_varbinding_t *bb) JL_NOTSAFEPOINT
{
    bb->lb = jl_bottom_type;
    bb->ub = jl_has_free_typevars(bb->var->ub) ? (jl_value_t*)jl_any_type : bb->var->ub;
}

static int intersect_var_ccheck_in_env(jl_value_t *xlb, jl_value_t *xub, jl_value_t *ylb, jl_value_t *yub, jl_stenv_t *e, int flip) JL_CANSAFEPOINT;

// A member of the union `u` with this `name`; `count` goes up by the number of them.
static jl_value_t *only_arm_named(jl_value_t *u JL_PROPAGATES_ROOT, jl_typename_t *name, int *count) JL_NOTSAFEPOINT
{
    if (jl_is_uniontype(u)) {
        jl_value_t *a = only_arm_named(((jl_uniontype_t*)u)->a, name, count);
        jl_value_t *b = only_arm_named(((jl_uniontype_t*)u)->b, name, count);
        return a ? a : b;
    }
    if (!jl_is_datatype(u) || ((jl_datatype_t*)u)->name != name)
        return NULL;
    (*count)++;
    return u;
}

static int match_value(jl_value_t *a, jl_value_t *val, jl_array_t *vars, jl_array_t *vals, int guess) JL_CANSAFEPOINT;

// `match_value` for each member `arm` of the union `u` that must equal a certain member of `val`, or
// that is the only one of its name if `guess`.
static int match_union_arms(jl_value_t *arm, jl_value_t *u, jl_value_t *val, jl_array_t *vars, jl_array_t *vals, int guess) JL_CANSAFEPOINT
{
    if (jl_is_uniontype(arm))
        return match_union_arms(((jl_uniontype_t*)arm)->a, u, val, vars, vals, guess) &&
               match_union_arms(((jl_uniontype_t*)arm)->b, u, val, vars, vals, guess);
    if (!jl_is_datatype(arm))
        return 1;
    int above = 0, below = 0;
    jl_value_t *other, *back;
    if (guess) {
        jl_typename_t *name = ((jl_datatype_t*)arm)->name;
        other = only_arm_named(val, name, &above);
        back = only_arm_named(u, name, &below);
    }
    else {
        // each has to contain the other if nothing else can
        other = only_member_above(arm, val, &above);
        back = other == NULL ? NULL : only_member_above(other, u, &below);
    }
    if (above != 1 || below != 1 || back != arm || !jl_is_datatype(other))
        return 1;
    return match_value(arm, other, vars, vals, guess);
}

// Fill `vals` with what `vars` must be for `a` to equal `val`. Returns 0 if a variable would need two values.
static int match_value(jl_value_t *a, jl_value_t *val, jl_array_t *vars, jl_array_t *vals, int guess) JL_CANSAFEPOINT
{
    if (a == val)
        return 1;
    if (jl_is_vararg(a) || jl_is_vararg(val)) {
        if (!jl_is_vararg(a) || !jl_is_vararg(val))
            return 1;
        jl_value_t *na = jl_unwrap_vararg_num(a), *nval = jl_unwrap_vararg_num(val);
        // the elements of two empty tails may differ
        if ((guess || na == NULL || nval == NULL) && !match_value(jl_unwrap_vararg(a), jl_unwrap_vararg(val), vars, vals, guess))
            return 0;
        return na == NULL || nval == NULL || match_value(na, nval, vars, vals, guess);
    }
    if (jl_is_typevar(a)) {
        for (size_t i = 0; i < jl_array_nrows(vals); i++) {
            if (jl_array_ptr_ref(vars, i) != a)
                continue;
            jl_value_t *old = jl_array_ptr_ref(vals, i);
            if (old != NULL)
                return old == a || obviously_egal(old, val);
            jl_array_ptr_set(vals, i, val);
            return 1;
        }
        return 1;
    }
    if (jl_is_uniontype(a))
        return match_union_arms(a, a, val, vars, vals, guess);
    if (!jl_is_datatype(a) || !jl_is_datatype(val) || ((jl_datatype_t*)a)->name != ((jl_datatype_t*)val)->name ||
        jl_nparams(a) != jl_nparams(val))
        return 1;
    for (size_t i = 0; i < jl_nparams(a); i++) {
        if (!match_value(jl_tparam(a, i), jl_tparam(val, i), vars, vals, guess))
            return 0;
    }
    return 1;
}

// Whether `v`, or the upper bound of `v` if it is a variable, is below `ub`.
static int within_bound(jl_value_t *v, jl_value_t *ub, jl_stenv_t *e) JL_CANSAFEPOINT
{
    while (jl_is_typevar(v) && ub != (jl_value_t*)jl_any_type && !in_union(ub, v)) {
        jl_varbinding_t *vb = lookup(e, (jl_tvar_t*)v);
        v = vb ? vb->ub : ((jl_tvar_t*)v)->ub;
    }
    return ub == (jl_value_t*)jl_any_type || in_union(ub, v) || (jl_is_type(v) && jl_subtype(v, ub));
}

// The free variables that occur in `t` and not only in bounds, without repetition, in the first `count` entries.
static jl_array_t *distinct_free_typevars(jl_value_t *t, size_t *count) JL_CANSAFEPOINT
{
    jl_array_t *vars = jl_find_free_typevars(t);
    size_t n = 0;
    for (size_t i = 0; i < jl_array_nrows(vars); i++) {
        jl_value_t *w = jl_array_ptr_ref(vars, i);
        size_t j = 0;
        while (j < n && jl_array_ptr_ref(vars, j) != w)
            j++;
        if (j == n && jl_has_typevar(t, (jl_tvar_t*)w))
            jl_array_ptr_set(vars, n++, w);
    }
    *count = n;
    return vars;
}

static int has_mark(jl_stenv_t *e, jl_value_t *v, jl_value_t *mark) JL_NOTSAFEPOINT
{
    for (size_t i = 0; e->marks != NULL && i < jl_array_nrows(e->marks); i += 2) {
        if (jl_array_ptr_ref(e->marks, i) == v && jl_array_ptr_ref(e->marks, i + 1) == mark)
            return 1;
    }
    return 0;
}

static void add_mark(jl_stenv_t *e, jl_value_t *v, jl_value_t *mark) JL_CANSAFEPOINT
{
    if (e->marks == NULL || has_mark(e, v, mark))
        return;
    jl_array_ptr_1d_push(e->marks, v);
    jl_array_ptr_1d_push(e->marks, mark);
}

// How often every type in `t` uses `v` at least, up to twice and in covariant positions only unless `anywhere`.
static int least_uses(jl_value_t *t, jl_tvar_t *v, int anywhere) JL_NOTSAFEPOINT
{
    if (t == (jl_value_t*)v)
        return 1;
    if (jl_is_uniontype(t)) {
        int a = least_uses(((jl_uniontype_t*)t)->a, v, anywhere), b = least_uses(((jl_uniontype_t*)t)->b, v, anywhere);
        return a < b ? a : b;
    }
    if (jl_is_unionall(t)) {
        jl_tvar_t *w = ((jl_unionall_t*)t)->var;
        jl_value_t *body = ((jl_unionall_t*)t)->body;
        if (w == v)
            return 0;
        // the uses in a bound are not added to others
        int a = least_uses(body, v, anywhere), b = least_uses(w->ub, v, anywhere);
        return b > a && least_uses(body, w, 1) > 0 ? b : a;
    }
    if (anywhere && jl_is_some_Type(t))
        return least_uses(jl_some_Type_T(t), v, anywhere);
    int n = 0;
    for (size_t i = 0; jl_is_datatype(t) && (anywhere || jl_is_tuple_type(t)) && n < 2 && i < jl_nparams(t); i++)
        n += least_uses(jl_tparam(t, i), v, anywhere);
    return n < 2 ? n : 2;
}

// Mark the variables of `t`, which takes the place of another term, unless `t` alone makes them concrete.
static void mark_new_uses(jl_value_t *t, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (e->marks == NULL || !jl_has_free_typevars(t))
        return;
    size_t n;
    jl_array_t *vars = distinct_free_typevars(t, &n);
    JL_GC_PUSH1(&vars);
    for (size_t i = 0; i < n; i++) {
        jl_value_t *v = jl_array_ptr_ref(vars, i);
        if (least_uses(t, (jl_tvar_t*)v, 0) < 2 || var_occurs_invariant(t, (jl_tvar_t*)v))
            add_mark(e, v, jl_false);
    }
    JL_GC_POP();
}

// Mark the variables that both `x` and `y` use, as their meet `t` puts the uses together.
static void mark_shared_uses(jl_value_t *x, jl_value_t *y, jl_value_t *t, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (e->marks == NULL || x == y || !jl_has_free_typevars(x) || !jl_has_free_typevars(y) || !jl_has_free_typevars(t))
        return;
    size_t n;
    jl_array_t *vars = distinct_free_typevars(t, &n);
    JL_GC_PUSH1(&vars);
    for (size_t i = 0; i < n; i++) {
        jl_tvar_t *v = (jl_tvar_t*)jl_array_ptr_ref(vars, i);
        if (jl_has_typevar(x, v) && jl_has_typevar(y, v))
            add_mark(e, (jl_value_t*)v, jl_false);
    }
    JL_GC_POP();
}

// Drop the entries of `marks` after the first `n`.
static void forget_marks(jl_stenv_t *e, size_t n) JL_CANSAFEPOINT
{
    if (e->marks != NULL && jl_array_nrows(e->marks) > n)
        jl_array_del_end(e->marks, jl_array_nrows(e->marks) - n);
}

// `t` with the first `n` of `vars` replaced by their `vals`, where they have one, or NULL if that is no type.
static jl_value_t *substitute_matched(jl_value_t *t, jl_array_t *vars, jl_array_t *vals, size_t n) JL_CANSAFEPOINT
{
    JL_GC_PUSH1(&t);
    for (size_t i = 0; t != NULL && i < n; i++) {
        jl_value_t *w = jl_array_ptr_ref(vars, i), *v = jl_array_ptr_ref(vals, i);
        if (v == NULL || v == w)
            continue;
        if (t == w)
            t = v;
        else if (jl_has_typevar(t, (jl_tvar_t*)w))
            t = jl_substitute_var_nothrow(t, (jl_tvar_t*)w, v, 1);
    }
    JL_GC_POP();
    return t;
}

// Replace the closed variable `v` by `to` in the bounds of every variable.
static void rename_closed(jl_tvar_t *v, jl_value_t *to, jl_stenv_t *e) JL_CANSAFEPOINT
{
    mark_new_uses(to, e);
    for (jl_varbinding_t *vb = e->vars; vb != NULL; vb = vb->prev) {
        if (jl_has_typevar(vb->lb, v))
            vb->lb = jl_substitute_var(vb->lb, v, to);
        if (jl_has_typevar(vb->ub, v))
            vb->ub = jl_substitute_var(vb->ub, v, to);
    }
}

// Give the first `n` of `vars`, the closed variables of the value `val` of `bb`, that nothing but `val`
// mentions what makes `val` look like `a`. Any other choice for them leads to the same types.
static int guess_unshared(jl_value_t *val, jl_value_t *a, jl_array_t *vars, jl_array_t *vals, size_t n, jl_varbinding_t *bb, jl_stenv_t *e) JL_CANSAFEPOINT
{
    int8_t *shared = (int8_t*)alloca(n + 1);
    int missing = 0;
    for (size_t i = 0; i < n; i++) {
        jl_tvar_t *w = (jl_tvar_t*)jl_array_ptr_ref(vars, i);
        shared[i] = jl_array_ptr_ref(vals, i) != NULL;
        for (jl_varbinding_t *v = e->vars; !shared[i] && v != NULL; v = v->prev) {
            shared[i] = v != bb && (jl_has_typevar(v->lb, w) || jl_has_typevar(v->ub, w));
            for (size_t j = 0; !shared[i] && v->innervars != NULL && j < jl_array_nrows(v->innervars); j++) {
                jl_tvar_t *z = (jl_tvar_t*)jl_array_ptr_ref(v->innervars, j);
                shared[i] = (jl_has_typevar(z->lb, w) || jl_has_typevar(z->ub, w)) && !jl_has_typevar(val, z);
            }
        }
        missing |= !shared[i];
    }
    if (!missing)
        return 1;
    jl_array_t *guesses = jl_array_copy(vals);
    JL_GC_PUSH1(&guesses);
    int ok = match_value(val, a, vars, guesses, 1);
    for (size_t i = 0; ok && i < n; i++) {
        if (!shared[i])
            jl_array_ptr_set(vals, i, jl_array_ptr_ref(guesses, i));
    }
    JL_GC_POP();
    return ok;
}

// Make `a` equal to the value that `bb` already has by giving a value to the variables of `a`.
// Returns 0 and leaves the environment as it was if this can not be decided by matching the two.
static int equate_with_value(jl_value_t *a, jl_varbinding_t *bb, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_array_t *closed = NULL, *closedvals = NULL, *vars = NULL, *vals = NULL;
    jl_value_t *val = bb->ub, *t = NULL;
    JL_GC_PUSH6(&closed, &closedvals, &vars, &vals, &val, &t);
    size_t nclosed, n;
    closed = distinct_free_typevars(val, &nclosed);
    closedvals = jl_alloc_vec_any(nclosed);
    for (size_t i = 0; i < nclosed; i++) {
        jl_value_t *w = jl_array_ptr_ref(closed, i);
        if (lookup(e, (jl_tvar_t*)w) != NULL || has_mark(e, w, jl_true))
            jl_array_ptr_set(closedvals, i, w);
    }
    int ok = match_value(val, a, closed, closedvals, 0) && guess_unshared(val, a, closed, closedvals, nclosed, bb, e);
    for (size_t i = 0; ok && i < nclosed; i++) {
        jl_tvar_t *w = (jl_tvar_t*)jl_array_ptr_ref(closed, i);
        jl_value_t *v = jl_array_ptr_ref(closedvals, i);
        if (v == NULL || v == (jl_value_t*)w)
            continue;
        t = substitute_matched(w->ub, closed, closedvals, nclosed);
        ok = t != NULL && (w->lb == jl_bottom_type || w->lb == v) && within_bound(v, t, e);
    }
    if (ok) {
        val = substitute_matched(val, closed, closedvals, nclosed);
        ok = val != NULL;
    }
    vars = distinct_free_typevars(a, &n);
    vals = jl_alloc_vec_any(n);
    for (size_t i = 0; ok && i < n; i++) {
        jl_tvar_t *w = (jl_tvar_t*)jl_array_ptr_ref(vars, i);
        jl_varbinding_t *wb = lookup(e, w);
        if (jl_has_typevar(val, w))
            jl_array_ptr_set(vals, i, (jl_value_t*)w);
        else if (wb == NULL || wb->depth0 > bb->depth0)
            ok = 0;
        else if (wb->lb == wb->ub)
            jl_array_ptr_set(vals, i, wb->lb);
    }
    ok = ok && match_value(a, val, vars, vals, 0);
    for (size_t i = 0; ok && i < n; i++)
        ok = jl_array_ptr_ref(vals, i) != NULL;
    if (ok) {
        t = substitute_matched(a, vars, vals, n);
        ok = t != NULL && (obviously_egal(t, val) || jl_types_equal(t, val));
    }
    for (size_t i = 0; ok && i < n; i++) {
        jl_value_t *w = jl_array_ptr_ref(vars, i), *v = jl_array_ptr_ref(vals, i);
        if (v == w)
            continue;
        jl_varbinding_t *wb = lookup(e, (jl_tvar_t*)w);
        if (wb->lb == wb->ub)
            continue;
        t = substitute_matched(wb->ub, vars, vals, n);
        ok = t != NULL && (wb->lb == jl_bottom_type || wb->lb == v) && within_bound(v, t, e);
    }
    if (ok) {
        jl_savedenv_t se;
        save_env(e, &se, 1);
        for (size_t i = 0; i < n; i++) {
            jl_value_t *w = jl_array_ptr_ref(vars, i), *v = jl_array_ptr_ref(vals, i);
            if (v != w) {
                jl_varbinding_t *wb = lookup(e, (jl_tvar_t*)w);
                if (jl_is_long(v) || (wb->intvalued && jl_is_typevar(v)))
                    ok = ok && relate_lengths(w, v, 0, e);
                else
                    wb->lb = wb->ub = v;
            }
        }
        for (jl_varbinding_t *vb = e->vars; ok && vb != NULL; vb = vb->prev) {
            if (vb == bb)
                continue;
            t = substitute_matched(vb->lb, closed, closedvals, nclosed);
            if ((ok = t != NULL))
                vb->lb = t;
            t = substitute_matched(vb->ub, closed, closedvals, nclosed);
            if ((ok = ok && t != NULL))
                vb->ub = t;
        }
        bb->lb = bb->ub = val;
        for (jl_varbinding_t *vb = e->vars; ok && vb != NULL; vb = vb->prev)
            ok = !reachable_var(vb->lb, vb->var, e) && !reachable_var(vb->ub, vb->var, e);
        for (size_t i = 0; ok && i < nclosed; i++) {
            jl_value_t *v = jl_array_ptr_ref(closedvals, i);
            if (v != NULL && v != jl_array_ptr_ref(closed, i))
                mark_new_uses(v, e);
        }
        if (!ok)
            restore_env(e, &se, 1);
        free_env(&se);
    }
    JL_GC_POP();
    return ok;
}

// Whether every type that `bb` binds uses the variable twice and no concrete type lies between its lower bound and `ub`.
static int no_concrete_value(jl_varbinding_t *bb, jl_value_t *ub, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (bb->lb == jl_bottom_type || jl_is_typevar(bb->lb) || !jl_is_type(ub) || least_uses(bb->ua->body, bb->var, 0) < 2)
        return 0;
    jl_value_t *lb = widen_Type_if_concrete(bb->lb, e, NULL, 1);
    JL_GC_PUSH1(&lb);
    int none = obviously_disjoint(lb, ub, 0);
    JL_GC_POP();
    return none;
}

// The union of the members of `x` that have no free variables.
static jl_value_t *closed_members(jl_value_t *x) JL_CANSAFEPOINT
{
    if (!jl_is_uniontype(x))
        return jl_has_free_typevars(x) ? jl_bottom_type : x;
    jl_value_t *a = NULL, *b = NULL;
    JL_GC_PUSH2(&a, &b);
    a = closed_members(((jl_uniontype_t*)x)->a);
    b = closed_members(((jl_uniontype_t*)x)->b);
    a = simple_union(a, b);
    JL_GC_POP();
    return a;
}

static int mentions_any(jl_value_t *t, jl_array_t *vars) JL_NOTSAFEPOINT
{
    for (size_t i = 0; vars != NULL && i < jl_array_nrows(vars); i++) {
        if (jl_has_typevar(t, (jl_tvar_t*)jl_array_ptr_ref(vars, i)))
            return 1;
    }
    return 0;
}

static jl_value_t *intersect_var_(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, int8_t R, jl_param_pos_t param) JL_CANSAFEPOINT
{
    int innervar = 0;
    jl_varbinding_t *bb = lookup_binding(e, b, &innervar);
    if (bb == NULL) {
        if (innervar) {
            jl_value_t *res = R ? intersect_aside(a, b->ub, e, 0) : intersect_aside(b->ub, a, e, 0);
            return param == PARAM_INVARIANT && res != jl_bottom_type ? a : res;
        }
        if (singleton_typevar_subtype(b, a))
            return (jl_value_t*)b;
        if (subtype_singleton_typevar(a, b))
            return a;
        return jl_bottom_type;
    }
    if (reachable_var(bb->lb, b, e) || reachable_var(bb->ub, b, e))
        return a;
    for (jl_typeenv_t *f = e->intersecting; f != NULL; f = f->prev) {
        if (f->var == b && obviously_egal(f->val, a))
            return a;
    }
    if (is_length((jl_value_t*)b, bb, e) && !jl_is_typevar(a))
        return jl_is_long(a) && relate_lengths((jl_value_t*)b, a, 0, e) ? a : jl_bottom_type;
    if (bb->lb == bb->ub && jl_is_typevar(bb->lb))
        return R ? intersect(a, bb->lb, e, param) : intersect(bb->lb, a, e, param);
    if (!jl_is_type(a) && !jl_is_typevar(a))
        return set_var_to_const(bb, a, e);
    if (param == PARAM_INVARIANT) {
        int bounded = 0; // true if the meet is only an upper bound of `b`
        jl_value_t *lb = NULL, *ub = NULL;
        JL_GC_PUSH2(&lb, &ub);
        if (!jl_has_free_typevars(a)) {
            int ccheck = intersect_var_ccheck_in_env(bb->lb, bb->ub, a, a, e, !R);
            if (!ccheck) {
                JL_GC_POP();
                return jl_bottom_type;
            }
            ub = a;
        }
        else {
            if (jl_subtype(a, bb->ub)) {
                ub = a;
            }
            else if (jl_is_type(bb->ub) && obviously_egal(bb->lb, bb->ub) &&
                     equate_with_value(a, bb, e)) {
                JL_GC_POP();
                return (jl_value_t*)b;
            }
            else {
                // forget a value from an earlier pass that can not be matched
                if (obviously_egal(bb->lb, bb->ub) && mentions_any(bb->ub, e->stale))
                    forget_bounds(bb);
                if (never_below_by_name(a, bb->ub)) {
                    JL_GC_POP();
                    return jl_bottom_type;
                }
                int old_triangular = e->triangular;
                // Memorize the side we meet the triangular intersection on.
                e->triangular = R + 1;
                // the meet with the bound of `b` tells whether it can equal `a`
                ub = R ? intersect_aside(a, bb->ub, e, bb->depth0) : intersect_aside(bb->ub, a, e, bb->depth0);
                if (ub != jl_bottom_type && jl_is_type(bb->ub) && obviously_egal(bb->lb, bb->ub))
                    ub = bb->ub;
                else if (jl_has_free_typevars(ub) || (jl_is_some_Type(a) && jl_is_kind(ub)) || try_subtype_in_env_nonexistential(a, ub, e))
                    ub = a;
                else if (ub != jl_bottom_type) {
                    bounded = 1;
                    lb = closed_members(a);
                    lb = simple_join(bb->lb, lb);
                }
                e->triangular = old_triangular;
            }
            if (!bounded)
                lb = bb->lb;
            jl_savedenv_t se;
            save_env(e, &se, 1);
            int issub = subtype_in_env_existential(lb, ub, e);
            restore_env(e, &se, 1);
            free_env(&se);
            if (!issub) {
                JL_GC_POP();
                return jl_bottom_type;
            }
        }
        if (ub != (jl_value_t*)b) {
            if (reachable_var(ub, b, e)) {
                int none = part_of_itself(ub, b, ub, !bounded, 0, e) ||
                           (!jl_is_uniontype(a) && part_of_itself(ub, b, ub, 0, 0, e));
                JL_GC_POP();
                return none ? jl_bottom_type : a;
            }
            bounded = bounded && !obviously_egal(lb, ub);
            bb->ub = ub;
            bb->lb = bounded ? lb : ub;
            if (bounded || jl_has_free_typevars(ub))
                ub = (jl_value_t*)b;
        }
        JL_GC_POP();
        return ub;
    }
    jl_typeenv_t frame = { b, a, e->intersecting };
    e->intersecting = &frame;
    int old_triangular = e->triangular;
    int below = e->triangular && e->triangular - 1 != R; // true if `b <: a` is known
    if (below)
        e->triangular = 0;
    jl_value_t *ub = R ? intersect_aside(a, bb->ub, e, bb->depth0) : intersect_aside(bb->ub, a, e, bb->depth0);
    e->triangular = old_triangular;
    e->intersecting = frame.prev;
    if (ub == jl_bottom_type)
        return jl_bottom_type;
    if (below)
        return var_below(bb, ub, e);
    bb->constraint_used = 1;
    if (bb->constraintkind == 1) {
        if (!jl_is_some_Type(ub) && !jl_is_uniontype(ub) && !jl_is_unionall(ub)) {
            if (bb->concrete) {
                JL_GC_PUSH1(&ub);
                int none = no_concrete_value(bb, ub, e);
                JL_GC_POP();
                if (none)
                    return jl_bottom_type;
            }
            // this branch is a fast path if there are no `Type`s and not needed for correctness
            return var_below(bb, ub, e);
        }
        jl_value_t *ub2 = NULL;
        JL_GC_PUSH2(&ub, &ub2);
        ub2 = widen_Type_to_union(ub, bb->ub, e);
        if (ub2 != ub) {
            if (!set_upper_bound(bb, ub2, e)) {
                JL_GC_POP();
                return jl_bottom_type;
            }
            if (jl_is_concrete_type(ub2)) {
                // all members widened to the same concrete kind
                JL_GC_POP();
                return ub;
            }
            bb->widened_to_kind = 1;
            JL_GC_POP();
            return (jl_value_t*)b;
        }
        ub = var_below(bb, ub, e);
        JL_GC_POP();
        return ub;
    }
    else if (bb->constraintkind == 0) {
        JL_GC_PUSH1(&ub);
        if (!jl_is_typevar(a) && try_subtype_in_env_nonexistential(bb->ub, a, e)) {
            JL_GC_POP();
            return (jl_value_t*)b;
        }
        JL_GC_POP();
        return ub;
    }
    assert(bb->constraintkind == 2);
    if (jl_egal(bb->ub, bb->lb))
        return ub == bb->ub && jl_has_free_typevars(ub) ? (jl_value_t*)b : ub;
    if (ub == a && bb->lb != jl_bottom_type)
        return ub;
    if (is_leaf_bound(ub) && !reachable_var(ub, b, e))
        bb->lb = ub;
    // TODO: can we improve this bound by pushing a new variable into the environment
    // and adding that to the lower bound of our variable?
    //jl_value_t *ntv = NULL;
    //JL_GC_PUSH2(&ntv, &ub);
    //if (bb->innervars == NULL)
    //    bb->innervars = jl_alloc_array_1d(jl_array_any_type, 0);
    //ntv = (jl_value_t*)jl_new_typevar(b->name, bb->lb, ub);
    //jl_array_ptr_1d_push(bb->innervars, ntv);
    //jl_value_t *lb = simple_join(b->lb, ntv);
    //JL_GC_POP();
    //bb->lb = lb;
    return ub;
}

static jl_value_t *intersect_var(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, int8_t R, jl_param_pos_t param) JL_CANSAFEPOINT
{
    if (param == PARAM_INVARIANT)
        return intersect_var_(b, a, e, R, param);
    jl_varbinding_t *bb = lookup(e, b);
    jl_value_t *res = NULL, *bound = bb == NULL ? b->ub : bb->ub;
    JL_GC_PUSH2(&res, &bound);
    res = intersect_var_(b, a, e, R, param);
    // the variable gives way to its bound
    if (res != (jl_value_t*)b && res != a && jl_has_free_typevars(res))
        mark_new_uses(bound, e);
    JL_GC_POP();
    return res;
}

typedef struct {
    jl_tvar_t *var;
    int want_inv;
} var_occurs_inside_ctx_t;

static int var_occurs_inside_visit(jl_value_t *v, int pos, jl_typeenv_t *binders, void *ctx_) JL_NOTSAFEPOINT
{
    var_occurs_inside_ctx_t *ctx = (var_occurs_inside_ctx_t*)ctx_;
    if (v == (jl_value_t*)ctx->var)
        return (pos & (ctx->want_inv ? JL_WALK_INVARIANT : JL_WALK_PARAM)) != 0;
    if (jl_is_unionall(v) && ((jl_unionall_t*)v)->var == ctx->var)
        return -1; // shadowed
    if (jl_is_known_closed(v))
        return -1;
    return 0;
}

JL_TYPE_WALKER(var_occurs_inside_walk, var_occurs_inside_visit)

// test whether `var` occurs inside constructors. `want_inv` tests only inside
// invariant constructors.
static int var_occurs_inside(jl_value_t *v, jl_tvar_t *var, int want_inv) JL_NOTSAFEPOINT
{
    var_occurs_inside_ctx_t ctx = { var, want_inv };
    return var_occurs_inside_walk(v, 0, NULL, &ctx);
}

// TODO: fuse with reachable_var?
static int has_typevar_via_flatten_env(jl_value_t *x, jl_tvar_t *t, jl_ivarbinding_t *allvars, int8_t *checked) JL_NOTSAFEPOINT
{
    if (jl_is_unionall(x)) {
        jl_tvar_t *var = ((jl_unionall_t *)x)->var;
        if (has_typevar_via_flatten_env(var->lb, t, allvars, checked) ||
            has_typevar_via_flatten_env(var->ub, t, allvars, checked))
            return 1;
        return var != t && has_typevar_via_flatten_env(((jl_unionall_t *)x)->body, t, allvars, checked);
    }
    else if (jl_is_uniontype(x)) {
        return has_typevar_via_flatten_env(((jl_uniontype_t *)x)->a, t, allvars, checked) ||
            has_typevar_via_flatten_env(((jl_uniontype_t *)x)->b, t, allvars, checked);
    }
    else if (jl_is_vararg(x)) {
        jl_vararg_t *v = (jl_vararg_t *)x;
        return (v->T && has_typevar_via_flatten_env(v->T, t, allvars, checked)) ||
            (v->N && has_typevar_via_flatten_env(v->N, t, allvars, checked));
    }
    else if (jl_is_datatype(x)) {
        for (size_t i = 0; i < jl_nparams(x); i++) {
            if (has_typevar_via_flatten_env(jl_tparam(x, i), t, allvars, checked))
                return 1;
        }
        return 0;
    }
    else if (jl_is_typevar(x)) {
        if (t == (jl_tvar_t *)x)
            return 1;
        size_t ind = 0;
        jl_ivarbinding_t *itemp = allvars;
        while (itemp && *itemp->var != (jl_tvar_t *)x)
        {
            ind++;
            itemp = itemp->next;
        }
        if (itemp == NULL || checked[ind])
            return 0;
        checked[ind] = 1;
        return has_typevar_via_flatten_env(*itemp->lb, t, allvars, checked) ||
            has_typevar_via_flatten_env(*itemp->ub, t, allvars, checked);
    }
    return 0;
}

static void check_diagonal(jl_value_t *t, jl_varbinding_t *troot, jl_param_pos_t param) JL_NOTSAFEPOINT;
static jl_value_t *insert_nondiagonal(jl_value_t *type, jl_varbinding_t *troot, int widen2ub) JL_CANSAFEPOINT;

// Whether a larger value of `v` makes `t` larger.
static int grows_with(jl_value_t *t, jl_tvar_t *v) JL_NOTSAFEPOINT
{
    if (t == (jl_value_t*)v || !jl_has_typevar(t, v))
        return 1;
    if (jl_is_uniontype(t))
        return grows_with(((jl_uniontype_t*)t)->a, v) && grows_with(((jl_uniontype_t*)t)->b, v);
    if (jl_is_vararg(t))
        return jl_unwrap_vararg_num(t) != (jl_value_t*)v && grows_with(jl_unwrap_vararg(t), v);
    if (!jl_is_tuple_type(t))
        return 0;
    for (size_t i = 0; i < jl_nparams(t); i++) {
        if (!grows_with(jl_tparam(t, i), v))
            return 0;
    }
    return 1;
}

// Whether `v` occurs in `t` only in upper bounds, of variables bound around all of `t`, that grow with it,
// and does not have to be concrete there if `may_be_diagonal`.
static int only_bounds_outer_vars(jl_value_t *t, jl_tvar_t *v, int may_be_diagonal) JL_NOTSAFEPOINT
{
    for (; jl_is_unionall(t); t = ((jl_unionall_t*)t)->body) {
        jl_tvar_t *w = ((jl_unionall_t*)t)->var;
        if (jl_has_typevar(w->lb, v) || !grows_with(w->ub, v))
            return 0;
        jl_varbinding_t vb;
        memset(&vb, 0, sizeof(vb));
        vb.var = v;
        if (may_be_diagonal && jl_has_typevar(w->ub, v)) {
            check_diagonal(w->ub, &vb, PARAM_NONE);
            if (cov_count(&vb) > 1)
                return 0;
        }
    }
    return !jl_has_typevar(t, v);
}

// Put `where var` around `t`, or its bound in its place if it only bounds others. Where `t` reads as
// diagonal in `var` although no input demands it, the uses of `var` get variables of their own.
static jl_value_t *bind_var(jl_value_t *t, jl_tvar_t *var, int may_be_diagonal, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_varbinding_t vb;
    memset(&vb, 0, sizeof(vb));
    vb.var = var;
    JL_GC_PUSH2(&t, &vb.innervars);
    check_diagonal(t, &vb, PARAM_NONE);
    int diagonal = cov_count(&vb) > 1 && !vb.occurs_inv;
    if (diagonal && !may_be_diagonal) {
        mark_new_uses(var->ub, e);
        t = insert_nondiagonal(t, &vb, 0);
        for (size_t i = 0; vb.innervars != NULL && i < jl_array_nrows(vb.innervars); i++)
            t = jl_type_unionall((jl_tvar_t*)jl_array_ptr_ref(vb.innervars, i), t);
        diagonal = 0;
    }
    if (!diagonal && only_bounds_outer_vars(t, var, may_be_diagonal)) {
        for (jl_value_t *w = t; jl_is_unionall(w); w = ((jl_unionall_t*)w)->body) {
            jl_value_t *ub = ((jl_unionall_t*)w)->var->ub;
            if (ub != (jl_value_t*)var && jl_has_typevar(ub, var))
                mark_new_uses(var->ub, e);
        }
        t = jl_substitute_var(t, var, var->ub);
    }
    else {
        t = jl_type_unionall(var, t);
    }
    JL_GC_POP();
    return t;
}

// Whether two covariant uses of the variable of `vb` make it concrete: none of them is new, or those in `u` do so already.
static int copies_are_diagonal(jl_varbinding_t *vb, jl_tvar_t *var, jl_unionall_t *u, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    return is_leaf_typevar(u->var) && !vb->body_occurs_inv &&
           (!has_mark(e, (jl_value_t*)var, jl_false) || least_uses(u->body, u->var, 0) > 1);
}

// How many tails in `t` that have a length named after `v` contain each other. `*most` is raised to the most that one is longer than `v`.
static int nested_tails(jl_value_t *t, jl_tvar_t *v, ssize_t *most, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (t == NULL || !jl_has_free_typevars(t))
        return 0;
    if (jl_is_uniontype(t)) {
        int a = nested_tails(((jl_uniontype_t*)t)->a, v, most, e), b = nested_tails(((jl_uniontype_t*)t)->b, v, most, e);
        return a > b ? a : b;
    }
    if (jl_is_unionall(t)) {
        jl_tvar_t *var = ((jl_unionall_t*)t)->var;
        int a = nested_tails(var->lb, v, most, e), b = nested_tails(var->ub, v, most, e), c = nested_tails(((jl_unionall_t*)t)->body, v, most, e);
        a = a > b ? a : b;
        return a > c ? a : c;
    }
    if (jl_is_some_Type(t))
        return nested_tails(jl_some_Type_T(t), v, most, e);
    if (jl_is_vararg(t)) {
        ssize_t plus;
        int n = nested_tails(jl_unwrap_vararg(t), v, most, e);
        if (jl_unwrap_vararg_num(t) == NULL || named_length(jl_unwrap_vararg_num(t), &plus, e) != (jl_value_t*)v)
            return n;
        if (*most < plus)
            *most = plus;
        return n + 1;
    }
    int deepest = 0;
    for (size_t i = 0; jl_is_datatype(t) && i < jl_nparams(t); i++) {
        int n = nested_tails(jl_tparam(t, i), v, most, e);
        if (n > deepest)
            deepest = n;
    }
    return deepest;
}

static int mentions_length_of(jl_tvar_t *v, jl_value_t *t, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (!jl_has_free_typevars(t))
        return 0;
    if (jl_has_typevar(t, v))
        return 1;
    jl_array_t **names = length_names(e);
    for (size_t i = 0; names != NULL && *names != NULL && i < jl_array_nrows(*names); i += 3) {
        if (jl_array_ptr_ref(*names, i + 1) == (jl_value_t*)v && jl_has_typevar(t, (jl_tvar_t*)jl_array_ptr_ref(*names, i)))
            return 1;
    }
    return 0;
}

// How the lengths named after `var`, which closes, are given from now on.
typedef struct {
    jl_tvar_t *var;
    jl_value_t *to;  // the length that is `plus` more than that of `var`, or NULL if that is no integer
    ssize_t plus;
    int spell;       // whether what a tail has more than `to` is spelled out
} jl_respelling_t;

// Give every length in `t` that is named after `r->var` by `r->to`. NULL if there is no such type.
static jl_value_t *respell_tails(jl_value_t *t, jl_respelling_t *r, int covariant, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (!mentions_length_of(r->var, t, e))
        return t;
    if (jl_is_typevar(t)) {
        ssize_t plus;
        named_length(t, &plus, e);
        return r->spell || t == (jl_value_t*)r->var ? t : r->to == NULL ? NULL : length_plus(r->to, plus - r->plus, e);
    }
    jl_value_t *a = NULL, *b = NULL;
    JL_GC_PUSH3(&t, &a, &b);
    if (jl_is_uniontype(t)) {
        a = respell_tails(((jl_uniontype_t*)t)->a, r, covariant, e);
        b = respell_tails(((jl_uniontype_t*)t)->b, r, covariant, e);
        if (a == NULL || b == NULL)
            t = a ? a : b;
        else if (a != ((jl_uniontype_t*)t)->a || b != ((jl_uniontype_t*)t)->b)
            t = simple_union(a, b);
    }
    else if (jl_is_unionall(t)) {
        ssize_t plus;
        jl_tvar_t *var = ((jl_unionall_t*)t)->var;
        if (named_length((jl_value_t*)var, &plus, e) == (jl_value_t*)r->var ||
            (r->to != NULL && named_length((jl_value_t*)var, &plus, e) == named_length(r->to, &plus, e))) {
            t = (jl_value_t*)jl_rename_unionall((jl_unionall_t*)t);
            var = ((jl_unionall_t*)t)->var;
        }
        a = respell_tails(var->lb, r, covariant, e);
        b = respell_tails(var->ub, r, covariant, e);
        jl_value_t *body = respell_tails(((jl_unionall_t*)t)->body, r, covariant, e);
        JL_GC_PUSH1(&body);
        if (a == NULL || b == NULL || body == NULL) {
            t = NULL;
        }
        else if (a != var->lb || b != var->ub) {
            a = (jl_value_t*)jl_new_typevar(var->name, a, b);
            body = jl_substitute_var(body, var, a);
            t = jl_type_unionall((jl_tvar_t*)a, body);
        }
        else if (body != ((jl_unionall_t*)t)->body) {
            t = jl_type_unionall(var, body);
        }
        JL_GC_POP();
    }
    else if (jl_is_typeeq(t)) {
        a = respell_tails(jl_typeeq_T(t), r, 0, e);
        if (a != jl_typeeq_T(t))
            t = a ? (jl_value_t*)jl_wrap_Type(a) : NULL;
    }
    else if (jl_is_datatype(t)) {
        size_t len = jl_nparams(t);
        jl_value_t *last = len > 0 ? jl_tparam(t, len - 1) : NULL, *n = NULL;
        int tail = jl_is_tuple_type(t) && last && jl_is_vararg(last), changed = 0, none = 0;
        size_t more = 0;
        JL_GC_PUSH1(&n);
        if (tail) {
            ssize_t plus;
            n = jl_unwrap_vararg_num(last);
            if (n != NULL && named_length(n, &plus, e) == (jl_value_t*)r->var) {
                if (r->to == NULL) {
                    none = 1;
                }
                else if (!r->spell) {
                    n = length_plus(r->to, plus - r->plus, e);
                    none = n == NULL;
                }
                else if (plus >= r->plus) {
                    n = r->to;
                    more = plus - r->plus;
                }
            }
            changed = more > 0 || n != jl_unwrap_vararg_num(last);
        }
        a = (jl_value_t*)jl_alloc_svec(len + more);
        for (size_t i = 0; !none && i < len + more; i++) {
            if (i <= len - tail) {
                jl_value_t *p = i < len - tail ? jl_tparam(t, i) : jl_unwrap_vararg(last);
                b = respell_tails(p, r, covariant && jl_is_tuple_type(t), e);
                changed |= b != p;
                if (b == NULL && i == len - tail && covariant) {
                    // no elements
                    b = a;
                    a = (jl_value_t*)jl_alloc_svec(i);
                    for (size_t j = 0; j < i; j++)
                        jl_svecset(a, j, jl_svecref(b, j));
                    break;
                }
                none = b == NULL;
            }
            if (!none)
                jl_svecset(a, i, tail && i == len + more - 1 ? (jl_value_t*)jl_wrap_vararg(b, n, 1, 0) : b);
        }
        JL_GC_POP();
        if (none)
            t = NULL;
        else if (changed && jl_is_tuple_type(t))
            t = jl_apply_tuple_type((jl_svec_t*)a, 1);
        else if (changed)
            t = jl_apply_type(((jl_datatype_t*)t)->name->wrapper, jl_svec_data(a), len);
    }
    JL_GC_POP();
    return t;
}

static jl_value_t *respell_tails_nothrow(jl_value_t *t JL_MAYBE_UNROOTED, jl_respelling_t *r, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (!mentions_length_of(r->var, t, e))
        return t;
    jl_value_t *res = NULL;
    JL_GC_PUSH2(&t, &res);
    JL_TRY {
        res = respell_tails(t, r, 1, e);
    }
    JL_CATCH {
        res = NULL;
    }
    JL_GC_POP();
    return res;
}

// Find out how the lengths named after the variable of `vb` are given after it closes around `res`. Those that have
// nothing to do with that any more are added to its `innervars`. Returns 0 if they need no change.
static int close_length(jl_varbinding_t *vb, jl_value_t *res, jl_respelling_t *r, jl_stenv_t *e) JL_CANSAFEPOINT
{
    ssize_t most = -MAX_SPELLED_TAIL;
    int depth = nested_tails(res, vb->var, &most, e);
    for (jl_varbinding_t *v = vb; v != NULL; v = v->prev) {
        for (size_t i = 0; i < 2 + (v->innervars == NULL ? 0 : jl_array_nrows(v->innervars)); i++) {
            jl_tvar_t *w = i < 2 ? NULL : (jl_tvar_t*)jl_array_ptr_ref(v->innervars, i - 2);
            int n = nested_tails(i == 0 ? v->lb : i == 1 ? v->ub : (jl_value_t*)w, vb->var, &most, e);
            if (w != NULL) {
                int a = nested_tails(w->lb, vb->var, &most, e);
                n = nested_tails(w->ub, vb->var, &most, e);
                n = a > n ? a : n;
            }
            depth = n > depth ? n : depth;
        }
    }
    jl_array_t *names = *length_names(e);
    int named = 0;
    for (size_t i = 0; names != NULL && !named && i < jl_array_nrows(names); i += 3)
        named = jl_array_ptr_ref(names, i + 1) == (jl_value_t*)vb->var;
    if (depth == 0 && !named)
        return 0;
    r->var = vb->var;
    r->plus = 0;
    r->spell = 0;
    r->to = vb->ub;
    if (vb->lb != vb->ub && (vb->lb != jl_bottom_type || vb->ub != (jl_value_t*)jl_any_type)) {
        r->to = NULL;
        return 1;
    }
    if (vb->lb == vb->ub && !jl_is_typevar(vb->ub)) {
        if (!jl_is_long(vb->ub))
            r->to = NULL;
        return 1;
    }
    jl_length_t length = length_of((jl_value_t*)vb->var, e);
    if (length.var == NULL || (length.vb != NULL && length.vb != vb))
        return 1;
    r->spell = 1;
    if (vb->lb != vb->ub) {
        // spell out what all of the tails have, unless nested ones become too long
        r->plus = -vb->min_length;
        while (r->plus < most) {
            ssize_t copies = 1;
            for (int i = 0; i < depth && copies <= MAX_SPELLED_TAIL + 1; i++)
                copies *= most - r->plus + 1;
            if (copies <= MAX_SPELLED_TAIL + 1)
                break;
            r->plus++;
        }
        r->to = length_plus((jl_value_t*)vb->var, r->plus, e);
    }
    // what is not spelled out has a variable of its own
    names = *length_names(e);
    for (size_t i = 0; names != NULL && i < jl_array_nrows(names); i += 3) {
        if (jl_array_ptr_ref(names, i) == r->to || jl_array_ptr_ref(names, i + 1) == (jl_value_t*)vb->var)
            push_innervar(vb, jl_array_ptr_ref(names, i));
    }
    return 1;
}

// Caller might not have rooted `res`
static jl_value_t *finish_unionall(jl_value_t *res JL_MAYBE_UNROOTED, jl_varbinding_t *vb, jl_unionall_t *u, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_value_t *varval = NULL, *ilb = NULL, *iub = NULL, *nivar = NULL;
    jl_tvar_t *newvar = vb->var, *ivar = NULL;
    JL_GC_PUSH6(&res, &newvar, &ivar, &nivar, &ilb, &iub);
    // Note: `Intersect` is subtype accounting only and is widened away before
    // it leaves the subtype path (see `subtype_unionall`), so the intersection
    // result here never contains one.
    assert(!jl_is_intersecttype(vb->ub));
    int may_be_diagonal = vb->concrete || copies_are_diagonal(vb, vb->var, u, e);
    jl_respelling_t r;
    int respell = close_length(vb, res, &r, e);
    // try to reduce var to a single value
    if (jl_is_long(vb->ub) && jl_is_typevar(vb->lb)) {
        varval = vb->ub;
    }
    else if (obviously_egal(vb->lb, vb->ub)) {
        // given x<:T<:x, substitute x for T
        varval = vb->ub;
    }
    // TODO: `vb.occurs_cov == 1`, we could also substitute Tuple{<:X} => Tuple{X},
    // but it may change some ambiguity errors so we don't need to do it yet.
    else if (cov_count(vb) && is_leaf_bound(vb->ub) && !jl_has_free_typevars(vb->ub)) {
        // replace T<:x with x in covariant position when possible
        varval = vb->ub;
    }

    // TODO: this can prevent us from matching typevar identities later
    if (!varval && (vb->lb != vb->var->lb || vb->ub != vb->var->ub))
        newvar = jl_new_typevar(vb->var->name, vb->lb, vb->ub);

    // flatten all innervar into a (reversed) list
    size_t icount = 0;
    if (vb->innervars)
        icount += jl_array_nrows(vb->innervars);
    for (jl_varbinding_t *btemp = vb->prev; btemp != NULL; btemp = btemp->prev) {
        if (btemp->innervars != NULL)
            icount += jl_array_nrows(btemp->innervars);
    }
    jl_svec_t *p = NULL;
    jl_value_t **iparams;
    jl_value_t **roots;
    JL_GC_PUSHARGS(roots, icount < 22 ? 3*icount : 1);
    if (icount < 22) {
        iparams = roots;
    }
    else {
        p = jl_alloc_svec(3*icount);
        roots[0] = (jl_value_t*)p;
        iparams = jl_svec_data(p);
    }
    jl_ivarbinding_t *allvars = NULL;
    size_t niparams = 0;
    if (vb->innervars) {
        for (size_t i = 0; i < jl_array_nrows(vb->innervars); i++) {
            jl_tvar_t *ivar = (jl_tvar_t *)jl_array_ptr_ref(vb->innervars, i);
            jl_ivarbinding_t *inew = (jl_ivarbinding_t *)alloca(sizeof(jl_ivarbinding_t));
            inew->var = (jl_tvar_t **)&iparams[niparams++]; *inew->var = ivar;
            inew->lb = &iparams[niparams++]; *inew->lb = ivar->lb;
            inew->ub = &iparams[niparams++]; *inew->ub = ivar->ub;
            inew->owner = (jl_value_t*)p;
            inew->root = vb;
            inew->next = allvars;
            allvars = inew;
        }
    }
    for (jl_varbinding_t *btemp = vb->prev; btemp != NULL; btemp = btemp->prev) {
        jl_ivarbinding_t *inew = (jl_ivarbinding_t *)alloca(sizeof(jl_ivarbinding_t));
        inew->var = &btemp->var;
        inew->lb = &btemp->lb;
        inew->ub = &btemp->ub;
        inew->owner = NULL;
        inew->root = btemp;
        inew->next = allvars;
        allvars = inew;
        if (btemp->innervars) {
            for (size_t i = 0; i < jl_array_nrows(btemp->innervars); i++) {
                jl_tvar_t *ivar = (jl_tvar_t *)jl_array_ptr_ref(btemp->innervars, i);
                jl_ivarbinding_t *inew = (jl_ivarbinding_t *)alloca(sizeof(jl_ivarbinding_t));
                inew->var = (jl_tvar_t **)&iparams[niparams++]; *inew->var = ivar;
                inew->lb = &iparams[niparams++]; *inew->lb = ivar->lb;
                inew->ub = &iparams[niparams++]; *inew->ub = ivar->ub;
                inew->owner = (jl_value_t*)p;
                inew->root = btemp;
                inew->next = allvars;
                allvars = inew;
            }
        }
    }

    if (respell) {
        res = respell_tails_nothrow(res, &r, e);
        for (jl_ivarbinding_t *btemp = allvars; res != NULL && btemp != NULL; btemp = btemp->next) {
            ilb = respell_tails_nothrow(*btemp->lb, &r, e);
            iub = respell_tails_nothrow(*btemp->ub, &r, e);
            if (ilb == NULL || iub == NULL) {
                res = NULL;
                break;
            }
            if (ilb != *btemp->lb)
                set_ivar_slot(btemp, btemp->lb, ilb);
            if (iub != *btemp->ub)
                set_ivar_slot(btemp, btemp->ub, iub);
        }
        if (res == NULL) {
            JL_GC_POP();
            JL_GC_POP();
            return jl_bottom_type;
        }
    }

    e->vars = vb->prev;

    // whether some variable equals a term with this var
    int fixed = 0;
    for (jl_ivarbinding_t *btemp = allvars; !fixed && !varval && btemp != NULL; btemp = btemp->next)
        fixed = jl_has_typevar(*btemp->lb, vb->var) && obviously_egal(*btemp->lb, *btemp->ub);

    // remove/replace/rewrap free occurrences of this var in the environment
    int wrapped = 0;
    jl_ivarbinding_t *pwrap = NULL;
    int vcount = icount + current_env_length(e);
    int8_t *checked = (int8_t *)alloca(vcount);
    for (jl_ivarbinding_t *btemp = allvars, *pbtemp = NULL; btemp != NULL; btemp = btemp->next) {
        int bdepth0 = btemp->root->depth0;
        int innerflag = 0;
        ivar = *btemp->var;
        ilb = *btemp->lb;
        iub = *btemp->ub;
        if (jl_has_typevar(ilb, vb->var)) {
            assert(btemp->root->var == ivar || bdepth0 == vb->depth0);
            if (vb->lb == (jl_value_t*)ivar) {
                JL_GC_POP();
                JL_GC_POP();
                return jl_bottom_type;
            }
            if (varval) {
                JL_TRY {
                    set_ivar_slot(btemp, btemp->lb, jl_substitute_var(ilb, vb->var, varval));
                }
                JL_CATCH {
                    res = jl_bottom_type;
                }
            }
            else if (ilb == (jl_value_t*)vb->var) {
                set_ivar_slot(btemp, btemp->lb, vb->lb);
            }
            else {
                innerflag |= 1;
            }
        }
        if (jl_has_typevar(iub, vb->var)) {
            assert(btemp->root->var == ivar || bdepth0 == vb->depth0);
            assert(vb->ub != (jl_value_t*)ivar); // no variable is reached from its own bounds
            if (varval) {
                mark_new_uses(varval, e);
                iub = jl_substitute_var_nothrow(iub, vb->var, varval, 2);
                if (iub == NULL)
                    res = jl_bottom_type;
                else
                    set_ivar_slot(btemp, btemp->ub, iub);
            }
            else if (iub == (jl_value_t*)vb->var) {
                // TODO: this loses some constraints, such as in this test, where we replace T4<:S3 (e.g. T4==S3 since T4 only appears covariantly once) with T4<:Any
                // a = Tuple{Float64,T3,T4} where T4 where T3
                // b = Tuple{S2,Tuple{S3},S3} where S2 where S3
                // Tuple{Float64, T3, T4} where {S3, T3<:Tuple{S3}, T4<:S3}
                set_ivar_slot(btemp, btemp->ub, vb->ub);
            }
            else {
                innerflag |= 2;
            }
        }
        if (innerflag == 2 && !fixed && btemp->root->var == ivar && bdepth0 == vb->depth0 &&
            btemp->root->aside < vb->aside) {
            // each member of a union below this bound may use another value of our var
            if (newvar != vb->var)
                iub = jl_substitute_var(iub, vb->var, (jl_value_t*)newvar);
            set_ivar_slot(btemp, btemp->ub, bind_var(iub, newvar, may_be_diagonal, e));
        }
        else if (innerflag) {
            memset(checked, 0, vcount);
            if (btemp->root == vb || bdepth0 != vb->depth0 ||
                has_typevar_via_flatten_env(vb->lb, ivar, allvars, checked) ||
                has_typevar_via_flatten_env(vb->ub, ivar, allvars, checked)) {
                if (innerflag & 1) {
                    ilb = jl_new_unionall(vb->var, ilb);
                    set_ivar_slot(btemp, btemp->lb, ilb);
                }
                if (innerflag & 2)
                    set_ivar_slot(btemp, btemp->ub, bind_var(iub, vb->var, may_be_diagonal, e));
            }
            else {
                assert(btemp->root != vb);
                // if our variable is T, and some outer variable has constraint S = Ref{T},
                // move the `where T` outside `where S` instead of putting it here. issue #21243.
                if (newvar != vb->var) {
                    if (innerflag & 1)
                        set_ivar_slot(btemp, btemp->lb, jl_substitute_var(ilb, vb->var, (jl_value_t*)newvar));
                    if (innerflag & 2)
                        set_ivar_slot(btemp, btemp->ub, jl_substitute_var(iub, vb->var, (jl_value_t*)newvar));
                }
                if (!wrapped)
                    pwrap = pbtemp;
                wrapped = 1;
            }
            assert((jl_value_t*)ivar != *btemp->lb);
            assert((jl_value_t*)ivar != *btemp->ub);
        }
        pbtemp = btemp;
    }

    // Insert the newvar into the (reversed) var list if needed.
    if (wrapped) {
        jl_ivarbinding_t *wrap = pwrap == NULL ? allvars : pwrap->next;
        jl_ivarbinding_t *inew = (jl_ivarbinding_t *)alloca(sizeof(jl_ivarbinding_t));
        inew->var = &newvar;
        inew->lb = &newvar->lb;
        inew->ub = &newvar->ub;
        inew->owner = (jl_value_t*)newvar;
        inew->root = wrap->root;
        inew->next = wrap;
        if (pwrap != NULL)
            pwrap->next = inew;
        else
            allvars = inew;
        vcount++;
    }

    // Re-sort the innervar inside the (reversed) var list.
    // `jl_has_typevar` is used as the partial-ordering predicate.
    // If this is slow, we could possibly switch to a simpler graph sort, such as Tarjan's SCC.
    if (icount > 0) {
        jl_ivarbinding_t *pib1 = NULL;
#ifndef NDEBUG
        size_t sort_count = 0;
#endif
        while (1) {
            jl_ivarbinding_t *ib1 = pib1 == NULL ? allvars : pib1->next;
            if (ib1 == NULL) break;
            assert((++sort_count) <= (vcount * (vcount + 1)) >> 1);
            int lbfree = jl_has_free_typevars(*ib1->lb);
            int ubfree = jl_has_free_typevars(*ib1->ub);
            if (lbfree || ubfree) {
                int changed = 0;
                jl_ivarbinding_t *pib2 = ib1, *ib2 = ib1->next;
                while (ib2 != NULL) {
                    int isinnervar = ib2->root->var != *ib2->var;
                    if (isinnervar && ib1->root->depth0 == ib2->root->depth0 &&
                        ((lbfree && jl_has_typevar(*ib1->lb, *ib2->var)) ||
                         (ubfree && jl_has_typevar(*ib1->ub, *ib2->var)))) {
                        pib2->next = ib2->next;
                        ib2->next = ib1;
                        ib2->root = ib1->root;
                        if (pib1)
                            pib1->next = ib2;
                        else
                            allvars = ib2;
                        changed = 1;
                        break;
                    }
                    pib2 = ib2;
                    ib2 = ib2->next;
                }
                if (changed) continue;
            }
            pib1 = ib1;
        }
    }

    // Freeze the innervars' lb/ub and perform substitution if needed.
    for (jl_ivarbinding_t *btemp1 = allvars; btemp1 != NULL; btemp1 = btemp1->next) {
        ivar = *btemp1->var;
        ilb = *btemp1->lb;
        iub = *btemp1->ub;
        int isinnervar = btemp1->root->var != ivar;
        if (isinnervar && (ivar->lb != ilb || ivar->ub != iub)) {
            nivar = (jl_value_t *)jl_new_typevar(ivar->name, ilb, iub);
            if (e->stale != NULL && array_ptr_contains(e->stale, (jl_value_t*)ivar))
                jl_array_ptr_1d_push(e->stale, nivar);
            if (has_mark(e, (jl_value_t*)ivar, jl_true))
                add_mark(e, nivar, jl_true);
            if (has_mark(e, (jl_value_t*)ivar, jl_false))
                add_mark(e, nivar, jl_false);
            if (jl_has_typevar(res, ivar))
                res = jl_substitute_var(res, ivar, nivar);
            for (jl_ivarbinding_t *btemp2 = btemp1->next; btemp2 != NULL; btemp2 = btemp2->next) {
                ilb = *btemp2->lb;
                iub = *btemp2->ub;
                if (jl_has_typevar(ilb, ivar))
                    set_ivar_slot(btemp2, btemp2->lb, jl_substitute_var(ilb, ivar, nivar));
                if (jl_has_typevar(iub, ivar))
                    set_ivar_slot(btemp2, btemp2->ub, jl_substitute_var(iub, ivar, nivar));
            }
            if (!wrapped && !varval) {
                // newvar also needs bounds substitution.
                if (jl_has_typevar(vb->lb, ivar))
                    vb->lb = jl_substitute_var(vb->lb, ivar, nivar);
                if (jl_has_typevar(vb->ub, ivar))
                    vb->ub = jl_substitute_var(vb->ub, ivar, nivar);
            }
            set_ivar_slot(btemp1, btemp1->var, (jl_value_t*)nivar);
        }
    }

    // Switch back the innervars' storage.
    while (1) {
        jl_ivarbinding_t *btemp = allvars;
        jl_varbinding_t *root = btemp ? btemp->root : vb;
        size_t icount = 0;
        while (btemp && btemp->root == root) {
            btemp = btemp->next;
            icount++;
        }
        if (root != vb) icount--;
        size_t len = root->innervars == NULL ? 0 : jl_array_nrows(root->innervars);
        int same = icount == len;
        btemp = allvars;
        for (size_t i = icount; i > 0 && same; i--) {
            same = jl_array_ptr_ref(root->innervars, i - 1) == (jl_value_t*)*btemp->var;
            btemp = btemp->next;
        }
        if (!same) {
            jl_array_t *rinnervars = jl_alloc_array_1d(jl_array_any_type, icount);
            btemp = allvars;
            for (size_t i = icount; i > 0; i--) {
                jl_array_ptr_set(rinnervars, i - 1, (jl_value_t*)*btemp->var);
                btemp = btemp->next;
            }
            root->innervars = rinnervars;
        }
        if (root == vb) break;
        assert(*btemp->var == root->var);
        allvars = btemp->next;
        assert(allvars == NULL || allvars->root != root);
    }
    JL_GC_POP();

    // if `v` still occurs, re-wrap body in `UnionAll v` or eliminate the UnionAll
    if (jl_has_typevar(res, vb->var)) {
        if (varval) {
            // you can construct `T{x} where x` even if T's parameter is actually
            // limited. in that case we might get an invalid instantiation here.
            mark_new_uses(varval, e);
            res = jl_substitute_var_nothrow(res, vb->var, varval, 2);
            // simplify chains of UnionAlls where bounds become equal
            while (res != NULL && jl_is_unionall(res) && obviously_egal(((jl_unionall_t*)res)->var->lb,
                                                         ((jl_unionall_t*)res)->var->ub)) {
                jl_unionall_t * ures = (jl_unionall_t *)res;
                mark_new_uses(ures->var->lb, e);
                res = jl_substitute_var_nothrow(ures->body, ures->var, ures->var->lb, 2);
            }
            if (res == NULL)
                res = jl_bottom_type;
        }
        else {
            // re-fresh newvar if bounds changed.
            if (!wrapped && (vb->lb != newvar->lb || vb->ub != newvar->ub))
                newvar = jl_new_typevar(newvar->name, vb->lb, vb->ub);
            if (newvar != vb->var)
                res = jl_substitute_var(res, vb->var, (jl_value_t*)newvar);
            varval = (jl_value_t*)newvar;
            if (!wrapped)
                res = bind_var(res, newvar, may_be_diagonal && (vb->concrete || copies_are_diagonal(vb, newvar, u, e)), e);
            else
                add_mark(e, varval, jl_true);
        }
    }

    if (wrapped && !may_be_diagonal)
        add_mark(e, (jl_value_t*)newvar, jl_false);

    if (vb->innervars != NULL) {
        for (size_t i = 0; i < jl_array_nrows(vb->innervars); i++) {
            jl_tvar_t *var = (jl_tvar_t*)jl_array_ptr_ref(vb->innervars, i);
            res = bind_var(res, var, !has_mark(e, (jl_value_t*)var, jl_false), e);
        }
    }

    JL_GC_POP();
    return res;
}

// `open` receives the environment as it is before the variable of `u` is closed.
static jl_value_t *intersect_unionall_(jl_value_t *t, jl_unionall_t *u, jl_stenv_t *e, int8_t R, jl_param_pos_t param, jl_varbinding_t *vb, jl_savedenv_t *open) JL_CANSAFEPOINT
{
    jl_varbinding_t *btemp = e->vars;
    int envsize = 0;
    while (btemp != NULL) {
        envsize++;
        if (envsize > 120) {
            vb->limited = 1;
            return t;
        }
        btemp = btemp->prev;
    }
    int reopened = vb->ua == u; // true in a second pass with the variable still open
    if (!reopened)
        u = unalias_unionall(u, e);
    jl_value_t *res = NULL;
    JL_GC_PUSH2(&u, &res);
    if (!reopened && may_capture_free_var(t, u->var, e))
        u = jl_rename_unionall(u);
    vb->var = u->var;
    vb->ua = u;
    e->vars = vb;
    if (R) {
        e->envidx++;
        res = intersect(t, u->body, e, param);
        e->envidx--;
    }
    else {
        res = intersect(u->body, t, e, param);
    }
    vb->concrete |= cov_count(vb) > 1 && copies_are_diagonal(vb, vb->var, u, e);

    // handle the "diagonal dispatch" rule, which says that a type var occurring more
    // than once, and only in covariant position, is constrained to concrete types. E.g.
    //  ( Tuple{Int, Int}    <: Tuple{T, T} where T) but
    // !( Tuple{Int, String} <: Tuple{T, T} where T)
    // Then check concreteness by checking that the lower bound is not an abstract type.
    if (res != jl_bottom_type && vb->concrete) {
        if (jl_is_typevar(vb->lb)) {
        }
        else if (!is_leaf_bound(vb->lb)) {
            // in the existential direction a `Type{X}` member of the bound
            // stands for its (nonempty) tag-homogeneous slice, so check the
            // tag-widened bound before rejecting (see `widen_Type_if_concrete`)
            jl_value_t *wlb = widen_Type_if_concrete(vb->lb, e, NULL, 1);
            if (!is_leaf_bound(wlb) || no_concrete_value(vb, vb->ub, e))
                res = jl_bottom_type;
        }
    }

    // Propagate "deeper-popped tvar leaks into outer bounds" taint upward.
    // See the matching block in `subtype_unionall`.
    for (jl_varbinding_t *btemp = vb->prev; btemp; btemp = btemp->prev) {
        if ((vb->depth0 > btemp->depth0 || vb->tainted_inner) &&
            (jl_has_typevar(btemp->lb, vb->var) || jl_has_typevar(btemp->ub, vb->var))) {
            btemp->tainted_inner = 1;
        }
    }

    if (open != NULL && res != jl_bottom_type)
        re_save_env(e, open, 1);
    if (res != jl_bottom_type) {
        assert(!jl_has_typevar(vb->lb, vb->var) && !jl_has_typevar(vb->ub, vb->var));
        if (vb->ub == jl_bottom_type && (cov_count(vb) || vb->ub != vb->lb))
            res = jl_bottom_type;
    }
    if (res != jl_bottom_type)
        // res is rooted by callee
        res = finish_unionall(res, vb, u, e);
    e->vars = vb->prev;
    JL_GC_POP();
    return res;
}

static int always_occurs_cov(jl_value_t *v, jl_tvar_t *var, jl_param_pos_t param) JL_NOTSAFEPOINT
{
    if (param == PARAM_INVARIANT) {
        return 0;
    }
    else if (v == (jl_value_t*)var) {
        return param == PARAM_COVARIANT;
    }
    else if (jl_is_uniontype(v)) {
        return always_occurs_cov(((jl_uniontype_t*)v)->a, var, param) &&
               always_occurs_cov(((jl_uniontype_t*)v)->b, var, param);
    }
    else if (jl_is_unionall(v)) {
        jl_unionall_t *ua = (jl_unionall_t*)v;
        return ua->var != var && always_occurs_cov(ua->body, var, param);
    }
    else if (jl_is_vararg(v)) {
        jl_vararg_t *vm = (jl_vararg_t*)v;
        return vm->T && always_occurs_cov(vm->T, var, param);
    }
    else if (jl_is_some_Type(v)) {
        return always_occurs_cov(jl_some_Type_T(v), var, PARAM_INVARIANT);
    }
    else if (jl_is_datatype(v)) {
        jl_param_pos_t nparam = jl_is_tuple_type(v) ? PARAM_COVARIANT : param;
        for (size_t i = 0; i < jl_nparams(v); i++) {
            if (always_occurs_cov(jl_tparam(v, i), var, nparam))
                return 1;
        }
    }
    return 0;
}

// does `var` occur in the upper bound of a binder nested in `v`?
static int var_occurs_in_inner_ub_visit(jl_value_t *v, int pos, jl_typeenv_t *binders, void *var) JL_NOTSAFEPOINT
{
    if (v == (jl_value_t*)var)
        return (pos & JL_WALK_UB) != 0;
    if (jl_is_unionall(v) && ((jl_unionall_t*)v)->var == (jl_tvar_t*)var)
        return -1; // shadowed
    // conservative for internal nodes (TypeApp, Intersect)
    if (jl_is_typeapp(v) || jl_is_intersecttype(v))
        return jl_has_typevar(v, (jl_tvar_t*)var) ? 1 : -1;
    if (jl_is_known_closed(v))
        return -1;
    return 0;
}

JL_TYPE_WALKER(var_occurs_in_inner_ub, var_occurs_in_inner_ub_visit)

static int never_occurs_in_inside_ub(jl_value_t *v, jl_tvar_t *var) JL_NOTSAFEPOINT
{
    return !var_occurs_in_inner_ub(v, 0, NULL, var);
}

// Setting constraintkind=1 for a covariant var is valid when it always occurs
// covariantly and never in a triangular position (inside an inner binder's
// upper bound); memoized in `u->flags` for the common covariant context
static int unionall_always_cov(jl_unionall_t *u, jl_param_pos_t param) JL_NOTSAFEPOINT
{
    if (param != PARAM_COVARIANT)
        return always_occurs_cov(u->body, u->var, param) && never_occurs_in_inside_ub(u->body, u->var);
    int r = jl_unionall_flag(u, JL_UNIONALL_ALWAYSCOV_KNOWN, JL_UNIONALL_ALWAYSCOV);
    if (r >= 0)
        return r;
    return jl_unionall_set_flag(u, JL_UNIONALL_ALWAYSCOV_KNOWN, JL_UNIONALL_ALWAYSCOV,
                                always_occurs_cov(u->body, u->var, PARAM_COVARIANT) &&
                                never_occurs_in_inside_ub(u->body, u->var));
}

// The variables that were closed since `se` and that bounds may still mention, added to `e->stale`.
static jl_array_t *closed_since(jl_stenv_t *e, jl_savedenv_t *se) JL_CANSAFEPOINT
{
    jl_array_t *names = e->stale == NULL ? jl_alloc_vec_any(0) : jl_array_copy(e->stale);
    JL_GC_PUSH1(&names);
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev) {
        for (size_t i = 0; v->innervars != NULL && i < jl_array_nrows(v->innervars); i++) {
            jl_value_t *w = jl_array_ptr_ref(v->innervars, i);
            if (!saved_innervars_contain(se, (jl_tvar_t*)w))
                jl_array_ptr_1d_push(names, w);
        }
    }
    JL_GC_POP();
    return names;
}

static jl_value_t *intersect_unionall(jl_value_t *t, jl_unionall_t *u, jl_stenv_t *e, int8_t R, jl_param_pos_t param) JL_CANSAFEPOINT
{
    jl_value_t *res = NULL;
    jl_savedenv_t se, open;
    int body_occurs_inv = unionall_body_occurs_inv(u);
    jl_varbinding_t vb;
    memset(&vb, 0, sizeof(vb));
    vb.var = u->var;
    vb.lb = u->var->lb;
    vb.ub = u->var->ub;
    vb.existential = R;
    vb.body_occurs_inv = body_occurs_inv;
    vb.depth0 = e->invdepth;
    vb.aside = e->aside;
    vb.prev = e->vars;
    jl_array_t *stale = NULL, *marks = NULL;
    JL_GC_PUSH8(&res, &vb.lb, &vb.ub, &vb.innervars, &vb.lengths, &vb.ua, &stale, &marks);
    save_env(e, &se, 1);
    if (e->marks == NULL)
        e->marks = marks = jl_alloc_vec_any(0);
    size_t nmarks = jl_array_nrows(e->marks);
    int noinv = !body_occurs_inv;
    if (is_leaf_typevar(u->var) && noinv && unionall_always_cov(u, param))
        vb.constraintkind = 1;
    e->vars = &vb;
    alloc_env(e, &open, 1);
    e->vars = vb.prev;
    res = intersect_unionall_(t, u, e, R, param, &vb, &open);
    int state_more = e->state_more, rerun = 0;
    if (vb.limited) {
        // if the environment got too big, avoid tree recursion and propagate the flag
        if (e->vars)
            e->vars->limited = 1;
    }
    else if (res != jl_bottom_type) {
        int constraint1 = vb.constraintkind;
        if (vb.concrete || vb.occurs_inv>1 || (vb.occurs_inv && cov_count(&vb)))
            vb.constraintkind = vb.concrete ? 1 : 2;
        else if (u->var->lb != jl_bottom_type)
            vb.constraintkind = 2;
        else if (cov_count(&vb) && vb.occurs < 2 && noinv && never_occurs_in_inside_ub(u->body, u->var))
            vb.constraintkind = 1;
        int only_length = vb.intvalued && !cov_count(&vb);
        int reintersection = !only_length && (constraint1 != vb.constraintkind || vb.concrete || (vb.occurs_inv == 1 && vb.occurs > 1));
        if (reintersection && constraint1 != vb.constraintkind && !vb.concrete &&
            !(vb.occurs_inv == 1 && vb.occurs > 1) && !vb.constraint_used && !vb.intvalued &&
            vb.occurs && vb.innervars == NULL && !vb.pinned && !vb.widened_to_kind &&
            !vb.lb_certainty && !vb.lb_required && !vb.lb_spell &&
            vb.lb == u->var->lb && vb.ub == u->var->ub)
            reintersection = 0;
        if (reintersection) {
            if (vb.constraintkind != 1) {
                // go on from what the first pass learned, with the variable still open
                e->vars = &vb;
                restore_env(e, &open, 1);
                e->vars = vb.prev;
                if (u->var != vb.ua->var)
                    u = vb.ua;
                vb.ua = u;
            }
            restore_env(e, &se, vb.constraintkind == 1);
            if (constraint1 == 1) {
                vb.lb = vb.var->lb;
                vb.ub = vb.var->ub;
            }
            rerun = 1;
            if (vb.constraintkind == 1)
                forget_marks(e, nmarks);
            jl_array_t *outer_stale = e->stale;
            e->vars = &vb;
            e->stale = stale = closed_since(e, &se);
            e->vars = vb.prev;
            vb.occurs = vb.occurs_cov = vb.occurs_inv = vb.cov_diag = 0;
            if (vb.constraintkind == 1) {
                vb.innervars = NULL;
                vb.min_length = vb.from = 0;
                close_length_names(vb.var, NULL, e);
            }
            res = intersect_unionall_(t, u, e, R, param, &vb, NULL);
            e->stale = outer_stale;
        }
    }
    if (res != jl_bottom_type && vb.constraintkind == 1 && vb.widened_to_kind == 1) {
        // a `Type` was widened to a non-concrete kind union during intersection
        if (cov_count(&vb) > 1) {
            // diagonal: reintersect if able to narrow across positions to a leaf bound
            // otherwise use original (possibly non-precise) bound
            if (is_leaf_bound(vb.ub)) {
                restore_env(e, &se, 1);
                rerun = 1;
                forget_marks(e, nmarks);
                vb.lb = vb.var->lb;
                vb.occurs = vb.occurs_cov = vb.occurs_inv = vb.cov_diag = 0;
                vb.innervars = NULL;
                vb.min_length = vb.from = 0;
                close_length_names(vb.var, NULL, e);
                res = intersect_unionall_(t, u, e, R, param, &vb, NULL);
            }
        }
        else {
            // actually non-diagonal: reintersect without widening or constraint
            restore_env(e, &se, 1);
            rerun = 1;
            forget_marks(e, nmarks);
            vb.lb = vb.var->lb;
            vb.ub = vb.var->ub;
            vb.constraintkind = 0;
            vb.widened_to_kind = 0;
            vb.occurs = vb.occurs_cov = vb.occurs_inv = vb.cov_diag = 0;
            vb.innervars = NULL;
            vb.min_length = vb.from = 0;
            close_length_names(vb.var, NULL, e);
            res = intersect_unionall_(t, u, e, R, param, &vb, NULL);
        }
    }
    if (rerun && state_more > e->Runions.more)
        e->Runions.more = state_more;
    close_length_names(vb.var, NULL, e);
    if (marks != NULL)
        e->marks = NULL;
    free_env(&open);
    free_env(&se);
    JL_GC_POP();
    return res;
}

// The value of the equal terms `x` and `y`: their meet `ii`, or one of the two if it may be wider than both.
static jl_value_t *value_of_equals(jl_value_t *ii JL_MAYBE_UNROOTED, jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT
{
    if (ii == jl_bottom_type || jl_is_typevar(x) || jl_is_typevar(y) ||
        !(jl_is_uniontype(x) || jl_is_uniontype(y) || jl_is_unionall(x) || jl_is_unionall(y)))
        return ii;
    jl_value_t *closed = NULL;
    JL_GC_PUSH2(&ii, &closed);
    if (!try_subtype_in_env_nonexistential(ii, x, e) && !try_subtype_in_env_nonexistential(ii, y, e)) {
        if (!jl_has_free_typevars(x) || !jl_has_free_typevars(y)) {
            ii = !jl_has_free_typevars(x) ? x : y;
        }
        else if (jl_is_uniontype(x)) {
            closed = closed_members(y);
            ii = simple_union(x, closed);
        }
        else {
            ii = x;
        }
    }
    JL_GC_POP();
    return ii;
}

static jl_value_t *intersect_invariant(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_CANSAFEPOINT;

// check n = (length of vararg type v)
static int intersect_vararg_length(jl_value_t *v, ssize_t n, jl_stenv_t *e, int8_t R) JL_CANSAFEPOINT
{
    jl_value_t *N = jl_unwrap_vararg_num(v);
    // only do the check if N is free in the tuple type's last parameter
    if (N && jl_is_typevar(N)) {
        jl_value_t *len = jl_box_long(n);
        JL_GC_PUSH1(&len);
        jl_varbinding_t *vb = lookup(e, (jl_tvar_t*)N);
        if (vb != NULL)
            vb->intvalued = 1;
        e->invdepth++;
        record_var_occurrence(vb, e, PARAM_INVARIANT);
        int ok = relate_lengths(N, len, 0, e);
        e->invdepth--;
        JL_GC_POP();
        return ok;
    }
    return 1;
}

// Whether the inner variable `xx` is bound inside an invariant parameter that `yy` is bound outside of.
static int bound_apart(jl_varbinding_t *xx, jl_varbinding_t *yy, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    return xx->depth0 != yy->depth0 && (xx->depth0 > e->basedepth || yy->depth0 > e->basedepth);
}

static jl_value_t *equate_apart(jl_varbinding_t *xx, jl_varbinding_t *yy, jl_stenv_t *e, int8_t R) JL_CANSAFEPOINT;

static int may_be_length(jl_value_t *n) JL_NOTSAFEPOINT
{
    if (n != NULL && jl_is_typevar(n))
        return ((jl_tvar_t*)n)->lb == jl_bottom_type && ((jl_tvar_t*)n)->ub == (jl_value_t*)jl_any_type;
    return n != NULL && jl_is_long(n) && jl_unbox_long(n) >= 0;
}

// Let the length `x` be `more` more than the length `y`. Returns whether that is possible.
static int relate_lengths(jl_value_t *x, jl_value_t *y, ssize_t more, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_length_t a = length_of(x, e), b = length_of(y, e);
    a.plus -= more;
    if (a.var == b.var)
        return a.plus == b.plus;
    // the inner one gets the value
    if (a.var == NULL || (a.vb != NULL && b.vb != NULL && var_outside(e, (jl_tvar_t*)a.var, (jl_tvar_t*)b.var))) {
        jl_length_t c = a;
        a = b;
        b = c;
    }
    b.plus -= a.plus;
    if (a.vb == NULL || (b.var != NULL && b.vb == NULL)) {
        // nothing but an equality can be told about a variable without a binding
        if (b.var != NULL && b.plus != 0)
            return 1;
        if (b.var == NULL && b.plus < 0)
            return 0;
        jl_value_t *n = b.var == NULL ? jl_box_long(b.plus) : b.var;
        JL_GC_PUSH1(&n);
        n = intersect_invariant(a.var, n, e);
        JL_GC_POP();
        return may_be_length(n);
    }
    if (b.vb != NULL && bound_apart(a.vb, b.vb, e))
        return equate_apart(a.vb, b.vb, e, 0) != jl_bottom_type;
    return set_length(a.vb, b, e);
}

// The length `n` of a tail without its first `skip` elements.
static jl_value_t *length_after(jl_value_t *n, ssize_t skip, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_length_t len = length_of(n, e);
    if (len.var == NULL)
        return jl_box_long(len.plus - skip);
    if (skip == 0 || e->vars == NULL)
        return n;
    n = length_plus(n, -skip, e);
    JL_GC_PUSH1(&n);
    if (len.vb == NULL)
        push_innervar(e->vars, n);
    JL_GC_POP();
    return n;
}

// The length of the shorter one of two tails, where `x` is `offset` more than `y` and either is NULL
// if any number of elements may follow. Returns `Union{}` if there is none.
static jl_value_t *intersect_lengths(jl_value_t *x, jl_value_t *y, ssize_t offset, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_varbinding_t *xb = x && jl_is_typevar(x) ? lookup(e, (jl_tvar_t*)x) : NULL;
    jl_varbinding_t *yb = y && jl_is_typevar(y) ? lookup(e, (jl_tvar_t*)y) : NULL;
    jl_varbinding_t *xl = x ? length_of(x, e).vb : NULL, *yl = y ? length_of(y, e).vb : NULL;
    e->invdepth++;
    record_var_occurrence(xb, e, PARAM_INVARIANT);
    record_var_occurrence(yb, e, PARAM_INVARIANT);
    int ok = !x || !y || relate_lengths(x, y, offset, e);
    e->invdepth--;
    // no length is any number
    if (!ok || ((!x || !y) && ((xb && xb->depth0 != e->invdepth) || (yb && yb->depth0 != e->invdepth) ||
                               (xl && xl->depth0 != e->invdepth) || (yl && yl->depth0 != e->invdepth))))
        return jl_bottom_type;
    ssize_t skipx = offset > 0 ? offset : 0, skipy = offset < 0 ? -offset : 0;
    if ((x && !length_at_least(length_of(x, e), skipx, e)) || (y && !length_at_least(length_of(y, e), skipy, e)))
        return jl_bottom_type;
    return x && (skipx == 0 || !y) ? length_after(x, skipx, e) : length_after(y, skipy, e);
}

static jl_value_t *intersect_branches(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int emptiness_only, jl_param_pos_t param) JL_CANSAFEPOINT;

// Intersect the elements of two tails, joining the arms of a union.
static jl_value_t *intersect_tail_element(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT
{
    if (param == PARAM_INVARIANT || !(jl_is_uniontype(x) || jl_is_uniontype(y)))
        return intersect(x, y, e, param);
    jl_saved_unionstate_t oldRunions; push_unionstate(&oldRunions, &e->Runions);
    jl_value_t *res = intersect_branches(x, y, e, 0, param);
    pop_unionstate(&e->Runions, &oldRunions);
    return res;
}

static jl_value_t *intersect_tail_elements(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT
{
    // in Vararg{T1} <: Vararg{T2}, need to check subtype twice to
    // simulate the possibility of multiple arguments, which is needed
    // to implement the diagonal rule correctly.
    jl_value_t *val = intersect_tail_element(x, y, e, param == PARAM_NONE ? PARAM_COVARIANT : param);
    if (val == jl_bottom_type)
        return jl_bottom_type;
    JL_GC_PUSH1(&val);
    jl_value_t *meet = intersect_tail_element(x, y, e, PARAM_COVARIANT);
    // equal elements have the value from the first round
    val = meet == jl_bottom_type || param != PARAM_INVARIANT ? meet : value_of_equals(val, x, y, e);
    JL_GC_POP();
    return val;
}

static jl_value_t *intersect_varargs(jl_vararg_t *vmx, jl_vararg_t *vmy, ssize_t offset, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT
{
    // Vararg: covariant in first parameter, invariant in second
    jl_value_t *xp1=jl_unwrap_vararg(vmx), *xp2=jl_unwrap_vararg_num(vmx),
                *yp1=jl_unwrap_vararg(vmy), *yp2=jl_unwrap_vararg_num(vmy);
    jl_varbinding_t *xb = xp2 && jl_is_typevar(xp2) ? lookup(e, (jl_tvar_t*)xp2) : NULL;
    jl_varbinding_t *yb = yp2 && jl_is_typevar(yp2) ? lookup(e, (jl_tvar_t*)yp2) : NULL;
    if (xb)
        xb->intvalued = 1;
    if (yb)
        yb->intvalued = 1;
    jl_value_t *i2=NULL, *ii = intersect_tail_elements(xp1, yp1, e, param);
    if (ii == jl_bottom_type)
        return jl_bottom_type;
    if (!xp2 && !yp2) {
        if (obviously_egal(xp1, ii))
            ii = (jl_value_t*)vmx;
        else if (obviously_egal(yp1, ii))
            ii = (jl_value_t*)vmy;
        else {
            JL_GC_PUSH1(&ii);
            ii = (jl_value_t*)jl_wrap_vararg(ii, NULL, 1, 0);
            JL_GC_POP();
        }
        return ii;
    }
    JL_GC_PUSH2(&ii, &i2);
    i2 = intersect_lengths(xp2, yp2, offset, e);
    if (i2 == jl_bottom_type) {
        ii = (jl_value_t*)jl_bottom_type;
    }
    else {
        if (xp2 && obviously_egal(xp1, ii) && obviously_egal(xp2, i2))
            ii = (jl_value_t*)vmx;
        else if (yp2 && obviously_egal(yp1, ii) && obviously_egal(yp2, i2))
            ii = (jl_value_t*)vmy;
        else
            ii = (jl_value_t*)jl_wrap_vararg(ii, i2, 1, 0);
    }
    JL_GC_POP();
    return ii;
}


typedef struct {
    jl_tvar_t *var;
    jl_value_t *tail;
    int seen;
} occurs_outside_ctx_t;

static int occurs_outside_visit(jl_value_t *t, int pos, jl_typeenv_t *binders, void *ctx_) JL_NOTSAFEPOINT
{
    occurs_outside_ctx_t *ctx = (occurs_outside_ctx_t*)ctx_;
    if (jl_is_known_closed(t))
        return -1;
    if (t == ctx->tail)
        return ctx->seen++ ? 1 : -1;
    return t == (jl_value_t*)ctx->var;
}

JL_TYPE_WALKER(occurs_outside_walk, occurs_outside_visit)

// Whether the elements of `tail` after the first `skip` mention a variable that is also used outside of them.
static int tail_shares_var(jl_value_t *tail, ssize_t skip, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    jl_value_t *elt = jl_unwrap_vararg(tail);
    if (!jl_has_free_typevars(elt))
        return 0;
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev) {
        if (!jl_has_typevar(elt, v->var))
            continue;
        occurs_outside_ctx_t ctx = { v->var, tail, 0 };
        if (skip > 0 || jl_unwrap_vararg_num(tail) == (jl_value_t*)v->var || v->ua == NULL || v->ua->var != v->var ||
            occurs_outside_walk(v->ua->body, 0, NULL, &ctx))
            return 1;
        if (jl_has_free_typevars(v->var->lb) || jl_has_free_typevars(v->var->ub))
            return 1;
        for (jl_varbinding_t *w = e->vars; w != NULL; w = w->prev) {
            if (w != v && (jl_has_typevar(w->var->lb, v->var) || jl_has_typevar(w->var->ub, v->var)))
                return 1;
        }
    }
    return 0;
}

// The value of `t` if it is a variable that has only one, else `t` itself.
static jl_value_t *pinned_value(jl_value_t *t, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    jl_varbinding_t *v = jl_is_typevar(t) ? lookup(e, (jl_tvar_t*)t) : NULL;
    return v && v->lb == v->ub ? v->ub : t;
}

// Whether the elements of two tails are the same type (1), are not (0), or this depends on
// variables (-1).
static int tail_elements_equal(jl_value_t *xi, jl_value_t *yi, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_value_t *x = pinned_value(jl_unwrap_vararg(xi), e), *y = pinned_value(jl_unwrap_vararg(yi), e);
    if (obviously_egal(x, y))
        return 1;
    if (jl_has_free_typevars(x) || jl_has_free_typevars(y))
        return -1;
    return jl_types_equal(x, y);
}

// The variable that gives the length of `tail`, unless the elements of `tail` or `other` use one that depends on it too.
static jl_varbinding_t *separate_length(jl_value_t *tail, jl_value_t *other, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    jl_value_t *n = jl_unwrap_vararg_num(tail);
    jl_varbinding_t *length = n ? length_of(n, e).vb : NULL;
    for (jl_varbinding_t *v = e->vars; length != NULL && v != NULL; v = v->prev) {
        if ((mentions_length_of(v->var, jl_unwrap_vararg(tail), e) || mentions_length_of(v->var, jl_unwrap_vararg(other), e)) &&
            length_of((jl_value_t*)v->var, e).vb == length)
            return NULL;
    }
    return length;
}

// Intersect two tails, where `yi` starts `offset` elements after `xi`. Returns `Union{}` if both
// must be empty, and NULL if this branch has no solution.
static jl_value_t *intersect_tails(jl_value_t *xi, jl_value_t *yi, ssize_t offset, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT
{
    int16_t more = e->Runions.more;
    int ask = 0, empty = pick_union_decision(e, 1);
    int known = tails_go_on(xi, yi, offset, e);
    if (known >= 0) {
        empty = !known;
    }
    else if (param != PARAM_INVARIANT) {
        ask = tail_shares_var(xi, offset, e) || tail_shares_var(yi, -offset, e);
    }
    else if (jl_unwrap_vararg_num(xi) && jl_unwrap_vararg_num(yi)) {
        ask = jl_has_free_typevars(jl_unwrap_vararg(xi)) || jl_has_free_typevars(jl_unwrap_vararg(yi));
        if (!ask)
            empty = !tail_elements_equal(xi, yi, e);
    }
    if (!ask)
        e->Runions.more = more;
    if (empty)
        return jl_bottom_type;
    int16_t asked = e->Runions.depth;
    jl_value_t *ii = NULL;
    JL_GC_PUSH1(&ii);
    jl_savedenv_t se;
    save_env(e, &se, 1);
    e->vararg_elements++;
    ii = intersect_varargs((jl_vararg_t*)xi, (jl_vararg_t*)yi, offset, e, param);
    e->vararg_elements--;
    if (ii == jl_bottom_type) {
        if (ask || known > 0)
            ii = NULL;
        else
            restore_env(e, &se, 1);
    }
    else if (ask) {
        if (env_is_as_saved(e, &se, separate_length(xi, yi, e), separate_length(yi, xi, e)) &&
            (param != PARAM_INVARIANT || tail_elements_equal(xi, yi, e) == 1)) {
            // empty tails are no other choice then
            if (e->Runions.more == asked)
                e->Runions.more = more;
        }
        else {
            if (e->Runions.more > e->state_more)
                e->state_more = e->Runions.more;
            for (int R = 0; R < 2; R++) {
                jl_length_t len = elements_after(R ? yi : xi, R ? -offset : offset, e);
                if (len.vb != NULL && len.vb->from <= -len.plus)
                    len.vb->from = 1 - len.plus;
            }
        }
    }
    free_env(&se);
    JL_GC_POP();
    return ii;
}

static jl_value_t *intersect_tuple(jl_datatype_t *xd, jl_datatype_t *yd, jl_stenv_t *e, jl_param_pos_t param) JL_CANSAFEPOINT
{
    size_t lx = jl_nparams(xd), ly = jl_nparams(yd);
    size_t llx = lx, lly = ly;
    if (lx == 0 && ly == 0)
        return (jl_value_t*)yd;
    int vx=0, vy=0;
    jl_vararg_kind_t vvx = lx > 0 ? jl_vararg_kind(jl_tparam(xd, lx-1)) : JL_VARARG_NONE;
    jl_vararg_kind_t vvy = ly > 0 ? jl_vararg_kind(jl_tparam(yd, ly-1)) : JL_VARARG_NONE;
    if (vvx == JL_VARARG_INT)
        llx += jl_unbox_long(jl_unwrap_vararg_num((jl_vararg_t *)jl_tparam(xd, lx-1))) - 1;
    if (vvy == JL_VARARG_INT)
        lly += jl_unbox_long(jl_unwrap_vararg_num((jl_vararg_t *)jl_tparam(yd, ly-1))) - 1;
    if ((vvx == JL_VARARG_NONE || vvx == JL_VARARG_INT) &&
        (vvy == JL_VARARG_NONE || vvy == JL_VARARG_INT)) {
        if (llx != lly)
            return jl_bottom_type;
    }

    size_t np = llx > lly ? llx : lly;
    jl_value_t *res = NULL;
    jl_svec_t *p = NULL;
    jl_value_t **params;
    jl_value_t **roots;
    JL_GC_PUSHARGS(roots, np < 64 ? np : 1);
    if (np < 64) {
        params = roots;
    }
    else {
        p = jl_alloc_svec(np);
        roots[0] = (jl_value_t*)p;
        params = jl_svec_data(p);
    }
    size_t i=0, j=0;
    jl_value_t *xi, *yi;
    int isx = 1, isy = 1; // try to reuse the object x or y as res whenever we can (e.g. when it is the supertype) instead of allocating a copy
    while (1) {
        vx = vy = 0;
        xi = i < llx ? jl_tparam(xd, i < lx ? i : lx - 1) : NULL;
        yi = j < lly ? jl_tparam(yd, j < ly ? j : ly - 1) : NULL;
        if (xi == NULL && yi == NULL) {
            assert(i == j && i == np);
            break;
        }
        if (xi && jl_is_vararg(xi)) vx = vvx == JL_VARARG_UNBOUND || (vvx == JL_VARARG_BOUND && i == llx - 1);
        if (yi && jl_is_vararg(yi)) vy = vvy == JL_VARARG_UNBOUND || (vvy == JL_VARARG_BOUND && j == lly - 1);
        if (xi == NULL || yi == NULL) {
            if (vx && intersect_vararg_length(xi, lly+1-llx, e, 0)) {
                np = j;
                p = NULL;
            }
            else if (vy && intersect_vararg_length(yi, llx+1-lly, e, 1)) {
                np = i;
                p = NULL;
            }
            else {
                res = jl_bottom_type;
            }
            break;
        }
        jl_value_t *ii = NULL;
        if (vx && vy) {
            // xi's offset: {A^n...,Vararg{T,N}} ∩ {Vararg{S,M}}
            // {(A∩S)^n...,Vararg{T∩S,N}} plus N = M-n
            ii = intersect_tails(xi, yi, lly - llx, e, param);
            if (ii == NULL) {
                res = jl_bottom_type;
                break;
            }
        }
        else {
            ii = intersect(jl_is_vararg(xi) ? jl_unwrap_vararg(xi) : xi,
                           jl_is_vararg(yi) ? jl_unwrap_vararg(yi) : yi,
                           e,
                           param == PARAM_NONE ? PARAM_COVARIANT : param);
            if (param == PARAM_INVARIANT)
                ii = value_of_equals(ii, jl_is_vararg(xi) ? jl_unwrap_vararg(xi) : xi,
                                     jl_is_vararg(yi) ? jl_unwrap_vararg(yi) : yi, e);
        }
        if (ii == jl_bottom_type) {
            if (vx && vy) {
                int len = i > j ? i : j;
                if (intersect_vararg_length(xi, len + 1 - llx, e, 0) && intersect_vararg_length(yi, len + 1 - lly, e, 1)) {
                    np = len;
                    p = NULL;
                }
                else {
                    res = jl_bottom_type;
                }
            }
            else {
                res = jl_bottom_type;
            }
            break;
        }
        isx = isx && ii == xi;
        isy = isy && ii == yi;
        if (p)
            jl_svecset(p, (i > j ? i : j), ii);
        else
            params[i > j ? i : j] = ii;
        if (vx && vy)
            break;
        if (!vx) i++;
        if (!vy) j++;
    }
    // TODO: handle Vararg with explicit integer length parameter
    if (res == NULL) {
        assert(!p || np == jl_svec_len(p));
        isx = isx && lx == np;
        isy = isy && ly == np;
        if (!isx && !isy) {
            // do a more careful check now for equivalence
            if (lx == np) {
                isx = 1;
                for (i = 0; i < np; i++)
                    isx = isx && obviously_egal(params[i], jl_tparam(xd, i));
            }
            if (!isx && ly == np) {
                isy = 1;
                for (i = 0; i < np; i++)
                    isy = isy && obviously_egal(params[i], jl_tparam(yd, i));
            }
        }
        if (isx)
            res = (jl_value_t*)xd;
        else if (isy)
            res = (jl_value_t*)yd;
        else if (p)
            res = jl_apply_tuple_type(p, 1);
        else
            res = jl_apply_tuple_type_v(params, np);
    }
    JL_GC_POP();
    return res;
}

static void flip_vars(jl_stenv_t *e)
{
    jl_varbinding_t *btemp = e->vars;
    while (btemp != NULL) {
        btemp->existential = !btemp->existential;
        btemp = btemp->prev;
    }
}

// intersection where xd nominally inherits from yd
static jl_value_t *intersect_sub_datatype(jl_datatype_t *xd, jl_datatype_t *yd, jl_stenv_t *e, int R, jl_param_pos_t param) JL_CANSAFEPOINT
{
    // attempt to populate additional constraints into `e`
    // if that attempt fails, then return bottom
    // otherwise return xd (finish_unionall will later handle propagating those constraints)
    jl_datatype_t *xdsuper = jl_get_super(xd);
    if (xdsuper == NULL)
        return jl_bottom_type; // definition in progress
    jl_value_t *isuper = R ? intersect((jl_value_t*)yd, (jl_value_t*)xdsuper, e, param) :
                             intersect((jl_value_t*)xdsuper, (jl_value_t*)yd, e, param);
    if (isuper == jl_bottom_type)
        return jl_bottom_type;
    return (jl_value_t*)xd;
}

static jl_value_t *intersect_invariant(jl_value_t *x, jl_value_t *y, jl_stenv_t *e)
{
    if (!jl_has_free_typevars(x) && !jl_has_free_typevars(y)) {
        return (jl_subtype(x,y) && jl_subtype(y,x)) ? y : NULL;
    }
    e->invdepth++;
    jl_value_t *ii = intersect(x, y, e, PARAM_INVARIANT);
    e->invdepth--;
    if (jl_is_typevar(x) && jl_is_typevar(y) && jl_is_typevar(ii))
        return ii; // skip the following check due to possible circular constraints.
    if (ii == jl_bottom_type) {
        if (!subtype_in_env(x, jl_bottom_type, e))
            return NULL;
        flip_vars(e);
        if (!subtype_in_env(y, jl_bottom_type, e)) {
            flip_vars(e);
            return NULL;
        }
        flip_vars(e);
        return jl_bottom_type;
    }
    jl_savedenv_t se;
    JL_GC_PUSH1(&ii);
    save_env(e, &se, 1);
    if (!subtype_in_env_existential(x, y, e))
        ii = NULL;
    else {
        restore_env(e, &se, 1);
        if (!subtype_in_env_existential(y, x, e))
            ii = NULL;
    }
    restore_env(e, &se, 1);
    free_env(&se);
    if (ii != NULL)
        ii = value_of_equals(ii, x, y, e);
    JL_GC_POP();
    return ii;
}

// intersection where x == Type{...} and y is not
static jl_value_t *intersect_type_type(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int8_t R) JL_CANSAFEPOINT
{
    // fast path: every member of a `Type{T}` is a type
    if (y == (jl_value_t*)jl_anytype_type || y == (jl_value_t*)jl_any_type)
        return x;
    jl_value_t *p0 = typeeq_unpin_tvar(jl_typeeq_T(x));
    if (!jl_is_typevar(p0)) {
        // a dispatch key for one specific open type object (dangling free
        // typevars, see `typeeq_vars_bound_in_env`) is pinned to its type tag
        if (typeeq_is_dangling_key(p0, e, NULL))
            return (jl_typeof(p0) == y) ? x : jl_bottom_type;
        // `Type{T}`'s members can carry any type tag in the kind mask, so the
        // intersection with `y` (a kind or a kind's supertype) is nonempty
        // whenever some kind in the mask lies in `y`. `Type{T}` itself is the
        // best expressible bound for the members with that tag (e.g. the
        // `Vector{S} where Int<:S<:Int` member of `Type{Vector{Int}} ∩ UnionAll`).
        return typeeq_mask_meets(typeeq_kind_mask(p0), y) ? x : jl_bottom_type;
    }
    if (!is_kind_or_anytype(y)) return jl_bottom_type;
    if (y == (jl_value_t*)jl_typeofbottom_type && ((jl_tvar_t*)p0)->lb == jl_bottom_type)
        return (jl_value_t*)jl_wrap_Type(jl_bottom_type);
    if (((jl_tvar_t*)p0)->ub == (jl_value_t*)jl_any_type)
        return y;
    return x;
    /*
    jl_value_t *ii = R ? intersect_invariant(y, jl_tparam0(x), e) : intersect_invariant(jl_tparam0(x), y, e);
    // NOTE: we cannot express e.g. DataType ∩ (UnionAll T<:Integer Type{T}), so returning `x`
    // here is a conservative over-estimate.
    if (ii == NULL || ii == jl_bottom_type) return x;
    if (ii == y) return ii;
    return (jl_value_t*)jl_wrap_Type(ii);
    */
}

// cmp <= 0: is x already <= y in this environment
// cmp >= 0: is x already >= y in this environment
static int compareto_var(jl_value_t *x, jl_tvar_t *y, jl_stenv_t *e, int cmp) JL_NOTSAFEPOINT
{
    if (x == (jl_value_t*)y)
        return 1;
    if (!jl_is_typevar(x))
        return 0;
    int innervar = 0;
    jl_varbinding_t *xv = lookup_binding(e, (jl_tvar_t*)x, &innervar);
    if (xv == NULL && !innervar)
        return 0;
    int ans = 1;
    if (cmp <= 0)
        ans &= compareto_var(xv ? xv->ub : ((jl_tvar_t*)x)->ub, y, e, cmp);
    if (cmp >= 0)
        ans &= compareto_var(xv ? xv->lb : ((jl_tvar_t*)x)->lb, y, e, cmp);
    return ans;
}

// Check whether the environment already asserts x <: y via recorded bounds.
// This is used to avoid adding redundant constraints that lead to cycles.
// Note this is a semi-predicate: 1 => is a subtype, 0 => unknown
static int subtype_by_bounds(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (!jl_is_typevar(x) || !jl_is_typevar(y))
        return 0;
    return compareto_var(x, (jl_tvar_t*)y, e, -1) || compareto_var(y, (jl_tvar_t*)x, e, 1);
}

static int intersect_var_ccheck_in_env(jl_value_t *xlb, jl_value_t *xub, jl_value_t *ylb, jl_value_t *yub, jl_stenv_t *e, int flip)
{
    int easy_check1 = xlb == jl_bottom_type ||
                      yub == (jl_value_t *)jl_any_type ||
                      obviously_in_union(yub, xlb);
    int easy_check2 = ylb == jl_bottom_type ||
                      xub == (jl_value_t *)jl_any_type ||
                      obviously_in_union(xub, ylb);
    int nofree1 = 0, nofree2 = 0;
    if (!easy_check1) {
        nofree1 = !jl_has_free_typevars(xlb) && !jl_has_free_typevars(yub);
        if (nofree1) {
            easy_check1 = jl_subtype(xlb, yub);
            if (!easy_check1)
                return 0;
        }
    }
    if (!easy_check2) {
        nofree2 = !jl_has_free_typevars(ylb) && !jl_has_free_typevars(xub);
        if (nofree2) {
            easy_check2 = jl_subtype(ylb, xub);
            if (!easy_check2)
                return 0;
        }
    }
    if (easy_check1 && easy_check2)
        return 1;
    int ccheck = 0;
    if ((easy_check1 || nofree1) && (easy_check2 || nofree2)) {
        jl_varbinding_t *vars = e->vars;
        e->vars = NULL;
        ccheck = easy_check1 || subtype_in_env(xlb, yub, e);
        if (ccheck && !easy_check2) {
            ccheck = subtype_in_env(ylb, xub, e);
        }
        e->vars = vars;
        return ccheck;
    }
    int8_t *saved_cov = (int8_t*)alloca(current_env_length(e));
    int nsaved_cov = push_consistency_scope(e->vars, saved_cov);
    jl_savedenv_t se;
    save_env(e, &se, 1);
    // first try normal flip.
    if (flip) flip_vars(e);
    ccheck = easy_check1 || subtype_in_env(xlb, yub, e);
    if (ccheck && !easy_check2) {
        ccheck = subtype_in_env(ylb, xub, e);
    }
    if (flip) flip_vars(e);
    if (!ccheck) {
        // then try reverse flip.
        restore_env(e, &se, 1);
        if (!flip) flip_vars(e);
        ccheck = easy_check1 || subtype_in_env(xlb, yub, e);
        if (ccheck && !easy_check2) {
            ccheck = subtype_in_env(ylb, xub, e);
        }
        if (!flip) flip_vars(e);
    }
    if (!ccheck) {
        // then try existential.
        restore_env(e, &se, 1);
        if (easy_check1)
            ccheck = 1;
        else {
            ccheck = subtype_in_env_existential(xlb, yub, e);
            restore_env(e, &se, 1);
        }
        if (ccheck && !easy_check2) {
            ccheck = subtype_in_env_existential(ylb, xub, e);
            restore_env(e, &se, 1);
        }
    }
    if (ccheck && ((!easy_check1 && jl_has_free_typevars(xlb)) || (!easy_check2 && jl_has_free_typevars(ylb))))
        restore_env(e, &se, 1);
    free_env(&se);
    pop_consistency_scope(e->vars, saved_cov, nsaved_cov);
    return ccheck;
}

// Whether the bounds `lb` and `ub` of a variable differ for every value of the variables in them.
static int bounds_never_equal(jl_value_t *lb, jl_value_t *ub) JL_CANSAFEPOINT
{
    if (!jl_has_free_typevars(lb) && !jl_has_free_typevars(ub))
        return !jl_types_equal(lb, ub);
    return lb == jl_bottom_type && jl_is_datatype(ub) && !jl_is_tuple_type(ub);
}

// Whether `var` occurs in `t` in an invariant position that is not inside a union.
static int occurs_invariant_outside_union(jl_value_t *t, jl_tvar_t *var, int inv) JL_NOTSAFEPOINT
{
    if (t == (jl_value_t*)var)
        return inv;
    if (jl_is_unionall(t)) {
        jl_unionall_t *ua = (jl_unionall_t*)t;
        return ua->var != var && occurs_invariant_outside_union(ua->body, var, inv);
    }
    if (jl_is_typeeq(t))
        return occurs_invariant_outside_union(jl_typeeq_T(t), var, 1);
    if (!jl_is_datatype(t))
        return 0;
    int pinv = inv || !jl_is_tuple_type(t);
    for (size_t i = 0; i < jl_nparams(t); i++) {
        jl_value_t *p = jl_tparam(t, i);
        if (jl_is_vararg(p)) {
            if (jl_unwrap_vararg_num(p) == (jl_value_t*)var)
                return 1;
            p = jl_unwrap_vararg(p);
        }
        if (occurs_invariant_outside_union(p, var, pinv))
            return 1;
    }
    return 0;
}


// Equate the variables of two such bindings. The outer variable cannot depend on the inner variable.
static jl_value_t *equate_apart(jl_varbinding_t *xx, jl_varbinding_t *yy, jl_stenv_t *e, int8_t R) JL_CANSAFEPOINT
{
    // If the inner variable's declared bounds fix a closed type,
    // match that type against the outer variable directly.
    jl_value_t *lb = xx->var->lb, *ub = xx->var->ub, *y = (jl_value_t*)yy->var;
    if (!jl_has_free_typevars(lb) && !jl_has_free_typevars(ub) && jl_types_equal(lb, ub))
        return intersect_var(yy->var, lb, e, !R, PARAM_INVARIANT);
    if (subtype_in_env(yy->ub, yy->lb, e))
        return y;
    if (xx->depth0 > yy->depth0 && bounds_never_equal(lb, ub) && xx->ua != NULL && xx->ua->var == xx->var &&
        occurs_invariant_outside_union(xx->ua->body, xx->var, 0))
        return jl_bottom_type;
    return y;
}

static jl_value_t *intersect(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_param_pos_t param)
{
    if (x == y) return y;
    if (jl_is_typevar(x)) {
        if (jl_is_typevar(y)) {
            int xinner = 0, yinner = 0;
            jl_varbinding_t *xx = lookup_binding(e, (jl_tvar_t*)x, &xinner);
            jl_varbinding_t *yy = lookup_binding(e, (jl_tvar_t*)y, &yinner);
            int xfree_singleton = xx == NULL && !xinner;
            int yfree_singleton = yy == NULL && !yinner;
            if (xfree_singleton && yfree_singleton)
                return jl_bottom_type;
            int R = 0;
            if (xx && (yy ? var_outside(e, (jl_tvar_t*)x, (jl_tvar_t*)y) : yinner && param == PARAM_INVARIANT)) {
                // to preserve variable identities correctly, always accumulate bounds
                // on the outer variable, return the outer variable, and set the inner
                // variable equal to the outer variable. A closed variable has no binding
                // to accumulate on, so there it is the open one that does.
                jl_value_t *temp; jl_varbinding_t *tvb;
                temp = x; x = y; y = temp;
                tvb = xx; xx = yy; yy = tvb;
                int tinner = xinner; xinner = yinner; yinner = tinner;
                R = 1;
            }
            if (xx && yy && (is_length(x, xx, e) || is_length(y, yy, e))) {
                record_var_occurrence(xx, e, param);
                record_var_occurrence(yy, e, param);
                return relate_lengths(x, y, 0, e) ? y : jl_bottom_type;
            }
            if (param == PARAM_INVARIANT) {
                jl_value_t *xlb = xx ? xx->lb : xinner ? ((jl_tvar_t*)x)->lb : x;
                jl_value_t *xub = xx ? xx->ub : xinner ? ((jl_tvar_t*)x)->ub : x;
                jl_value_t *ylb = yy ? yy->lb : yinner ? ((jl_tvar_t*)y)->lb : y;
                jl_value_t *yub = yy ? yy->ub : yinner ? ((jl_tvar_t*)y)->ub : y;
                if (xx && yy && bound_apart(xx, yy, e)) {
                    record_var_occurrence(xx, e, param);
                    record_var_occurrence(yy, e, param);
                    return equate_apart(xx, yy, e, R);
                }
                if (xub == xlb && jl_is_typevar(xub) && xub != x) {
                    record_var_occurrence(xx, e, param);
                    if (y == xub) {
                        record_var_occurrence(yy, e, param);
                        return y;
                    }
                    return intersect(xub, y, e, param);
                }
                if (yub == ylb && jl_is_typevar(yub) && yub != y) {
                    record_var_occurrence(yy, e, param);
                    return intersect(x, yub, e, param);
                }
                record_var_occurrence(xx, e, param);
                record_var_occurrence(yy, e, param);
                if (!jl_is_type(ylb) && !jl_is_typevar(ylb)) {
                    if (xx)
                        return set_var_to_const(xx, ylb, e);
                    if ((xlb == jl_bottom_type && xub == (jl_value_t*)jl_any_type) || jl_egal(xlb, ylb))
                        return ylb;
                    return jl_bottom_type;
                }
                if (!jl_is_type(xlb) && !jl_is_typevar(xlb)) {
                    if (yy)
                        return set_var_to_const(yy, xlb, e);
                    if (ylb == jl_bottom_type && yub == (jl_value_t*)jl_any_type)
                        return xlb;
                    return jl_bottom_type;
                }
                if (xx && yy && xub != yub && obviously_egal(xlb, xub) && obviously_egal(ylb, yub) &&
                    (jl_has_free_typevars(xub) || jl_has_free_typevars(yub))) {
                    // equal variables have equal values
                    JL_GC_PUSH1(&xub);
                    int ok = intersect_var((jl_tvar_t*)y, xub, e, !R, param) != jl_bottom_type;
                    JL_GC_POP();
                    if (!ok)
                        return jl_bottom_type;
                    if (!reachable_var(y, (jl_tvar_t*)x, e)) {
                        xx->lb = y;
                        xx->ub = y;
                    }
                    return y;
                }
                int ccheck;
                jl_value_t *ub=NULL, *lb=NULL;
                JL_GC_PUSH6(&lb, &ub, &xlb, &xub, &ylb, &yub);
                if (yub == xub ||
                    (subtype_by_bounds(xlb, yub, e) && subtype_by_bounds(ylb, xub, e))) {
                    ccheck = 1;
                }
                else {
                    // try many subtype check to avoid false `Union{}`
                    ccheck = intersect_var_ccheck_in_env(xlb, xub, ylb, yub, e, R);
                }
                if (!ccheck) {
                    JL_GC_POP();
                    return jl_bottom_type;
                }
                int d = xx ? xx->depth0 : yy ? yy->depth0 : 0;
                ub = R ? intersect_aside(yub, xub, e, d) : intersect_aside(xub, yub, e, d);
                if (reachable_var(xlb, (jl_tvar_t*)y, e))
                    lb = ylb;
                else
                    lb = simple_join(xlb, ylb);
                if (yy) {
                    yy->lb = lb;
                    // `x` is `y` in this bound too
                    if (xx && jl_has_typevar(ub, (jl_tvar_t*)x)) {
                        mark_new_uses(y, e);
                        ub = jl_substitute_var(ub, (jl_tvar_t*)x, y);
                    }
                    if (!set_upper_bound(yy, ub, e)) {
                        JL_GC_POP();
                        return jl_bottom_type;
                    }
                    assert(yy->ub != y);
                    assert(yy->lb != y);
                }
                if (xx && !reachable_var(y, (jl_tvar_t*)x, e)) {
                    xx->lb = y;
                    xx->ub = y;
                    assert(xx->ub != x);
                }
                if (xinner && yy && !reachable_var(yy->lb, (jl_tvar_t*)x, e) &&
                    !reachable_var(yy->ub, (jl_tvar_t*)x, e)) {
                    if (has_mark(e, x, jl_true)) {
                        yy->lb = yy->ub = x;
                        y = x;
                    }
                    else {
                        rename_closed((jl_tvar_t*)x, y, e);
                    }
                }
                JL_GC_POP();
                return y;
            }
            record_var_occurrence(xx, e, param);
            record_var_occurrence(yy, e, param);
            if (xx && yy && ((xx->concrete && !yy->concrete) || (xx->lb == xx->ub && xx->lb == y))) {
                return intersect_var((jl_tvar_t*)x, y, e, R, param);
            }
            return intersect_var((jl_tvar_t*)y, x, e, !R, param);
        }
        record_var_occurrence(lookup(e, (jl_tvar_t*)x), e, param);
        return intersect_var((jl_tvar_t*)x, y, e, 0, param);
    }
    if (jl_is_typevar(y)) {
        record_var_occurrence(lookup(e, (jl_tvar_t*)y), e, param);
        return intersect_var((jl_tvar_t*)y, x, e, 1, param);
    }
    if (!jl_has_free_typevars(x) && !jl_has_free_typevars(y)) {
        if (jl_subtype(x, y)) return x;
        if (jl_subtype(y, x)) return y;
    }
    if (jl_is_uniontype(x)) {
        if (obviously_in_union(x, y))
            return y;
        if (jl_is_uniontype(y) && obviously_in_union(y, x))
            return x;
        return intersect_union(y, (jl_uniontype_t*)x, e, 0, param);
    }
    if (jl_is_uniontype(y)) {
        if (obviously_in_union(y, x))
            return x;
        if (param != PARAM_INVARIANT && jl_is_unionall(x) && (jl_has_free_typevars(x) || jl_has_free_typevars(y)))
            return intersect_unionall(y, (jl_unionall_t*)x, e, 0, param);
        return intersect_union(x, (jl_uniontype_t*)y, e, 1, param);
    }
    if (y == (jl_value_t*)jl_any_type) return x;
    if (x == (jl_value_t*)jl_any_type) return y;
    if (jl_is_unionall(x))
        return intersect_unionall(y, (jl_unionall_t*)x, e, 0, param);
    if (jl_is_unionall(y))
        return intersect_unionall(x, (jl_unionall_t*)y, e, 1, param);
    if (jl_is_typeegal(x) || jl_is_typeegal(y)) {
        // the intersection is `TypeEgal{A}` itself when `A` lies in the other
        // operand (binding its typevars), else `Bottom`
        int8_t R = 0;
        if (!jl_is_typeegal(x)) { jl_value_t *t = x; x = y; y = t; R = 1; }
        jl_value_t *A = jl_typeegal_T(x);
        if (jl_is_typeegal(y))
            return jl_egal(A, jl_typeegal_T(y)) ? x : jl_bottom_type; // intersection is nonempty iff `A === B`
        if (jl_is_typeeq(y)) {
            jl_value_t *yp = jl_typeeq_T(y);
            // as in the subtype rule: `A` is egal-known, but `Type{B}` pins `B`
            // only up to `==`, so `A`'s spelling is only `==`-authoritative
            int saved_spell = e->spell_channel;
            if (e->spell_channel > BOUND_EQ)
                e->spell_channel = BOUND_EQ;
            jl_value_t *ii = R ? intersect_invariant(yp, A, e) : intersect_invariant(A, yp, e);
            e->spell_channel = saved_spell;
            return (ii == NULL || ii == jl_bottom_type) ? jl_bottom_type : x;
        }
        // `A` lies in `y` iff the singleton `typeof(A)` does; `jl_subtype` also
        // covers abstract supertypes (e.g. `AnyType`) when the closed-types
        // fast path above was skipped
        if (param != PARAM_INVARIANT && !jl_has_free_typevars(y) &&
            jl_subtype(jl_typeof(A), y))
            return x;
        return jl_bottom_type;
    }
    if (jl_is_typeeq(x) && jl_is_typeeq(y)) {
        jl_value_t *xp = jl_typeeq_T(x);
        jl_value_t *yp = jl_typeeq_T(y);
        jl_value_t *ii = intersect_invariant(xp, yp, e);
        if (ii == NULL)
            return jl_bottom_type;
        JL_GC_PUSH1(&ii);
        jl_value_t *ans = (jl_value_t*)jl_wrap_Type(ii);
        JL_GC_POP();
        return ans;
    }
    if (param != PARAM_INVARIANT) {
        if (jl_is_typeeq(x))
            return intersect_type_type(x, y, e, 0);
        if (jl_is_typeeq(y))
            return intersect_type_type(y, x, e, 1);
    }
    if (jl_is_datatype(x) && jl_is_datatype(y)) {
        jl_datatype_t *xd = (jl_datatype_t*)x, *yd = (jl_datatype_t*)y;
        if (param != PARAM_INVARIANT) {
            if (jl_is_typeeq(x)) {
                if (!jl_is_typeeq(y))
                    return intersect_type_type(x, y, e, 0);
            }
            else if (jl_is_typeeq(y)) {
                return intersect_type_type(y, x, e, 1);
            }
        }
        if (xd->name == yd->name) {
            if (jl_is_tuple_type(xd))
                return intersect_tuple(xd, yd, e, param);
            size_t i, np = jl_nparams(xd);
            jl_value_t **newparams;
            JL_GC_PUSHARGS(newparams, np);
            int isx = 1, isy = 1; // try to reuse the object x or y as res whenever we can (e.g. when it is the supertype) instead of allocating a copy
            for (i = 0; i < np; i++) {
                jl_value_t *xi = jl_tparam(xd, i), *yi = jl_tparam(yd, i);
                jl_value_t *ii = intersect_invariant(xi, yi, e);
                if (ii == NULL)
                    break;
                isx = isx && ii == xi;
                isy = isy && ii == yi;
                newparams[i] = ii;
            }
            jl_value_t *res = jl_bottom_type;
            if (i == np) {
                if (!isx && !isy) {
                    // do a more careful check now for equivalence
                    isx = 1;
                    for (i = 0; i < np; i++)
                        isx = isx && obviously_egal(newparams[i], jl_tparam(xd, i));
                    if (!isx) {
                        isy = 1;
                        for (i = 0; i < np; i++)
                            isy = isy && obviously_egal(newparams[i], jl_tparam(yd, i));
                    }
                }
                if (isx)
                    res = x;
                else if (isy)
                    res = y;
                else {
                    JL_TRY {
                        res = jl_apply_type(xd->name->wrapper, newparams, np);
                    }
                    JL_CATCH {
                        res = jl_bottom_type;
                    }
                }
            }
            JL_GC_POP();
            return res;
        }
        if (param == PARAM_INVARIANT) return jl_bottom_type;
        while (xd != NULL && xd != jl_any_type && xd->name != yd->name)
            xd = jl_get_super(xd);
        if (xd == NULL || xd == jl_any_type) {
            xd = (jl_datatype_t*)x;
            while (yd != NULL && yd != jl_any_type && yd->name != xd->name)
                yd = jl_get_super(yd);
            if (yd == NULL || yd == jl_any_type)
                return jl_bottom_type;
            return intersect_sub_datatype((jl_datatype_t*)y, xd, e, 1, param);
        }
        return intersect_sub_datatype((jl_datatype_t*)x, yd, e, 0, param);
    }
    if (jl_egal(x, y)) return y;
    return jl_bottom_type;
}

// What a branch knows about the length of a variable.
typedef struct {
    jl_length_t len;
    ssize_t least, from;
    int open; // whether `len` can be a length
} jl_branch_length_t;

static void get_lengths(jl_varbinding_t *v, jl_branch_length_t *lengths, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    for (; v != NULL; v = v->prev, lengths++) {
        jl_length_t len = length_of((jl_value_t*)v->var, e);
        lengths->len = len;
        lengths->least = len.plus + (len.vb == NULL ? 0 : len.vb->min_length);
        lengths->from = len.vb == NULL ? 0 : len.vb->from + len.plus;
        lengths->open = len.vb == NULL || has_open_length(len.vb);
    }
}

// Exchange what `e` and `se` know about lengths.
static void swap_lengths(jl_stenv_t *e, jl_savedenv_t *se, jl_svec_t *sv, jl_value_t **roots) JL_NOTSAFEPOINT
{
    jl_savedvar_t *s = se->vars;
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev, roots += 3, s++) {
        jl_value_t *lb = v->lb, *ub = v->ub;
        jl_array_t *innervars = v->innervars;
        int8_t min_length = v->min_length;
        v->lb = roots[0];
        v->ub = roots[1];
        v->innervars = (jl_array_t*)roots[2];
        v->min_length = s->min_length;
        set_env_root(sv, &roots[0], lb);
        set_env_root(sv, &roots[1], ub);
        set_env_root(sv, &roots[2], (jl_value_t*)innervars);
        s->min_length = min_length;
        int from = v->from;
        v->from = s->from;
        s->from = from;
    }
}

// What the length of `v` is in both of two branches, `a` and `b`, which start with `v`: a value that depends on
// the outermost variable that differs from it by the same number in both, or NULL if there is none.
static jl_value_t *common_length(jl_varbinding_t *v, jl_branch_length_t *a, jl_branch_length_t *b, jl_stenv_t *e) JL_CANSAFEPOINT
{
    jl_length_t la = a->len, lb = b->len;
    if (la.var == NULL && lb.var == NULL && la.plus == lb.plus)
        return jl_box_long(la.plus);
    jl_value_t *w = NULL;
    ssize_t more = 0;
    for (v = v->prev; v != NULL; v = v->prev) {
        a++;
        b++;
        if (a->len.var == la.var && b->len.var == lb.var && la.plus - a->len.plus == lb.plus - b->len.plus) {
            w = (jl_value_t*)v->var;
            more = la.plus - a->len.plus;
        }
    }
    return w == NULL ? NULL : length_plus(w, more, e);
}

// Whether a variable with these bounds is equal to one of which nothing is known, not even that it is a type.
static int names_open_var(jl_value_t *lb, jl_value_t *ub, jl_branch_length_t *l) JL_NOTSAFEPOINT
{
    return lb == ub && jl_is_typevar(lb) && l->open;
}

// Add the environment of a branch to `me`. The branches are alternatives, or members of the elements
// of a tail if `param` is `PARAM_COVARIANT`.
static int merge_env(jl_stenv_t *e, jl_savedenv_t *me, jl_savedenv_t *se, int count, jl_param_pos_t param) JL_CANSAFEPOINT
{
    if (count == 0) {
        save_env(e, me, 1);
        return 1;
    }
    jl_value_t **merged = NULL;
    jl_value_t **saved = NULL;
    jl_svec_t *msv = NULL;
    int nroots = 0;
    assert(se->gcframe.nroots == me->gcframe.nroots);
    if (se->gcframe.nroots == JL_GC_ENCODE_PUSHARGS(1)) {
        jl_svec_t *sv = (jl_svec_t*)se->roots[0];
        assert(jl_is_svec(sv));
        saved = jl_svec_data(sv);
        nroots = jl_svec_len(sv);
        msv = (jl_svec_t*)me->roots[0];
        assert(jl_is_svec(msv));
        merged = jl_svec_data(msv);
        assert(nroots == jl_svec_len(msv));
    }
    else {
        saved = se->roots;
        merged = me->roots;
        nroots = JL_GC_DECODE_NROOTS(se->gcframe.nroots);
    }
    assert(nroots == current_env_length(e) * 3);
    assert(nroots % 3 == 0);
    jl_savedvar_t *s = me->vars;
    int n = 0;
    jl_varbinding_t *v = e->vars;
    size_t len = nroots / 3;
    jl_branch_length_t *lengths1 = (jl_branch_length_t*)alloca(len * sizeof(jl_branch_length_t));
    jl_branch_length_t *lengths2 = (jl_branch_length_t*)alloca(len * sizeof(jl_branch_length_t));
    get_lengths(v, lengths2, e);
    swap_lengths(e, me, msv, merged);
    get_lengths(v, lengths1, e);
    swap_lengths(e, me, msv, merged);
    while (v != NULL) {
        jl_value_t *b0, *b1, *b2;
        jl_branch_length_t *l1 = &lengths1[n / 3], *l2 = &lengths2[n / 3];
        if (v->intvalued && (v->lb != merged[n] || v->ub != merged[n+1])) {
            // a length is the same in both, or open
            b1 = l1->open && l2->open ? common_length(v, l1, l2, e) : NULL;
            if (b1)
                l1->least = l1->from = 0;
            set_env_root(msv, &merged[n], b1 ? b1 : l1->open && l2->open ? jl_bottom_type : saved[n]);
            set_env_root(msv, &merged[n+1], b1 ? b1 : l1->open && l2->open ? (jl_value_t*)jl_any_type : saved[n+1]);
        }
        else if ((v->lb != merged[n] || v->ub != merged[n+1]) &&
                 (names_open_var(merged[n], merged[n+1], l1) || names_open_var(v->lb, v->ub, l2))) {
            set_env_root(msv, &merged[n], saved[n]);
            set_env_root(msv, &merged[n+1], saved[n+1]);
        }
        else {
            // merge `lb`
            b0 = saved[n];
            b1 = merged[n];
            JL_GC_PROMISE_ROOTED(b1); // clang-sagc doesn't know this came from our GC frame
            b2 = v->lb;
            JL_GC_PROMISE_ROOTED(b2); // clang-sagc doesn't know the fields of this are stack GC roots
            set_env_root(msv, &merged[n], (b1 == b0 || b2 == b0) ? b0 : simple_meet(b1, b2, 0));
            // merge `ub`
            b0 = saved[n+1];
            b1 = merged[n+1];
            JL_GC_PROMISE_ROOTED(b1); // clang-sagc doesn't know this came from our GC frame
            b2 = v->ub;
            JL_GC_PROMISE_ROOTED(b2); // clang-sagc doesn't know the fields of this are stack GC roots
            set_env_root(msv, &merged[n+1], (b1 == b0 || b2 == b0) ? b0 : simple_join(b1, b2));
        }
        // merge `innervars`
        b1 = merged[n+2];
        JL_GC_PROMISE_ROOTED(b1); // clang-sagc doesn't know this came from our GC frame
        b2 = (jl_value_t*)v->innervars;
        JL_GC_PROMISE_ROOTED(b2); // clang-sagc doesn't know the fields of this are stack GC roots
        if (b2 && b1 != b2) {
            if (b1) {
                jl_array_t *a1 = (jl_array_t*)b1, *a2 = (jl_array_t*)b2;
                size_t l1 = jl_array_nrows(a1), l2 = jl_array_nrows(a2);
                size_t start = 0;
                while (start < l1 && start < l2 && jl_array_ptr_ref(a1, start) == jl_array_ptr_ref(a2, start))
                    start++;
                if (start == l1) {
                    if (l2 > l1)
                        set_env_root(msv, &merged[n+2], b2);
                }
                else {
                    jl_array_t *a = NULL;
                    JL_GC_PUSH1(&a);
                    for (size_t i = start; i < l2; i++) {
                        jl_value_t *iv = jl_array_ptr_ref(a2, i);
                        if (array_ptr_contains(a ? a : a1, iv))
                            continue;
                        if (a == NULL) {
                            a = innervars_resized(a1, l1 + 1);
                            jl_array_ptr_set(a, l1, iv);
                        }
                        else {
                            jl_array_ptr_1d_push(a, iv);
                        }
                    }
                    if (a)
                        set_env_root(msv, &merged[n+2], (jl_value_t*)a);
                    JL_GC_POP();
                }
            }
            else {
                set_env_root(msv, &merged[n+2], b2);
            }
        }
        if (v->occurs > s->occurs)
            s->occurs = v->occurs;
        if (v->occurs_inv > s->occurs_inv)
            s->occurs_inv = v->occurs_inv;
        if (param != PARAM_COVARIANT) {
            int8_t occurs_cov = v->cov_diag > 1 ? 2 : v->occurs_cov;
            int8_t merged_cov = s->cov_diag > 1 ? 2 : s->occurs_cov;
            s->occurs_cov = occurs_cov < merged_cov ? occurs_cov : merged_cov;
            if (v->cov_diag < s->cov_diag)
                s->cov_diag = v->cov_diag;
        }
        else {
            if (v->occurs_cov > s->occurs_cov)
                s->occurs_cov = v->occurs_cov;
            if (v->cov_diag > s->cov_diag)
                s->cov_diag = v->cov_diag;
        }
        // what is known about a length holds in both
        ssize_t least = l1->least < l2->least ? l1->least : l2->least, from = l1->from < l2->from ? l1->from : l2->from;
        s->min_length = least < 0 ? 0 : least > MAX_SPELLED_TAIL ? MAX_SPELLED_TAIL : least;
        s->from = from < 0 ? 0 : from;
        // required lower-bound evidence must hold for every merged branch
        if (!v->lb_required)
            s->lb_required = 0;
        // the merged binding's spelling is only as authoritative as its
        // weakest contributor
        if (v->lb_spell < s->lb_spell)
            s->lb_spell = v->lb_spell;
        if (!v->pinned)
            s->pinned = 0;
        s++;
        n = n + 3;
        v = v->prev;
    }
    assert(n == nroots); (void)nroots;
    return count + 1;
}

// Move the entries of `marks` after the first `n` to `others`.
static jl_array_t *set_aside_marks(jl_stenv_t *e, size_t n, jl_array_t *others JL_MAYBE_UNROOTED) JL_CANSAFEPOINT
{
    if (e->marks == NULL || jl_array_nrows(e->marks) <= n)
        return others;
    JL_GC_PUSH1(&others);
    if (others == NULL)
        others = jl_alloc_vec_any(0);
    for (size_t i = n; i < jl_array_nrows(e->marks); i++)
        jl_array_ptr_1d_push(others, jl_array_ptr_ref(e->marks, i));
    forget_marks(e, n);
    JL_GC_POP();
    return others;
}

static jl_value_t *intersect_branches(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int emptiness_only, jl_param_pos_t param) JL_CANSAFEPOINT
{
    e->Runions.depth = 0;
    e->Runions.more = 0;
    e->Runions.used = 0;
    int vararg_elements = e->vararg_elements, state_more = e->state_more;
    e->vararg_elements = 0;
    e->state_more = 0;
    jl_value_t **is;
    JL_GC_PUSHARGS(is, 3);
    size_t nmarks = e->marks == NULL ? 0 : jl_array_nrows(e->marks);
    jl_savedenv_t se, me;
    save_env(e, &se, 1);
    int niter = 0, total_iter = 0;
    is[0] = intersect(x, y, e, param); // root
    if (is[0] == jl_bottom_type) {
        restore_env(e, &se, 1);
        forget_marks(e, nmarks);
    }
    else if (!emptiness_only && has_next_union_state(e, 1)) {
        niter = merge_env(e, &me, &se, niter, param);
        restore_env(e, &se, 1);
    }
    while (next_union_state(e, 1)) {
        if (emptiness_only && is[0] != jl_bottom_type)
            break;
        e->Runions.depth = 0;
        e->Runions.more = 0;
        e->state_more = 0;
        is[2] = (jl_value_t*)set_aside_marks(e, nmarks, (jl_array_t*)is[2]);

        is[1] = intersect(x, y, e, param);
        if (is[1] == jl_bottom_type) {
            restore_env(e, &se, 1);
            forget_marks(e, nmarks);
        }
        else if (niter > 0 || (!emptiness_only && has_next_union_state(e, 1))) {
            niter = merge_env(e, &me, &se, niter, param);
            restore_env(e, &se, 1);
        }
        else {
            assert(is[0] == jl_bottom_type);
        }
        if (is[0] == jl_bottom_type)
            is[0] = is[1];
        else if (is[1] != jl_bottom_type) {
            // TODO: the repeated subtype checks in here can get expensive
            is[0] = jl_type_union(is, 2);
        }
        total_iter++;
        if (has_next_union_state(e, 1) && (niter > 4 || total_iter > 400000)) {
            is[0] = y;
            // we give up precise intersection here, just restore the saved env
            restore_env(e, &se, 1);
            forget_marks(e, nmarks);
            is[2] = NULL;
            if (niter > 0) {
                free_env(&me);
                niter = 0;
            }
            break;
        }
    }
    if (niter) {
        restore_env(e, &me, 1);
        free_env(&me);
        for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev) {
            if (reachable_var(v->lb, v->var, e) || reachable_var(v->ub, v->var, e))
                forget_bounds(v);
        }
    }
    if (is[2] != NULL)
        jl_array_ptr_1d_append(e->marks, (jl_array_t*)is[2]);
    free_env(&se);
    e->vararg_elements = vararg_elements;
    e->state_more = state_more;
    JL_GC_POP();
    return is[0];
}

static jl_value_t *intersect_all(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int emptiness_only)
{
    return intersect_branches(x, y, e, emptiness_only, PARAM_NONE);
}

// type intersection entry points

static jl_value_t *intersect_types(jl_value_t *x, jl_value_t *y, int emptiness_only) JL_CANSAFEPOINT
{
    jl_stenv_t e;
    if (obviously_disjoint(x, y, 0))
        return jl_bottom_type;
    if (jl_is_dispatch_tupletype(x) || jl_is_dispatch_tupletype(y)) {
        if (jl_subtype(x, y))
            return x;
        else if (jl_subtype(y, x))
            return y;
        else
            return jl_bottom_type;
    }
    init_stenv(&e, NULL, 0);
    e.intersection = 1;
    e.closed_inputs = -1;
    e.inputs[0] = x;
    e.inputs[1] = y;
    jl_value_t *ans = intersect_all(x, y, &e, emptiness_only);
    free_stenv(&e);
    return ans;
}

JL_DLLEXPORT jl_value_t *jl_intersect_types(jl_value_t *x, jl_value_t *y) JL_CANSAFEPOINT
{
    return intersect_types(x, y, 0);
}

// TODO: this can probably be done more efficiently
JL_DLLEXPORT int jl_has_empty_intersection(jl_value_t *x, jl_value_t *y)
{
    return intersect_types(x, y, 1) == jl_bottom_type;
}

// return a SimpleVector of all vars from UnionAlls wrapping a given type
jl_svec_t *jl_outer_unionall_vars(jl_value_t *u)
{
    int ntvars = jl_subtype_env_size((jl_value_t*)u);
    jl_svec_t *vec = jl_alloc_svec_uninit(ntvars);
    jl_unionall_t *ua = (jl_unionall_t*)u;
    int i;
    for (i = 0; i < ntvars; i++) {
        assert(jl_is_unionall(ua));
        jl_gc_write_fresh(vec, jl_svec_data(vec)[i], jl_value_t, (jl_value_t*)ua->var);
        ua = (jl_unionall_t*)ua->body;
    }
    return vec;
}

// `t` with a `where` for each of `vars`, the first one outermost.
static jl_value_t *wrap_vars(jl_value_t *t JL_MAYBE_UNROOTED, jl_array_t *vars) JL_CANSAFEPOINT
{
    JL_GC_PUSH1(&t);
    for (size_t i = jl_array_nrows(vars); i > 0; i--) {
        if (jl_array_ptr_ref(vars, i - 1) != NULL)
            t = jl_type_unionall((jl_tvar_t*)jl_array_ptr_ref(vars, i - 1), t);
    }
    JL_GC_POP();
    return t;
}

// The body of `t`; the variables around it are added to `vars`.
static jl_value_t *open_vars(jl_value_t *t JL_PROPAGATES_ROOT, jl_array_t *vars) JL_CANSAFEPOINT
{
    for (; jl_is_unionall(t); t = ((jl_unionall_t*)t)->body)
        jl_array_ptr_1d_push(vars, (jl_value_t*)((jl_unionall_t*)t)->var);
    return t;
}

// Whether `t` is a member of the union `u`.
static int has_member(jl_value_t *u, jl_value_t *t) JL_NOTSAFEPOINT
{
    if (jl_is_uniontype(u))
        return has_member(((jl_uniontype_t*)u)->a, t) || has_member(((jl_uniontype_t*)u)->b, t);
    return obviously_egal(u, t);
}

// Whether each member of `t` that has free variables is also a member of `u`.
static int keeps_open_members(jl_value_t *t, jl_value_t *u) JL_NOTSAFEPOINT
{
    if (jl_is_uniontype(t))
        return keeps_open_members(((jl_uniontype_t*)t)->a, u) && keeps_open_members(((jl_uniontype_t*)t)->b, u);
    return !jl_has_free_typevars(t) || has_member(u, t);
}

// The parameters of a tuple type that contains the tuple types `a` and `b`.
static jl_svec_t *join_params(jl_value_t *a, jl_value_t *b) JL_CANSAFEPOINT
{
    size_t la = jl_nparams(a), lb = jl_nparams(b);
    int xa = la > 0 && jl_is_vararg(jl_tparam(a, la - 1)), xb = lb > 0 && jl_is_vararg(jl_tparam(b, lb - 1));
    size_t fa = la - xa, fb = lb - xb, n = fa < fb ? fa : fb;
    int same_tail = fa == fb && ((!xa && !xb) || (xa && xb && obviously_egal(jl_tparam(a, fa), jl_tparam(b, fb))));
    jl_value_t *tail = NULL;
    jl_svec_t *ps = NULL;
    JL_GC_PUSH2(&tail, &ps);
    if (same_tail) {
        tail = xa ? jl_tparam(a, fa) : NULL;
    }
    else {
        tail = jl_bottom_type;
        for (int side = 0; side < 2; side++) {
            jl_value_t *t = side ? b : a;
            for (size_t i = n; i < jl_nparams(t); i++) {
                jl_value_t *p = jl_tparam(t, i);
                jl_value_t *ts[2] = { tail, jl_is_vararg(p) ? jl_unwrap_vararg(p) : p };
                tail = jl_type_union(ts, 2);
            }
        }
        tail = (jl_value_t*)jl_wrap_vararg(tail, NULL, 1, 0);
    }
    ps = jl_alloc_svec(n + (tail != NULL));
    for (size_t i = 0; i < n; i++) {
        jl_value_t *ts[2] = { jl_tparam(a, i), jl_tparam(b, i) };
        jl_svecset(ps, i, jl_type_union(ts, 2));
    }
    if (tail != NULL)
        jl_svecset(ps, n, tail);
    JL_GC_POP();
    return ps;
}

// Whether `v` may stand for a variable of `a` and one of `b` at once in their joined parameters `ps`:
// if it can be diagonal there, no member of one may cover a member of the other, as `v` may then be
// used more often than before.
static int can_share_var(jl_value_t *a, jl_value_t *b, jl_svec_t *ps, jl_tvar_t *v) JL_NOTSAFEPOINT
{
    size_t n = jl_svec_len(ps);
    for (size_t i = 0; i < n; i++) {
        if (var_occurs_invariant(jl_svecref(ps, i), v))
            return 1;
    }
    for (int side = 0; side < 2; side++) {
        jl_value_t *t = side ? b : a;
        for (size_t i = 0; i < jl_nparams(t); i++) {
            jl_value_t *p = jl_tparam(t, i), *u = jl_svecref(ps, i < n ? i : n - 1);
            p = jl_is_vararg(p) ? jl_unwrap_vararg(p) : p;
            u = jl_is_vararg(u) ? jl_unwrap_vararg(u) : u;
            if (jl_has_typevar(u, v) && !keeps_open_members(p, u))
                return 0;
        }
    }
    return 1;
}

// A tuple type that contains the tuple types `a` and `b`.
static jl_value_t *join_signatures(jl_value_t *a, jl_value_t *b) JL_CANSAFEPOINT
{
    jl_array_t *va = NULL, *vb = NULL, *unused = NULL;
    jl_value_t *t = NULL;
    jl_svec_t *ps = NULL;
    JL_GC_PUSH7(&a, &b, &va, &vb, &unused, &t, &ps);
    va = jl_alloc_vec_any(0);
    vb = jl_alloc_vec_any(0);
    for (; jl_is_unionall(a); a = ((jl_unionall_t*)a)->body) {
        a = (jl_value_t*)jl_rename_unionall((jl_unionall_t*)a);
        jl_array_ptr_1d_push(va, (jl_value_t*)((jl_unionall_t*)a)->var);
    }
    unused = jl_array_copy(va);
    size_t na = jl_array_nrows(va);
    while (jl_is_unionall(b)) {
        jl_tvar_t *vj = ((jl_unionall_t*)b)->var;
        t = NULL;
        for (size_t i = 0; i < na; i++) {
            jl_tvar_t *vi = (jl_tvar_t*)jl_array_ptr_ref(unused, i);
            if (vi == NULL || !obviously_egal(vi->lb, vj->lb) || !obviously_egal(vi->ub, vj->ub))
                continue;
            t = jl_instantiate_unionall((jl_unionall_t*)b, (jl_value_t*)vi);
            ps = join_params(a, jl_unwrap_unionall(t));
            if (can_share_var(a, jl_unwrap_unionall(t), ps, vi)) {
                jl_array_ptr_set(unused, i, NULL);
                break;
            }
            t = NULL;
        }
        if (t == NULL) {
            b = (jl_value_t*)jl_rename_unionall((jl_unionall_t*)b);
            jl_array_ptr_1d_push(vb, (jl_value_t*)((jl_unionall_t*)b)->var);
            t = ((jl_unionall_t*)b)->body;
        }
        b = t;
    }
    ps = join_params(a, b);
    t = jl_apply_tuple_type(ps, 1);
    t = wrap_vars(t, vb);
    t = wrap_vars(t, va);
    JL_GC_POP();
    return t;
}

// `t` itself if it is a tuple type, else one that contains every tuple type in the union `t`,
// or NULL if there is something else in it.
static jl_value_t *single_signature(jl_value_t *t JL_PROPAGATES_ROOT) JL_CANSAFEPOINT
{
    jl_value_t *body = jl_unwrap_unionall(t);
    if (jl_is_datatype(body))
        return jl_is_tuple_type(body) ? t : NULL;
    if (!jl_is_uniontype(body))
        return NULL;
    jl_array_t *vars = NULL;
    jl_value_t *a = NULL, *b = NULL;
    JL_GC_PUSH3(&vars, &a, &b);
    vars = jl_alloc_vec_any(0);
    open_vars(t, vars);
    a = wrap_vars(((jl_uniontype_t*)body)->a, vars);
    a = single_signature(a);
    b = wrap_vars(((jl_uniontype_t*)body)->b, vars);
    b = single_signature(b);
    a = a && b ? join_signatures(a, b) : NULL;
    JL_GC_POP();
    return a;
}

// `a` might have a non-empty intersection with some concrete type b even if !(a<:b) and !(b<:a)
// For example a=`Tuple{Type{<:Vector}}` and b=`Tuple{DataType}`
// TODO: this query is partly available memoized as jl_type_equality_is_identity
static int might_intersect_concrete(jl_value_t *a) JL_NOTSAFEPOINT
{
    if (jl_is_unionall(a))
        a = jl_unwrap_unionall(a);
    if (jl_is_typevar(a))
        return 1; // (maybe)
    if (jl_is_uniontype(a))
        return might_intersect_concrete(((jl_uniontype_t*)a)->a) ||
               might_intersect_concrete(((jl_uniontype_t*)a)->b);
    if (jl_is_vararg(a))
        return might_intersect_concrete(jl_unwrap_vararg(a));
    if (jl_is_some_Type(a))
        return 1;
    if (jl_is_datatype(a)) {
        int tpl = jl_is_tuple_type(a);
        int i, n = jl_nparams(a);
        for (i = 0; i < n; i++) {
            jl_value_t *p = jl_tparam(a, i);
            if (jl_is_typevar(p))
                return 1;
            if (tpl && p == jl_bottom_type)
                return 1;
            if (tpl && might_intersect_concrete(p))
                return 1;
        }
    }
    return 0;
}

// sets *issubty to 1 iff `a` is a subtype of `b`
jl_value_t *jl_type_intersection_env_s(jl_value_t *a, jl_value_t *b, jl_svec_t **penv, int *issubty)
{
    if (issubty) *issubty = 0;
    if (obviously_disjoint(a, b, 0)) {
        if (issubty && a == jl_bottom_type) *issubty = 1;
        return jl_bottom_type;
    }
    if (jl_is_typeapp(a) || jl_is_typeapp(b))
        jl_error("internal error: TypeApp in type intersection");
    int szb = penv ? jl_subtype_env_size(b) : 0;
    int sz = 0, i = 0;
    jl_value_t **env, **ans;
    JL_GC_PUSHARGS(env, szb+1);
    ans = &env[szb];
    *ans = jl_bottom_type;
    int lta = jl_is_concrete_type(a);
    int ltb = jl_is_concrete_type(b);
    if (jl_subtype_env(a, b, env, szb)) {
        *ans = a; sz = szb;
        if (issubty) *issubty = 1;
    }
    // else if (lta && ltb) { // !jl_type_equality_is_identity known in this case because obviously_disjoint returned false
    //     goto bot;
    // }
    else if (jl_subtype(b, a)) {
        *ans = b;
    }
    else {
        // TODO: these tests could probably be ordered better with above
        if (lta && !might_intersect_concrete(b))
            goto bot;
        if (ltb && !might_intersect_concrete(a))
            goto bot;
        // A dispatch tuple is a concrete leaf type, so its intersection with any other
        // type is just itself (when it is a subtype) or empty. The subtype checks above
        // having failed, the intersection must be empty.
        if (jl_is_dispatch_tupletype(a) || jl_is_dispatch_tupletype(b))
            goto bot;
        jl_stenv_t e;
        init_stenv(&e, NULL, 0);
        e.intersection = 1;
        e.closed_inputs = -1;
        e.inputs[0] = a;
        e.inputs[1] = b;
        e.envout = env;
        if (szb)
            memset(env, 0, szb*sizeof(void*));
        e.envsz = szb;
        *ans = intersect_all(a, b, &e, 0);
        free_stenv(&e);
        if (*ans == jl_bottom_type) goto bot;
        // TODO: code dealing with method signatures is not able to handle unions, so if
        // `a` and `b` are both tuples, we need to be careful and may not return a union,
        // even if `intersect` produced one
        if (jl_is_tuple_type(jl_unwrap_unionall(a)) && jl_is_tuple_type(jl_unwrap_unionall(b)) &&
            !jl_is_datatype(jl_unwrap_unionall(*ans))) {
            jl_value_t *single = single_signature(*ans);
            if (single != NULL)
                *ans = single;
            if (!jl_is_datatype(jl_unwrap_unionall(*ans))) {
                // Bail: caller can't handle a non-datatype here. The env computed
                // by `intersect` is meaningless after this assignment, but the
                // subtype call below recovers a usable env via the `x == y` fast
                // path in `jl_subtype_env` (typevars from `b`).
                *ans = b;
            }
        }
        sz = szb;
        // TODO: compute better `env` directly during intersection.
        // for now, we attempt to compute env by using subtype on the intersection result
        if (szb > 0 && !jl_types_equal(b, (jl_value_t*)jl_type_type)) {
            if (!jl_subtype_env(*ans, b, env, szb)) {
                sz = 0;
            }
        }
    }
    if (sz > 0 && szb > 0) {
        for (i = 0; i < sz; i++) {
            if (!env[i]) {
                sz = 0;
                break;
            }
        }
    }
    if (sz == 0 && szb > 0) {
        jl_unionall_t *ub = (jl_unionall_t*)b;
        while (jl_is_unionall(ub)) {
            int constrained = constrains_param_static(ub->var, ub->body, 1);
            env[i++] = wrap_tvar_env((jl_value_t*)ub->var, constrained);
            ub = (jl_unionall_t*)ub->body;
        }
        sz = szb;
    }
    if (penv) {
        jl_svec_t *e = jl_alloc_svec(sz);
        for (i = 0; i < sz; i++) {
            assert(env[i]);
            jl_svecset(e, i, env[i]);
        }
        *penv = e;
    }
 bot:
    JL_GC_POP();
    return *ans;
}

jl_value_t *jl_type_intersection_env(jl_value_t *a, jl_value_t *b, jl_svec_t **penv)
{
    return jl_type_intersection_env_s(a, b, penv, NULL);
}

JL_DLLEXPORT jl_value_t *jl_type_intersection(jl_value_t *a, jl_value_t *b)
{
    return jl_type_intersection_env(a, b, NULL);
}

JL_DLLEXPORT jl_svec_t *jl_type_intersection_with_env(jl_value_t *a, jl_value_t *b) JL_CANSAFEPOINT
{
    jl_svec_t *env = jl_emptysvec;
    jl_value_t *ti = NULL;
    JL_GC_PUSH2(&env, &ti);
    ti = jl_type_intersection_env(a, b, &env);
    jl_svec_t *pair = jl_svec2(ti, env);
    JL_GC_POP();
    return pair;
}

int jl_subtype_matching(jl_value_t *a, jl_value_t *b, jl_svec_t **penv)
{
    int szb = penv ? jl_subtype_env_size(b) : 0;
    if (szb == 0)
        return jl_subtype_env(a, b, NULL, szb);

    jl_value_t **env;
    JL_GC_PUSHARGS(env, szb);
    int sub = jl_subtype_env(a, b, env, szb);
    if (sub) {
        // copy env to svec for return
        int i = 0;
        jl_svec_t *e = jl_alloc_svec(szb);
        for (i = 0; i < szb; i++) {
            assert(env[i]);
            jl_svecset(e, i, env[i]);
        }
        *penv = e;
    }
    JL_GC_POP();
    return sub;
}

// type utils
static void check_diagonal(jl_value_t *t, jl_varbinding_t *troot, jl_param_pos_t param)
{
    if (jl_is_uniontype(t)) {
        int i, len = 0;
        jl_varbinding_t *v;
        for (v = troot; v != NULL; v = v->prev)
            len++;
        // 3 bytes per var: [occurs_inv, occurs_cov, cov_diag].
        int8_t *occurs = (int8_t *)alloca(len * 3);
        for (v = troot, i = 0; v != NULL; v = v->prev, i++) {
            occurs[i*3]   = v->occurs_inv;
            occurs[i*3+1] = v->occurs_cov;
            occurs[i*3+2] = v->cov_diag;
        }
        jl_value_t *a = ((jl_uniontype_t *)t)->a;
        check_diagonal(a, troot, param);
        for (v = troot, i = 0; v != NULL; v = v->prev, i++) {
            int8_t a_inv = v->occurs_inv;
            int8_t a_cov = v->occurs_cov;
            int8_t a_diag = v->cov_diag;
            v->occurs_inv = occurs[i*3];
            v->occurs_cov = occurs[i*3+1];
            v->cov_diag   = occurs[i*3+2];
            occurs[i*3]   = a_inv;
            occurs[i*3+1] = a_cov;
            occurs[i*3+2] = a_diag;
        }
        jl_value_t *b = ((jl_uniontype_t *)t)->b;
        check_diagonal(b, troot, param);
        for (v = troot, i = 0; v != NULL; v = v->prev, i++) {
            if (v->occurs_inv < occurs[i*3])
                v->occurs_inv = occurs[i*3];
            if (v->occurs_cov < occurs[i*3+1])
                v->occurs_cov = occurs[i*3+1];
            if (v->cov_diag  < occurs[i*3+2])
                v->cov_diag  = occurs[i*3+2];
        }
    }
    else if (jl_is_unionall(t)) {
        assert(troot != NULL);
        jl_varbinding_t *v1 = troot, *v2 = troot->prev;
        while (v2 != NULL) {
            if (v2->var == ((jl_unionall_t *)t)->var) {
                v1->prev = v2->prev;
                break;
            }
            v1 = v2;
            v2 = v2->prev;
        }
        jl_value_t *body = ((jl_unionall_t *)t)->body;
        check_diagonal(body, troot, param);
        v1->prev = v2;
    }
    else if (jl_is_some_Type(t)) {
        jl_value_t *T = jl_some_Type_T(t);
        check_diagonal(T, troot, PARAM_INVARIANT);
    }
    else if (jl_is_datatype(t)) {
        jl_param_pos_t nparam = jl_is_tuple_type(t) ? PARAM_COVARIANT : PARAM_INVARIANT;
        if (nparam < param) nparam = param;
        for (size_t i = 0; i < jl_nparams(t); i++) {
            jl_value_t *p = jl_tparam(t, i);
            check_diagonal(p, troot, nparam);
        }
    }
    else if (jl_is_vararg(t)) {
        jl_value_t *T = jl_unwrap_vararg(t);
        jl_value_t *N = jl_unwrap_vararg_num(t);
        int n = (N && jl_is_long(N)) ? jl_unbox_long(N) : 2;
        if (T && n > 0) check_diagonal(T, troot, param);
        if (T && n > 1) check_diagonal(T, troot, param);
        if (N)          check_diagonal(N, troot, PARAM_INVARIANT);
    }
    else if (jl_is_typevar(t)) {
        jl_varbinding_t *v = troot;
        for (; v != NULL; v = v->prev) {
            if (v->var == (jl_tvar_t *)t) {
                if (param == PARAM_COVARIANT && v->occurs_cov < 2) v->occurs_cov++;
                if (param == PARAM_INVARIANT && v->occurs_inv < 2) v->occurs_inv++;
                break;
            }
        }
        if (v == NULL && jl_has_free_typevars(((jl_tvar_t*)t)->ub)) {
            int len = 0;
            for (v = troot; v != NULL; v = v->prev)
                len++;
            int8_t *saved = (int8_t*)alloca(len);
            push_consistency_scope(troot, saved);
            check_diagonal(((jl_tvar_t*)t)->ub, troot, PARAM_NONE);
            pop_consistency_scope(troot, saved, len);
        }
    }
}

static jl_value_t *insert_nondiagonal(jl_value_t *type, jl_varbinding_t *troot, int widen2ub) JL_CANSAFEPOINT
{
    if (jl_is_typevar(type)) {
        int concretekind = widen2ub > 1 ? 0 : 1;
        jl_varbinding_t *v = troot;
        for (; v != NULL; v = v->prev) {
            if (v->occurs_inv == 0 &&
                cov_count(v) > concretekind &&
                v->var == (jl_tvar_t *)type)
                break;
        }
        if (v != NULL) {
            if (widen2ub) {
                jl_value_t *ub = ((jl_tvar_t *)type)->ub;
                type = insert_nondiagonal(ub, troot, 2);
            }
            else {
                // we must replace each covariant occurrence of newvar with a different newvar2<:newvar (diagonal rule)
                if (v->innervars == NULL)
                    v->innervars = jl_alloc_array_1d(jl_array_any_type, 0);
                jl_value_t *newvar = NULL, *lb = v->var->lb, *ub = (jl_value_t *)v->var;
                jl_array_t *innervars = v->innervars;
                JL_GC_PUSH4(&newvar, &lb, &ub, &innervars);
                newvar = (jl_value_t *)jl_new_typevar(v->var->name, lb, ub);
                jl_array_ptr_1d_push(innervars, newvar);
                JL_GC_POP();
                type = newvar;
            }
        }
    }
    else if (jl_is_unionall(type)) {
        jl_value_t *body = ((jl_unionall_t*)type)->body;
        jl_tvar_t *var = ((jl_unionall_t*)type)->var;
        jl_varbinding_t *v = troot;
        for (; v != NULL; v = v->prev) {
            if (v->var == var)
                break;
        }
        if (v) v->var = NULL; // Temporarily remove `type->var` from binding list.
        jl_value_t *newbody = insert_nondiagonal(body, troot, widen2ub);
        if (v) v->var = var; // And restore it after inner insertation.
        jl_value_t *newvar = NULL;
        JL_GC_PUSH3(&newbody, &newvar, &type);
        if (body == newbody || jl_has_typevar(newbody, var)) {
            if (body != newbody)
                type = jl_new_unionall(var, newbody);
            // n.b. we do not widen lb, since that would be the wrong direction
            jl_value_t *ub = var->ub;
            newvar = insert_nondiagonal(ub, troot, widen2ub);
            if (newvar != ub) {
                jl_value_t *lb = var->lb;
                newvar = (jl_value_t*)jl_new_typevar(var->name, lb, newvar);
                newbody = jl_apply_type1(type, newvar);
                type = jl_type_unionall((jl_tvar_t*)newvar, newbody);
            }
        }
        JL_GC_POP();
    }
    else if (jl_is_uniontype(type)) {
        jl_value_t *a = ((jl_uniontype_t*)type)->a;
        jl_value_t *b = ((jl_uniontype_t*)type)->b;
        jl_value_t *newa = NULL;
        jl_value_t *newb = NULL;
        JL_GC_PUSH2(&newa, &newb);
        newa = insert_nondiagonal(a, troot, widen2ub);
        newb = insert_nondiagonal(b, troot, widen2ub);
        if (newa != a || newb != b)
            type = simple_union(newa, newb);
        JL_GC_POP();
    }
    else if (jl_is_vararg(type)) {
        // As for Vararg we'd better widen its var to ub as otherwise they are still diagonal
        jl_value_t *t = jl_unwrap_vararg(type);
        jl_value_t *n = jl_unwrap_vararg_num(type);
        if (widen2ub == 0)
            widen2ub = !(n && jl_is_long(n)) || jl_unbox_long(n) > 1;
        jl_value_t *newt = insert_nondiagonal(t, troot, widen2ub);
        if (t != newt) {
            JL_GC_PUSH1(&newt);
            type = (jl_value_t *)jl_wrap_vararg(newt, n, 0, 0);
            JL_GC_POP();
        }
    }
    else if (jl_is_typeeq(type)) {
        jl_value_t *T = jl_typeeq_T(type);
        jl_value_t *newT = insert_nondiagonal(T, troot, 1);
        if (T != newT) {
            JL_GC_PUSH1(&newT);
            type = (jl_value_t*)jl_wrap_Type(newT);
            JL_GC_POP();
        }
    }
    else if (jl_is_typeegal(type)) {
        // a no-op for closed `T`; kept parallel to the `TypeEq` case
        jl_value_t *T = jl_typeegal_T(type);
        jl_value_t *newT = insert_nondiagonal(T, troot, 1);
        if (T != newT) {
            JL_GC_PUSH1(&newT);
            type = jl_wrap_TypeEgal(newT);
            JL_GC_POP();
        }
    }
    else if (jl_is_datatype(type)) {
        if (jl_is_tuple_type(type)) {
            jl_svec_t *newparams = NULL;
            jl_value_t *newelt = NULL;
            JL_GC_PUSH2(&newparams, &newelt);
            for (size_t i = 0; i < jl_nparams(type); i++) {
                jl_value_t *elt = jl_tparam(type, i);
                newelt = insert_nondiagonal(elt, troot, widen2ub);
                if (elt != newelt) {
                    if (!newparams)
                        newparams = jl_svec_copy(((jl_datatype_t*)type)->parameters);
                    jl_svecset(newparams, i, newelt);
                }
            }
            if (newparams)
                type = (jl_value_t*)jl_apply_tuple_type(newparams, 1);
            JL_GC_POP();
        }
    }
    return type;
}

static jl_value_t *_widen_diagonal(jl_value_t *t, jl_varbinding_t *troot) JL_CANSAFEPOINT {
    check_diagonal(t, troot, PARAM_NONE);
    int any_concrete = 0;
    for (jl_varbinding_t *v = troot; v != NULL; v = v->prev)
        any_concrete |= cov_count(v) > 1 && v->occurs_inv == 0;
    if (!any_concrete)
        return t; // no diagonal
    return insert_nondiagonal(t, troot, 0);
}

static jl_value_t *widen_diagonal(jl_value_t *t, jl_unionall_t *u, jl_varbinding_t *troot) JL_CANSAFEPOINT
{
    jl_varbinding_t vb;
    memset(&vb, 0, sizeof(vb));
    vb.var = u->var;
    vb.existential = 1;
    vb.prev = troot;
    jl_value_t *nt = NULL;
    JL_GC_PUSH2(&vb.innervars, &nt);
    if (jl_is_unionall(u->body))
        nt = widen_diagonal(t, (jl_unionall_t *)u->body, &vb);
    else
        nt = _widen_diagonal(t, &vb);
    if (vb.innervars != NULL) {
        for (size_t i = 0; i < jl_array_nrows(vb.innervars); i++) {
            jl_tvar_t *var = (jl_tvar_t*)jl_array_ptr_ref(vb.innervars, i);
            nt = jl_type_unionall(var, nt);
        }
    }
    JL_GC_POP();
    return nt;
}

JL_DLLEXPORT jl_value_t *jl_widen_diagonal(jl_value_t *t, jl_unionall_t *ua) JL_CANSAFEPOINT
{
    return widen_diagonal(t, ua, NULL);
}

// specificity comparison
static int count_missing_wrap(jl_value_t *x, jl_typeenv_t *env)
{
    if (!jl_has_free_typevars(x))
        return 0;
    jl_typeenv_t *wrapped = NULL;
    int count = 0;
    for (jl_typeenv_t *env2 = env; env2 != NULL; env2 = env2->prev) {
        int need_wrap = 0;
        for (jl_typeenv_t *env3 = wrapped; env3 != NULL && need_wrap == 0; env3 = env3->prev) {
            if (env3->var == env2->var)
                need_wrap = -1;
            else if (jl_has_typevar(env3->var->lb, env2->var) || jl_has_typevar(env3->var->ub, env2->var))
                need_wrap = 1;
        }
        need_wrap = need_wrap == 0 ? jl_has_typevar(x, env2->var) :
                    need_wrap == -1 ? 0 : 1;
        if (need_wrap) {
            count++;
            jl_typeenv_t *newenv = (jl_typeenv_t*)alloca(sizeof(jl_typeenv_t));
            newenv->var = env2->var;
            newenv->val = NULL;
            newenv->prev = wrapped;
            wrapped = newenv;
        }
    }
    return count;
}

static int obvious_subtype_msp(jl_value_t *x, jl_value_t *y, jl_value_t *y0, int *subtype, int wrapx, int wrapy) JL_CANSAFEPOINT
{
    if (wrapx != 0 || wrapy != 0) {
        int wrap_count = wrapx - wrapy;
        while (wrap_count > 0 && jl_is_unionall(y))
        {
            y = ((jl_unionall_t*)y)->body;
            wrap_count--;
        }
        while (wrap_count < 0 && jl_is_unionall(x))
        {
            x = ((jl_unionall_t*)x)->body;
            wrap_count++;
        }
        if (wrap_count > 0) {
            if (obvious_subtype(jl_unwrap_unionall(x), y, y0, subtype) && !*subtype)
                return 1;
            return 0;
        }
    }
    return obvious_subtype(x, y, y0, subtype);
}

static int eq_msp(jl_value_t *a, jl_value_t *b, jl_value_t *a0, jl_value_t *b0, jl_typeenv_t *env) JL_CANSAFEPOINT
{
    if (!(jl_is_type(a) || jl_is_typevar(a)) ||
        !(jl_is_type(b) || jl_is_typevar(b)))
        return jl_egal(a, b);
    if (a == b) // assume the TypeVar env is the same??
        return 1;
    if (jl_typeof(a) == jl_typeof(b) && jl_types_struct_equiv(a, b))
        return 1;
    if (obviously_unequal(a, b))
        return 0;
    // the following is an interleaved version of:
    //   return jl_type_equal(a, b)
    // where we try to do the fast checks before the expensive ones
    if (jl_is_datatype(a) && !jl_is_concrete_type(b)) {
        // if one type looks simpler, check it on the right
        // first in order to reject more quickly.
        jl_value_t *temp = a;
        a = b;
        b = temp;
    }
    int wrapa = count_missing_wrap(a, env);
    int wrapb = count_missing_wrap(b, env);
    // first check if a <: b has an obvious answer
    int subtype_ab = 2;
    if (b == (jl_value_t*)jl_any_type || a == jl_bottom_type) {
        subtype_ab = 1;
    }
    else if (obvious_subtype_msp(a, b, b0, &subtype_ab, wrapa, wrapb)) {
#ifdef NDEBUG
        if (subtype_ab == 0)
            return 0;
#endif
    }
    else {
        subtype_ab = 3;
    }
    // next check if b <: a has an obvious answer
    int subtype_ba = 2;
    if (a == (jl_value_t*)jl_any_type || b == jl_bottom_type) {
        subtype_ba = 1;
    }
    else if (obvious_subtype_msp(b, a, a0, &subtype_ba, wrapb, wrapa)) {
#ifdef NDEBUG
        if (subtype_ba == 0)
            return 0;
#endif
    }
    else {
        subtype_ba = 3;
    }
    // finally, do full subtyping for any inconclusive test
    JL_GC_PUSH2(&a, &b);
    jl_typeenv_t *env2 = env;
    while (env2 != NULL) {
        a = jl_type_unionall(env2->var, a);
        b = jl_type_unionall(env2->var, b);
        env2 = env2->prev;
    }
    // with assertions, every obvious answer is still checked, but a test whose answer
    // is not needed is skipped: a lazy supertype in progress may leave it unanswerable
    jl_stenv_t e;
#ifdef NDEBUG
    if (subtype_ab != 1)
#else
    if (subtype_ab != 3 || subtype_ba != 0)
#endif
    {
        init_stenv(&e, NULL, 0);
        int subtype = forall_exists_subtype(a, b, &e, PARAM_NONE);
        assert(subtype_ab == 3 || subtype_ab == subtype || jl_has_free_typevars(a) || jl_has_free_typevars(b));
#ifndef NDEBUG
        if (subtype_ab != 0 && subtype_ab != 1) // ensures that running in a debugger doesn't change the result
#endif
        subtype_ab = subtype;
#ifdef NDEBUG
        if (subtype_ab == 0) {
            JL_GC_POP();
            return 0;
        }
#endif
    }
#ifdef NDEBUG
    if (subtype_ba != 1)
#else
    if (subtype_ba != 3 || subtype_ab != 0)
#endif
    {
        init_stenv(&e, NULL, 0);
        int subtype = forall_exists_subtype(b, a, &e, PARAM_NONE);
        assert(subtype_ba == 3 || subtype_ba == subtype || jl_has_free_typevars(a) || jl_has_free_typevars(b));
#ifndef NDEBUG
        if (subtype_ba != 0 && subtype_ba != 1) // ensures that running in a debugger doesn't change the result
#endif
        subtype_ba = subtype;
    }
    JL_GC_POP();
    // all tests successful
    return subtype_ab && subtype_ba;
}

static int sub_msp(jl_value_t *x, jl_value_t *y, jl_value_t *y0, jl_typeenv_t *env) JL_CANSAFEPOINT
{
    jl_stenv_t e;
    if (y == (jl_value_t*)jl_any_type || x == jl_bottom_type)
        return 1;
    if (x == y ||
        (jl_typeof(x) == jl_typeof(y) &&
         (jl_is_unionall(y) || jl_is_uniontype(y)) &&
         jl_types_struct_equiv(x, y))) {
        return 1;
    }
    int obvious_sub = 2;
    int wrapx = count_missing_wrap(x, env);
    int wrapy = count_missing_wrap(y, env);
    if (obvious_subtype_msp(x, y, y0, &obvious_sub, wrapx, wrapy)) {
#ifdef NDEBUG
        return obvious_sub;
#endif
    }
    else {
        obvious_sub = 3;
    }
    JL_GC_PUSH2(&x, &y);
    while (env != NULL) {
        if (jl_is_type(x) || jl_is_typevar(x))
            x = jl_type_unionall(env->var, x);
        if (jl_is_type(y) || jl_is_typevar(y))
            y = jl_type_unionall(env->var, y);
        env = env->prev;
    }
    init_stenv(&e, NULL, 0);
    e.closed_inputs = -1;
    e.inputs[0] = x;
    e.inputs[1] = y;
    int subtype = forall_exists_subtype(x, y, &e, PARAM_NONE);
    assert(obvious_sub == 3 || obvious_sub == subtype || jl_has_free_typevars(x) || jl_has_free_typevars(y));
#ifndef NDEBUG
    if (obvious_sub == 0 || obvious_sub == 1)
        subtype = obvious_sub; // this ensures that running in a debugger doesn't change the result
#endif
    JL_GC_POP();
    return subtype;
}

static int type_morespecific_(jl_value_t *a, jl_value_t *b, jl_value_t *a0, jl_value_t *b0, int invariant, jl_typeenv_t *env) JL_CANSAFEPOINT;

static int num_occurs(jl_tvar_t *v, jl_typeenv_t *env);

static jl_value_t *nth_tuple_elt(jl_datatype_t *t JL_PROPAGATES_ROOT, size_t i) JL_NOTSAFEPOINT
{
    size_t len = jl_nparams(t);
    if (len == 0)
        return NULL;
    if (i < len-1)
        return jl_tparam(t, i);
    jl_value_t *last = jl_unwrap_unionall(jl_tparam(t, len-1));
    if (jl_is_vararg(last)) {
        jl_value_t *n = jl_unwrap_vararg_num(last);
        if (n && jl_is_long(n) && i >= len-1+jl_unbox_long(n))
            return NULL;
        return jl_unwrap_vararg(last);
    }
    if (i == len-1)
        return jl_tparam(t, i);
    return NULL;
}

static int tuple_morespecific(jl_datatype_t *cdt, jl_datatype_t *pdt, jl_value_t *c0, jl_value_t *p0, int invariant, jl_typeenv_t *env) JL_CANSAFEPOINT
{
    size_t plen = jl_nparams(pdt);
    if (plen == 0) return 0;
    size_t clen = jl_nparams(cdt);
    if (clen == 0) return 1;
    int i = 0;
    jl_value_t *clast = jl_tparam(cdt,clen-1);
    jl_vararg_kind_t ckind = jl_vararg_kind(clast);
    int cva = ckind > JL_VARARG_INT;
    int pva = jl_vararg_kind(jl_tparam(pdt,plen-1)) > JL_VARARG_INT;
    int cdiag = 0, pdiag = 0;
    int some_morespecific = 0;
    while (1) {
        if (cva && pva && i >= clen && i >= plen)
            break;

        jl_value_t *ce = nth_tuple_elt(cdt, i);
        jl_value_t *pe = nth_tuple_elt(pdt, i);

        if (ce == NULL) {
            if (pe == NULL) break;
            return 1;
        }
        if (pe == NULL) {
            if (!cva && !some_morespecific)
                return 0;
            break;
        }

        if (type_morespecific_(pe, ce, p0, c0, invariant, env)) {
            assert(!type_morespecific_(ce, pe, c0, p0, invariant, env));
            return 0;
        }

        if (!cdiag && jl_is_typevar(ce) && num_occurs((jl_tvar_t*)ce,env) > 1)
            cdiag = 1;
        if (!pdiag && jl_is_typevar(pe) && num_occurs((jl_tvar_t*)pe,env) > 1)
            pdiag = 1;

        // in Tuple{a,b...} and Tuple{c,d...} allow b and d to be disjoint
        if (cva && pva && i >= clen-1 && i >= plen-1 && (some_morespecific || (cdiag && !pdiag)))
            return 1;

        int cms = type_morespecific_(ce, pe, c0, p0, invariant, env);

        if (!cms && !sub_msp(ce, pe, p0, env)) {
            /*
              A bound vararg tuple can be more specific despite disjoint elements in order to
              preserve transitivity. For example in
              A = Tuple{Array{T,N}, Vararg{Int,N}} where {T,N}
              B = Tuple{Array, Int}
              C = Tuple{AbstractArray, Int, Array}
              we need A < B < C and A < C.
            */
            return some_morespecific && cva && ckind == JL_VARARG_BOUND && num_occurs((jl_tvar_t*)jl_unwrap_vararg_num(clast), env) > 1;
        }

        // Tuple{..., T} not more specific than Tuple{..., Vararg{S}} if S is diagonal
        if (!cms && i == clen-1 && clen == plen && !cva && pva && eq_msp(ce, pe, c0, p0, env) &&
            jl_is_typevar(ce) && jl_is_typevar(pe) && !cdiag && pdiag)
            return 0;

        if (cms) some_morespecific = 1;
        i++;
    }
    if (cva && pva && clen > plen && (!pdiag || cdiag))
        return 1;
    if (cva && !pva && !some_morespecific)
        return 0;
    return some_morespecific || (cdiag && !pdiag);
}

static size_t tuple_full_length(jl_value_t *t)
{
    size_t n = jl_nparams(t);
    if (n == 0) return 0;
    jl_value_t *last = jl_unwrap_unionall(jl_tparam(t,n-1));
    if (jl_is_vararg(last)) {
        jl_value_t *N = jl_unwrap_vararg_num(last);
        if (jl_is_long(N))
            n += jl_unbox_long(N)-1;
    }
    return n;
}

// Called when a is a bound-vararg and b is not a vararg. Sets the vararg length
// in a to match b, as long as this makes some earlier argument more specific.
static int args_morespecific_fix1(jl_value_t *a, jl_value_t *b, jl_value_t *a0, jl_value_t *b0, int swap, jl_typeenv_t *env) JL_CANSAFEPOINT
{
    size_t n = jl_nparams(a);
    int taillen = tuple_full_length(b)-n+1;
    if (taillen <= 0)
        return -1;
    assert(jl_is_va_tuple((jl_datatype_t*)a));
    jl_datatype_t *new_a = NULL;
    jl_value_t *e[2] = { jl_unwrap_vararg_num(jl_unwrap_unionall(jl_tparam(a, n-1))), jl_box_long(taillen) };
    JL_GC_PUSH2(&new_a, &e[1]);
    new_a = (jl_datatype_t*)jl_instantiate_type_with((jl_value_t*)a, e, 1);
    int changed = 0;
    for (size_t i = 0; i < n-1; i++) {
        if (jl_tparam(a, i) != jl_tparam(new_a, i)) {
            changed = 1;
            break;
        }
    }
    int ret = -1;
    if (changed) {
        if (eq_msp(b, (jl_value_t*)new_a, b0, a0, env))
            ret = swap;
        else if (swap)
            ret = type_morespecific_(b, (jl_value_t*)new_a, b0, a0, 0, env);
        else
            ret = type_morespecific_((jl_value_t*)new_a, b, a0, b0, 0, env);
    }
    JL_GC_POP();
    return ret;
}

static int count_occurs(jl_value_t *t, jl_tvar_t *v) JL_NOTSAFEPOINT
{
    if (t == (jl_value_t*)v)
        return 1;
    if (jl_is_uniontype(t)) {
        int a = count_occurs(((jl_uniontype_t*)t)->a, v);
        int b = count_occurs(((jl_uniontype_t*)t)->b, v);
        return a > b ? a : b;
    }
    if (jl_is_unionall(t)) {
        if (((jl_unionall_t*)t)->var == v)
            return 0;
        return count_occurs(((jl_unionall_t*)t)->body, v);
    }
    if (jl_is_vararg(t)) {
        jl_vararg_t *vm = (jl_vararg_t*)t;
        if (vm->T) {
            return count_occurs(vm->T, v) + (vm->N ? count_occurs(vm->N, v) : 0);
        }
    }
    if (jl_is_some_Type(t))
        return count_occurs(jl_some_Type_T(t), v);
    if (jl_is_datatype(t)) {
        int i, c=0;
        for(i=0; i < jl_nparams(t); i++)
            c += count_occurs(jl_tparam(t,i), v);
        return c;
    }
    return 0;
}

static int num_occurs(jl_tvar_t *v, jl_typeenv_t *env)
{
    while (env != NULL) {
        if (env->var == v)
            return (int)(ssize_t)env->val;
        env = env->prev;
    }
    return 0;
}

// Return true if `t == Type{Union{}}`, so that `morespecific` ranks `t` above any other
// parameter. This must accept every `t` that subtyping proves `<: Type{Union{}}`, since the
// typemap's `Union{}` pruning relies on that ranking. The rule is sound because `Union{}`
// cannot appear covariantly in a tuple, so such a parameter admits exactly the `Union{}` calls.
int jl_is_typeofbottom_param(jl_value_t *t) JL_NOTSAFEPOINT
{
    if (t == NULL)
        return 0;
    while (1) {
        t = jl_unwrap_unionall(t);
        if (jl_is_typevar(t)) {
            t = ((jl_tvar_t*)t)->ub;
        }
        else if (jl_is_uniontype(t)) {
            if (!jl_is_typeofbottom_param(((jl_uniontype_t*)t)->a))
                return 0;
            t = ((jl_uniontype_t*)t)->b;
        }
        else {
            return is_typeofbottom_typealias(t);
        }
    }
}

static int tuple_cmp_typeofbottom(jl_datatype_t *a, jl_datatype_t *b)
{
    size_t i, la = jl_nparams(a), lb = jl_nparams(b);
    for (i = 0; i < la || i < lb; i++) {
        jl_value_t *pa = i < la ? jl_tparam(a, i) : NULL;
        jl_value_t *pb = i < lb ? jl_tparam(b, i) : NULL;
        assert(jl_typeofbottom_type); // for clang-sa
        int xa = jl_is_typeofbottom_param(pa);
        int xb = jl_is_typeofbottom_param(pb);
        if (xa != xb)
            return xa - xb;
    }
    return 0;
}


#define HANDLE_UNIONALL_A                                               \
    jl_unionall_t *ua = (jl_unionall_t*)a;                              \
    jl_typeenv_t newenv = { ua->var, 0x0, env };                        \
    newenv.val = (jl_value_t*)(intptr_t)count_occurs(ua->body, ua->var); \
    return type_morespecific_(ua->body, b, a0, b0, invariant, &newenv)

#define HANDLE_UNIONALL_B                                               \
    jl_unionall_t *ub = (jl_unionall_t*)b;                              \
    jl_typeenv_t newenv = { ub->var, 0x0, env };                        \
    newenv.val = (jl_value_t*)(intptr_t)count_occurs(ub->body, ub->var); \
    return type_morespecific_(a, ub->body, a0, b0, invariant, &newenv)

static int type_morespecific_(jl_value_t *a, jl_value_t *b, jl_value_t *a0, jl_value_t *b0, int invariant, jl_typeenv_t *env)
{
    if (a == b)
        return 0;

    if (jl_is_tuple_type(a) && jl_is_tuple_type(b)) {
        // compare whether a and b have Type{Union{}} included,
        // which makes them instantly the most specific, regardless of all else,
        // for whichever is left most (the left-to-right behavior here ensures
        // we do not need to keep track of conflicts with multiple methods).
        int msp = tuple_cmp_typeofbottom((jl_datatype_t*)a, (jl_datatype_t*)b);
        if (msp)
            return msp > 0;
        // When one is JL_VARARG_BOUND and the other has fixed length,
        // allow the argument length to fix the tvar
        jl_vararg_kind_t akind = jl_va_tuple_kind((jl_datatype_t*)a);
        jl_vararg_kind_t bkind = jl_va_tuple_kind((jl_datatype_t*)b);
        int ans = -1;
        if (akind == JL_VARARG_BOUND && bkind < JL_VARARG_BOUND) {
            ans = args_morespecific_fix1(a, b, a0, b0, 0, env);
            if (ans == 1) return 1;
        }
        if (bkind == JL_VARARG_BOUND && akind < JL_VARARG_BOUND) {
            ans = args_morespecific_fix1(b, a, b0, a0, 1, env);
            if (ans == 0) return 0;
        }
        return tuple_morespecific((jl_datatype_t*)a, (jl_datatype_t*)b, a0, b0, invariant, env);
    }

    if (!invariant) {
        if ((jl_datatype_t*)a == jl_any_type) return 0;
        if ((jl_datatype_t*)b == jl_any_type && !jl_is_typevar(a)) return 1;
    }

    if (jl_is_uniontype(a)) {
        if (jl_is_unionall(b)) {
            HANDLE_UNIONALL_B;
        }
        // Union a is more specific than b if some element of a is more specific than b, but
        // not vice-versa.
        if (sub_msp(b, a, a0, env))
            return 0;
        jl_uniontype_t *u = (jl_uniontype_t*)a;
        if (type_morespecific_(u->a, b, a0, b0, invariant, env) || type_morespecific_(u->b, b, a0, b0, invariant, env)) {
            if (jl_is_uniontype(b)) {
                jl_uniontype_t *v = (jl_uniontype_t*)b;
                if (type_morespecific_(v->a, a, b0, a0, invariant, env) || type_morespecific_(v->b, a, b0, a0, invariant, env))
                    return 0;
            }
            return 1;
        }
        return 0;
    }

    if (jl_is_some_Type(a) && !invariant) {
        if (b == (jl_value_t*)jl_typeofbottom_type)
            return 0;
        jl_value_t *tp0a = jl_some_Type_T(a);
        if (jl_is_typevar(tp0a)) {
            jl_value_t *ub = ((jl_tvar_t*)tp0a)->ub;
            if (jl_is_kind(b) && !sub_msp((jl_value_t*)jl_any_type, ub, b0, env))
                return 1;
        }
        else if (tp0a == jl_bottom_type) {
            if (sub_msp(b, (jl_value_t*)jl_type_type, (jl_value_t*)jl_type_type, env))
                return 1;
        }
        else if (jl_is_kind(b)) {
            return 1;
        }
    }

    if (jl_is_uniontype(b)) {
        if (jl_is_unionall(a)) {
            HANDLE_UNIONALL_A;
        }
        jl_uniontype_t *u = (jl_uniontype_t*)b;
        if (type_morespecific_(a, u->a, a0, b0, invariant, env) || type_morespecific_(a, u->b, a0, b0, invariant, env))
            return !type_morespecific_(b, a, b0, a0, invariant, env);
        return 0;
    }

    if (jl_is_some_Type(a) && jl_is_some_Type(b)) {
        jl_value_t *apara = jl_some_Type_T(a);
        jl_value_t *bpara = jl_some_Type_T(b);
        int afree = jl_has_free_typevars(apara);
        int bfree = jl_has_free_typevars(bpara);
        if (!afree && !bfree && !jl_types_equal(apara, bpara))
            return 0;
        if (type_morespecific_(apara, bpara, a0, b0, 1, env) && (jl_is_typevar(apara) || !afree || bfree))
            return 1;
        if (type_morespecific_(bpara, apara, b0, a0, 1, env) && (jl_is_typevar(bpara) || !bfree || afree))
            return 0;
        if (eq_msp(apara, bpara, a0, b0, env))
            return !afree && bfree;
        return 0;
    }

    if (jl_is_kind(a) && jl_is_typeeq(b) && !invariant) {
        // a kind (e.g. `DataType`) is more specific than an unbounded `Type{T}`
        jl_value_t *tp0b = jl_typeeq_T(b);
        if (jl_is_typevar(tp0b) && sub_msp((jl_value_t*)jl_any_type, ((jl_tvar_t*)tp0b)->ub, b0, env))
            return 1;
    }

    if (jl_is_datatype(a) && jl_is_datatype(b)) {
        jl_datatype_t *tta = (jl_datatype_t*)a, *ttb = (jl_datatype_t*)b;
        // Type{Union{}} is more specific than other types, so TypeofBottom must be too
        if (tta == jl_typeofbottom_type && (is_kind_or_anytype(b) || jl_is_typeeq(b)))
            return 1;
        int super = 0;
        while (tta != jl_any_type) {
            if (tta->name == ttb->name) {
                if (super) {
                    if (!jl_is_typeeq(b)) return 1;
                    jl_value_t *tp0 = jl_typeeq_T(b);
                    if (jl_is_typevar(tp0)) {
                        if (sub_msp((jl_value_t*)jl_any_type, ((jl_tvar_t*)tp0)->ub, b0, env))
                            return 1;
                    }
                }
                assert(jl_nparams(tta) == jl_nparams(ttb));
                int ascore=0, bscore=0, ascore1=0, bscore1=0, adiag=0, bdiag=0;
                for(size_t i=0; i < jl_nparams(tta); i++) {
                    jl_value_t *apara = jl_tparam(tta,i);
                    jl_value_t *bpara = jl_tparam(ttb,i);
                    int afree = jl_has_free_typevars(apara);
                    int bfree = jl_has_free_typevars(bpara);
                    if (!afree && !bfree && !jl_types_equal(apara, bpara))
                        return 0;
                    if (type_morespecific_(apara, bpara, a0, b0, 1, env) && (jl_is_typevar(apara) || !afree || bfree))
                        ascore += 1;
                    else if (type_morespecific_(bpara, apara, b0, a0, 1, env) && (jl_is_typevar(bpara) || !bfree || afree))
                        bscore += 1;
                    else if (eq_msp(apara, bpara, a0, b0, env)) {
                        if (!afree && bfree)
                            ascore += 1;
                        else if (afree && !bfree)
                            bscore += 1;
                    }
                    if (jl_is_typevar(bpara) && !jl_is_typevar(apara) && !jl_is_type(apara))
                        ascore1 = 1;
                    else if (jl_is_typevar(apara) && !jl_is_typevar(bpara) && !jl_is_type(bpara))
                        bscore1 = 1;
                    if (!adiag && jl_is_typevar(apara)) {
                        for(int j=i+1; j < jl_nparams(tta); j++) {
                            if (jl_has_typevar(jl_tparam(tta,j), (jl_tvar_t*)apara)) {
                                adiag = 1; break;
                            }
                        }
                    }
                    if (!bdiag && jl_is_typevar(bpara)) {
                        for(int j=i+1; j < jl_nparams(ttb); j++) {
                            if (jl_has_typevar(jl_tparam(ttb,j), (jl_tvar_t*)bpara)) {
                                bdiag = 1; break;
                            }
                        }
                    }
                }
                if (ascore1 > bscore1)
                    return 1;
                if (bscore1 > ascore1 || bscore > ascore || bdiag > adiag)
                    return 0;
                return ascore > bscore || adiag > bdiag;
            }
            tta = jl_get_super(tta); super = 1;
            if (tta == NULL)
                return 0; // definition in progress
        }
        return 0;
    }

    if (jl_is_typevar(a)) {
        if (jl_is_typevar(b)) {
            return (( type_morespecific_((jl_value_t*)((jl_tvar_t*)a)->ub,
                                         (jl_value_t*)((jl_tvar_t*)b)->ub, a0, b0, 0, env) &&
                     !type_morespecific_((jl_value_t*)((jl_tvar_t*)a)->lb,
                                         (jl_value_t*)((jl_tvar_t*)b)->lb, a0, b0, 0, env)) ||
                    ( type_morespecific_((jl_value_t*)((jl_tvar_t*)b)->lb,
                                         (jl_value_t*)((jl_tvar_t*)a)->lb, b0, a0, 0, env) &&
                     !type_morespecific_((jl_value_t*)((jl_tvar_t*)b)->ub,
                                         (jl_value_t*)((jl_tvar_t*)a)->ub, b0, a0, 0, env)));
        }
        if (!jl_is_type(b))
            return 0;
        if (invariant) {
            if (((jl_tvar_t*)a)->ub == jl_bottom_type)
                return 1;
            if (!jl_has_free_typevars(b))
                return 0;
            if (eq_msp(((jl_tvar_t*)a)->ub, b, a0, b0, env))
                return num_occurs((jl_tvar_t*)a, env) >= 2;
        }
        else {
            // need `{T,T} where T` more specific than `{Any, Any}`
            if (b == (jl_value_t*)jl_any_type && ((jl_tvar_t*)a)->ub == (jl_value_t*)jl_any_type &&
                num_occurs((jl_tvar_t*)a, env) >= 2)
                return 1;
        }
        return type_morespecific_(((jl_tvar_t*)a)->ub, b, a0, b0, 0, env);
    }
    if (jl_is_typevar(b)) {
        if (!jl_is_type(a))
            return 1;
        if (invariant) {
            if (((jl_tvar_t*)b)->ub == jl_bottom_type)
                return 0;
            if (jl_has_free_typevars(a)) {
                if (type_morespecific_(a, ((jl_tvar_t*)b)->ub, a0, b0, 0, env))
                    return 1;
                if (eq_msp(a, ((jl_tvar_t*)b)->ub, a0, b0, env))
                    return num_occurs((jl_tvar_t*)b, env) < 2;
                return 0;
            }
            else {
                if (obviously_disjoint(a, ((jl_tvar_t*)b)->ub, 1))
                    return 0;
                if (type_morespecific_(((jl_tvar_t*)b)->ub, a, b0, a0, 0, env))
                    return 0;
                return 1;
            }
        }
        return type_morespecific_(a, ((jl_tvar_t*)b)->ub, a0, b0, 0, env);
    }

    if (jl_is_unionall(a)) {
        HANDLE_UNIONALL_A;
    }
    if (jl_is_unionall(b)) {
        HANDLE_UNIONALL_B;
    }

    return 0;
}

JL_DLLEXPORT int jl_type_morespecific(jl_value_t *a, jl_value_t *b)
{
    if (obviously_disjoint(a, b, 1))
        return 0;
    if (jl_has_free_typevars(a) || jl_has_free_typevars(b))
        return 0;
    if (jl_subtype(b, a))
        return 0;
    if (jl_subtype(a, b))
        return 1;
    return type_morespecific_(a, b, a, b, 0, NULL);
}

JL_DLLEXPORT int jl_type_morespecific_no_subtype(jl_value_t *a, jl_value_t *b)
{
    return type_morespecific_(a, b, a, b, 0, NULL);
}

// Equivalent to `jl_type_morespecific` of the signatures, except that more recent
// methods are more specific, iff the methods signatures are type-equal
JL_DLLEXPORT int jl_method_morespecific(jl_method_t *ma, jl_method_t *mb)
{
    jl_value_t *a = (jl_value_t*)ma->sig;
    jl_value_t *b = (jl_value_t*)mb->sig;
    if (obviously_disjoint(a, b, 1))
        return 0;
    if (jl_has_free_typevars(a) || jl_has_free_typevars(b))
        return 0;
    if (jl_subtype(b, a)) {
        if (jl_types_equal(a, b))
            return jl_atomic_load_relaxed(&ma->primary_world) > jl_atomic_load_relaxed(&mb->primary_world);
        return 0;
    }
    if (jl_subtype(a, b))
        return 1;
    return type_morespecific_(a, b, a, b, 0, NULL);
}

#ifdef __cplusplus
}
#endif
