"""Three-valued (strong Kleene) logic used by GROUND-ONTO V2.

Values: T (true), F (false), U (undetermined: the available evidence does not fix the value).
Information order (Fitting/Belnap knowledge order): U <=_k T and U <=_k F; T and F are incomparable (they are not confidence levels).
Connectives (strong Kleene), complete truth tables:

    NOT:  T->F, F->T, U->U
    AND:  T T->T  T F->F  T U->U  F T->F  F F->F  F U->F  U T->U  U F->F  U U->U
    OR :  T T->T  T F->T  T U->T  F T->T  F F->F  F U->U  U T->T  U F->U  U U->U

Key facts used in the proofs (MATHEMATICAL_PROOFS_V2.md, L1-L3):
 L1 (agreement with two-valued logic) on inputs without U, the connectives coincide with Boolean ones;
 L2 (k-monotonicity) refining any U input to T or F never changes a T/F output, it can only turn U into T or F;
 L3 (soundness) if the output is T (resp. F) then every completion of the U inputs makes the Boolean formula true (resp. false).
"""
T, F, U = "T", "F", "U"
VALUES = (T, F, U)
def k_leq(a, b):
    """information order: a <=_k b."""
    return a == b or a == U
def NOT(a): return {T: F, F: T, U: U}[a]
def AND2(a, b):
    if a == F or b == F: return F
    if a == T and b == T: return T
    return U
def OR2(a, b):
    if a == T or b == T: return T
    if a == F and b == F: return F
    return U
def AND(vals):
    out = T
    for v in vals: out = AND2(out, v)
    return out
def OR(vals):
    out = F
    for v in vals: out = OR2(out, v)
    return out
TRUTH_TABLE = {"NOT": {a: NOT(a) for a in VALUES}, "AND": {(a, b): AND2(a, b) for a in VALUES for b in VALUES},
               "OR": {(a, b): OR2(a, b) for a in VALUES for b in VALUES}}
