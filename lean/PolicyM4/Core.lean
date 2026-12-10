/-
# Core decision machinery for the M4 Lean backend

This module holds the *only* primitives that generated M4 check modules are
allowed to use:

* `Model` -- a finite model: a propositional part (one `Bool` per atomic
  proposition) and a numeric part (one `Int` per numeric slot).
* `enumBits` / `enumInt` / `models` -- exhaustive enumeration of the
  finite model space of one query.
* `anySat` / `firstSat` -- the decision procedures.

Nothing here is an axiom and nothing here is `sorry`: every answer the M4
Lean backend reports is a proposition that Lean's own kernel checks.
-/
namespace PolicyM4

/-- A finite model of one query: propositional atoms plus numeric slots. -/
structure Model where
  /-- One `Bool` per propositional atom, in slot order. -/
  bits : List Bool
  /-- One `Int` per numeric slot, in slot order. -/
  nums : List Int
deriving Repr

/-- A structurally recursive list lookup with definitional reduction. -/
def slot (fallback : α) : List α → Nat → α
  | [], _ => fallback
  | x :: _, 0 => x
  | _ :: xs, n + 1 => slot fallback xs n

/-- Read the propositional atom with the given slot index. -/
def Model.getB (m : Model) (i : Nat) : Bool := slot false m.bits i

/-- Read the numeric slot with the given slot index. -/
def Model.getN (m : Model) (i : Nat) : Int := slot 0 m.nums i

/-- All Boolean vectors of length `n`. -/
def enumBits : Nat → List (List Bool)
  | 0 => [[]]
  | n + 1 => (enumBits n).flatMap fun l => [false :: l, true :: l]

/-- `[lo, lo + n)`. -/
def enumRange : Nat → Nat → List Nat
  | _, 0 => []
  | lo, n + 1 => lo :: enumRange (lo + 1) n

/-- All integers in the closed interval `[lo, hi]`. -/
def enumInt (lo hi : Int) : List Int :=
  if lo > hi then []
  else (enumRange 0 (Int.toNat (hi - lo + 1))).map fun k => lo + Int.ofNat k

/-- All numeric vectors for the given per-slot bounds. -/
def enumNums : List (Int × Int) → List (List Int)
  | [] => [[]]
  | (lo, hi) :: rest => (enumInt lo hi).flatMap fun v => (enumNums rest).map fun ns => v :: ns

/-- The complete finite model space of a query. -/
def models (nb : Nat) (bounds : List (Int × Int)) : List Model :=
  let bitVecs := enumBits nb
  let numVecs := enumNums bounds
  bitVecs.flatMap fun b => numVecs.map fun n => ⟨b, n⟩

/-- Does any model in the list satisfy `φ`? -/
def anySat (φ : Model → Bool) : List Model → Bool
  | [] => false
  | m :: ms => if φ m then true else anySat φ ms

/-- The first model in the list that satisfies `φ`, if any. -/
def firstSat (φ : Model → Bool) : List Model → Option Model
  | [] => none
  | m :: ms => if φ m then some m else firstSat φ ms

/-- Render a model in a machine readable form. -/
def renderModel (m : Model) : String :=
  let bits := m.bits.map fun b => if b then "1" else "0"
  let nums := m.nums.map fun n => toString n
  "bits=" ++ String.intercalate "," bits ++ ";nums=" ++ String.intercalate "," nums

/-- Render the outcome of `firstSat`. -/
def renderOption : Option Model → String
  | none => "none"
  | some m => renderModel m

/-- Replace the element at index `i` by `v`. -/
def setAt : List α → Nat → α → List α
  | [], _, _ => []
  | _ :: xs, 0, v => v :: xs
  | x :: xs, n + 1, v => x :: setAt xs n v

/-- Conjoin the assumptions whose flag is set. -/
def conjFlags (assumptions : List (Model → Bool)) (flags : List Bool) (m : Model) : Bool :=
  (assumptions.zip flags).foldl (fun acc (a, f) => if f then acc && a m else acc) true

/-- Is the goal satisfiable together with the flagged assumptions? -/
def anySatAssumptions (assumptions : List (Model → Bool)) (flags : List Bool)
    (goal : Model → Bool) (ms : List Model) : Bool :=
  anySat (fun m => goal m && conjFlags assumptions flags m) ms

/-- Shrink the assumption set to a minimal subset that is unsatisfiable
together with the goal. -/
def minimizeFlags (assumptions : List (Model → Bool)) (goal : Model → Bool)
    (ms : List Model) (flags : List Bool) : List Bool :=
  (List.range assumptions.length).foldl (fun flags idx =>
    let trial := setAt flags idx false
    if anySatAssumptions assumptions trial goal ms then flags else trial) flags

/-- A list of `n` flags, all set. -/
def allTrue : Nat → List Bool
  | 0 => []
  | n + 1 => true :: allTrue n

/-- Render a flag list in a machine readable form. -/
def renderFlags : List Bool → String
  | [] => ""
  | b :: bs => (if b then "1" else "0") ++ "," ++ renderFlags bs

end PolicyM4
