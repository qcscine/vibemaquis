# Generic bounded SU(2) particle-RDM conventions

The conventions from which `tools/su2_rdm_codegen` derives the SU(2) RDM algebra for
particle ranks 1–4. The [theory](../../docs/developer/theory.md#10-measurements) summarizes
them and cites this file for the derivations.

## 1. Product boundary

The algebra accepts particle ranks `n=1,2,3,4`, hence at most eight spin-½ leaves. The
installed C++ and Python API exposes dense spin-traced spatial 1- and 2-RDMs and their
transition and root-ensemble variants, the packed 3-RDM and its Fock-contracted 4-RDM
(`rdm3`, `rdm3_fock`, `transition_rdm3`, `transition_rdm3_fock`), individual rank-3 and
rank-4 elements (`selected_rdms`), and the orbital entropies of `orb_q_info`, which use
rank-1 to rank-4 elements. Fusion trees, channel expansions and local reductions stay
internal.

The generic algebra and every generated numerical coefficient are derived from the
definitions below by explicit magnetic/Fock projection.

One runtime table is consumed: the 23 `LocalOperatorKind` operators of
`LocalAlgebra`, whose definitions are adopted from BSD-3-Clause QCMaquis
`59635575` and whose reduced values are derived by
`tools/su2_local_oracle/local_operator_table.py`
([theory §2](../../docs/developer/theory.md#2-hamiltonian)).  The generator reads
that table solely to derive the family→kind adapter of
section 10a.  It is never an input to the generated RDM algebra (local families,
local reductions, scalar channels, braids), and the generated manifest records
this classification and authority.

## 2. RDM axes and written operator

For rank `n`, the private logical axes are

`[p₁,q₁,p₂,q₂,…,pₙ,qₙ]`.

The element is

`Γ⁽ⁿ⁾[p₁,q₁,…,pₙ,qₙ] = ∑σ₁…σₙ ⟨a†(p₁,σ₁)…a†(pₙ,σₙ) a(qₙ,σₙ)…a(q₁,σ₁)⟩`.

The written action is exactly left-to-right as displayed; application to a ket
is right-to-left.  No Hamiltonian integral symmetry or permutation is implied.
All output axes use original zero-based FCIDUMP orbital order.  Internal orbital
maps are applied only while compiling endpoints.

## 3. Explicit local Fock authority

A spatial orbital uses site-major spin modes `(α,β)` and the ordered basis

`|0⟩, |α⟩, |β⟩, |αβ⟩`,

represented by bit patterns `00,01,10,11`.  Matrix storage is
`M[target,source]`.  For mode `i`,

`a†ᵢ|b⟩ = (−1)^popcount(b below i) |b with i set⟩`

when `i` is empty and zero otherwise.  Annihilation clears an occupied mode with
the same lower-mode sign and is zero otherwise.  This fixes the local β sign:
`a†β|α⟩ = −|αβ⟩`.

The project-owned integer-bitstring action is the fermionic authority for
generation and tests.  Symbolic fermion packages are neither definitions nor
required dependencies.  Same-site words are multiplied as ordinary exact
`4×4` matrices after their written fermion order has been retained.

Every fermion leaf has odd grade.  Exchanging two odd leaves contributes exactly
one Koszul factor `−1`, separately from the SU(2) exchange phase.  Particle
number and point-group charge flow remain ordinary additive/Abelian metadata.

## 4. Spin labels and components

All spin labels are doubled non-negative integers: spin `j` is stored as `2j`.
A spin-½ component is `two_m=+1` for α and `two_m=−1` for β.  Triangle fusion is

`|2j₁−2j₂| ≤ 2j ≤ 2j₁+2j₂`

with step two and even `2j₁+2j₂+2j`.

Clebsch–Gordan coefficients use the Condon–Shortley convention implemented by
SymPy 1.14.0.  Coupled component matrices obey the project equation

`⟨jₜmₜ|Tᵏ_q|jₛmₛ⟩ = CG(jₛmₛ,kq|jₜmₜ) ⟨jₜ||Tᵏ||jₛ⟩project`.

This equation, explicit component matrices, and source→target orientation define
the generated reduced matrix elements.  The runtime local reduced table is used
only as the target of the section 10a adapter; it never defines a family.

## 5. Three distinct reversals

The following operations must never be conflated.

1. **Dense Hermitian adjoint:** transpose/conjugate an explicit
   target-row/source-column matrix.
2. **Project reduced adjoint:** reverse a reduced source/target block and, for a
   nonscalar operator, multiply its value by target-state fermion parity and
   `sqrt((2S_target+1)/(2S_source+1))`.  This is the adopted left-to-right
   adapter convention.
3. **Categorical dual/bending:** reverse the variance of a spinor leg through a
   cup or cap.  It is a representation-space operation, not a dense adjoint.

The generator derives dense operators first, projects their RMEs, and tests the
project reduced adjoint separately.

## 6. Annihilator dual and pivotal sign

Creation components are ordinary outgoing spinors.  Raw annihilator component
`D_σ` is represented by the covariant component

`D̃_m = (−1)^(1/2−m) D_−m`.

In doubled notation, raw component `σ=±1` maps to effective component `−σ` with
phase `−σ`.  Applying this map twice gives the spin-½ pivotal factor `−1`.
Cup and cap orientation is chosen so the two zig-zag contractions return the
identity after this pivotal factor is included.  The generator checks both
orientations explicitly.

## 7. Fusion trees and scalar-channel order

A fusion tree is an ordered binary tree whose leaves retain their written
ordinal, variance, grade, number charge, and point-group charge.  Every internal
edge retains its doubled spin.  Equal root labels do not identify paths;
internal-edge labels are semantic keys.

The canonical tree for `L` leaves is fully left-associated:

`(((leaf₀×leaf₁)×leaf₂)…×leafL−1)`.

For `L=2,4,6,8`, enumerate every legal intermediate doubled-spin path ending in
zero.  Sort channels lexicographically by the postorder internal-spin sequence.
The exact scalar dimensions are respectively `1,2,5,14`.  This semantic order is
part of generated-table ABI v1.

The normalized component tensor of a labelled tree is the product of its CG
vertices.  A tree transform is defined normatively as exact component overlap:

`U(target←source) = B_target† B_source`.

This definition fixes orientation without relying on a memorized 6j layout.
Elementary F coefficients are also calculated through the frozen closed 6j
formula and must equal component overlap exactly.  Existing
`ordered_mpo_coupling_factor` and `mod_coupling` are later numeric adapters to
validate; they are not definitions of the category.

## 8. F, R, braiding, and path independence

F-moves reassociate three adjacent coupled subtrees without changing leaf order.
They are real orthogonal transformations under the normalized component basis.
The generator requires F inverse/unitarity and the pentagon identity exactly.

The SU(2) exchange phase for `a×b→c` is

`R_SU2(a,b;c) = (−1)^((2a+2b−2c)/2)`.

The graded exchange is

`R_graded = R_SU2 × (−1)^(grade_a grade_b)`.

No other fermion exchange sign is permitted.  Arbitrary permutations are stable
compositions of adjacent graded swaps, never a precomputed `8!` table.  The
exact tests require R inverse, braid/Yang–Baxter, both F/R hexagons, and equality
of all tested recoupling paths.

## 9. Physical spin trace

For each endpoint pair `i`, the physical target has equal raw spin components on
`C(pᵢ)` and `D(qᵢ)`.  In the written leaf order

`C(p₁)…C(pₙ)D(qₙ)…D(q₁)`,

this gives a raw α/β vector of dimension `2^(2n)`.  Projecting it onto the
canonical scalar basis gives the complete reduced channel vector.  The maximum
projection is only `256×14` at rank four.  Reconstructing the raw vector from
those channels must be exact.

With the frozen conventions, rank one has coefficient `−sqrt(2)` and rank two
has canonical coefficients `−1` and `sqrt(3)`.  These values are consequences of
explicit projection, not hand-entered generator inputs.

## 10. Same-site reduction and structural zeros

After a graded stable permutation groups leaves by site, consecutive local
leaves are multiplied in retained written order using the exact local Fock
matrices.  The 16-dimensional local operator algebra is finite, so all words of
length at most eight reduce exactly.  Nilpotency and CAR zeros arise from matrix
action, not equality-topology branches.

Point-group pruning may omit only total-flux-forbidden elements.  Repeated
spatial indices are not automatically zero.  Numerical zeros in allowed
channels are retained.

## 10a. Runtime local-operator adapter

The evaluator contracts runtime `LocalAlgebra` operators, so every generated
family must be expressed as one of them.  `runtime_local.py` records the 23
runtime operators (enumerator order, `(two_rank, action)` descriptor, exact
reduced values in the same `M[target,source]=CG·RME` source→target convention)
as an explicit input.  For every family of rank `k` and every running-spin
action `a = 2S_out − 2S_in ∈ {−2k, …, 2k}` the generator solves exactly, over
all nine vacuum/single/pair reduced slots,

`family = s · LocalAlgebra[kind]`,  `s ≠ 0`,

among kinds whose descriptor is `(k, a)`.  Kinds with identical descriptor and
values (`identity`, `identity_full`) form one alias class that resolves to its
first enumerator.  Exactly one class must solve; otherwise generation fails.
The `(family, action, kind, s)` rows are emitted with `s` rounded correctly to
binary64.  Three checks guard the input: a C++ test compares the emitted runtime
table with the live `LocalAlgebra` bit-for-bit, the oracle rebuilds every
runtime row from explicit Fock components, and the oracle pins the derived map.

## 11. Generated artifacts and dependency boundary

The development generator is pinned to CPython 3.12.3, SymPy 1.14.0, and mpmath
1.3.0 with package hashes.  SymPy is limited to exact arithmetic, matrices,
CG/6j/9j, simplification, and printing.  `sympy.physics.secondquant` and SymPy
fermion classes are prohibited.

Checked-in artifacts use UTF-8/LF, sorted JSON keys, stable semantic arrays,
exact expression strings, audited binary64 hexadecimal values, source and
convention digests, no timestamps, and no absolute paths.  Generation under
different `PYTHONHASHSEED` values must be byte-identical.  Ordinary build,
install, wheel, and sdist creation never run the generator or depend on SymPy.

## 12. Validation boundary

The generator's oracle tests (`tests/oracle/test_su2_rdm_codegen.py`) check:

- exact CAR, nilpotency, parity, and local β sign;
- reconstruction of every generated local irreducible family;
- scalar-channel counts and completeness `1,2,5,14`;
- exact category identities and path independence;
- every rank-1/rank-2 complete Fock operator on up to four sites;
- the live witness `Γ[0,1,1,2][row 5,column 20]=+1`;
- all 4,140 restricted-growth equality partitions of eight leaves exactly once;
- meaningful complete/sparse rank-3/rank-4 action representatives;
- higher-spin component anchors;
- deterministic artifact bytes.

No coefficient may be fitted to a DMRG output.  Failure of an exact identity is
a stop condition.

## 13. Implementation scope

The generic machinery serves every particle rank from one to four in production: dense
rank-1 and rank-2 RDMs and their transitions, the packed rank-3 CASPT2 densities, selected
rank-3 and rank-4 elements, and the rank-1 to rank-4 probes of the orbital entropies.
Section 1 lists the public API.
