# Theory

This document states every equation VibeMaquis uses, where it comes from, and where the code
implements it. Each numbered equation is followed by its source, either an equation in the
cited literature or a derivation given here, and by the files and symbols that implement it.
Exact constants are derived by the SymPy generators in `tools/` from the formulas stated here;
`make check-tables` regenerates them and `make check-oracles` checks them independently.

## 1. Notation and SU(2) conventions

### 1.1 Spins, sectors and the one-orbital basis

Spins are stored doubled (`spin_twice`, `two_rank` $=2j$). We write $d_j = 2j+1$. A reduced
block is keyed `(source, target)` = (ket, bra). In this section, $s$ and $t$ are its source
and target spins and $k$ is the operator rank.

One spatial orbital has the ordered determinant basis

$$
|0\rangle,\quad |\alpha\rangle = a^\dagger_\alpha|0\rangle,\quad
|\beta\rangle = a^\dagger_\beta|0\rangle,\quad
|2\rangle = a^\dagger_\alpha a^\dagger_\beta|0\rangle. \tag{1.1}
$$

Source: derived in §1.1 (definition)\
Code: `tools/su2_local_oracle/local_operator_table.py` `definitions`

Its reduced sectors $(2j, N)$ are vacuum $(0,0)$, single $(1,1)$ and pair $(0,2)$
(`LocalSector`). For a Fock space of several orbitals, the spin orbitals are ordered
orbital-major with $\alpha$ before $\beta$: mode $(p,\sigma) = 2p+\sigma$. A ladder operator
on mode $m$ carries the sign $(-1)^{\#\{\text{occupied modes} < m\}}$. The diagonal local
operators are $P = (-1)^{n}$, $n = n_\alpha + n_\beta$ and $D = n_\alpha n_\beta$.

### 1.2 Spinors and the Wigner–Eckart convention

The creation spinor and the dual (tilde) annihilation spinor are the doublets

$$
c^\dagger_{+1/2} = a^\dagger_\alpha,\quad c^\dagger_{-1/2} = a^\dagger_\beta,\qquad
\tilde c_{m} = (-1)^{1/2-m} a_{-m}:\quad \tilde c_{+1/2} = a_\beta,\quad \tilde c_{-1/2} = -a_\alpha. \tag{1.2}
$$

Source: Wouters 2014 [Wou14], Eqs. (3.49)–(3.50)\
Code: `tools/su2_local_oracle/local.py` `creation`, `dual_annihilation`

Matrix elements are written with the ket first in the Clebsch–Gordan (CG) coefficient, and
no dimension factor is hidden in the reduced matrix element (RME):

$$
\langle t\, m_t | T^k_q | s\, m_s\rangle = C^{t m_t}_{s m_s,\,k q}\,\langle t\|T^k\|s\rangle . \tag{1.3}
$$

Source: Keller and Reiher 2016 [KR16], Eq. (4); Wouters 2014 [Wou14], Eq. (3.14); McCulloch and Gulácsi 2002 [MG02], Eq. (4)\
Code: `tools/su2_local_oracle/local_operator_table.py` `derive`; `src/dmrg/hamiltonian/local_operator_table.inc` `local_operator_table`

The CG coefficients are real, with the Condon–Shortley phase. Two symmetries are used below:

$$
C^{JM}_{j_1m_1,\,j_2m_2} = (-1)^{j_1+j_2-J} C^{JM}_{j_2m_2,\,j_1m_1}
= (-1)^{j_2+m_2}\sqrt{d_J/d_{j_1}}\; C^{j_1,-m_1}_{J,-M,\,j_2m_2}. \tag{1.4}
$$

Source: Varshalovich, Moskalev and Khersonskii 1988 [VMK88] (standard Condon–Shortley symmetries)\
Code: `tools/su2_rdm_codegen/conventions.py` `cg`

### 1.3 Coupled products, 6j and 9j symbols

A coupled product puts its left factor first in the CG coefficient:

$$
[T^{k}\times U^{l}]^{J}_{M} = \sum_{qr} C^{JM}_{kq,\,lr}\, T^{k}_{q} U^{l}_{r}. \tag{1.5}
$$

Source: Keller and Reiher 2016 [KR16], Eq. (5); Sharma and Chan 2012 [SC12], Eq. (31)\
Code: `tools/su2_local_oracle/local.py` `couple`

The coupled states of two spaces are $|(j_1 j_2) j m\rangle = \sum C^{jm}_{j_1m_1, j_2m_2} |j_1m_1\rangle|j_2m_2\rangle$. For operators on different spaces, combining (1.3) and (1.5)
gives the 9j product law

$$
\langle (j_1'j_2')j' \| [S^{k_1}(1)\times T^{k_2}(2)]^{k} \| (j_1j_2)j\rangle
= \sqrt{d_{j_1'}d_{j_2'}d_j d_k}
\begin{Bmatrix} j_1 & j_2 & j\\ k_1 & k_2 & k\\ j_1' & j_2' & j'\end{Bmatrix}
\langle j_1'\|S^{k_1}\|j_1\rangle\langle j_2'\|T^{k_2}\|j_2\rangle . \tag{1.6}
$$

Source: Keller and Reiher 2016 [KR16], Eqs. (9)–(10); McCulloch and Gulácsi 2002 [MG02], Eq. (8)\
Code: `src/dmrg/symmetry/wigner_adapter.cpp` `wigner_9j`

The product in (1.6) is ungraded: the two factors commute. Fermionic signs are never applied
by a recoupling coefficient. They are carried by explicit `fill` factors (§1.5).

`wigner_9j` returns libwignernj's exact 9j rounded once to `long double`. It returns exact
zero when a triangle fails, and it keeps a per-thread cache. The production 9j recoupling
coefficients are defined in §3.2. The pair-basis coefficient is defined in §4.1. 6j symbols
appear only in the generators. The three-factor tree change is

$$
\langle ((a b)_{ab}\, c)_J | (a\,(b c)_{bc})_J\rangle = (-1)^{a+b+c+J}\sqrt{d_{ab}d_{bc}}
\begin{Bmatrix} a & b & ab\\ c & J & bc\end{Bmatrix}, \tag{1.7}
$$

Source: Varshalovich, Moskalev and Khersonskii 1988 [VMK88] (standard 6j recoupling)\
Code: `tools/su2_local_oracle/projection.py` `six_j_tree_recoupling`, `direct_tree_recoupling`

The generator evaluates (1.7) twice: once from the 6j and once as an explicit four-CG overlap.
It requires the two results to agree exactly.

### 1.4 Tensor adjoint and reduced adjoint

Convention: the tensor adjoint is

$$
(T^k_q)^\ddagger = (-1)^{k-q}\,(T^k_{-q})^\dagger , \tag{1.8}
$$

Source: derived in §1.4 (convention; Sharma and Chan 2012 [SC12], Eq. (30) use $(-1)^{k+q}$, which differs by $(-1)^{2k}$)\
Code: `tools/su2_local_oracle/conventions.py` `matrix_tensor_adjoint`

This choice makes $(c^\dagger)^\ddagger = \tilde c$ by (1.2). Applied twice, it gives
$(T^\ddagger)^\ddagger = (-1)^{2k}T$, so $\tilde c^\ddagger = -c^\dagger$. Substituting (1.8)
into (1.3) and using (1.4) gives the reduced adjoint

$$
\langle s\|T^{k\ddagger}\|t\rangle = (-1)^{t-s+k}\sqrt{d_t/d_s}\;\langle t\|T^k\|s\rangle^* . \tag{1.9}
$$

Source: derived in §1.4\
Code: `tools/su2_local_oracle/conventions.py` `rme_adjoint_factor`

Derivation: $\langle s m_s|T^\ddagger_q|t m_t\rangle = (-1)^{k-q}\langle t m_t|T_{-q}|s m_s\rangle^* = (-1)^{k-q} C^{t m_t}_{s m_s, k,-q}\langle t\|T\|s\rangle^*$. By (1.4),
$C^{t m_t}_{s m_s,k,-q} = (-1)^{k-q}(-1)^{t+k-s}\sqrt{d_t/d_s}\,C^{s m_s}_{t m_t,kq}$.
The two factors $(-1)^{k-q}$ multiply to one.

### 1.5 Stored boundary blocks

Boundary operators are not stored as RMEs. Their stored values use the storage convention
that QCMaquis also uses. A **left** block (states $|(j_W j_s) j\rangle$ of (1.6), old block
first) stores

$$
X(s\to t) = \sqrt{d_t/d_s}\;\langle t\|T^k\|s\rangle . \tag{1.10}
$$

Source: derived in §1.5 (convention)\
Code: `tools/su2_local_oracle/conventions.py` `left_storage_is_scaled_rme`

A **right** block of bond spin $j$ is built from the adjoint-left fusion of the MPS. Its
states are the dual vectors $\Phi_{jm}$, defined by
$|SM\rangle = \sum_{jm} |jm\rangle_{\text{left}}\otimes\Phi^{(SM)}_{jm}$. They satisfy
$\Phi_{jm} = \sum C^{j_W m_W}_{jm,\,j_s m_s}\,|j_s m_s\rangle\otimes\Phi_{j_W m_W}$ and
$\Phi_{Sm} = \delta_{mM}$. A right block stores $R$, defined by

$$
\sum_M \langle \Phi_{t m_t}|T^k_q|\Phi_{s m_s}\rangle
= \frac{d_S}{d_s}(-1)^{s-t+k}\sqrt{d_k}\; C^{s m_s}_{t m_t,\,kq}\; R(s\to t). \tag{1.11}
$$

Source: derived in §1.5 (convention)\
Code: `tools/su2_local_oracle/conventions.py` `verify_right_storage_identity`

Derivation of the dual basis. Define $|\tilde j\mu\rangle = \sqrt{d_j/d_S}\,(-1)^{j-\mu} \Phi_{j,-\mu}$. These states are orthonormal under $\sum_M$. Insert the $\Phi$ recursion and
apply both identities in (1.4). The phase exponent reduces to $2j_s + 2(j_W+m_W)$, which gives

$$
|\tilde j\mu\rangle = (-1)^{2j_s}\sum C^{j\mu}_{j_s m_s,\,j_W\mu_W}\,|j_s m_s\rangle|\tilde j_W\mu_W\rangle . \tag{1.12}
$$

Source: derived in §1.5\
Code: `src/dmrg/plan/step_plan.hpp` `kernel_tasks` (right orientation, §3.2)

So the dual states form an ordinary coupled basis with the **site first**, up to the sign
$(-1)^{2j_s}$. Write $\widetilde{\mathrm{RME}}$ for the RME (1.3) in this basis. Substituting
$|\tilde j\mu\rangle$ into (1.11) and using (1.4) gives
$R = (-1)^{2k}\,\widetilde{\mathrm{RME}}/\sqrt{d_k}$. Both maps (1.10) and (1.11) are
rank-dependent rescalings of the RME. They are chosen so that the boundary recurrences
(§3.2) and the scalar coupling across a bond (§4.1) carry no further dimension factors.

The reduced adjoint (1.9) of a stored block becomes

$$
R^\ddagger(t\to s) = (-1)^{t-s+k}\sqrt{d_t/d_s}\,R(s\to t),\qquad
X^\ddagger(t\to s) = (-1)^{t-s+k}\sqrt{d_s/d_t}\,X(s\to t). \tag{1.13}
$$

Source: derived in §1.5\
Code: `src/dmrg/contraction/adjoint.hpp` `adjoint_factor`

For the right form, $R$ is a rank-only multiple of $\widetilde{\mathrm{RME}}$, so (1.9) carries
over unchanged. For the left form, conjugate (1.9) by (1.10):
$X^\ddagger(t\to s) = \sqrt{d_s/d_t}\,\mathrm{RME}^\ddagger = (-1)^{t-s+k}\,\mathrm{RME}(s\to t)$.
The arguments of `adjoint_factor` name the stored block. The phase is computed from
the integer $(t-s+k)$. Applying (1.13) twice gives $(-1)^{2k}$, as (1.8) requires.

## 2. Hamiltonian

### 2.1 Integrals and canonical rows

The orbitals are real, and the two-electron integrals are in chemists' order:
$(pq|rs) = \iint \phi_p(1)\phi_q(1)\,r_{12}^{-1}\,\phi_r(2)\phi_s(2)$. The Hamiltonian is

$$
H = E_{\text{core}} + \sum_{pq} h_{pq}\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}
+ \tfrac12 \sum_{pqrs}(pq|rs)\sum_{\sigma\tau} a^\dagger_{p\sigma}a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}. \tag{2.1}
$$

Source: Keller and Reiher 2016 [KR16], Eqs. (2) and (48)\
Code: `tools/su2_local_oracle/lowering_table.py` `hamiltonian_piece`

For real orbitals, the permutation symmetry of [KR16] Eq. (49) becomes an eightfold orbit:

$$
(pq|rs)=(qp|rs)=(pq|sr)=(qp|sr)=(rs|pq)=(sr|pq)=(rs|qp)=(sr|qp). \tag{2.2}
$$

Source: Keller and Reiher 2016 [KR16], Eq. (49), with real orbitals\
Code: `src/dmrg/hamiltonian/integrals.hpp` `two_body_orbit`

Each orbit is represented once, by its aligned row:

$$
(i,j,k,l)\ \text{with}\ i\ge j,\ k\ge l,\ (i,j)\ge_{\text{lex}}(k,l). \tag{2.3}
$$

Source: derived in §2.1\
Code: `src/dmrg/hamiltonian/model.cpp` `align_real_integral`

`lower_integrals` aligns every record and sums the records that share a row. One-body rows
are stored with $i\ge j$. The dense FCIDUMP overload reads only the aligned element of each
materialized orbit. Every row is then lowered with unit value, and the result is multiplied by
the row value. The operator of a row with unit value is:

- core: $1$;
- one-body $(i,j)$: $\sum_\sigma (a^\dagger_{i\sigma}a_{j\sigma} + a^\dagger_{j\sigma}a_{i\sigma})$
  for $i\ne j$, and $\sum_\sigma a^\dagger_{i\sigma}a_{i\sigma}$ for $i=j$;
- two-body: $\tfrac12\sum_{(pq|rs)\in\text{orbit}} \sum_{\sigma\tau} a^\dagger_{p\sigma}a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}$,
  summed over the *distinct* elements of the orbit (2.2).

These operators sum to (2.1). Rows whose orbital irreps do not multiply to the totally
symmetric irrep (XOR of the $D_{2h}$ labels) are skipped (`lower_one_body`, `lower_two_body`).

### 2.2 The 23 local operator kinds

The kinds are the local vocabulary of the lowered terms (the same vocabulary as QCMaquis).
Each kind is defined by a second-quantized expression in the spinors (1.2), $P$, $n$, $D$,
$A^0 = [c^\dagger\times c^\dagger]^0$ and $T^1 = [c^\dagger\times\tilde c]^1$ (1.5). Each kind
also has a rank $k$ and a path `action`: the doubled bond spin after the factor is the bond
spin before it plus `action` (`couple`).

| kind | $2k$ | action | definition | RMEs (source→target) |
|---|---:|---:|---|---|
| `identity`, `identity_full` | 0 | 0 | $1$ | 1 on every sector |
| `fill` | 0 | 0 | $P$ | $+1, -1, +1$ (v, s, p) |
| `create_fill` / `create_fill_couple_down` | 1 | $+1$ / $-1$ | $c^\dagger P$ | v→s $1$, s→p $\sqrt2$ |
| `create` / `create_couple_up` | 1 | $-1$ / $+1$ | $-c^\dagger$ | v→s $-1$, s→p $\sqrt2$ |
| `destroy_fill` / `destroy_fill_couple_down` | 1 | $+1$ / $-1$ | $P\tilde c$ | s→v $-\sqrt2$, p→s $1$ |
| `destroy` / `destroy_couple_up` | 1 | $-1$ / $+1$ | $-\tilde c$ | s→v $\sqrt2$, p→s $1$ |
| `create_fill_count` / `create_count` | 1 | $+1$ / $-1$ | $-c^\dagger n$ | s→p $\sqrt2$ |
| `destroy_fill_count` / `destroy_count` | 1 | $+1$ / $-1$ | $-\tilde c D$ | p→s $1$ |
| `count` | 0 | 0 | $n$ | s $1$, p $2$ |
| `double_occupancy` | 0 | 0 | $D$ | p $1$ |
| `empty_to_double` | 0 | 0 | $A^0/\sqrt2 = a^\dagger_\alpha a^\dagger_\beta$ | v→p $1$ |
| `double_to_empty` | 0 | 0 | $(A^0)^\dagger/\sqrt2 = a_\beta a_\alpha$ | p→v $1$ |
| `count_fill` | 0 | 0 | $nP$ | s $-1$, p $2$ |
| `flip_flat` / `flip_up` / `flip_down` | 2 | $0$ / $+2$ / $-2$ | $-T^1$ | s→s $\sqrt6/2$ |

Kinds in the same row have equal matrices and differ only in `action`. The RMEs are the
projection (1.3) of the exact $4\times4$ component matrices:

$$
\langle t\|O^k\|s\rangle = \langle t\,m_t|O^k_q|s\,m_s\rangle \,/\, C^{t m_t}_{s m_s,\,kq}
\quad\text{for every nonzero element}. \tag{2.4}
$$

Source: derived in §2.2 (Wigner–Eckart theorem (1.3))\
Code: `tools/su2_local_oracle/local_operator_table.py` `definitions`, `derive`; `src/dmrg/hamiltonian/local_operator_table.inc` `local_operator_table`, `local_kind_specs`

The generator requires the following before it writes a row:

- the components are exactly $q=-k,\dots,k$;
- a nonzero `action` is $\pm 2k$;
- every element gives the same RME for its sector pair;
- every magnetic component, including the zeros, is reconstructed from those RMEs;
- the particle change is homogeneous.

Each kind is therefore an irreducible tensor of its stated rank. Its fermion parity is the
particle change mod 2. Its point-group flux is the orbital irrep when the particle change is
odd and trivial otherwise. The spinor RMEs $\langle s\|c^\dagger\|v\rangle = 1$ and
$\langle p\|c^\dagger\|s\rangle = -\sqrt2$, which give `create_fill` above through $P$, agree
with Keller and Reiher 2016 [KR16], Eq. (20).

### 2.3 Jordan–Wigner carriers and the coupling path

A lowered term places its non-carrier factors in increasing site order. Every gap site
between two of them gets an explicit carrier. The carrier is `fill` if the number of
fermionic factors strictly to the right of the gap is odd. Otherwise it is `identity_full`
if the running doubled bond spin exceeds 1, and `identity` if not. The running bond spin
starts at 0, adds each factor's `action`, and must end at 0. The term's operator is the
left-associated coupling along these bond spins:

$$
O_t = \sum_{\{q_p\}} \prod_{p} C^{S_p M_p}_{S_{p-1}M_{p-1},\,k_p q_p}\;\bigotimes_p T^{(p)}_{q_p},
\qquad S_0 = S_n = 0, \tag{2.5}
$$

Source: derived in §2.3\
Code: `src/dmrg/hamiltonian/model.cpp` `finish_term`; `tools/su2_local_oracle/lowering_table.py` `template_operator`

Here $\otimes$ is the plain (ungraded) tensor product. The carriers are correct because a
ladder operator on site $t$ in the mode order of §1.1 equals
$P\otimes\cdots\otimes P\otimes a^{(\dagger)}_{t\sigma}\otimes 1\otimes\cdots$, with $P$ on
every site before $t$ (`jw_factors`). The generator checks this factorization against the CAR
sign exactly on three sites (`check_jw_factorization`). A gap site collects one $P$ for each
fermionic factor to its right. The `_fill` kinds absorb that string on their own site, as in
$c^\dagger P$ and $P\tilde c$.

### 2.4 Lowering templates and coefficients

A canonical row is classified by its **pattern**: each aligned index replaced by its rank
among the row's distinct sites, with $-1$ for an absent leg. There are 17 patterns, from core
`-1,-1,-1,-1` to the four-distinct patterns `3,0,2,1`, `3,1,2,0` and `3,2,1,0`. For each
pattern, the template list fixes which kind sits on which slot (the same templates as
QCMaquis). The templates carry no numbers. The coefficients are the unique exact solution of

$$
\sum_{t\in\text{templates}(\pi)} x_t\, O_t = H_\pi , \tag{2.6}
$$

Source: derived in §2.4\
Code: `tools/su2_local_oracle/lowering_table.py` `templates`, `solve`; `src/dmrg/hamiltonian/model.cpp` `lowering_table`, `lower_source_row`

Here $O_t$ is (2.5) and $H_\pi$ is the unit-value row operator of §2.1. The generator builds
both sides as exact matrices over $\mathbb{Q}(\sqrt2,\sqrt3)$, and the solve proceeds as
follows:

- each slot $r$ is placed on site $2r+1$ of a lattice that has spectator and gap sites, so
  that `fill`, `identity` and `identity_full` all occur;
- the solve requires rank equal to the number of templates (a unique solution) and an exact
  zero residual;
- the solve is repeated on the contiguous layout and must give the same coefficients.

The resulting coefficients are $\pm1$, $\pm2$, $\pm\sqrt2$, $\pm\sqrt2/2$, $\pm\sqrt3$ and
$-1/2$. For example:

- hopping: `create_fill`·`destroy` $\sqrt2$ and `destroy_fill`·`create` $-\sqrt2$;
- exchange: `flip_up`·`flip_down` $\sqrt3$ and `count`·`count` $-1/2$.

`lowering_table.inc` gives every exact value in a comment. `lower_source_row` multiplies the
table coefficient by the row value and calls `finish_term`.

`aggregate_terms` then sums lowered terms that have the same factor word. It drops a sum $c$
of terms $c_i$ when

$$
|c| \le 64\,\varepsilon \sum_i |c_i| , \tag{2.7}
$$

Source: derived in §4.4 (rounding-level zero test)\
Code: `src/dmrg/hamiltonian/model.cpp` `cancelled`, `aggregate_terms`

Each $c_i$ is one table value times one row value, and each is rounded once. A sum of exactly
cancelling terms therefore stays far below the bound, by the argument of §4.4.

### 2.5 Core energy

The core row lowers to one term of topology `core`: $E_{\text{core}}$ times `identity` on
site 0. The boundary compiler skips this term (`record_left_step`, `record_right_step`), and
`centre_residuals` admits no zero-site term. The two-site action therefore applies
$H - E_{\text{core}}$, and the energy is

$$
E = \lambda + \sum_{t:\ \text{topology}=\text{core}} c_t , \tag{2.8}
$$

Source: derived in §2.5\
Code: `src/dmrg/hamiltonian/model.hpp` `core_energy_of_terms`; `src/dmrg/run/su2_sweep_driver.cpp` `SweepDriver::run`

Here $\lambda$ is the eigenvalue of the action. The core energy is added once, after the solve.

## 3. Boundary operators

### 3.1 Families

A boundary member is an `OperatorIdentity`: an `OperatorFamily`, one or two
orbitals, a rank, and an external particle change. The Hamiltonian families are:

| family | object | rank | coefficients |
|---|---|---|---|
| `normal_scalar` | identity of the block | 0 | none |
| `creation`, `annihilation` | $c^\dagger_p$, and its adjoint | 1/2 | none |
| `creation_pair`, `annihilation_pair` | $[c^\dagger_p\times c^\dagger_q]^K$ ($p\le q$), and its adjoint | $K=0,1$ | none |
| `neutral_pair` | $N^K_{pq}$, built from one creator and one annihilator, keyed (creator, annihilator) | $K=0,1$ | none |
| `pair_complement` | $\sum \Xi\cdot$(bare pair), keyed by the external pair on the other side | $K$ | two-body integrals |
| `four_body_single` | three-leg doublet weighted by two-body integrals, keyed by its external orbital | 1/2 | two-body integrals |
| `one_body_single` | one-leg doublet weighted by one-body coefficients | 1/2 | one-body |
| `scalar_complement` | every term supported inside the block | 0 | all |

The weighted families take their integrals once, when the boundary recurrence adds the
second second-quantized operator of a pair. After that they are only transported
[Wou14, Eq. (2.35)]. A three-operator complement is formed from the two-operator complements
when its third operator is added [Wou14, text after Eq. (2.35)]. A block holds the weighted
pairs (`pair_complement`) on the left at cuts $c\ge\lfloor K/2\rfloor$ and on the right at
cuts $c\le\lfloor K/2\rfloor+1$. Thus every two-site centre has one complementary
environment and one bare-pair environment, including the middle and odd $K$. On crossing
these thresholds, the recurrence renormalises the bare pairs before converting them once
to complements; subsequent steps transport and inject complements. Only centre-labelled
pair sums are expanded in the action, never a missing middle two-block complement.

### 3.2 One recurrence step

One step adds a site $s$ to a block $W$: on the right of a left block, or on the left of a
right block. Each new member is the old member, or a seed from `normal_scalar`, coupled with
one local kind $o^l$ to the new rank $J$. It is then contracted with the MPS site tensor on
ket and bra. The coupling uses the product basis of the site tensor, and the rank of a
transported member is unchanged. In terms of stored values (§1.5), the step for one
ket/bra sector pair is

$$
O'(j\to j') = U\;\langle j_s'\|o^l\|j_s\rangle\; O(j_W\to j_W') , \tag{3.1}
$$

Source: derived in §3.2\
Code: `src/dmrg/plan/step_plan.hpp` `kernel_tasks`; `src/dmrg/contraction/batched_boundary.cpp` `recoupling_rows`

followed by the isometry of the site tensor. The isometry adds no spin factor. The unit
recoupling is

$$
U(a,c,d,e,f,g,i) = \sqrt{d_a d_f d_h d_i}\begin{Bmatrix} a&b&c\\ d&e&f\\ g&h&i\end{Bmatrix},
\qquad b=|a-c|,\ h=|g-i| , \tag{3.2}
$$

Source: derived in §3.2 from Keller and Reiher 2016 [KR16], Eqs. (9)–(10)\
Code: `src/dmrg/contraction/recoupling.cpp` `unit_recoupling`

The arguments are (ket-left, ket-right, incoming rank, local rank, outgoing rank, bra-left,
bra-right). Because the site spin is 0 or 1/2, $b$ and $h$ are the site spins.

**Left step** (old block first, $[O^k(W)\times o^l(s)]^J$): the arguments are
$(j_W, j, k, l, J, j_W', j')$. Apply (1.6) with factor 1 = $W$, then use (1.10) on the new and
old blocks:

$$
X' = \sqrt{\tfrac{d_{j'}}{d_j}}\sqrt{d_{j_W'}d_{j_s'}d_j d_J}\{\cdots\}\sqrt{\tfrac{d_{j_W}}{d_{j_W'}}}\,X\,\langle\|o\|\rangle
= \sqrt{d_{j_W} d_J d_{j_s'} d_{j'}}\begin{Bmatrix} j_W&j_s&j\\ k&l&J\\ j_W'&j_s'&j'\end{Bmatrix} X\langle\|o\|\rangle . \tag{3.3}
$$

Source: derived in §3.2\
Code: `src/dmrg/plan/step_plan.hpp` `kernel_tasks`

**Right step** (site first, $[o^l(s)\times O^k(W)]^J$): the arguments are
$(j, j_W, J, l, k, j', j_W')$, with $j$ the new bond. In the dual basis (1.12), the right
states are a site-first coupled basis up to the sign $(-1)^{2j_s}$. Apply (1.6) with factor
1 = site. The ket and bra signs multiply to $(-1)^{2j_s+2j_s'} = (-1)^{2l}$. Converting both
blocks with $R = (-1)^{2k}\widetilde{\mathrm{RME}}/\sqrt{d_k}$ contributes
$(-1)^{2J+2k}\sqrt{d_k/d_J}$. All signs cancel because $2(J+k+l)$ is even, which leaves

$$
R' = \sqrt{d_{j_s'} d_{j_W'} d_j d_k}\begin{Bmatrix} j_s&j_W&j\\ l&k&J\\ j_s'&j_W'&j'\end{Bmatrix}\langle\|o\|\rangle R . \tag{3.4}
$$

Source: derived in §3.2\
Code: `src/dmrg/plan/step_plan.hpp` `kernel_tasks`

A cyclic (even) column permutation leaves the 9j unchanged and turns (3.4) into
$U(j, j_W, J, l, k, j', j_W')$. Both orientations therefore use the one function (3.2).

**Boundary-step evaluation.** The step planner reads $U$ from a dense table that
`recoupling_rows` fills with `detail::task_recoupling`. This function evaluates $U$ as a
product of two factors:

$$
U = \underbrace{\sqrt{\tfrac{d_i d_a}{d_g d_c}}}_{\text{prefactor}}\;\times\;
\underbrace{\sqrt{d_g d_h d_c d_f}\begin{Bmatrix} a&b&c\\ d&e&f\\ g&h&i\end{Bmatrix}}_{\texttt{mod\_coupling}} . \tag{3.5}
$$

Source: derived in §3.2 (algebraically equal to (3.2); the same factorization as QCMaquis)\
Code: `src/dmrg/contraction/recoupling.cpp` `detail::task_recoupling`; `src/dmrg/tensor/reduced_tensor.cpp` `mod_coupling`

The value is the same as (3.2), but it is rounded twice instead of once. The table also
covers operator ranks up to doubled 4, which `unit_recoupling` rejects. The
two-site action (§4) uses `unit_recoupling`.

### 3.3 Bare members

Members are ungraded products of local kinds (§2.2), coupled in construction order. For
$p<q$ with gap sites $g$:

| member | left (old $\times$ site) | right (site $\times$ old) |
|---|---|---|
| creation $p$ | `create_fill`$(p)$ `fill`$(g\ldots)$ | `fill`$(\ldots g)$ `create`$(p)$ |
| annihilation $p$ | `destroy_fill`$(p)$ `fill`$(g\ldots)$ | `fill`$(\ldots g)$ `destroy`$(p)$ |
| creation pair $(p,q,K)$ | $[$creation$(p)\times$ `create`$(q)]^K$ | $[$`create_fill`$(p)\times$ creation$(q)]^K$ |
| annihilation pair $(p,q,K)$ | $[$annihilation$(p)\times$ `destroy`$(q)]^K$ | $[$`destroy_fill`$(p)\times$ annihilation$(q)]^K$ |
| neutral $(p,q,K)$, creator first | $[$creation$(p)\times$ `destroy`$(q)]^K$ | $[$`create_fill`$(p)\times$ annihilation$(q)]^K$ |
| neutral $(q,p,K)$, creator second | $[$annihilation$(p)\times$ `create`$(q)]^K$ | $[$`destroy_fill`$(p)\times$ creation$(q)]^K$ |

For $K=1$, the site factor uses the `couple_up` variant on the left and the `couple_down`
variant on the right. These have the same matrix and only fix the path. Members are
transported with `fill` (rank 1/2) or `identity` (pairs and scalars), as §2.3 requires.

**Same-orbital members.** A pair on one orbital is one local kind times a factor (1.1, 1.2, 1.5):

$$
A^0_{pp} = \sqrt2\,\texttt{empty\_to\_double},\quad
\bar A^0_{pp} = \sqrt2\,\texttt{double\_to\_empty},\quad
N^0_{pp} = \tfrac{1}{\sqrt2}\texttt{count},\quad
N^1_{pp} = \texttt{flip},\quad A^1_{pp}=0 . \tag{3.6}
$$

Source: derived in §3.3\
Code: `tools/su2_local_oracle/conventions.py` `onsite_entries`; `src/dmrg/contraction/conventions.hpp` `onsite_pair_member`

For example, $[c^\dagger\times c^\dagger]^0_0 = (a^\dagger_\alpha a^\dagger_\beta - a^\dagger_\beta a^\dagger_\alpha)/\sqrt2 = \sqrt2\,a^\dagger_\alpha a^\dagger_\beta$.
The neutral family has the sign of Sharma–Chan Table II [SC12]: $N^K = -[c^\dagger\times\tilde c]^K$.
This gives $N^0_{pp} = (n_\alpha+n_\beta)/\sqrt2$ and $N^1_{pp} = -T^1$, which is `flip_up` on
the left and `flip_down` on the right. The same-orbital normalization is a definition. It is
not the Jordan–Wigner continuation of the off-site words.

### 3.4 Adjoint key scales

One member of each adjoint pair is stored. The other is $\sigma$ times the tensor adjoint
(1.8) of the stored member, and its blocks are obtained from the stored blocks with
`adjoint_factor` (1.13). The factors in (3.1) are on different sites and commute.
For such factors, (1.8) and the symmetry $C^{K,-Q}_{kq,lr} = (-1)^{k+l-K}C^{KQ}_{k,-q,l,-r}$
give

$$
([T^k\times U^l]^K)^\ddagger = [T^{k\ddagger}\times U^{l\ddagger}]^K . \tag{3.7}
$$

Source: derived in §3.4\
Code: `tools/su2_local_oracle/conventions.py` `adjoint_scale_entries`

The kind adjoints are `create_fill`$^\ddagger$ = `destroy_fill`,
`destroy_fill`$^\ddagger = -$`create_fill`, `create`$^\ddagger$ = `destroy`,
`destroy`$^\ddagger = -$`create` and `fill`$^\ddagger$ = `fill` (from $\tilde c^\ddagger = -c^\dagger$).
Multiplying these through the construction words of §3.3 gives the scales:

$$
\sigma = +1\ (\text{annihilation, annihilation pair}),\quad
\sigma = -1\ (\text{neutral }(q,p),\ p\ne q,\ K=0,1),\quad
\sigma_{pp} = +1\ (K=0),\ -1\ (K=1). \tag{3.8}
$$

Source: derived in §3.4\
Code: `src/dmrg/contraction/adjoint_scale_table.inc`; `src/dmrg/contraction/adjoint.hpp` `adjoint_key`

The neutral sign is $-1$ for both ranks because the stored member's last factor is
`destroy`, and `destroy`$^\ddagger = -$`create` is the reversed member's last factor. The
generator builds the three-site words as explicit $64\times64$ matrices in both orientations
and requires the two orientations to agree. A `pair_complement` takes the scale of its
external family: the charge complement with $\delta>0$ is stored as $\delta<0$, and the
neutral complement $(q,p)$ is stored as $(p,q)$.

### 3.5 Cut projection and pair-complement coefficients

Weights come from the lowered coupling path (2.5), not from raw CAR operators. Remove the
rank-0 factors of a term $t$, which leaves at most four active factors with doubled ranks
$r_i\le2$. A cut after $a$ of them splits the path into a left part and a right part, each
coupled left to right. Then

$$
O_t = \sum_{(\rho,\lambda,\mu)} w_{t}(\rho,\lambda,\mu)\,\big[O^{(\lambda)\rho}_{\text{left}}\times O^{(\mu)\rho}_{\text{right}}\big]^0,
\qquad w_t = \langle \text{cut basis}(\rho,\lambda,\mu)\,|\,\text{path}\rangle . \tag{3.9}
$$

Source: derived in §3.5\
Code: `tools/su2_canonical_codegen/project.py` `project_scalar_path`; `tools/su2_local_oracle/projection.py` `projection_entries`; `src/dmrg/contraction/projection.cpp` `project_tagged_path`

Both the cut basis and the path are products of CG coefficients over the magnetic
assignments, and the cut basis is orthonormal. So $w$ is a plain overlap. The scalar coupling
is $C^{00}_{\rho m,\rho,-m}$. The generator requires exact reconstruction of the path, and the
weights are exact algebraic numbers. At run time the rank-0 factors are put back into the
side paths (`expand_path`). A key outside the table is an error.

For a 2|2 term, with internal pair $(r,s)$ in the owning block and external pair $(p,q)$
across the cut, the coefficients are

$$
\Xi^{\rho}_{(p,q,\delta);(r,s)} = \sum_t c_t\, w_t(\rho)\;\beta(r,s)\,\beta(p,q),\qquad
\beta = \begin{cases}1 & \text{distinct orbitals}\\ 1/\text{factor of (3.6)} & \text{same orbital}\end{cases} . \tag{3.10}
$$

Source: derived in §3.5\
Code: `src/dmrg/contraction/operator_boundary.cpp` `compile_pair_coefficients`, `pair_basis_ratio`

The factor $\beta$ arises because the projection is written for the lowered same-orbital
kind, while the stored member is that kind times the factor in (3.6). The coefficient $c_t$ is
the `TaggedTerm` coefficient (§2.4). The complement
$\sum_{rs}\Xi\cdot(\text{bare pair of flux }-\delta)$ is accumulated at the step where the last
internal orbital enters (`accumulate_pair_coefficients`), and is then transported with
`identity`.

### 3.6 Singles, scalars and structural scales

The terms of the other families are injected in the following ways:

- **`four_body_single`.** A *closure* at site $s$ applies the term's local kind to a pair:
  either the resident `pair_complement`, or $\sum\Xi\cdot$(bare pairs), with rows formed
  like (3.10). The result is a doublet.
- **`one_body_single`.** A crossing one-body term contributes $c_t w_t\times$(local kind at
  its owned site).
- **`scalar_complement`.** It accumulates the following:
  - the transported old value;
  - single complements closed by their local kind at the injection site;
  - `one_body_single` values closed at their external site;
  - direct paths: one-body and repeated-index terms whose last source orbital enters. These
    contribute $c_t w_t\,\beta_{\text{prefix}}\times$(resident prefix $\otimes$ local kind).

Singles are transported with `fill`. The step from one cut to the next uses an exact
structural scale. It is a closed form in the weights (3.9). The tree change (1.7) is written
$T$, and the outside-pair ratio is $\beta_o = 1$ for distinct orbitals, $\sqrt2$ for a neutral
same-orbital pair of rank 0, $1$ for one of rank 1, and $1/\sqrt2$ for a charge same-orbital
pair (the factor $\beta$ of (3.10) for the outside pair):

$$
\begin{aligned}
\text{left scalar} &= \frac{W(\text{outer})}{W(\text{inner, doublet})}, &
\text{right scalar} &= \frac{V(\mu)}{W(\text{inner},\mu)}, &
\text{right single} &= \frac{\sum_f W_f(\text{outer})\,T(a,b,c;\mu_f,\rho,1)}{W(\text{inner},\rho)},\\
\text{left closure} &= \frac{\sum W(\text{next},\rho)}{\sum W(\text{old},\rho)\,\beta_o(\rho)}, &
\text{right closure} &= \frac{1}{\sum W(\text{old},\rho)\,\beta_o(\rho)} .
\end{aligned} \tag{3.11}
$$

Source: derived in §3.6\
Code: `tools/su2_local_oracle/transitions.py` `scale_entries`; `src/dmrg/contraction/projection.cpp` `structural_scales`

Here $V(\mu)$ is the final scalar re-projected onto $[a\times R_\mu]^0$ at the inner cut. Each
ratio must be the same for every term with the same key, which is checked exactly. Every
transition scale equals $1$. Every closure scale equals $1$, except for same-orbital rank-0
outside pairs, where it is $1/\sqrt2$ (neutral) or $\sqrt2$ (charge), that is $1/\beta_o$.
A missing key is an error. Two terms that reach one key must select bitwise-equal values
(`insert_transition`). A closure must also equal its scale times the public pair row to
within $10^{-12}$ relative, which is checked as an invariant.

### 3.7 Hermitian closure of pair complements

Write $D_{pq} = \sum_{rs}\Xi_{pq;rs}N_{rs}$ and $N^\ddagger_{rs} = \sigma_{rs}N_{sr}$ (3.8). Then
$D^\ddagger_{pq} = \sum\Xi_{pq;rs}\sigma_{rs}N_{sr}$. So the external key $(q,p)$ can be
served as an adjoint, $D_{qp} = \sigma_{pq}D^\ddagger_{pq}$, exactly when

$$
\Xi_{qp;sr} = \sigma_{pq}\,\sigma_{rs}\,\Xi_{pq;rs}\qquad(\text{real coefficients}). \tag{3.12}
$$

Source: derived in §3.7\
Code: `src/dmrg/contraction/operator_boundary.cpp` `pair_coefficients_have_adjoints`

The check reads $\sigma$ from the adjoint scale table for the external pair and for the
internal pair, including the same-orbital rows. It uses a $10^{-12}$ relative tolerance.
Storage is shared only when (3.12) holds.

### 3.5 GPU homes

Distribution does not change the boundary recurrences above. Each canonical operator member
has one home GPU. Its adjoint is a transpose/scale view of that same block. Raw pair matrices
are never communicated. Each home forms its weighted contribution to a complete pre-sum along
the GEMM contraction dimension. Local contributions write directly to the reader's final sum,
and remote contributions write compact sparse packets. NCCL delivers these packets and a
segmented receive kernel adds them into the complete sum before the two-site action uses it.
Single-index operators are cached at readers once per prepared bond and combined there.

Memory consists of canonical home blocks, reader pre-sums and nonpair caches, action vectors
and contraction scratch. Formation uses bounded packing/send/receive buffers, released before
Davidson. Boundary steps share source transforms and reduce complete operators to their homes.
For each global boundary frame, all local GPUs join after submitting its computation, then
join after submitting its reduction; ranks skip frames in which they do not participate.
Before any worker enters a possibly blocking CUDA call, every NCCL operation that a peer's
already launched NCCL kernel can wait on has been submitted on all local devices. Timing
events are created before the exchange starts. These host joins retain adjacent-frame
compute/communication overlap through the two buffer slots, without device synchronization.
The distribution trades extra local contraction work for fewer stored copies and bounded
preparation memory. Traffic counts directed payload, excluding self copies and transport
protocol overhead. A device-side guard bounds pre-sum payload by the sparse reduction schedule.

The ahead thread compiles member/label structure. Current sector keys bind dimensions and the
GPU resolves exact calls. The shape-only planner uses these same programs to count explicit
allocation lifetimes. It excludes uncalibrated driver/library memory and pool reservation.
See the [planner reference](https://github.com/qcscine/vibemaquis/blob/main/tools/dryrun/README.md#gpu-homes-and-complete-pre-sums).

## 4. Two-site action and diagonal

### 4.1 Two-site vector

A two-site problem has a left bond $L$, sites $p_L, p_R$ and a right bond $R$. A *sequential*
tile with middle spin $M$ holds the amplitudes of $|(L\,p_L)M\rangle\otimes\Phi_M$. Here
$|(L\,p_L)M\rangle$ is the left-coupled state of §1.5, and $\Phi_M$ is the dual state of the
right-enlarged block ($p_R$, then the right block). The solver vector is stored in *pair*
tiles $(L, p_L, p_R, R, J)$, with $J\in p_L\otimes p_R$ and $J \in L\otimes R$:

$$
\psi_{\text{pair}}(J) = \sum_M c(J,M)\,\psi_{\text{seq}}(M),\qquad
c(J,M) = (-1)^{L+p_L-M}\,d_M d_J\begin{Bmatrix} p_L & L & M\\ p_R & R & M\\ J & J & 0\end{Bmatrix}. \tag{4.1}
$$

Source: Varshalovich, Moskalev and Khersonskii 1988 [VMK88] (the 9j symbol as the four-spin recoupling coefficient $\langle((p_L L)M,(p_R R)M)0|((p_L p_R)J,(L R)J)0\rangle$), times the phase $(-1)^{L+p_L-M}$ of $|(L\,p_L)M\rangle = (-1)^{L+p_L-M}|(p_L\,L)M\rangle$, since the left site couples its bond first. With it each pair tile is a spin-$J$ state of the two centre orbitals (tested by expanding single tiles into determinants).\
Code: `src/dmrg/tensor/su2_two_site_tiles.cpp` `su2_pair_recoupling_coefficient`, `Su2PairCoupledBasis`

The basis constructor requires $c$ to be orthogonal to within $10^{-11}$. `to_sequential`
applies $c^{\mathsf T}$, and `join`, `from_sequential` and `fill_sequential_block` use the
same table. The action below is $c\,F_{\text{seq}}\,c^{\mathsf T}$, so the solver only needs
$c$ to be orthogonal and the same table to be used everywhere.

### 4.2 A scalar across one bond is a plain product

Let $A^\mu$ act on the left part of bond $M$, stored as $X$ (1.10), and let $B^\mu$ act on
the right part, stored as $R$ (1.11). Their scalar product
$[A^\mu\times B^\mu]^0 = \sum_q C^{00}_{\mu q,\,\mu,-q}A_qB_{-q}$, with
$C^{00}_{\mu q,\mu,-q} = (-1)^{\mu-q}/\sqrt{d_\mu}$, maps reduced amplitudes as

$$
\psi'(M') = \sum_M X(M\to M')\,R(M\to M')\,\psi(M). \tag{4.2}
$$

Source: derived in §4.2\
Code: `src/dmrg/plan/action_plan.hpp` `transition`

Derivation. Project $[A\times B]^0\sum_M\psi(M)\,|M m\rangle\Phi_{Mm}$ onto
$\sum_{m'}\langle M'm'|\langle\Phi_{M'm'}|$, and sum over the total projection. The norm is
$\sum_{m',M_{\text{tot}}}\|\Phi_{M'm'}\|^2 = d_S$. Write $A_q$ by (1.3) and (1.10) as
$(-1)^{\mu+q}C^{s,-m_s}_{t,-m_t,\,\mu q}X$, and write $B_{-q}$ by (1.11). The phases multiply to
$(-1)^{2\mu}(-1)^{s-t+\mu}(-1)^{t+\mu-s} = 1$. The factor $\sqrt{d_\mu}$ cancels, and
$\sum|C|^2 = d_s$ cancels the factor $d_S/d_s$ of (1.11).

A lowered term is coupled left-associatively (2.5): $((A^\mu\times o^{l})^{k}\times O^{k})^0$.
By the tree change (1.7) with total 0, this equals $[A^\mu\times[o^l\times O^k]^\mu]^0$:

$$
\langle ((\mu\, l)_k\, k)_0\,|\,(\mu\,(l\, k)_\mu)_0\rangle
= (-1)^{\mu+l+k}\sqrt{d_k d_\mu}\begin{Bmatrix}\mu&l&k\\k&0&\mu\end{Bmatrix} = (-1)^{2(\mu+l+k)} = 1. \tag{4.3}
$$

Source: derived in §4.2\
Code: `src/dmrg/contraction/product_enumeration.hpp` `enumerate_two_site_products`

### 4.3 The H·v spin factor

`enumerate_two_site_products` lists the products of the bond as
$(O_L, o_1, \mu, o_2, O_R, \text{coefficient})$. Here $O_L$ is a left boundary member of rank
$k_L$, $o_1$ and $o_2$ are local kinds on $p_L$ and $p_R$, $\mu$ is the bond spin after $o_1$,
and $O_R$ is a right member of rank $k_R$. It checks that
$k_L\oplus\text{action}(o_1)=\mu$ and $\mu\oplus\text{action}(o_2)=k_R$ (`couple`), and that
particle number and point group are conserved. By (4.3) each product is
$[A^\mu\times B^\mu]^0$ with $A = [O_L\times o_1]^\mu$ (old block first, (3.3)) and
$B = [o_2\times O_R]^\mu$ (site first, (3.4)). Combining (3.3), (3.4), (4.2) and (4.1) gives
the action on pair tiles:

$$
\psi'_{\text{pair}}(J';L',R') \mathrel{+}= \text{coef}\;F(J'\leftarrow J)\;X_L(L\to L')\,R_R(R\to R')\,\psi_{\text{pair}}(J;L,R), \tag{4.4}
$$

Source: derived in §4.3\
Code: `src/dmrg/plan/action_plan.hpp` `transition`

$$
F = \langle p_L'\|o_1\|p_L\rangle\langle p_R'\|o_2\|p_R\rangle\sum_{M,M'} c(J',M')\;
U(L, M, k_L, l_1, \mu, L', M')\;U(M, R, \mu, l_2, k_R, M', R')\;c(J,M). \tag{4.5}
$$

Source: derived in §4.3\
Code: `src/dmrg/plan/action_plan.hpp` `pair_spin_factor`, `transition`; `src/dmrg/contraction/batched_action.cpp` `batched_action_planner_words`

Equation (4.4) is written per sector pair. The plan's GEMMs contract the degeneracy indices
of $X_L$, $\psi$ and $R_R$. $U$ is (3.2), and it is read from a dense table of `unit_recoupling`
(ranks up to doubled 2). The argument maps in `pair_spin_factor` are
`(lbi, mi, left_rank, pl_rank, middle, lbo, mo)` and
`(mi, rbi, middle, pr_rank, right_rank, mo, rbo)`. These are exactly the left map of (3.3)
on $(L\,p_L)\to M$ and the right map of (3.4) on $(p_R\,R)\to M$. The sum runs over
$M\in(L\otimes p_L)\cap(R\otimes p_R)$, with $c=0$ outside the tile's middle spins.
`transition` multiplies (4.5) by the two local RMEs (§2.2) and sums over the local blocks.

The coefficient is set as follows:

- 1 for products whose coefficients already sit in a boundary complement (§3);
- weight × same-orbital factors (3.6) for pair continuations (§4.4);
- $c_t$ for the residual terms of `centre_residuals`: terms of support 2 or 4 with
  at most one source orbital on each side and at least two on the centre.

The scalar products are $\texttt{scalar\_complement}\otimes 1\otimes 1\otimes\texttt{normal\_scalar}$
and its mirror. Weighted groups first combine members linearly (mixes). That is a linear
combination of operands and adds no spin factor.

### 4.4 Pair and single continuations through the centre

A `pair_complement` on one side closes with the bare pair of the same key. The two legs of
that pair lie on the centre sites or on the other side. `close_pair_at` (left complement,
legs taken left to right with $r$ legs still to the right of the site) and `open_pair_at`
(right complement, with $r$ legs already to the left) choose kinds by the carrier rule of
§2.3 and the words of §3.3:

| legs on site | `close_pair_at` (left complement) | `open_pair_at` (right complement) |
|---|---|---|
| 0 | `fill` if one leg remains beyond, else `identity` | `fill` if one leg was taken before, else `identity` |
| 1, another leg follows | $K=0$: `create_fill`/`destroy_fill`; $K=1$: `…_fill_couple_down` | `create_fill`/`destroy_fill` |
| 1, last leg | `create`/`destroy` | $K=0$: `create`/`destroy`; $K=1$: `…_couple_up` |
| 2 | same-orbital kind of (3.6), right variant, scale = factor | same, left variant |

The bond spin after the first centre site is 0, 1/2 or $K$ when 0, 1 or 2 legs remain
(`rank_for_pair_count`). The product coefficient is the weight times the product of the
same-orbital factors. Single complements continue in the same way. A left single whose
external leg is on the first site uses its continuation kind there and `identity` on the
second site. A leg on the second site gets `fill`, then the kind. A leg beyond the centre
gets `fill`, `fill` and the right `creation`/`annihilation` member. Right singles mirror
this: their own three legs make every centre carrier a `fill`, except that `identity` is
used when four fermions lie to the right.

### 4.5 Diagonal

The preconditioner diagonal is the exact diagonal of (4.4). Only records whose input and
output sector pairs agree, $(L',R')=(L,R)$, and only tiles with $F(J\leftarrow J)\neq0$
contribute:

$$
\operatorname{diag}(J; a, b) = \sum_{\text{products}} \text{coef}\;F(J\leftarrow J)\;X_L(a,a)\;R_R(b,b), \tag{4.6}
$$

Source: derived in §4.5\
Code: `src/dmrg/plan/action_share.hpp` `ActionShare`; `src/dmrg/plan/action_host.hpp` `prepare_action_host`

Here $a$ and $b$ are the left and right degeneracy indices. Mixed operands are formed first,
so (4.6) uses the same combined members as (4.4).

### 4.6 The 64ε zero test

`pair_spin_factor` returns 0 when the sum $F_\Sigma$ of its terms $t_i$ satisfies

$$
|F_\Sigma| \le 64\,\varepsilon\sum_i |t_i| ,\qquad \varepsilon = 2^{-52}. \tag{4.7}
$$

Source: derived in §4.6\
Code: `src/dmrg/plan/action_plan.hpp` `pair_spin_factor`

This test separates exact cancellations, which arise from 9j orthogonality, from true values.
Each term is a product of four factors: two values of $c$ and two values of $U$. Each factor
is within 3 ulp of its exact value, because it is rounded from libwignernj's exact 9j. Three
products and a sum of at most four terms follow, because $M$ and $M'$ take at most two values
each. The first-order error bound is therefore about $15\,\varepsilon\sum|t_i|$. The factor 64
leaves a margin of about four over this bound, so an exact zero computes inside (4.7).

A true nonzero value is far above the threshold. An exact survey of every admissible
argument set of (4.5) with doubled bond spins $\le 10$ found a smallest nonzero ratio
$|F|/\sum|t_i| = 1/330$. Along the worst family the ratio decays like $(2S)^{-2}$
($9.6\times10^{-7}$ at $2S=160$). It would reach $64\varepsilon$ only for bond spins of order
$10^7$. A zero factor drops the transition, which removes the work but changes no other
value. The same rounding argument is behind (2.7).

## 5. Rational constants and signs

§§1–4 derive the irrational values, and every one of them is read from a generated table or
computed by a closed form with a test. This section lists the rational values and signs in
the SU(2) sources that `scripts/check_physics_literals.py` scans:

- `src/dmrg/hamiltonian/`
- `src/dmrg/contraction/`
- `src/dmrg/measurement/su2*` and `src/dmrg/measurement/orb_q_info*`
- `src/dmrg/backend/cuda/`
- `src/dmrg/symmetry/`
- `src/dmrg/tensor/reduced_tensor.cpp` and `src/dmrg/tensor/su2_two_site_tiles.cpp`

### 5.1 Values read from generated tables

`make check-tables` reruns each generator with `--check`, and each table must be
byte-identical to the regenerated one.

| table | generator | content |
|---|---|---|
| `local_operator_table.inc` | `tools/su2_local_oracle/generate_local_operator_table.py` | local RMEs, ranks, actions (§2.2) |
| `lowering_table.inc` | `tools/su2_local_oracle/generate_lowering_table.py` | lowering coefficients (§2.4) |
| `onsite_pair_table.inc` | `tools/su2_local_oracle/generate_conventions.py` | same-orbital factors (3.6) |
| `adjoint_scale_table.inc` | same | adjoint key scales (3.8) |
| `projection_table.inc` | `tools/su2_local_oracle/generate_projection.py` | cut weights (3.9) |
| `transition_table.inc` | `tools/su2_local_oracle/generate_transitions.py` | structural scales (3.11), including the right-scalar scale 1 |
| `orb_q_info_table.inc` | `tools/su2_rdm_codegen/generate_orb_q_info.py` | `one_orbital_map`, `one_orbital_degeneracy` |
| `su2_rdm_tables.inc` | `tools/su2_rdm_codegen` | RDM fusion data and `local_family_adapters` |

Each value is the correctly rounded binary64 of an exact expression. The exact form is given
in a comment or in the JSON manifest.

### 5.2 Closed forms kept in code

| closed form | code | derivation |
|---|---|---|
| $(-1)^{t-s+k}\,(d_t/d_s)^{\pm1/2}$ | `adjoint_factor` | (1.13) |
| $\sqrt{d_ad_fd_hd_i}\,\{9j\}$ | `unit_recoupling` | (3.2) |
| $\sqrt{d_id_a/(d_gd_c)}\times\sqrt{d_gd_hd_cd_f}\,\{9j\}$ | `detail::task_recoupling`, `mod_coupling` | (3.5) |
| $(-1)^{L+p_L-M}d_Md_J\,\{9j\}$ | `su2_pair_recoupling_coefficient` | (4.1) |
| Jordan–Wigner carrier parity (`fill` when an odd number of fermionic factors lie to the right) | `finish_term`; `src/dmrg/measurement/su2_rdm_candidates.cpp` | §2.3 |
| Koszul sign: the stored odd/odd $-1$ is applied only when both leaves are odd | `apply_adjacent_braid` | `tools/su2_rdm_codegen/GENERIC_SU2_RDM_CONVENTIONS.md` §3 |
| half mutual information $(S_i+S_j-S_{ij})/2$ | `src/dmrg/measurement/orb_q_info.cpp` | definition of `OrbQInfo::mutual_info` |
| $64\varepsilon\sum\lvert c_i\rvert$ zero test | `cancelled` | (2.7), §4.6 |
| $d_j = 2j+1$, written `spin_twice + 1` | throughout | definition |

The integer phase of `adjoint_factor` is evaluated from the even integer
$t-s+k$ (doubled), and its `? 1.0 : -1.0` is annotated `physics-literal`.

### 5.3 Values that are not physics constants

These need no table:

- **Structural values.** The remaining `1.0` and `1` values are:
  - GEMM `alpha` and `beta`, accumulator start values, and `axpy` weights;
  - the scale of a step that applies no transform;
  - carrier and fill steps;
  - the unit weight of a resident complement;
  - the unit edges of the two-site leg factorization;
  - the distinct-orbital pair ratio $\beta=1$ of (3.10) (`pair_basis_ratio`).
- **Quantum-number bookkeeping.** Particle-number arithmetic is not a coefficient. This
  covers `-external_particle_delta`, pair fluxes $\pm2$, leaf deltas $\pm1$, `pair_delta_at`,
  and the rank offsets of the recoupling tables (`largest + 4`).
- **Engineering values.** Each one carries a `numeric-literal:` reason:
  - invariant tolerances: `coefficient_tolerance` ($10^{-12}$, §3.6–3.7) and
    `orthogonality_tolerance` ($10^{-11}$, §4.1);
  - the numerical-rank cutoff of `cut_rank`;
  - flop counts (`flops_per_multiply_add`);
  - stream and lane counts;
  - the measurement validation tolerances in `orb_q_info.cpp`.

  A repeated tolerance is a named `constexpr` with one annotation.

### 5.4 Lint rule

`scripts/check_physics_literals.py` runs in pre-commit and as ctest `vibemaquis_physics_literals`.
It lexes C++ tokens, including comments, strings, raw strings and every numeric-literal
spelling. In the scoped sources it applies these rules:

- It rejects `sqrt`, `sqrtf`, `sqrtl` or `std::sqrt` of a literal constant expression, the
  `M_SQRT*` and `std::numbers` irrational constants, and decimal literals with six or more
  significant digits. A `// physics-literal: <test or derivation>` annotation admits them.
- It rejects every other floating literal whose value is not 0 or 1, and a unary minus on a
  floating 1. A `// numeric-literal: <reason>` or `physics-literal` annotation admits them.
  The annotation must be on a line of the construct, or in the comment block directly above it.
- It does not lint integer factors and signs (`2 * x`, `x / 2`, `? 1 : -1`), because a lexer
  cannot tell them apart from index and quantum-number arithmetic. This inventory covers them.

## 6. MPS initialization and truncation

### 6.1 Charges and multiplet counts

A charge is $q=(S_q,N_q,\Gamma_q)$: spin, particle number, and abelian point-group irrep. In the code it is `ReducedCharge`, which stores $2S$. Write $d_q = 2S_q+1$. The fusion $q\otimes s$ is the set $\{(S,\,N_q+N_s,\,\Gamma_q\Gamma_s) : S=|S_q-S_s|,\dots,S_q+S_s\}$. A left charge $q$ and a right charge $r$ are *compatible* with the target $t$ when $N_q+N_r=N_t$, $\Gamma_q\Gamma_r=\Gamma_t$ and $(S_q,S_r,S_t)$ satisfy the triangle rule. Site $k$ ($0\le k<n$) carries sectors $s$ with multiplicity $m_s$. Cut $k$ separates sites $<k$ from sites $\ge k$.

The number of left multiplets of charge $q$ (prefix counts $P_k$) and of right multiplets (suffix counts $S_k$), both starting from the vacuum $v=(0,0,\Gamma_0)$, are

$$P_0=\{v:1\},\qquad P_{k+1}(q')=\sum_{q\in P_k}\sum_{s\in k}[q'\in q\otimes s]\,P_k(q)\,m_s \tag{6.1}$$

$$S_n=\{v:1\},\qquad S_k(q')=\sum_{q\in S_{k+1}}\sum_{s\in k}[q'\in q\otimes s]\,S_{k+1}(q)\,m_s \tag{6.2}$$

Source: derived in §6.1. Each multiplet of the block extended by one site is a distinct coupling path (block multiplet, site multiplet, total spin).\
Code: `src/dmrg/tensor/initial_bonds.cpp` `extend_block`, `exact_su2_sector_dimension`

$P_n(t)$ is the number of target multiplets. The code uses it to bound the root count. Counts are unsigned 128-bit integers that saturate at $2^{128}-1$. Saturation commutes with sums, products and minima of nonnegative counts, so every result below the maximum is exact.

### 6.2 Exact bond bound

In the reduced Schmidt decomposition at cut $k$ (§6.6), sector $q$ is a matrix. Its rows are the $P_k(q)$ left multiplets. Its columns are the right multiplets $r$ that couple with $q$ to the target, and each compatible $r$ couples in exactly one way. Its rank is therefore at most

$$d_k(q)=\min\Bigl(P_k(q),\ \sum_{r\in S_k,\ r\ \text{compatible with}\ q}S_k(r)\Bigr),\qquad T_k=\sum_q d_k(q). \tag{6.3}$$

Source: derived in §6.2.\
Code: `src/dmrg/tensor/initial_bonds.cpp` `exact_cut`, `build_exact_topology`, `make_su2_legal_bond_capacities`

A checkpoint whose bonds exceed $d_k(q)$ is rejected.

### 6.3 Initial share of the bond dimension

With `init_method = InitMethod::random` (`dmrg.init.method = "random"`), the initial cap $M$ is the first `max_bond_dims` entry and counts multiplets. Let $Q$ be the number of sectors at cut $k$ with $d_q>0$. Then:
- if $T\le M$, $D_q=d_q$;
- if $Q\ge M$, $D_q=1$;
- otherwise, with $E=M-Q$, $a_q=d_q-1$, $Z=T-Q$, and $\mathcal R$ the $R=E-\sum_q\lfloor Ea_q/Z\rfloor$ sectors with the largest remainders $(Ea_q)\bmod Z$ (ties broken in charge order):

$$D_q = 1+\Bigl\lfloor\frac{E\,a_q}{Z}\Bigr\rfloor+[\,q\in\mathcal R\,]. \tag{6.4}$$

Source: derived in §6.3. Convention: largest-remainder (Hamilton) apportionment of the excess over one state per sector.\
Code: `src/dmrg/tensor/initial_bonds.cpp` `dmrg_detail::allocate_cut_dimensions`, `wide_multiply_divide`, `dmrg_detail::allocate_initial_bond_sectors`

The remainders sum to $RZ$, so $\sum_q D_q=M$. A sector in $\mathcal R$ has a nonzero remainder, and $E<Z$ gives $\lfloor Ea_q/Z\rfloor<a_q$, so $1\le D_q\le d_q$. The product $Ea_q$ is computed exactly in 192 bits, so the share does not depend on the platform.

With `init_method = InitMethod::occ` (`dmrg.init.method = "occ"`), the user supplies $n_i\in[0,2]$ in FCIDUMP orbital order. The occupations follow every orbital permutation, including Fiedler ordering. Set $f_i=n_i/2$. Independent spins give the maximum-entropy local reduced weights constrained by $n_i$:

$$a_i(0,0,\mathbf1)=(1-f_i)^2,\quad a_i(1,\tfrac12,\Gamma_i)=f_i(1-f_i),\quad a_i(2,0,\Gamma_i^2)=f_i^2.$$

The singly occupied doublet is one reduced sector: its weight is that of one spin projection, **not** $2f_i(1-f_i)$. Weighted prefix and suffix tables $A_L,A_R$ start with vacuum weight one and use (6.1)–(6.2), replacing $m_s$ with $a_i(s)$; each allowed spin coupling contributes once. At cut $k$, condition on the target:

$$\widetilde w_k(q)=A_L(q)\sum_{r:\,t\in q\otimes r}A_R(r),\qquad w_k(q)=\frac{\widetilde w_k(q)}{\sum_{q'}\widetilde w_k(q')}.$$

There is no extra $(2S_q+1)$ factor. The length must be NORB, values finite and in $[0,2]$, and $|\sum_i n_i-N|\le10^{-8}\max(1,N)$ (floating-point consistency, not a physics tolerance). The target must have nonzero prior weight. Logarithmic tables preserve positive support without an empirical cutoff.

Reserve a complete vacuum-to-target fusion path of positive weight, maximizing $\prod_i a_i(s_i)$; ties use lexicographic charge-path order. With $b_q=1$ on that path and zero elsewhere, and exact capacities $c_q=d_k(q)$, choose $\lambda$ so that

$$x_q=b_q+\min(c_q-b_q,\lambda w_q),\qquad \sum_q x_q=\min\left(M,\sum_{q:\,w_q>0\ \mathrm{or}\ b_q=1}c_q\right).$$

Zero-weight sectors receive nothing unless reserved. Capped proportional water filling computes the quotas; floor each quota and distribute the remainder by largest fractional part, ties in charge order. Capacities, budget sums and residual counts use integer arithmetic; weights and fractional quotas use floating point. The reserved path prevents disconnected rounding. Apply the same rank fixed point (§6.4), random filling and seeds (§6.5). Every fresh ground, sequential-root and state-averaged start uses this rule; restarts reject occupation initialization and validate their structure solely against exact capacities. Integer closed-shell occupations restrict the prior to the determinant path; no occupation smearing or neighbour-sector expansion is added.

Source: independent-site occupation initialization is described by Zhai et al., *J. Chem. Phys.* **159**, 234801 (2023), §II.A.6, [arXiv:2310.03920](https://arxiv.org/abs/2310.03920). The SU(2) conditioning and connected capped allocation above are derived here from §6.1–§6.3.\
Code: `src/dmrg/tensor/initial_bonds.cpp` `local_log_weight`, `extend_weights`, `build_occupation_prior`, `conditioned_log_weights`, `allocate_occupation_cut`, `validate_init_occ`; `src/dmrg/run/scalar_dmrg.cpp` `prepare_su2_dmrg`

### 6.4 Site-rank fixed point

A site tensor maps $B_k\otimes(\text{site }k)$ onto $B_{k+1}$, so no sector can be larger than what its neighbour can reach:

$$B_{k+1}(q)\le\sum_{p\in B_k}\sum_{s\in k}[q\in p\otimes s]\,B_k(p)\,m_s,\qquad B_k(q)\le\sum_{s\in k}\sum_{r\in q\otimes s,\ r\in B_{k+1}}m_s\,B_{k+1}(r). \tag{6.5}$$

Source: derived in §6.4.\
Code: `src/dmrg/tensor/initial_bonds.cpp` `lower_from_left`, `lower_from_right`, `make_charge_legal_bonds`

Start from (6.4), or the occupation-conditioned allocation of §6.3. Repeat left-to-right and right-to-left passes that lower every sector to its bounds and drop the sectors that reach zero, until nothing changes. Both bounds are monotone in the bonds, so the iteration descends to the greatest fixed point below the initial allocation whatever the order.

### 6.5 Random sites and canonical form

Site $k$ is filled with independent $\mathcal N(0,1)$ entries from `std::mt19937_64` seeded with

$$s_k = s + \gamma\,(k+1)\bmod 2^{64},\qquad \gamma=\texttt{0x9e3779b97f4a7c15}=\lfloor 2^{64}/\varphi\rfloor . \tag{6.6}$$

Source: derived in §6.5. Convention: one golden-ratio stride per site, so every site draws from its own stream.\
Code: `src/dmrg/tensor/initial_bonds.cpp` `site_seed_stride`, `initialize_canonical_mps`; `src/dmrg/tensor/mps.cpp` `MpsTensor::fill_random`

The sites then take mixed-canonical form [Sch11] around the centre $c$. Sites $<c$ are left-normalized by a block QR, in increasing order. Sites $>c$ are right-normalized by a block LQ, in decreasing order. The gauge factors are discarded and the centre stays unnormalized.

### 6.6 Reduced normalization and multiplet weights

Convention: plain Clebsch–Gordan coupling from left to right, the same as McCulloch and Gulácsi 2002 [MG02], Eq. (1). A site tensor $A[\sigma,l\alpha;r\beta]$ defines the states

$$|r\beta,m_r\rangle=\sum_{\sigma l\alpha}\sum_{m_l m_\sigma}\langle j_l m_l\,j_\sigma m_\sigma|j_r m_r\rangle\,A[\sigma,l\alpha;r\beta]\,|l\alpha,m_l\rangle|\sigma m_\sigma\rangle . \tag{6.7}$$

Source: McCulloch and Gulácsi 2002 [MG02], Eq. (1).\
Code: `src/dmrg/tensor/mps.hpp` `MpsTensor`

The code normalizes reduced blocks with no dimension factors. The right-paired matrix is a pure reshape of the stored tensor:

$$\sum_{\sigma l\alpha}A[\sigma,l\alpha;r\beta]A[\sigma,l\alpha;r\beta']=\delta_{\beta\beta'},\qquad \sum_{\sigma r\beta}B[l\alpha;\sigma,r\beta]B[l\alpha';\sigma,r\beta]=\delta_{\alpha\alpha'} . \tag{6.8}$$

Source: derived in §6.6.\
Code: `src/dmrg/tensor/mps.cpp` `MpsTensor::left_normalize`, `MpsTensor::right_normalize`, `MpsTensor::right_paired`

*Left side.* At fixed $(j_l,j_\sigma)$ the Clebsch–Gordan matrix is orthogonal. By induction from the vacuum, (6.8) therefore makes the left states (6.7) orthonormal for every $m$.

*Right side.* Fix the target multiplet $|\Psi_{SM}\rangle$, $M=-S,\dots,S$, and average over $M$ as in the projection-summed density matrix of [MG02], Eq. (3). Every right-block state $|R^{(M)}_{\beta,m}\rangle$ attached to bond multiplet $\beta$ (spin $j$; the dual states $\Phi_{jm}$ of §1.5) has the averaged Gram matrix

$$\bar G_j(\beta m;\beta'm')=\frac1{2S+1}\sum_M\langle R^{(M)}_{\beta m}|R^{(M)}_{\beta'm'}\rangle=\frac{\delta_{\beta\beta'}\delta_{mm'}}{2j+1}. \tag{6.9}$$

Source: derived in §6.6.\
Code: `src/dmrg/tensor/mps.cpp` `MpsTensor::right_normalize`

Proof by induction from the right end. At the target bond $\bar G=\frac1{2S+1}\sum_M\delta_{mM}\delta_{m'M}=\delta_{mm'}/(2S+1)$. Projection conservation forces $m=m'$. For one site with right-normalized $B$, the recursion gives

$$\bar G_{j_l}=\delta_{mm'}\sum_{\sigma r\beta}B\,B'\,\sum_{m_\sigma}\langle j_l m\,j_\sigma m_\sigma|j_r,m+m_\sigma\rangle^2\frac1{2j_r+1}.$$

The inner sum equals $(2j_r+1)/(2j_l+1)$ for every $m$. By the second identity of (1.4), each coefficient is $\pm\sqrt{d_{j_r}/d_{j_l}}\,C^{j_l,-m}_{j_r,-m-m_\sigma,\,j_\sigma m_\sigma}$, and the squares of these sum to 1 over $m_\sigma$ (orthonormality of the coupled state $|j_l,-m\rangle$). With (6.8) this gives $\delta_{\alpha\alpha'}\delta_{mm'}/(2j_l+1)$. The two-site columns $c=(\sigma_2,r\beta)$ follow by the same step with $B$ the identity.

Let $\Psi_q[a,c]$ be the reduced two-site block with centre charge $q$: rows are left states (orthonormal for each $m$), columns are right states, and $\Psi_q=U\Sigma V^{\mathsf T}$. Then (6.9) gives

$$\langle\Psi_{SM}|\Psi_{SM}\rangle=\sum_q\|\Psi_q\|_F^2,\qquad \bar\rho_L=\bigoplus_q\Psi_q\Psi_q^{\mathsf T}\otimes\frac{\mathbb 1_{2j_q+1}}{2j_q+1}. \tag{6.10}$$

Source: derived in §6.6. This is the reduced density matrix of [MG02], Eq. (7), normalized here.\
Code: `src/dmrg/tensor/two_site.cpp` `TwoSiteTensor::split`

The first identity holds for each $M$ separately, because the norm is the expectation of the scalar operator $\mathbb 1$ and does not depend on $M$ (Wigner–Eckart). A left singular multiplet with value $\sigma_k$ is an eigenvalue $\sigma_k^2/(2j_q+1)$ of $\bar\rho_L$, repeated $2j_q+1$ times. Its total weight, with no factor $(2S+1)$ or $(2j_q+1)$ and for every target spin $S$, is therefore

$$w_k=\sigma_k^2 . \tag{6.11}$$

Source: derived in §6.6.\
Code: `src/dmrg/tensor/two_site.cpp` `select_singular_candidates`

Let $\Pi$ be the projector onto a set of kept multiplets with all their $m$ components. $\Pi$ is SU(2)-invariant, so $\langle\Psi_{SM}|\Pi|\Psi_{SM}\rangle=\sum_{\rm kept}\sigma_k^2$ for every $M$.

Convention: the bond dimension $D$ counts multiplets. For a fixed number of multiplets, keeping the largest $w_k$ minimizes the discarded weight. By (6.10) the reduced Frobenius norm is the physical norm, so truncating the reduced SVD is the best approximation with that many multiplets (Eckart and Young 1936 [EY36]).

The shared reduced-tensor Frobenius norm evaluates BLAS `dnrm2` on each block in chunks
of at most `INT_MAX` entries and combines their norms with `hypot`. One-entry chunks use
`abs`. Empty storage returns zero; explicit input checks make NaN take precedence over
infinity regardless of BLAS behavior. Finite tiny or huge entries avoid the underflow or
overflow of a direct sum of squares, though the norm itself can overflow if unrepresentable.

Source: scaled Euclidean norm and hypotenuse accumulation.\
Code: `src/dmrg/tensor/reduced_tensor.cpp` `frobenius_norm`

### 6.7 Truncation rule

All singular values of all centre blocks are sorted together: by decreasing $\sigma$, then charge order, then ordinal. Let $\varepsilon$ be `discarded_weight_cutoff` and $p$ the number of positive values. The required rank is the smallest $n_\varepsilon\ge 1$ (or $p$ when $\varepsilon=0$) with

$$\sum_{i>n_\varepsilon,\ \sigma_i>0}\sigma_i^2\ \le\ \varepsilon\sum_{i}\sigma_i^2 , \tag{6.12}$$

$$n=\min\bigl(\max(n_\varepsilon,D_{\min}),\ N_{\rm cand},\ D_{\max}\bigr),\qquad \delta=\frac{\sum_{i>n}\sigma_i^2}{\sum_i\sigma_i^2},\qquad W=\sum_{i>n}\sigma_i^2 . \tag{6.13}$$

Source: Legeza, Röder and Hess 2003 [LRH03]. Eq. (5) defines the truncation error $1-\sum_{\rm kept}\omega_\alpha$, equal to $\delta$ for a normalized state. §III.A keeps states until the neglected weight is at most a threshold. §III.B keeps zero-weight "virtual states" up to $M_{\min}$. Here $\omega=\sigma^2$ by (6.11).\
Code: `src/dmrg/tensor/two_site.cpp` `select_singular_candidates`, `truncation_results`

$D_{\min}$ and $D_{\max}$ are the scheduled `min_bond_dims` and `max_bond_dims` entries for the sweep. LRH03 applies $M_{\min}$ only in the first two sweeps. Here the floor applies whenever it is scheduled. Zero singular values come last, so they fill the floor. $N_{\rm cand}$ counts eligible singular values. With $K$ averaged roots, sweep splits cap each sector at
$\min(P_k(q), K S_k(q))$ for a left-to-right shared prefix, and
$\min(K P_k(q), S_k(q))$ for a right-to-left shared suffix. Here $P$ counts
physical prefix states and $S$ target-compatible suffix states (§6.2). All roots
currently share one target, so $K S$ is the sum of their compatible suffix counts;
$K=1$ gives the single-root rule. Multiply before the minimum and before saturating
counts at `SIZE_MAX`; multiplying the single-root minimum is not this bound.
Absent sectors contribute none. The grown-side product basis also bounds the candidate
count. Thin SVD also limits candidates to the local factorization shape.
Zero-weight virtual states fill the scheduled floor only within these capacities.
Equal minimum and maximum request fixed D wherever the capacity permits it.
One topology is built per prepared problem and supplies sector dimension, legal initial
bonds, every root seed, and capacities for all needed root counts. Preparation and run
orchestration use the same root-count helper. The derived tables are reused by all
sweep drivers, including sequential excited roots. Each cut computes
both directional bounds in one pass; a single-root problem stores only the prefix
table because its suffix bound is identical.
The checkpoint loader builds the topology once too. State-averaged checkpoints must
have their center at a sweep endpoint (0 or L-1); an interior center is rejected. It
uses prefix bounds to the left of the center and suffix bounds to its right. The update is flagged `maximum_limited` when $n_\varepsilon>D_{\max}$, and the actual $\delta$ is reported. The sums are formed in units of $\sigma_1$ to avoid overflow. A left-to-right split keeps $U$ on the left and moves $\Sigma V^{\mathsf T}$ right. A right-to-left split keeps $V^{\mathsf T}$ and moves $U\Sigma$ left.

The selection cutoff uses only eligible candidates: with eligible weight $T_e$ and
eligible discarded weight $W_e$, it budgets $W_e/T_e$ (zero for $T_e=0$).
Capacity-excluded weight $C$ does not consume that budget. Split diagnostics cover
all squared singular values, including excluded weight. The reported fraction can
therefore exceed the selection cutoff because of mandatory capacity exclusions.
Selection fails when no positive eligible value remains. Retained-root Gram
validation also rejects a physically zero or rank-deficient root set.

The separate per-update `capacity_discarded_weight` records $C$. For SVD and pair
splits it sums excluded squared singular values; it can be nonzero without noise,
for example when starting from a shared-root checkpoint whose local rank exceeds the
single-root capacity. In a noise-free single-root sweep with orthonormal environments,
the local rank is bounded by the two-sided capacity, so excluded weight is at most
roundoff. Shared roots
report the same ensemble value. It does not replace physical projection loss in the
Rayleigh check. `maximum_limited` continues to describe the scheduled D maximum only.

### 6.8 State-averaged split

Roots $\Psi_k$ with weights normalized to $\hat w_k=w_k/\sum_l w_l$ share one bond basis. Per centre block, the code decomposes $X_q$ (blocks stacked vertically for a right-to-left split). By (6.10), $X_qX_q^{\mathsf T}$ is the reduced form of the ensemble $\sum_k\hat w_k\bar\rho_L^{(k)}$, so its squared singular values are multiplet weights and (6.12)–(6.13) select the kept multiplets. Each root keeps the shared $U_{\rm kept}$ and gets its own right factor $U_{\rm kept}^{\mathsf T}\Psi_k$, with the reported loss $W_k$:

$$X_q=\bigl[\sqrt{\hat w_1}\,\Psi_{1,q}\ \big|\ \cdots\ \big|\ \sqrt{\hat w_K}\,\Psi_{K,q}\bigr],\qquad X_qX_q^{\mathsf T}=\sum_k\hat w_k\Psi_{k,q}\Psi_{k,q}^{\mathsf T}, \tag{6.14}$$

$$W_k=\|\Psi_k\|^2-\|U_{\rm kept}^{\mathsf T}\Psi_k\|^2,\qquad \delta_k=W_k/\|\Psi_k\|^2 . \tag{6.15}$$

Source: derived in §6.8.\
Code: `src/dmrg/tensor/two_site.cpp` `TwoSiteTensor::split_state_avg`, `detail::state_avg_singular_value`, `detail::checked_projection_loss`, `canonicalize_shared_vectors`

For an $m\times n$ stacked block, the numerical rank threshold is
$\max(m,n)\epsilon_{\rm mach}\sigma_{\max}$ in singular values, where $\sigma_{\max}$
is the global largest singular value across all stacked blocks. This clips sectors
containing only roundoff relative to the full operator. The discarded-weight
cutoff (6.12) then decides physical truncation. Tiny normalized root weights can
fall below the shared SVD rank threshold; the retained-root Gram check rejects
a split that has lost an entire root.

Source: FP64 rank convention.\
Code: `src/dmrg/tensor/two_site.cpp` `TwoSiteTensor::split_state_avg`, `detail::state_avg_singular_value`

Singular values form a degenerate cluster only when their separation is at most
$64\epsilon_{\rm mach}$ times the cluster's largest singular value; there is no unit-scale
floor for small spectra. Within a degenerate cluster, state-averaged singular vectors use the same
construction as the Davidson projected problem (§7.1). For an orthonormal cluster
$V\in\mathbb R^{n\times k}$, column-pivoted Householder QR (`DGEQP3`) gives
$V^{\mathsf T}\Pi=QR$. `DORGQR` forms $Q$ and the replacement basis is $VQ$.
It spans the original eigenspace and costs $O(nk^2)$ work with $O(nk)$ storage;
no full $n\times n$ projector is formed. `orient_positive` makes the largest-magnitude
entry of each vector positive, preferring the first coordinate on an exact sign tie,
for both singleton and larger clusters. Pivot ties follow LAPACK's own order.
Provider and device-count gauge differences are accepted; a shared sign rule does not
promise identical vectors across floating-point reduction orders.

Source: pivoted Householder QR identity above; LAPACK `DGEQP3`, `DORGQR`; project sign convention.\
Code: `src/linalg/dense_factorization.cpp` `canonical_eigenspace`;
`src/linalg/orientation.hpp` `orient_positive`;
`src/dmrg/tensor/two_site.cpp` `canonicalize_shared_vectors`;
`src/solver/davidson.hpp` `davidson_detail::canonicalize_clusters`

### 6.9 Noise

Positive `dmrg.sweeps.noise[s]` applies the random-wavefunction correction in §11
before the ordinary split. Every root follows the same host-vector path.

The independent stability probe (§7.6) starts from Gaussian entries in the reduced pair basis,
which keep $(N,S,\Gamma)$ exact, with $g_i\sim\mathcal N(0,1)$:

$$g\ \text{from}\ \texttt{mt19937\_64}\bigl(s_0+\gamma(b+1)+\gamma' s\bigr),\qquad \gamma'=\texttt{0xbf58476d1ce4e5b9}. \tag{6.17}$$

Source: seeded probe convention.\
Code: `src/dmrg/run/su2_sweep_driver.cpp` `normal_vector`;
`src/dmrg/run/su2_sweep_support.hpp` `bond_engine`;
`src/dmrg/run/su2_sweep_route.hpp` `Su2SweepRoute::end_bond`

Sweep convergence (7.9) is tested only on sweeps after the last positive prefactor.
Code: `src/dmrg/run/noise_schedule.hpp` `noise_sweeps`, `converging_sweeps_after_noise`

### 6.10 CI-DEAS

`init_method = InitMethod::ci_deas` (`dmrg.init.method = "ci_deas"`) replaces the environment at every pair $(i,i+1)$ of
**only the first left-to-right directional sweep**. The optimized prefix is retained.
The pilot uses the Fiedler pre-run policy (same target, seed, backend, first two noise
entries, no stability or extrapolation, first round-trip check, and
`min(system.fiedler_bond_dim, max(bond_dims.max))` multiplets). With Fiedler ordering,
its single-orbital entropies are retained in input order alongside the mutual-information
permutation; otherwise the same pilot measures `orb_q_info` in the requested chain order.
Descending entropy, with original orbital index as tie-breaker, supplies the activation
priority separately from chain order.

Source: Legeza and Sólyom 2003 [LS03], §V.A; Barcza et al. 2011 [BLMR11], §III.7\
Code: `src/dmrg/api/dmrg.cpp` `resolve_opts`, `DMRGFrontendAccess::fiedler_order`

The deterministic reference minimizes $\sum_p n_p h_{pp}$ over legal occupation/spin
paths with the target $(N,S,\Gamma)$. A dynamic programme advances cumulative charges
through physical orbitals in **original input order**, retaining the least-cost path
per charge. Exact energy ties prefer lexicographically larger occupations at earlier
input orbitals, then lexicographically smaller intermediate doubled spins. The result
is mapped to calculation order. There is no mean-field iteration; nontrivial-irrep
singlets may require singly occupied orbitals coupled to zero spin.

Source: project reference policy (adaptation, **not** the papers' HF prescription)\
Code: `src/dmrg/tensor/ci_deas.cpp` `ci_deas_reference`

At each pair the environment covers $i+2,\ldots,L-1$. Initially all its occupations
are frozen at the reference. Activate suffix orbitals in priority order. A configuration
path has independent counters $h=\sum_p\max(n_p^{ref}-n_p,0)$ and
$a=\sum_p\max(n_p-n_p^{ref},0)$, each at most the excitation level (default 2).
These are **environment-only** restrictions: $h$ and $a$ need not be equal and the
renormalized system is not assigned an excitation class. All compatible intermediate
SU(2) spins are included, even for frozen single occupations. Dynamic-programming
counts indexed by `(site, cumulative charge, holes, particles)` saturate above every
useful dimension. Only selected paths are enumerated. Within a charge their deterministic
order prefers reference occupations, then larger occupation, then smaller spin at each site.

Source: Szalay et al. 2015 [S+15], §4.4.7, Eq. (196); [BLMR11], §III.7\
Code: `src/dmrg/tensor/ci_deas.cpp` `Paths`, `ci_deas_environment`

Here $D$ is the first bond cap, $M_{start}=D$, $M_l$ counts retained prefix multiplets,
and $M_r=\max(M_l,D)$. Selected path quotas grow round-robin in charge order up to
$M_r$. For the actual pair layout compute

$$R=\sum_q\min(r_q,c_q),\quad r=(\sigma_i\otimes L_i),\quad
c=(\sigma_{i+1}^{\dagger}\otimes E_{i+2}).$$

After the scalar target, grow only sectors whose next path increases $R$. If either
target is unavailable, activate more orbitals; after all are active, raise the excitation
restriction one level at a time. Stop when $M_r$ and
$R\ge\min(D,R_{unrestricted})$ are met, or the entire compatible suffix is included.
$R_{unrestricted}$ uses the **preserved prefix**, not an imagined full system block.
Counts saturate at least at the sum of row dimensions, so this rank remains exact.
Endpoint spaces below $M_r$ are accepted only after the full-space fallback.
This guarantees candidate capacity, not nonzero Schmidt weights or convergence.

Source: scalar target [BLMR11], §III.7; full-space endpoint fallback [LS03], §V.A;
sector-resolved rank enforcement and automatic CI-level growth are **project SU(2)
adaptations beyond the published scalar rule**\
Code: `src/dmrg/tensor/ci_deas.cpp` `ci_deas_capacity`, `ci_deas_environment`

Identical tails merge into a routing MPS. Each tensor maps an incoming cumulative
prefix-charge/ordinal to a distinct `(physical, outgoing charge/ordinal)` column, with
entry one; all other entries vanish. Rows at a fixed incoming charge are disjoint unit
vectors, so $BB^T=I$ exactly in the reduced right-paired convention of (6.8)–(6.10).
The terminal bond is the target charge, not a physical suffix charge. After the previous
split and outward gauge transfer, join the carried centre with the next site of the
old suffix. At the new pair's right cut, let $t_a$ and $u_b$ be the old and new tails,
including every cumulative charge from that cut through the target. Their overlap is
$O_{ba}=\delta_{u_b,t_a}$: orthogonal SU(2) coupling paths match exactly, including
intermediate spins and point-group charges. Obtain each tail's ordinal by the same
first-encounter order and tail merging as the routing construction. Remap the next
site's right columns by this sparse matching; the carried centre and optimized prefix
keep their bases. No contraction over the suffix is needed.

For the normalized incoming two-site vector $g$, use $\widetilde g=Og$ and normalize
by $r=\|\widetilde g\|_2$. The implementation divides the projected norm by the
incoming norm, removing the previous split's truncation loss from $r$. Thus $r^2$ is
the retained probability. If the unnormalized projected norm is below
`std::numeric_limits<double>::min()` (including zero), or at the first step with no prior CI
routing suffix, recreate the two centre tensors with compatible middle ranks and
the existing deterministic random values. No separate CI eigensolve is performed.

Source: project routing representation of the selected CI-DEAS space; normalization §6.6\
Code: `src/dmrg/tensor/ci_deas.cpp` `routing`, `install_ci_deas`

Before `merge`, join outstanding planning, discard obsolete right states/templates,
and reconstruct the current right operator boundary from the vacuum through the
ordinary symbolic/planned steps and backend `step/keep/expand` machinery. Preserve the
moving left state and previously stored left boundaries. CPU and CUDA execute the
same sequence; MPI ranks build the same deterministic path space and issue backend
operations in identical order. The existing prepare/solve/split/gauge/advance follows.
Reverse and subsequent sweeps use the ordinary boundaries without replacement.

Source: project integration of [LS03]/[BLMR11] with this engine\
Code: `src/dmrg/run/planned_sweep.cpp` `replace_suffix`;
`src/dmrg/run/su2_sweep_driver.cpp` `SweepDriver::run`

YAML `timing.preparation.ci_deas_pilot_wall_seconds` includes pilot measurement.
Each first-sweep `timing.update_phases[].ci_deas` reports $R$, unrestricted capacity,
selected environment size, activated site indices, level used, `guess` (`projected` or
`random`), `projected_guess_norm` ($r$, zero for a random start), environment time and
synchronized boundary time. If Fiedler supplies the pilot, its time is also the orbital
ordering time: these are overlapping attributions, not additive costs. Environment
and boundary time are included in update wall time (its unattributed portion).
Frozen empty/double orbitals still use ordinary operator contractions: the analytical
frozen-orbital elimination of [S+15] §4.4.7 is not implemented.

Source: project telemetry and current implementation limit\
Code: `src/dmrg/runtime/telemetry.hpp` `CiDeasStepRecord`;
`src/io/result_record.cpp` `dmrg_result_to_yaml`

## 7. Eigensolver

Each local update finds the lowest $K$ eigenpairs of the real symmetric two-site operator $H$ on the reduced pair basis. By (6.10) the plain dot product of that basis is the physical inner product. $D_i$ is the diagonal of $H$. Constraints, when present, enter through the orthogonal projector $P$ of §7.5; otherwise $P=\mathbb 1$. The host and CUDA solvers run the same algorithm.

### 7.1 Subspace and Ritz pairs

The basis $V=[v_1,\dots,v_d]$ is kept orthonormal: two passes of Gram–Schmidt, then $P$, then normalization. The images $w_i=PHv_i$ are cached. Ritz pairs come from

$$G=\tfrac12\bigl(V^{\mathsf T}W+W^{\mathsf T}V\bigr),\quad Gy_k=\theta_ky_k,\quad x_k=\frac{PVy_k}{\|PVy_k\|},\quad r_k=P\,(Hx_k-\theta_kx_k). \tag{7.1}$$

Source: Davidson 1975 [Dav75] (subspace iteration with diagonal-preconditioned residual corrections). The projected form is derived in §7.5.\
Code: `src/solver/davidson.hpp` `davidson_lowest`, `davidson_detail::orthonormalize`

Degenerate projected eigenvector clusters use the shared pivoted Householder construction
of §6.8: `DGEQP3` on the transposed cluster, `DORGQR`, multiplication by the original
basis, and `orient_positive`. It costs $O(nk^2)$ for extent $n$ and cluster size $k$.
Exact pivot ties follow LAPACK, and gauge differences between device counts are accepted.
The host-byte admission bound includes the projected cache/matrix, eigenvalues, cluster
work/result and tau arrays, the native pivot permutation, and the larger queried optimal
`DGEQP3`/`DORGQR` workspace. A capacity-one singleton needs no QR workspace.

Source: shared QR construction in §6.8; live-buffer upper bound and LAPACK workspace queries.\
Code: `src/linalg/dense_factorization.cpp` `canonical_eigenspace`;
`src/solver/davidson.hpp` `davidson_detail::canonicalize_clusters`;
`src/dmrg/tensor/two_site.cpp` `canonicalize_shared_vectors`;
`src/solver/eigensolver.hpp` `davidson_projected_host_bytes`;
`src/linalg/host_backend.cpp` `pivoted_qr_workspace_bytes`

The solve fails if $V^{\mathsf T}W$ is asymmetric by more than $10^{-10}\max(1,\max|G_{ij}|)$. A vector whose norm after orthogonalization is at most $64\,\epsilon_{\rm mach}\max(1,\|v\|_{\rm before})$ counts as collapsed. The initial vectors are the current two-site state, or the current roots.

### 7.2 Correction vector

Take $H^{(0)}=\operatorname{diag}(D)$. The correction for each unconverged root is Olsen's:

$$t=(D-\theta)^{-1}\bigl(-r+\epsilon\,x\bigr),\qquad \epsilon=\frac{x^{\mathsf T}(D-\theta)^{-1}r}{x^{\mathsf T}(D-\theta)^{-1}x}. \tag{7.2}$$

Source: Olsen, Jørgensen and Simons 1990 [OJS90], Eqs. (6)–(7), with $C^{(0)}=x$, $E^{(0)}=\theta$, $(H-E^{(0)})C^{(0)}=r$, $E^{(1)}=\epsilon$.\
Code: `src/solver/local_linear_algebra.hpp` `DiagonalOlsenPreconditioner`, `jacobi_correction_value`

The code forms $u=r\oslash\Delta$ and $z=x\oslash\Delta$ with $\Delta_i=\theta-D_i$. Since $(D-\theta)^{-1}=-\Delta^{-1}$, it follows that $t=u-\frac{x^{\mathsf T}u}{x^{\mathsf T}z}z$. Each denominator is held away from zero, with sign $+$ when $\Delta_i=0$:

$$\Delta_i\leftarrow\operatorname{sign}(\Delta_i)\,f\ \ \text{if}\ |\Delta_i|<f,\qquad f=\max\bigl(10^{-12},\ 10^{-10}\max(1,|\theta|,|D_i|)\bigr). \tag{7.3}$$

Source: derived in §7.2. Convention: absolute and relative floors fixed by the project.\
Code: `src/solver/jacobi_denominator.hpp` `jacobi_denominator`, `jacobi_absolute_floor`, `jacobi_relative_floor`

Fallbacks:
- If $|x^{\mathsf T}z|\le 64\,\epsilon_{\rm mach}\max(1,\|x\|\|z\|)$, the code uses Davidson's correction $t=u$ [Dav75].
- If $t$ collapses after orthogonalization, the code tries $t=r$.
- If $r$ also collapses, that root adds nothing in this iteration. The solve stops with `breakdown` only when no root adds a vector.

### 7.3 Convergence and iteration count

Let $\tau$ be `dmrg.davidson.tol` ($10^{-5}$). The solve has converged when every root satisfies

$$\|r_k\|\le\tau\qquad(\|x_k\|=1). \tag{7.4}$$

Source: derived in §7.3.\
Code: `src/solver/davidson.hpp` `davidson_lowest`; `src/solver/eigensolver.hpp` `davidson_default_max_iterations`

Iterations count applications of $H$, including those to the initial vectors. Restarts do not reset the count. The solve stops at `dmrg.davidson.max_iterations` (1000).

### 7.4 Thick restart

The basis capacity $C$ and the number $m$ of Ritz vectors kept at a restart ($m=0$ when $C=1$) are

$$C=\min\bigl(\text{max\_iter},\ \dim\operatorname{range}P,\ \max(50,K+1)\bigr),\qquad m=\begin{cases}\operatorname{clamp}(\min(6,\lfloor C/2\rfloor),1,C-1)&K=1\\ \min(2K,\,C-1)&K>1\end{cases} \tag{7.5}$$

Source: derived in §7.4. Convention: the sizes are the project's choice.\
Code: `src/solver/eigensolver.hpp` `davidson_basis_capacity`, `davidson_default_basis_capacity`, `davidson_retained_count`

$C$ can be lowered further to fit a workspace byte budget. When the basis reaches $C$, it is replaced by the lowest $m$ Ritz vectors, re-orthonormalized together with their images. No new application of $H$ is needed.

### 7.5 Sequential roots by projection

Root $J$ is optimized orthogonal to the converged roots $\Phi_j$, $j<J$. At the bond being updated, each $\Phi_j$ is projected into the current pair basis. Its two sites are padded to the union bonds and contracted with the transition boundaries $\langle\Psi|\Phi_j\rangle$ of both sides through the identity action:

$$v_j=\bigl(L_j\otimes\mathbb 1\otimes\mathbb 1\otimes R_j\bigr)\,\phi_j . \tag{7.6}$$

Source: derived in §7.5.\
Code: `src/dmrg/run/root_projections.cpp` `Su2RootProjections::vectors`

The current environments are orthonormal in the sense of (6.8)–(6.9). The overlap of two target multiplets is the reduced dot product by the same argument as (6.10), so $\langle\Phi_j|\Psi\rangle=v_j^{\mathsf T}\psi$. The constraint basis $Q$ is built in four steps:
1. Normalize the $v_j$.
2. Run modified Gram–Schmidt twice.
3. Take the SVD of the resulting factor $R$.
4. Keep the left singular directions above the rank tolerance, where $n$ is the pair-basis dimension:

$$\sigma>\max\bigl(64\,\epsilon_{\rm mach},\ \max(n,J)\,\epsilon_{\rm mach}\,\sigma_{\max}\bigr),\qquad P=\mathbb 1-QQ^{\mathsf T}. \tag{7.7}$$

Source: derived in §7.5.\
Code: `src/solver/vector_projection.hpp` `OrthonormalConstraintProjector`, `constraint_absolute_tolerance`; `src/solver/davidson.hpp` `davidson_lowest`

$P$ is applied as two passes of Gram–Schmidt against $Q$. Because every basis vector and every image in (7.1) is projected, the solver diagonalizes $PHP$ on $\operatorname{range}P$. That is the Rayleigh–Ritz problem for $\min\langle\Psi|H|\Psi\rangle$ subject to $\langle\Phi_j|\Psi\rangle=0$ within the current two-site space.

The final root check scales temporary site copies, moves their gauges by QR with a unit
centre, and forms overlaps of the resulting normalized states. Published states are unchanged.
The normalized root-overlap Gram matrix is factored with lower-triangle LAPACK
`dpotrf` in column-major storage. Every squared factor diagonal must exceed
`64 * epsilon * nroots`, including when LAPACK reports success. Nonfinite lower-triangle
input or successful factor diagonals are errors. Positive LAPACK `info` reports rank loss
without reading the unspecified failed pivot; successful below-cutoff pivots also report rank loss.
Library factorization and scaled norms can round differently from scalar arithmetic,
especially at a rank cutoff.

Source: normalized overlaps and Cholesky rank test.\
Code: `src/dmrg/run/scalar_dmrg.cpp` `validate_final_normalized_gram`, `normalized_gram_has_full_rank`

### 7.6 Stability probe and sweep convergence

If `dmrg.sweeps.stability_check` is set, a sweep that meets (7.9) is followed by one more sweep. At each of its bonds (where $\dim>K$), a second solve starts from a seeded Gaussian vector (6.17) and is restricted to the complement of the solved roots. Its lowest value $E_{\rm probe}$ is compared with the highest solved root $E_{\max}$, using $\tau_E$ = `dmrg.sweeps.energy_tol` ($10^{-8}$):

$$\Delta=E_{\rm probe}-E_{\max},\qquad \text{instability}\iff\Delta<-\tau_E . \tag{7.8}$$

Source: derived in §7.6. Convention: the threshold $\tau_E$ is the project's choice.\
Code: `src/dmrg/run/su2_sweep_driver.cpp` `SweepDriver::run`, `Su2SingleRootStrategy::probe_initial`, `Su2SingleRootStrategy::retry_initial`; `src/dmrg/run/su2_sweep_support.hpp` `tally_stability`

After an instability, the probe vector replaces the solution and the bond is solved again under the original constraints. For a single root, the probe vector is the new start. For a state average, it replaces the highest root. The sweeps then continue.

Let $s_{\rm noise}$ count the sweeps up to the last positive noise entry. $E_s$ and $E_{s-2}$ are one round trip apart, so both sweeps truncate in the same direction. The sweep energies are converged when

$$|E_s-E_{s-2}|\le\tau_E,\qquad s\ \text{a right-to-left sweep},\quad s\ge\max(1,\ s_{\rm noise}+3). \tag{7.9}$$

Source: derived in §7.6.\
Code: `src/dmrg/run/scalar_solver.hpp` `sweep_converged`, `round_trip_delta`; `src/dmrg/run/su2_dmrg.hpp` `converging_sweeps`

## 8. Energy extrapolation

### 8.1 Points

Extrapolation is available for one root. The converged run supplies the first point $(\delta_0,E^{\rm run})$. Each further point continues from that state at a smaller cap $D_i$, largest first. These sweeps use no noise, no stability check and $D_{\min}=D_i$, and run until $|E_s-E_{s-2}|\le\tau_E$ holds after a right-to-left sweep, as in (7.9). This is the reverse schedule of Olivares-Amaya et al. 2015 [OA15], §II.D. For every point, $\delta$ is the largest discarded fraction (6.13) over the bonds of its final sweep.

The automatic caps step down from the largest retained bond dimension $D_{\rm ret}$ of the converged run. Only the values that are $\ge 1$, $<D_{\rm ret}$ and strictly decreasing are kept:

$$D_i=\bigl\lfloor D_{\rm ret}\,0.8^{\,i}\bigr\rfloor,\qquad i=1,\dots,4. \tag{8.1}$$

Source: derived in §8.1. Convention: the ratio 0.8 and four points are the project's choice.\
Code: `src/dmrg/run/extrapolation.cpp` `automatic_extrapolation_bond_dims`; `src/dmrg/run/extrapolation.hpp` `extrapolation_ratio`, `automatic_extrapolation_points`

Extrapolation is skipped, reporting $E_0=E^{\rm run}$ with zero error, when $\delta_0\le\max(\varepsilon,10^{-12})$, where $\varepsilon$ is `discarded_weight_cutoff`.
Code: `src/dmrg/run/extrapolation.hpp` `negligible_discarded_fraction`

### 8.2 Linear model

The energy error of a truncated DMRG state is proportional to the discarded weight:

$$E(\delta)=E_0+b\,\delta . \tag{8.2}$$

Source: Chan and Head-Gordon 2002 [CHG02], Eq. (27), $|E(M)-E_0|\sim{\rm const}\sum_{i>M}w_i$. Equivalently, Legeza, Röder and Hess 2003 [LRH03], Eq. (6) with the exponent $a=1$, the value §IV.B recommends.\
Code: `src/dmrg/run/extrapolation.cpp` `fit_extrapolation`

$E_0$ and $b$ are the ordinary least-squares fit over all $n\ge3$ points. The fit is absent when
$\sum_i(\delta_i-\bar\delta)^2\le n\epsilon_{\rm mach}\bar\delta^2$,
or any fitted output is nonfinite. This normalized-variance check rejects intercepts
whose extrapolation to zero is unresolved at FP64 precision; it does not certify a
particular absolute energy accuracy. The same check applies to the leave-largest-out
fit; if either fit is absent, the extrapolation is absent. Energy-tolerance amplification
is checked as described in §8.3:

$$b=\frac{\sum_i(\delta_i-\bar\delta)(E_i-\bar E)}{\sum_i(\delta_i-\bar\delta)^2},\qquad E_0=\bar E-b\,\bar\delta,\qquad R^2=1-\frac{\sum_i\bigl(E_i-E_0-b\delta_i\bigr)^2}{\sum_i(E_i-\bar E)^2}. \tag{8.3}$$

Source: derived in §8.2 (normal equations of a straight-line fit).\
Code: `src/dmrg/run/extrapolation.cpp` `least_squares`, `fit_extrapolation`

### 8.3 Error estimate and warnings

Let $\ell$ be the point with the largest $\delta$, and $E_0^{(-\ell)}$ the intercept of (8.3) refitted without it.
With $S_{xx}=\sum_i(\delta_i-\bar\delta)^2$ and $\tau_E$ = `dmrg.sweeps.energy_tol`,
propagate the per-point energy uncertainty scale to the intercept:

$$u=\tau_E\sqrt{1/n+\bar\delta^2/S_{xx}}.$$

Source: intercept variance from the inverse two-parameter least-squares normal matrix;
using the sweep tolerance as the per-point uncertainty scale is the project's policy.\
Code: `src/dmrg/run/extrapolation.cpp` `least_squares`; `src/dmrg/run/su2_dmrg.cpp` `run_su2_ground_root_impl`

Compute this scale for both the full and leave-largest-out fits. Reject the extrapolation
if either scale is nonfinite or exceeds that fit's energy range $\max_i E_i-\min_i E_i$.
This is a conditioning criterion, not a bound on systematic solver or model errors.
The reported error covers both propagated scales as well as the existing heuristics:

$$\sigma_{E_0}=\max\Bigl(\tfrac15\bigl|E_0-E^{\rm run}\bigr|,\ \bigl|E_0-E_0^{(-\ell)}\bigr|,\ u,\ u^{(-\ell)}\Bigr). \tag{8.4}$$

Source: derived in §8.3. Convention: the first two terms are heuristics, explained below;
the last two propagate the energy-tolerance scale.\
Code: `src/dmrg/run/extrapolation.cpp` `fit_extrapolation`

- The factor $\tfrac15$ is the "conservative rule of thumb" of [OA15], §III.B, which attributes it to S. R. White (private communication). It is not derived.
- The leave-largest-out term is the project's choice. It measures how strongly $E_0$ depends on the least converged point.
- The propagated scales prevent reporting an error smaller than the amplified sweep tolerance.

An absent-fit warning lists insufficient distinct points, unresolved spread, excessive
energy-tolerance amplification and nonfinite outputs as rejection reasons. For an
available fit, the run warns when any of these holds:
- $R^2<0.99$;
- $\delta$ does not increase from one point to the next;
- a point's residual exceeds $\sigma_{E_0}/5$;
- `max_sweeps` stopped a point.

These thresholds are the project's choice.
Code: `src/dmrg/api/dmrg.cpp` `run_warnings`

## 9. Orbital ordering

### 9.1 Averaged mutual information

`system.orbital_order = "fiedler"` orders the chain from a short pre-run (§9.3). Each root $k$ of the pre-run gives the half mutual information $I^{(k)}_{ij}$ of §10.4. The roots are averaged with the state-average weights $w_k$, or equal weights when none are given. The weights are scaled by their maximum first, so that summing them cannot overflow:

$$\bar I_{ij}=\sum_k\hat w_k I^{(k)}_{ij},\qquad \hat w_k=\frac{w_k/w_{\max}}{\sum_l w_l/w_{\max}} . \tag{9.1}$$

Source: derived in §9.1.\
Code: `src/dmrg/api/dmrg.cpp` `detail::DMRGFrontendAccess::fiedler_order`

### 9.2 Fiedler vector

Treat $\bar I$ as the weight matrix of a graph on the orbitals. Place orbital $i$ at position $x_i$ on a line and minimize the entanglement-weighted squared distance $x^{\mathsf T}Lx$ subject to $\sum_ix_i=0$ and $\sum_ix_i^2=1$. The minimizer is the eigenvector $f$ of the second-smallest eigenvalue $\lambda_2$ of the graph Laplacian

$$L=D-\bar I,\qquad D_{ii}=\sum_{j\ne i}\bar I_{ij},\qquad x^{\mathsf T}Lx=\tfrac12\sum_{i,j}\bar I_{ij}(x_i-x_j)^2 . \tag{9.2}$$

Source: Fiedler 1973 [Fie73] (second Laplacian eigenvalue, algebraic connectivity) and Fiedler 1975 [Fie75] (its eigenvector); applied to DMRG orbital ordering by Barcza, Legeza, Marti and Reiher 2011 [Bar11], §III.D (an unnumbered equation in arXiv:1008.4607v1, written there without the factor $\tfrac12$, which does not change the minimizer). Olivares-Amaya et al. 2015 [OA15], Eq. (3), minimize the same cost with exchange integrals in place of $\bar I$.\
Code: `src/dmrg/measurement/orb_q_info.cpp` `measurement_detail::fiedler_order`

Derivation. $\bar I_{ij}\ge0$ (§10.4), so $L$ is positive semidefinite, and $L\mathbf 1=0$. The constraint $\sum_ix_i=0$ restricts $x$ to $\mathbf 1^\perp$. By the Courant–Fischer theorem, the minimum of the Rayleigh quotient on $\mathbf 1^\perp$ is $\lambda_2$, attained at its eigenvector.

### 9.3 Deterministic order

The orbitals are sorted by increasing $\varsigma f_i$, ties broken by orbital index. The sign $\varsigma=\pm1$ makes the component of largest magnitude positive (the first one on a tie). If $\lambda_2$ is degenerate, with cluster $\mathcal C=\{k\ge2:\lambda_k-\lambda_2\le64\,\epsilon_{\rm mach}\max(1,|\lambda_{\max}|)\}$, the solver may return any vector of that eigenspace. The code therefore uses the eigenspace's projection of the orbital axis $a$ it holds most of:

$$f_i=\sum_{k\in\mathcal C}u_{k,a}\,u_{k,i},\qquad a=\arg\max_i\sum_{k\in\mathcal C}u_{k,i}^2\ \ (\text{first }i\text{ on a tie}). \tag{9.3}$$

Source: derived in §9.3. Convention: a tie-break that makes the order independent of the LAPACK provider.\
Code: `src/dmrg/measurement/orb_q_info.cpp` `measurement_detail::fiedler_order`

The pre-run has the same target as the main run, in input order, and the following settings:
- bond dimension `system.fiedler_bond_dim`;
- at most the first two `dmrg.sweeps.noise` entries;
- no stability check, no warm-up and no extrapolation;
- unbounded `energy_tol` and at most 8 sweeps, so it stops at its first round-trip check: sweep 6 with noise, sweep 4 without (7.9);
- sequential multi-root runs become an equal-weight state average.

A restart takes the order stored in its checkpoint instead.
Code: `src/frontend/run.cpp` `choose_fiedler_order`

## 10. Measurements

Every measured quantity is an expectation value of a spin-summed product of spatial-orbital
ladder operators in a retained SU(2) MPS with real coefficients. Output axes use the original
FCIDUMP orbital order (zero-based in the C++ API, the same layout in HDF5). The sweep maps each
axis to its chain site with `original_to_internal` before compiling. The orbital energies of
§10.3 are mapped with `internal_to_original`.

### 10.1 Spin-traced RDMs

The rank-$n$ spin-traced spatial RDM, $n = 1,\dots,4$, with axes ordered as
$[p_1,q_1,\dots,p_n,q_n]$, is

$$\Gamma^{(n)}[p_1,q_1,\dots,p_n,q_n] = \sum_{\sigma_1\cdots\sigma_n}
\langle a^\dagger_{p_1\sigma_1}\cdots a^\dagger_{p_n\sigma_n}\,
a_{q_n\sigma_n}\cdots a_{q_1\sigma_1}\rangle,
\qquad \langle O\rangle = \frac{\langle\Psi|O|\Psi\rangle}{\langle\Psi|\Psi\rangle}. \tag{10.1}$$

Source: Wouters, Van Speybroeck and Van Neck 2016 [WVV16], Eqs. (15)–(17) (ranks 2–4; rank 1 is the same form), with $\Gamma^{(n)}[p_1,q_1,\dots] = \Gamma n_{p_1\cdots p_n;q_1\cdots q_n}$\
Code: `src/dmrg/measurement/rdm_sweep.hpp` `SweepElement`; `src/dmrg/measurement/su2_rdm_operator.cpp` `make_particle_rdm_operator`

The public dense outputs are `rdm1[p,q]` $=\Gamma^{(1)}[p,q]$ and
`rdm2[p,q,r,s]` $=\Gamma^{(2)}[p,q,r,s] = \sum_{\sigma\tau}\langle a^\dagger_{p\sigma} a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}\rangle$. `selected_rdms` returns individual rank-3 and
rank-4 elements in the same order.

**Symmetry unfolding.** For a real state:

$$\Gamma^{(1)}[p,q] = \Gamma^{(1)}[q,p],\qquad
\Gamma^{(2)}[p,q,r,s] = \Gamma^{(2)}[r,s,p,q] = \Gamma^{(2)}[q,p,s,r] = \Gamma^{(2)}[s,r,q,p]. \tag{10.2}$$

Source: derived in §10.1\
Code: `src/dmrg/measurement/rdm_symmetry.hpp` `rdm_rank_one_representative` `rdm_rank_two_representative`; `src/dmrg/measurement/rdm3.cpp` `representative`

Derivation. Swapping the pairs $(p,q)\leftrightarrow(r,s)$ reorders the creators by one
transposition and the annihilators by one transposition, so the sign is $(-1)^2$.
Hermitian conjugation maps $a^\dagger_p a^\dagger_r a_s a_q$ to
$a^\dagger_q a^\dagger_s a_r a_p$, which is element $[q,p,s,r]$. For a real state and real
operator matrices the expectation value equals its complex conjugate. Only the
lexicographically smallest member of each orbit is measured, and the value is copied to the
other members.

**Point-group zeros.** With real Abelian irreps, each irrep is its own inverse, so

$$\Gamma^{(n)}[p_1,q_1,\dots,p_n,q_n] = 0 \quad\text{unless}\quad
\textstyle\bigotimes_{i}\,(\Gamma_{p_i}\otimes\Gamma_{q_i}) = A_1. \tag{10.3}$$

Source: derived in §10.1 (each $a^\dagger_p$ and $a_p$ carries the irrep $\Gamma_p$ of its orbital)\
Code: `src/dmrg/measurement/su2_rdm_operator.cpp` `compile_operator`; `src/dmrg/measurement/rdm_measurement.cpp` `validate_rdm12`

**Validation identity.** For a ket with $N$ electrons:

$$\sum_x \Gamma^{(2)}[p,q,x,x] = (N-1)\,\Gamma^{(1)}[p,q]. \tag{10.4}$$

Source: derived in §10.1\
Code: `src/dmrg/measurement/rdm_measurement.cpp` `validate_rdm12`

Derivation. $\sum_{x\tau} a^\dagger_{p\sigma}a^\dagger_{x\tau}a_{x\tau}a_{q\sigma} = a^\dagger_{p\sigma}\hat N a_{q\sigma} = a^\dagger_{p\sigma}a_{q\sigma}(\hat N-1)$, because
$\hat N a_q = a_q(\hat N - 1)$. `validate_rdm12` checks (10.4) whenever both dense ranks
are measured, for diagonal and transition pairs alike, with tolerance
$2^{16}\,\varepsilon\,\max(1,K)\,\max(1,|{\rm lhs}|,|{\rm rhs}|)$. It also checks that
every element forbidden by (10.3) is exactly zero and that every value is finite. Packed
rank-3 densities, $f_3$ and selected elements are checked only for finiteness.

**Transition RDMs.** For roots $a$ (bra) and $b$ (ket), which must share orbitals, orbital
order, irreps and target $(N, S, \text{irrep})$:

$$\Gamma^{(n)}_{ab}[\dots] = \frac{\langle a|\,O^{(n)}[\dots]\,|b\rangle}
{\sqrt{\langle a|a\rangle\,\langle b|b\rangle}}, \tag{10.5}$$

Source: derived in §10.1 (the normalized form of (10.1) for two states)\
Code: `src/dmrg/measurement/rdm_sweep.cpp` `measure_rdm_sweeps`

Here $O^{(n)}$ is the operator of (10.1). The diagonal case divides by
$\langle\Psi|\Psi\rangle$. The bra and ket norms are taken apart, so their product cannot
overflow. Only the pair swap of (10.2) survives:

$$\Gamma^{(2)}_{ab}[p,q,r,s] = \Gamma^{(2)}_{ab}[r,s,p,q],\qquad
\Gamma^{(n)}_{ba}[p_1,q_1,\dots] = \Gamma^{(n)}_{ab}[q_1,p_1,\dots]. \tag{10.6}$$

Source: derived in §10.1 (Hermitian conjugation now exchanges bra and ket)\
Code: `src/dmrg/measurement/rdm3.cpp` `representative` `transition_rdm12`

The overall sign of $\Gamma_{ab}$ follows the arbitrary phases of the two roots.

### 10.2 SU(2) evaluation

Each element of (10.1) is compiled into a short sum of products of site-local reduced
operators. Each product is coupled along the running bond spin and evaluated by the same
boundary contraction the solver uses. All numbers below are evaluated exactly by
`tools/su2_rdm_codegen` (SymPy) and emitted to
`src/dmrg/measurement/su2/su2_rdm_tables.inc` as correctly rounded binary64 values. The full
generator derivation is in `tools/su2_rdm_codegen/GENERIC_SU2_RDM_CONVENTIONS.md`, cited
below as G§n. That file stays the generator's input, and its SHA-256 is recorded in the
generated manifest.

**Local basis and Fock signs (G§3, G§4).** Each orbital has modes $(\alpha,\beta)$ and basis
$|0\rangle,|\alpha\rangle,|\beta\rangle,|\alpha\beta\rangle$. Mode $i$ has
$a^\dagger_i|b\rangle = (-1)^{\#\{\text{occupied modes below } i\}}|b\cup i\rangle$, with
modes ordered site-major along the chain. Clebsch–Gordan coefficients use the
Condon–Shortley convention. A reduced matrix element is defined by
$\langle t\,m_t|T^k_q|s\,m_s\rangle = \langle s\,m_s;k\,q|t\,m_t\rangle\,\langle t\|T^k\|s\rangle$.

**Leaves and the annihilator dual (G§6).** The written leaf order is
$C(p_1)\cdots C(p_n)\,D(q_n)\cdots D(q_1)$, where $C_\sigma = a^\dagger_\sigma$ is a
spin-½ tensor and $D_\sigma = a_\sigma$. Annihilators enter through the covariant dual:

$$\tilde D_m = (-1)^{1/2-m}\,D_{-m},\qquad\text{so}\qquad
\tilde D_{+1/2} = a_\beta,\quad \tilde D_{-1/2} = -a_\alpha. \tag{10.7}$$

Source: derived in §10.2 (a phase convention, see below; applying the map twice gives the spin-½ factor $-1$)\
Code: `tools/su2_rdm_codegen/conventions.py` `dual_component`; `tools/su2_rdm_codegen/fock4.py` `local_tensor_families`

Convention: the opposite overall sign is equally valid. The generator derives every
dependent coefficient (channels, reductions, adapter scales) from (10.7), so the measured
$\Gamma$ does not depend on this choice.

**Spin-trace channels (G§7, G§9).** The $2n$ leaves are coupled in the left-associated tree
$((\ell_0\ell_1)\ell_2)\cdots$ to total spin 0. The scalar channels are the admissible
prefix-spin paths ending in 0, ordered lexicographically by their internal spins. There are
1, 2, 5 and 14 of them for $n=1,\dots,4$. $B$ is the matrix whose columns are the normalized
coupled vectors, written in raw $\alpha/\beta$ leaf components. Each column is a product of
CG vertices with the phases of (10.7). $v$ is the spin pairing of (10.1): $v_{\vec\sigma}=1$
when leaf $C(p_i)$ and leaf $D(q_i)$ carry the same raw spin for every $i$, and 0
otherwise. Then

$$\sum_{\sigma_1\cdots\sigma_n} C_{\sigma_1}\cdots D_{\sigma_1}
= \sum_k c_k\,\big[C\cdots\tilde D\big]^{0}_{k},\qquad c = B^{\mathsf T} v,\qquad Bc = v. \tag{10.8}$$

Source: derived in §10.2 ($B$ has orthonormal columns; the generator requires exact reconstruction $Bc=v$)\
Code: `tools/su2_rdm_codegen/rdm.py` `explicit_spin_trace` `channel_coefficients`; `tools/su2_rdm_codegen/trees.py` `state_vector` `basis_matrix`; `src/dmrg/measurement/su2/su2_rdm_tables.inc` `scalar_channels`; `src/dmrg/measurement/su2/fusion.cpp` `physical_spin_trace`

Check at rank 1: $[C\otimes\tilde D]^0 = (C_{1/2}\tilde D_{-1/2} - C_{-1/2}\tilde D_{1/2})/\sqrt2$.
By (10.7) this equals $-(a^\dagger_\alpha a_\alpha + a^\dagger_\beta a_\beta)/\sqrt2$, so
$c = -\sqrt2$. At rank 2 the coefficients are $-1$ and $\sqrt3$ for the internal spins
$(0,\tfrac12)$ and $(1,\tfrac12)$.

**Graded braid to site order (G§8).** The leaves are stably sorted by chain site with
adjacent swaps, so leaves on the same site keep their written order. The swap of leaves
$k,k+1$ acts on the channel vector as

$$U^{(k)} = B^{\mathsf T}\,\Pi^{\rm gr}_{k}\,B, \tag{10.9}$$

Source: derived in §10.2\
Code: `tools/su2_rdm_codegen/trees.py` `adjacent_swap_transform` `permute_vector`; `src/dmrg/measurement/su2/su2_rdm_tables.inc` `braid_entries`; `src/dmrg/measurement/su2/fusion.cpp` `apply_adjacent_braid` `stable_site_order`

Here $\Pi^{\rm gr}_k$ permutes the two leaves' components and multiplies by the Koszul sign
$(-1)^{g_k g_{k+1}}$. Every RDM leaf has odd grade $g=1$. For the elementary vertex this is
the exchange phase $(-1)^{a+b-c}(-1)^{g_a g_b}$; the oracle checks that and the F/R
identities.

**Same-site reduction (G§10).** Take the $L \le 4$ consecutive leaves on one site, with
incoming running spin $S_{\rm in}$, prefix spins $S_1,\dots,S_L = S_{\rm out}$, leaf
components $X^{(l)}_{q}$ ($C$ or $\tilde D$ from (10.7)) and a flag $\pi$ (below). They are
re-expressed exactly in the local irreducible families $T^f$, which are themselves obtained
from the $4\times4$ Fock matrices:

$$\sum_{q_1\cdots q_L}\prod_{l=1}^{L}\langle S_{l-1}m_{l-1};\tfrac12 q_l|S_l m_l\rangle\;
X^{(1)}_{q_1}\cdots X^{(L)}_{q_L}\,P^{\pi}
= \sum_f c_f\,\langle S_{\rm in}m_{\rm in};k_f q|S_{\rm out}m_{\rm out}\rangle\,T^f_q, \tag{10.10}$$

Source: derived in §10.2 (exact linear solve over all magnetic slots)\
Code: `tools/su2_rdm_codegen/local_reduction.py` `reduce_local_key`; `src/dmrg/measurement/su2/su2_rdm_tables.inc` `local_reductions`; `src/dmrg/measurement/su2/fusion.cpp` `generated_local_reduction`; `src/dmrg/measurement/su2_rdm_operator.cpp` `compile_operator`

This holds for all $m_{\rm in}, m_{\rm out}$, with $P$ the site parity. A word with more
than two creators or more than two annihilators is zero, because each site has two modes.

**Jordan–Wigner placement.** By the sign rule above, a fermion operator on site $i$ equals
$P_0\otimes\cdots\otimes P_{i-1}\otimes x_i\otimes 1\otimes\cdots$ in the plain tensor product.
In a product of factors sorted by site, each gap site collects one $P$ for every odd factor to
its right. A factor's own site collects the same strings to the right of its local operator,
so they act first, on the source state:

$$\text{gap carrier} = P^{\,n_>},\qquad \pi = n_> \bmod 2,\qquad
n_> = \#\{\text{fermion leaves on sites to the right}\}. \tag{10.11}$$

Source: derived in §10.2\
Code: `src/dmrg/measurement/su2_rdm_operator.cpp` `compile_operator`

When $n_>$ is even, a gap carries `identity` if the bond spin is $\le\tfrac12$ and
`identity_full` otherwise. The two kinds have identical values; the engine treats them as
separate kinds.

**Family→kind adapter (G§10a).** The evaluator contracts the runtime operators $L^\kappa$
of `local_operator_table.inc`. For each family $f$ of rank $k$ and each running-spin action
$a = 2S_{\rm out}-2S_{\rm in}\in\{-2k,\dots,2k\}$, the generator solves exactly, over the
nine (vacuum, single, pair) reduced slots, among the kinds with descriptor $(k,a)$:

$$T^f = s\,L^{\kappa},\qquad s\neq0. \tag{10.12}$$

Source: derived in §10.2 (exactly one alias class must solve; `identity` and `identity_full` resolve to `identity`)\
Code: `tools/su2_rdm_codegen/runtime_local.py` `derive_family_adapters`; `src/dmrg/measurement/su2/su2_rdm_tables.inc` `local_family_adapters`; `src/dmrg/measurement/su2_rdm_candidates.cpp` `local_step_kind`

The 20 rows: identity, number, parity, double_occupancy, empty_to_double and double_to_empty
map to the kind of the same name (number→`count`, parity→`fill`) with $s=1$.
pair_create_scalar→`empty_to_double` with $\sqrt2$; pair_destroy_scalar→`double_to_empty`
with $-\sqrt2$; particle_hole_scalar→`count` with $-1/\sqrt2$;
particle_hole_vector $(-2,0,2)$→`flip_down`/`flip_flat`/`flip_up` with $-1$;
create $(-1,+1)$→`create`/`create_couple_up` with $-1$; destroy_dual→`destroy`/`destroy_couple_up`
with $-1$; create_source_parity→`create_fill_couple_down`/`create_fill` with $1$;
destroy_source_parity→`destroy_fill_couple_down`/`destroy_fill` with $-1$.

**Element value.** Combining (10.8)–(10.12):

$$\Gamma^{(n)}[\dots] = \sum_{\text{channel},\,\text{reductions}} c_k\,
\Big(\prod_{\text{sites}} c_f\,s_f\Big)\,
\big\langle \textstyle\prod_{\text{sites}} L^{\kappa}\ \text{with carriers (10.11)}\big\rangle. \tag{10.13}$$

Source: derived in §10.2\
Code: `src/dmrg/measurement/su2_rdm_candidates.cpp` `element_candidates`; `src/dmrg/measurement/rdm_sweep.cpp` `measure_rdm_sweeps`

Terms with identical step sequences are merged, and terms whose coefficients cancel to zero
are dropped.

### 10.3 CASPT2 densities

`output.measure` selects each rank explicitly: `rdm1`/`rdm2` (or `rdm12`) provide
$G_1=\Gamma^{(1)}$, $G_2=\Gamma^{(2)}$ (dense, (10.1)); `rdm3` and `rdm3_fock` provide the packed

$$G_3[t,u,v,x,y,z] = \Gamma^{(3)}[t,u,v,x,y,z] = \sum_{\sigma\tau\upsilon}
\langle a^\dagger_{t\sigma}a^\dagger_{v\tau}a^\dagger_{y\upsilon}a_{z\upsilon}a_{x\tau}a_{u\sigma}\rangle. \tag{10.14}$$

Source: Wouters, Van Speybroeck and Van Neck 2016 [WVV16], Eq. (16), with $G_3[t,u,v,x,y,z]=\Gamma3_{tvy;uxz}$\
Code: `src/dmrg/measurement/rdm3.cpp` `slots` `measure_set`

**Pair permutation and packing.** For any permutation $\pi$ of the three pairs
$(t,u),(v,x),(y,z)$, the value is unchanged. The same $\pi$ reorders the creators and the
annihilators, which gives the sign $(\operatorname{sgn}\pi)^2=1$; this holds for transitions
too. With pair numbers $P_1=tK+u$, $P_2=vK+x$, $P_3=yK+z$ sorted as $i_1\ge i_2\ge i_3$:

$$\operatorname{offset}(t,u,v,x,y,z) = \binom{i_1+2}{3}+\binom{i_2+1}{2}+i_3,\qquad
\text{size} = \binom{K^2+2}{3}. \tag{10.15}$$

Source: derived in §10.3\
Code: `src/dmrg/measurement/packed_rdm3.cpp` `PackedRDM3::packed_offset` `PackedRDM3::packed_size` `PackedRDM3::to_dense`

**Transpose partner.** For a real diagonal state, Hermitian conjugation gives

$$G_3[u,t,x,v,z,y] = G_3[t,u,v,x,y,z]. \tag{10.16}$$

Source: derived in §10.3 (as for (10.2))\
Code: `src/dmrg/measurement/rdm3.cpp` `slots` `fill_partners`

A diagonal pair measures a slot only when its partner's offset is not smaller, and then
copies the value. A transition pair measures every slot, since the partner belongs to the
reversed transition (10.6).

**Fock-contracted 4-RDM.** For a Fock operator that is diagonal in the active orbitals
(quasi-canonical), $\hat F = \sum_w e_w\hat n_w$ with $\hat n_w = \sum_\sigma a^\dagger_{w\sigma}a_{w\sigma}$:

$$f_3[t,u,v,x,y,z] = \sum_w e_w\,\Gamma^{(4)}[t,u,v,x,y,z,w,w]
= \sum_w e_w \sum_{\sigma\tau\upsilon\phi}\langle a^\dagger_{t\sigma}a^\dagger_{v\tau}a^\dagger_{y\upsilon}
a^\dagger_{w\phi}a_{w\phi}a_{z\upsilon}a_{x\tau}a_{u\sigma}\rangle. \tag{10.17}$$

Source: Wouters, Van Speybroeck and Van Neck 2016 [WVV16], Eqs. (17), (20) and (21): $f_3[t,u,v,x,y,z] = (F.\Gamma4)_{tvy;uxz}$ with $F_{pq}=F_{pp}\delta_{pq}$\
Code: `src/dmrg/measurement/rdm3.cpp` `measure_set` `check_fock`

Only a diagonal Fock operator is supported. `measure.fock_diagonal` supplies one finite
$e_w$ per orbital.

**Derivation of the evaluated form.** Let $O = \sum a^\dagger_t a^\dagger_v a^\dagger_y a_z a_x a_u$
(spins summed per pair). Since $[a_{z\tau},\hat n_w] = \delta_{zw}a_{z\tau}$, we have
$a_z\hat F = (\hat F + e_z)a_z$. Moving $\hat F$ to the left through $a_u$, $a_x$ and $a_z$
gives

$$\langle O\hat F\rangle = \sum_w e_w\langle a^\dagger_t a^\dagger_v a^\dagger_y\,\hat n_w\,a_z a_x a_u\rangle
+ (e_u+e_x+e_z)\,G_3
\;\;\Rightarrow\;\;
f_3 = \langle O\hat F\rangle - (e_u+e_x+e_z)\,G_3[t,u,v,x,y,z]. \tag{10.18}$$

Source: derived in §10.3\
Code: `src/dmrg/measurement/rdm3.cpp` `measure_set`

The same algebra holds for $\langle a|O\hat F|b\rangle$, so transitions ($tf_3$) use (10.18)
with the normalization of (10.5).

**Evaluating $\langle O\hat F\rangle$.** $\hat F$ is a sum of one-site operators, so every
operator string $W$ built during the sweep carries a Fock-weighted twin $W^F$. When the
string passes site $w$ with local operator $x_w$ (a factor of $O$ or a carrier), the product
rule gives

$$W'^{F} = x_w\,W^{F} + e_w\,(x_w\,\hat n_w)\,W,\qquad
(x\,\hat n)(t,s) = x(t,s)\,N(s), \tag{10.19}$$

Source: derived in §10.3\
Code: `src/dmrg/measurement/rdm_sweep.cpp` `emit` `measure_rdm_sweeps`; `src/dmrg/run/transition.hpp` `StepBuilder::apply`; `src/dmrg/plan/step_plan.hpp` `make_entry`

Here $N(s)$ is the particle number of the source local state. $\hat n_w$ sits to the right
of $O$'s factor on its site, matching the order $O\hat F$. It is even, so it needs no
Jordan–Wigner string. At the split site, $\langle O\hat F\rangle = \langle W_{\rm left}^F, X\rangle + \langle W_{\rm left}, X^F\rangle$, where $X$ is the right
string carried through the centre tensor.

$f_3$ uses the packing (10.15). For a diagonal pair it is copied to its transpose partner,
because (10.16) holds for $f_3$ by the same Hermitian argument.

### 10.4 Orbital entropies and mutual information

**Multiplet average.** The retained state is an SU(2) multiplet $|S M\rangle$. A single $M$
component can give an $M$-dependent orbital RDM. `orb_q_info` reports the reduced density
matrices of

$$\bar\rho = \frac{1}{2S+1}\sum_{M}|S M\rangle\langle S M|. \tag{10.20}$$

Source: derived in §10.4\
Code: `src/dmrg/measurement/orb_q_info.cpp` `orb_q_info` (convention `OrbQInfoConvention::su2_multiplet_average`)

These RDMs are spin-rotation invariant. Spin-summed operators are scalars, so by the
Wigner–Eckart theorem their expectation values are the same for every $M$ and equal their
$\bar\rho$ values. The invariant RDMs are therefore fixed by the spin-traced elements of
(10.1).

**One orbital.** $\bar\rho_i = \operatorname{diag}(p_0,p_\sigma,p_\sigma,p_2)$. Its probes are
$n_i = \Gamma^{(1)}[i,i] = 2p_\sigma+2p_2$ and
$\Gamma^{(2)}[i,i,i,i] = 2\langle\hat n_{i\alpha}\hat n_{i\beta}\rangle = 2p_2$, so

$$p_2 = \tfrac12\Gamma_{iiii},\qquad p_\sigma = \tfrac12(n_i-\Gamma_{iiii}),\qquad
p_0 = 1-n_i+\tfrac12\Gamma_{iiii},\qquad
S_i = -\sum_h d_h\,p_h\ln p_h,\quad d = (1,2,1). \tag{10.21}$$

Source: probabilities derived in §10.4; entropy: Rissler, Noack and White 2006 [RNW06], Eq. (6)\
Code: `tools/su2_rdm_codegen/orb_q_info.py` `one_orbital_density_basis` `one_orbital_map`; `src/dmrg/measurement/orb_q_info_table.inc` `one_orbital_map` `one_orbital_degeneracy`; `src/dmrg/measurement/orb_q_info.cpp` `orb_q_info` `xlogx` `checked_probability`

Each $p_h$ must lie in $[-5\cdot10^{-8},\,1+5\cdot10^{-8}]$ and is then clamped to $[0,1]$.
$\sum_h d_h p_h$ must be within $2\cdot10^{-7}$ of 1, and the $p_h$ are divided by it. The
logarithm is natural and $0\ln0=0$.

**Two orbitals.** On the 16-dimensional Fock space of orbitals $i<j$, the invariant density
is block diagonal by pair particle number and pair spin:

$$\bar\rho_{ij} = \bigoplus_h A_h\otimes\mathbb 1_{d_h},\qquad
h\in\{(0,0),(1,\tfrac12),(2,0),(2,1),(3,\tfrac12),(4,0)\}, \tag{10.22}$$

Source: derived in §10.4 (the averaged density commutes with the pair's particle number and total spin)\
Code: `tools/su2_rdm_codegen/orb_q_info.py` `invariant_density_basis`; `src/dmrg/measurement/orb_q_info_table.inc` `sectors`

The blocks have multiplicity blocks of size $1,2,3,1,2,1$ and degeneracies $d_h = 1,2,1,3,2,1$. The
packed upper triangles of the $A_h$ give 15 real coordinates $a_k$ with basis matrices
$D_k$ (`invariant_density_basis`). The probes are $P_0=\mathbb 1$ and 14 spin-traced
elements on $\{i,j\}$, written as operators on that space with the modes of $i$ before $j$:
$\Gamma^{(1)}$: $ii, ij, jj$; $\Gamma^{(2)}$: $iiii, iiij, ijij, iijj, ijji, ijjj, jjjj$;
$\Gamma^{(3)}$: $iiiijj, iiijjj, iijjjj$; $\Gamma^{(4)}$: $iiiijjjj$. Their values
$y_p$ are measured, and $\bar\rho_{ij}$ is the density with $\operatorname{tr}(\bar\rho_{ij}P_p) = y_p$:

$$y = M a,\quad M_{pk} = \operatorname{tr}(D_k P_p),\qquad a = M^{-1}y,\qquad
S_{ij} = -\sum_h d_h\sum_{\lambda\in\operatorname{spec}A_h}\lambda\ln\lambda. \tag{10.23}$$

Source: $M$ and its inverse derived in §10.4; entropy: Rissler, Noack and White 2006 [RNW06], Eq. (6)\
Code: `tools/su2_rdm_codegen/orb_q_info.py` `invariant_density_basis` `selected_probes` `coordinate_map`; `src/dmrg/measurement/orb_q_info_table.inc` `coordinate_map` `sectors` `trace_weights`; `src/dmrg/measurement/orb_q_info.cpp` `pair_entropy`

`selected_probes` scans rank 1 to 4 and keeps each probe whose row increases the rank of
$M$, until 15 rows give an invertible $M$. The C++ probe list in `orb_q_info` follows that
order. When $\Gamma_i\neq\Gamma_j$, the four coordinates that move one electron between $i$
and $j$ ($a_2,a_5,a_8,a_{12}$) are forbidden by symmetry. They must be below
$5\cdot10^{-8}$ and are set to 0.

`pair_entropy` then performs these checks and repairs, each by a fixed tolerance:
- the trace $\sum_h d_h\operatorname{tr}A_h$ must be within $2\cdot10^{-7}$ of 1, and $a$ is divided by it;
- eigenvalues below $-5\cdot10^{-8}$ throw, and the rest are clamped to $\ge 0$;
- $\sum_h d_h\sum\lambda$ must be within $3\cdot10^{-7}$ of 1, and the spectrum is renormalized;
- the marginals $n_i, n_j, \Gamma_{iiii}, \Gamma_{jjjj}$ of the repaired $\bar\rho_{ij}$ (`number_i_weights` … `pair_j_weights`) must match the one-orbital probes within $2\cdot10^{-7}$.

$S_{ii}$ is reported as $S_i$.

**Mutual information.**

$$I_{ij} = \tfrac12\,(S_i + S_j - S_{ij})\,(1-\delta_{ij}). \tag{10.24}$$

Source: Rissler, Noack and White 2006 [RNW06], Eq. (8) (the factor ½ is theirs)\
Code: `src/dmrg/measurement/orb_q_info.cpp` `orb_q_info`

Subadditivity, $S_{ij}\le S_i+S_j$ ([RNW06], Eq. (7)), makes $I_{ij}\ge0$ exactly, because
$\bar\rho_{ij}$ has $\bar\rho_i$ and $\bar\rho_j$ as marginals (checked above). A negative
value can therefore only come from rounding. The code throws below $-5\cdot10^{-7}$ and
clamps the rest to 0.

## 11. Random-wavefunction noise

Wouters et al. [WPA14], §§2.6 and 4.2, and the CheMPS2 manual §6.2 describe
random noise added to the reduced two-site tensor before decomposition, bounded
by half a noise prefactor times the preceding sweep's maximum discarded weight.
We retain the random two-site correction and discarded-weight scaling, but
normalize the random direction so its size does not grow with the tensor.
For root k and directional sweep s, use

$$\eta_{s,k}=\tfrac12\gamma_s w_{s-1,k}^{\max},\qquad
 R_i=2u_i-1,\quad u_i\in[0,1),\qquad
 \psi'=\psi+\eta_{s,k}\|\psi\|_2 R/\|R\|_2,\qquad
 \widetilde\psi=\psi'/\|\psi'\|_2.$$

Thus $\|\psi'-\psi\|_2/\|\psi\|_2=\eta_{s,k}$ at every tensor dimension.
This norm-relative convention is ours; [WPA14]/the manual prescribe a per-entry
bound. The ordinary Schmidt SVD and existing truncation/capacity rules act on
$\widetilde\psi$. All allowed coefficients of the reduced pair-coupled tensor
are sampled, including zero and near-zero tiles. No new symmetry block or absent
outer index is created.

For a shared state average, each root receives an independent perturbation before
the existing weighted stacked SVD and retained-root Gram repair. Sequential
excited roots use the same correction between constrained solves.

**Initialization convention.** Before a completed sweep, set $w_{-1,k}^{\max}=1$,
the largest possible discarded weight of a normalized state. The first kick is
therefore $\gamma_s/2$ in relative norm, independent of tensor dimension, so the
existing bootstrap remains appropriate. This bootstrap is our choice; the cited
sources do not specify their first-sweep bootstrap. Later sweeps use the measured
preceding maximum, including zero, with no noise floor. Normalization keeps these weights in unit-norm units.
Continuing checkpoints already contain each root's maximum discarded weight in
the canonical result record; the driver reads that existing field, without
changing the checkpoint format. Starting a new trajectory initializes to one.

The existing endpoint policy leaves the final bond of each directional sweep
unperturbed, allowing the Rayleigh and constrained-root overlap checks to compare
solved states. Extrapolation uses no noise. Sweep convergence still requires a
noise-free round trip after the final scheduled positive prefactor.

**Deterministic execution.** A counter-based SplitMix64-family permutation maps
the existing run seed, global sweep, bond, root and coefficient index to each
53-bit uniform sample. Device rank is not part of the key: disjoint global
coefficient ranges have disjoint counters, independent of how a vector is
partitioned. Generation acts on the host vectors the solve already returns,
using the existing executor; no extra full-size host vector or GPU arena is
allocated. Fixed 4096-element reduction chunks define normalization order,
independent of lane count. First measure the input and random norms, then regenerate
the same counter values while adding the scaled direction in place, and finally normalize. Scratch is two
partial norms per chunk. Different H.v/SVD reduction orders may still change solved states across backends.

Source: [WPA14], §§2.6, 4.2;
[CheMPS2 manual §6.2](https://sebwouters.github.io/CheMPS2/inoutput.html#chemps2-convergencescheme);
SplitMix-family mixer: [Steele, Lea and Flood, OOPSLA 2014](https://gee.cs.oswego.edu/dl/papers/oopsla14.pdf).
No CheMPS2 or block2 implementation source was used.
Code: `src/dmrg/run/wavefunction_noise.hpp`, `SweepDriver::run`;
`vm::io::previous_root_discarded_weights`.

## 12. Finite-precision limits

### 12.1 Tied Schmidt spectra at a hard cap

If a hard bond cap cuts through equal Schmidt weights, the optimal retained state is
not unique. For example, either direction of
$\operatorname{diag}(1/\sqrt2,1/\sqrt2)$ is equally good at cap one. Roundoff can break
ties across sectors, while different bases within a tied sector can select different
retained subspaces. Providers and GPU counts can therefore produce different finite-D
states or root trajectories, even with the shared sign and cluster conventions (§6.8).
This concerns multiplets; magnetic components of one SU(2) multiplet remain together.
Compare physical observables and convergence as the cap increases, rather than tensor entries.

Source: nonuniqueness of the truncated SVD at a repeated singular value, (6.11)–(6.13).\
Code: `src/dmrg/tensor/two_site.cpp` `select_singular_candidates`, `canonicalize_shared_vectors`

### 12.2 Small derived observables

Spin density, mutual information and Fock-contracted RDMs subtract quantities that
may be much larger than the result. Their absolute errors include upstream RDM,
probability-repair and contraction errors; near zero, relative accuracy can be poor.
For example, subtracting $300$ from an FP64 value intended as $300+10^{-14}$ can give
zero. Clipping a small negative mutual information does not certify the relative
accuracy of a small positive value. Assess small signals with absolute tolerances
and convergence of the underlying measurements.

Source: cancellation in the spin-density contraction (§10.1), entropy difference (§10.4)
and Fock contraction (§10.3).\
Code: `python/vibemaquis/pyscf.py` `DMRGCI.make_rdm1s`;
`src/dmrg/measurement/orb_q_info.cpp` `orb_q_info`;
`src/dmrg/measurement/rdm3.cpp` `measure_set`

### 12.3 Constant energy offsets

The supported regime is normally normalized states and chemical energies, with total
energy magnitudes up to about $10^5$ hartree for the default $10^{-8}$ hartree sweep
tolerance. FP64 spacing is about $1.82\times10^{-12}$ hartree at $10^4$ and
$1.46\times10^{-11}$ at $10^5$. Tighter tolerances must remain above the resolution
at the chosen energy magnitude. Full sweep energies include the constant core offset:
at $10^{12}$ hartree their spacing is $1.220703125\times10^{-4}$ hartree, so a true
$10^{-8}$ change can round to zero in (7.9). Avoid huge irrelevant offsets or unsuitable
units. The independent local residual gate excludes the core shift, but does not restore
resolution to recorded full-energy differences.

Source: binary64 spacing $2^{\lfloor\log_2|E|\rfloor-52}$ and convergence subtraction (7.9).\
Code: `src/dmrg/run/su2_sweep_driver.cpp` `SweepDriver::run`;
`src/dmrg/run/scalar_solver.hpp` `round_trip_delta`, `sweep_converged`

### 12.4 Dimension-dependent constraint tolerances

Constraint rank and basis-verification tolerances grow with the ambient scalar dimension
(§7.5). At sufficiently large dimensions, nearly parallel independent constraints can
lose a direction under the rank threshold, and verification becomes less restrictive.
The measured constrained solves had no rank loss through ambient dimension 49,502:
the smallest singular value was 0.354068, and the largest solved-root overlap against
every original normalized constraint was $7.57\times10^{-16}$. Nearly parallel constraints
did not occur in those runs. Virtual zero padding did reproduce dimension-dependent
rank loss, including at checkpoint-sized ambient dimensions. The real-solve measurements
therefore do not certify arbitrary large-D constraint families. Retain the final overlap
gates; revisit the thresholds when an actual constraint spectrum approaches them.

Source: numerical-stability measurement study, 2026-11-02, `measure-report.md`, finding 3
(base `b042d1e8`; H₄/H₁₆ constrained solves and virtual-padding checks).\
Code: `src/solver/vector_projection.hpp` `OrthonormalConstraintProjector`, `verify_basis`;
`src/dmrg/run/su2_orthogonal_root.cpp` `ConstrainedLocalStrategy::assess`

### 12.5 Projection-loss subtraction

State-averaged per-root projection losses (6.15) subtract
accumulated squared norms. Measured absolute errors against explicit long-double
residual norms reached $6.32\times10^{-14}$ in real H₁₆ state-average splits and
$1.35\times10^{-13}$ (about $1.4\times10^{-13}$) in a saved N₂ D1024 one-root replay.
A residual weight of $2.69\times10^{-14}$ was reported as zero: losses below about
$3\times10^{-14}$ can disappear in the subtraction. Small negative roundoff losses
are clipped to zero. These are empirical scales for the sampled layouts, not universal
error bounds; zero does not certify exact retention. No material error relative to the
default $10^{-10}$ cutoff was demonstrated. This accounting follows factor selection
and does not select the projected tensors. Accurate losses near $10^{-13}$ or below
require a check for the particular calculation; improved summation alone cannot remove
the cancellation.

Source: numerical-stability measurement study, 2026-11-02, `measure-report.md`, finding 4
(base `b042d1e8`; C₂/H₁₆ splits and saved N₂ projection replay, using the same FP64 factors).\
Code: `src/dmrg/tensor/two_site.cpp` `TwoSiteTensor::split_state_avg`, `detail::checked_projection_loss`

### 12.6 LP64 factorization workspaces

LAPACK and cuSOLVER LP64 workspace counts are limited to 2,147,483,647 elements;
representable input dimensions alone do not guarantee representable workspace.
All checkpoint-derived query shapes fit this limit, including two-root stacks and
sector-scaled D≈10,000 estimates. The largest queried workspaces were 340,996,609 host
and 683,527,619 CUDA double elements, respectively 15.9% and 31.8% of the limit.
The scaled shapes preserve the saved sector distributions; they do not bound every
possible D≈10,000 block. Workspace representability also does not guarantee GPU memory
capacity: the CUDA maximum alone is about 5.47 GB.

Much larger single-block sentinels (32,768² and 40,000²) produced wrapped or zero
workspace counts, or rejected queries. These were queries only, without matrix
allocation or factorization. Before supporting substantially larger individual blocks
or root stacks, query the actual provider and validate the workspace independently of
input dimensions; a successful query with a zero or implausibly small count is insufficient.

Source: numerical-stability measurement study, 2026-11-02, `measure-report.md`, finding 7
(base `b042d1e8`; OpenBLAS 0.3.26/LAPACK 3.12.0 and cuSOLVER 12.0.4 workspace queries).\
Code: `src/linalg/host_backend.cpp` `svd_thin`, `symmetric_eigenvectors_upper`, `qr_factor`, `qr_form_thin_q`;
`src/dmrg/backend/cuda/gpu_factorization.cu` `GpuFactorization::svd`, `GpuFactorization::qr`

## References

- [LS03] Ö. Legeza and J. Sólyom, Optimizing the density-matrix renormalization group method using quantum information entropy, Phys. Rev. B 68, 195116 (2003), §V.A. [arXiv:cond-mat/0305336](https://arxiv.org/abs/cond-mat/0305336).
- [BLMR11] G. Barcza, Ö. Legeza, K. H. Marti and M. Reiher, Quantum-information analysis of electronic states of different molecular structures, Phys. Rev. A 83, 012508 (2011), §III.7. [arXiv:1008.4607](https://arxiv.org/abs/1008.4607).
- [S+15] S. Szalay et al., Tensor product methods and entanglement optimization for ab initio quantum chemistry, Int. J. Quantum Chem. 115, 1342–1391 (2015), §4.4.7. [arXiv:1412.5829](https://arxiv.org/abs/1412.5829).

- [Bar11] G. Barcza, Ö. Legeza, K. H. Marti and M. Reiher, Quantum-information analysis of electronic states of different molecular structures, Phys. Rev. A 83, 012508 (2011). doi:10.1103/PhysRevA.83.012508 (section numbers of arXiv:1008.4607v1)
- [CHG02] G. K.-L. Chan and M. Head-Gordon, Highly correlated calculations with a polynomial cost algorithm: A study of the density matrix renormalization group, J. Chem. Phys. 116, 4462 (2002). doi:10.1063/1.1449459
- [Dav75] E. R. Davidson, The iterative calculation of a few of the lowest eigenvalues and corresponding eigenvectors of large real-symmetric matrices, J. Comput. Phys. 17, 87 (1975). doi:10.1016/0021-9991(75)90065-0
- [EY36] C. Eckart and G. Young, The approximation of one matrix by another of lower rank, Psychometrika 1, 211 (1936). doi:10.1007/BF02288367
- [Fie73] M. Fiedler, Algebraic connectivity of graphs, Czech. Math. J. 23, 298 (1973). doi:10.21136/CMJ.1973.101168
- [Fie75] M. Fiedler, A property of eigenvectors of nonnegative symmetric matrices and its application to graph theory, Czech. Math. J. 25, 619 (1975). doi:10.21136/CMJ.1975.101357
- [KR16] S. Keller and M. Reiher, Spin-adapted matrix product states and operators, J. Chem. Phys. 144, 134101 (2016). doi:10.1063/1.4944921 (equation numbers of arXiv:1602.01145v2)
- [LRH03] Ö. Legeza, J. Röder and B. A. Hess, Controlling the accuracy of the density-matrix renormalization-group method: The dynamical block state selection approach, Phys. Rev. B 67, 125114 (2003). doi:10.1103/PhysRevB.67.125114
- [MG02] I. P. McCulloch and M. Gulácsi, The non-Abelian density matrix renormalization group algorithm, Europhys. Lett. 57, 852 (2002). doi:10.1209/epl/i2002-00393-0 (equation numbers of arXiv:cond-mat/0012319v3)
- [OA15] R. Olivares-Amaya, W. Hu, N. Nakatani, S. Sharma, J. Yang and G. K.-L. Chan, The ab-initio density matrix renormalization group in practice, J. Chem. Phys. 142, 034102 (2015). doi:10.1063/1.4905329
- [OJS90] J. Olsen, P. Jørgensen and J. Simons, Passing the one-billion limit in full configuration-interaction (FCI) calculations, Chem. Phys. Lett. 169, 463 (1990). doi:10.1016/0009-2614(90)85633-N
- [RNW06] J. Rissler, R. M. Noack, S. R. White, Measuring orbital interaction using quantum information theory, Chem. Phys. 323, 519 (2006). doi:10.1016/j.chemphys.2005.10.018
- [SC12] S. Sharma and G. K.-L. Chan, Spin-adapted density matrix renormalization group algorithms for quantum chemistry, J. Chem. Phys. 136, 124121 (2012). doi:10.1063/1.3695642 (equation numbers of arXiv:1408.5039v1)
- [Sch11] U. Schollwöck, The density-matrix renormalization group in the age of matrix product states, Ann. Phys. 326, 96 (2011). doi:10.1016/j.aop.2010.09.012
- [VMK88] D. A. Varshalovich, A. N. Moskalev and V. K. Khersonskii, Quantum Theory of Angular Momentum, World Scientific (1988). doi:10.1142/0270
- [Wou14] S. Wouters, Accurate variational electronic structure calculations with the density matrix renormalization group, PhD thesis, Ghent University (2014). arXiv:1405.1225
- [WVV16] S. Wouters, V. Van Speybroeck, D. Van Neck, DMRG-CASPT2 study of the longitudinal static second hyperpolarizability of all-trans polyenes, J. Chem. Phys. 145, 054120 (2016). doi:10.1063/1.4959817

- [WPA14] S. Wouters, W. Poelmans, P. W. Ayers and D. Van Neck, CheMPS2: a free open-source spin-adapted implementation of the density matrix renormalization group for ab initio quantum chemistry, Comput. Phys. Commun. 185, 1501–1514 (2014). [arXiv:1312.2415](https://arxiv.org/abs/1312.2415).
