"""Runtime local-operator input and the derived family -> LocalOperatorKind adapter.

The generator's local families (``fock4.local_tensor_families``) are derived from
explicit Fock matrices.  The C++ evaluator, however, contracts the runtime
``LocalAlgebra`` operators selected by ``LocalOperatorKind``.  This module solves
exactly, for every generated family and running-spin action, for the unique
runtime kind and nonzero scale with ``family = scale * kind`` on every reduced
block.  The C++ evaluator consumes only the emitted solution.
"""

from __future__ import annotations

from sympy import Integer, simplify

from tools.su2_local_oracle import local_operator_table

from .conventions import LOCAL_MULTIPLETS
from .fock4 import local_tensor_families


# The runtime operators are the derived LocalAlgebra table itself: the same generator
# (tools/su2_local_oracle/local_operator_table.py) emits
# src/dmrg/hamiltonian/local_operator_table.inc, which the C++ LocalAlgebra consumes.
# Rows follow LocalOperatorKind enumerator order; each row is
#   (name, two_rank, action, ((source, target, exact reduced element), ...)).
def _runtime_rows():
    specs, entries = local_operator_table.table()
    return tuple(
        (
            spec.kind,
            spec.two_rank,
            spec.action,
            tuple((e.source, e.target, e.value) for e in entries if e.kind == spec.kind),
        )
        for spec in specs
    )


RUNTIME_LOCAL_OPERATORS = _runtime_rows()

_ORDER = {multiplet.name: index for index, multiplet in enumerate(LOCAL_MULTIPLETS)}
_PARTICLES = {multiplet.name: multiplet.particle_number for multiplet in LOCAL_MULTIPLETS}
_SLOTS = tuple((source, target) for source in _ORDER for target in _ORDER)


def runtime_local_operators():
    """The input table with canonical (source, target) block order and derived deltas."""
    result = []
    for name, two_rank, action, entries in RUNTIME_LOCAL_OPERATORS:
        blocks = []
        for source, target, value in sorted(
            entries, key=lambda entry: (_ORDER[entry[0]], _ORDER[entry[1]])
        ):
            blocks.append(
                {
                    "source": source,
                    "target": target,
                    "two_rank": two_rank,
                    "particle_delta": _PARTICLES[target] - _PARTICLES[source],
                    "rme": simplify(Integer(value) if isinstance(value, int) else value),
                }
            )
        deltas = {block["particle_delta"] for block in blocks}
        if len(deltas) != 1 or len({(b["source"], b["target"]) for b in blocks}) != len(blocks):
            raise ValueError(f"runtime local operator {name} is malformed")
        result.append(
            {
                "name": name,
                "two_rank": two_rank,
                "action": action,
                "particle_delta": deltas.pop(),
                "blocks": blocks,
            }
        )
    return result


def _dense(blocks) -> tuple:
    values = {(block["source"], block["target"]): block["rme"] for block in blocks}
    return tuple(values.get(slot, Integer(0)) for slot in _SLOTS)


def _solve_scale(family: tuple, kind: tuple):
    """Exact nonzero s with family == s * kind on all nine reduced slots, else None."""
    pivot = next((index for index, value in enumerate(kind) if value != 0), None)
    if pivot is None or family[pivot] == 0:
        return None
    scale = simplify(family[pivot] / kind[pivot])
    if all(simplify(lhs - scale * rhs) == 0 for lhs, rhs in zip(family, kind, strict=True)):
        return scale
    return None


def derive_family_adapters():
    """Unique exact (kind, scale) for every generated family and running-spin action.

    The action is the plan step's outgoing minus incoming doubled running spin,
    so it ranges over -2k..2k in steps of two for a rank-k family.  A runtime
    kind is a candidate when its SpinDescriptor (two_rank, action) equals the
    family rank and that action.  Runtime kinds with identical descriptor and
    reduced blocks (identity and identity_full) are one operator; such an alias
    class resolves to its first kind in enumerator order.  Exactly one alias
    class must solve the proportionality, otherwise generation fails.
    """
    runtime = runtime_local_operators()
    kinds = {item["name"]: index for index, item in enumerate(runtime)}
    classes: dict[tuple, list[str]] = {}
    for item in runtime:
        signature = (item["two_rank"], item["action"], _dense(item["blocks"]))
        classes.setdefault(signature, []).append(item["name"])
    result = []
    for family_name, family in sorted(local_tensor_families().items()):
        two_rank = family["two_rank"]
        dense = _dense(family["blocks"])
        for action in range(-two_rank, two_rank + 1, 2):
            matches = []
            for (rank, kind_action, kind_dense), names in classes.items():
                if (rank, kind_action) != (two_rank, action):
                    continue
                scale = _solve_scale(dense, kind_dense)
                if scale is not None:
                    matches.append((names[0], scale))
            if len(matches) != 1:
                raise ValueError(
                    f"family {family_name} action {action} has {len(matches)} runtime matches: "
                    f"{matches}"
                )
            kind, scale = matches[0]
            result.append(
                {
                    "family": family_name,
                    "action": action,
                    "kind": kind,
                    "kind_index": kinds[kind],
                    "scale": scale,
                }
            )
    return result
