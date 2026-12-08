"""Render the recorded idealized all-trans decapentaene orbital-entanglement figure (NumPy + matplotlib only).

    python docs/_static/figures/polyene-orbital-entanglement.py

Optionally replace the JSON using the installed, compiled VibeMaquis API, then
render separately with a plotting environment (no project dependency changes):

    python docs/_static/figures/polyene-orbital-entanglement.py --record
    python docs/_static/figures/polyene-orbital-entanglement.py

AutoCAS-style encoding: node area represents single-orbital entropy and links
represent mutual information; see https://scine.ethz.ch/static/download/documentation/
autocas/v2.3.1/py/plots.html. Here I is explicitly HALF mutual information.
Both panels show the same measured state, with only linear chain positions changed.
Recording needs PySCF and compiled VibeMaquis; it forces all CPU thread counts to
one and builds the idealized geometry and localized pi integrals from scratch.
Pipek-Mezey uses meta-Lowdin populations, exponent 2, and separate occupied/virtual
blocks; see https://pyscf.org/pyscf_api_docs/pyscf.lo.html. The initial order is
PySCF's returned occupied columns followed by returned virtual columns, with no
subsequent sorting. Rendering the recorded JSON never imports PySCF or VibeMaquis.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STEM = HERE / "polyene-orbital-entanglement"
THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
COLORS = {
    "background": "#fbf1c7",
    "ink": "#3c3836",
    "muted": "#665c54",
    "ring": "#d5c4a1",
    "node": "#458588",
}


def theme_colors(theme):
    """Match the documentation's Gruvbox palettes without changing recorded data."""
    if theme == "dark":
        return {
            "background": "#282828",
            "ink": "#ebdbb2",
            "muted": "#bdae93",
            "ring": "#504945",
            "node": "#83a598",
            "accent": "#fe8019",
            "edges": ["#665c54", "#928374", "#83a598", "#fe8019"],
        }
    return {**COLORS, "accent": "#af3a03", "edges": ["#bdae93", "#a89984", "#076678", "#af3a03"]}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry():
    """Planar all-trans C10H12: alternating bonds and trigonal C-H directions."""
    import numpy as np

    carbon = [np.zeros(3)]
    for bond in range(9):
        angle = np.deg2rad(30 if bond % 2 == 0 else -30)
        length = 1.34 if bond % 2 == 0 else 1.46
        carbon.append(carbon[-1] + length * np.array([np.cos(angle), np.sin(angle), 0]))
    atoms = [("C", position.tolist()) for position in carbon]
    for i, position in enumerate(carbon):
        if i in (0, 9):
            neighbor = carbon[1 if i == 0 else 8] - position
            angle = np.arctan2(neighbor[1], neighbor[0])
            directions = [
                np.array([np.cos(angle + delta), np.sin(angle + delta), 0])
                for delta in (2 * np.pi / 3, -2 * np.pi / 3)
            ]
        else:
            directions = [
                -sum(
                    (other - position) / np.linalg.norm(other - position)
                    for other in (carbon[i - 1], carbon[i + 1])
                )
            ]
        for direction in directions:
            direction /= np.linalg.norm(direction)
            atoms.append(("H", (position + 1.09 * direction).tolist()))
    assert len(atoms) == 22
    bonds = np.diff(np.array(carbon), axis=0)
    assert np.allclose(np.linalg.norm(bonds, axis=1), [1.34, 1.46] * 4 + [1.34])
    for left, right in zip(bonds[:-1], bonds[1:]):
        assert np.isclose(np.dot(-left, right) / np.linalg.norm(left) / np.linalg.norm(right), -0.5)
    normals = np.cross(bonds[:-1], bonds[1:])
    for left, right in zip(normals[:-1], normals[1:]):
        assert np.isclose(np.dot(left, right) / np.linalg.norm(left) / np.linalg.norm(right), -1)
    return atoms


def integrals():
    """Select the canonical pi span, then localize its occupied/virtual blocks."""
    import numpy as np
    import pyscf
    from pyscf import ao2mo, gto, lib, lo, mcscf, scf, symm
    from pyscf.tools import fcidump

    lib.num_threads(1)
    atoms = geometry()
    started = perf_counter()
    mol = gto.M(
        atom=atoms,
        unit="Angstrom",
        basis="cc-pvdz",
        symmetry="Cs",
        charge=0,
        spin=0,
        verbose=4,
        max_memory=3000,
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    labels = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff)
    odd = np.flatnonzero(labels == 'A"')
    occupied = odd[mf.mo_occ[odd] == 2]
    virtual = odd[mf.mo_occ[odd] == 0]
    assert len(occupied) == 5 and len(virtual) >= 6
    virtual = virtual[np.argsort(mf.mo_energy[virtual])]
    active = np.array(sorted([*occupied, *virtual[:5]], key=lambda i: mf.mo_energy[i]))
    mocas = mf.mo_coeff[:, active]
    overlap = mf.get_ovlp()
    fock = mf.get_fock()
    canonical_residual = np.max(np.abs(fock @ mocas - (overlap @ mocas) * mf.mo_energy[active]))
    assert canonical_residual < 1e-7
    assert np.max(np.abs(mocas.T @ overlap @ mocas - np.eye(10))) < 1e-10

    # Direct reflection in the ORIGINAL molecular xy plane verifies the Cs label;
    # PySCF may rotate its internal symmetry axes. Coordinates below are in bohr.
    points = mol.atom_coords()[:10] + np.array([0.37, 0.21, 0.63])
    reflected = points * np.array([1, 1, -1])
    values = mol.eval_gto("GTOval_sph", points) @ mf.mo_coeff[:, odd]
    mirror_values = mol.eval_gto("GTOval_sph", reflected) @ mf.mo_coeff[:, odd]
    reflection_residual = np.linalg.norm(values + mirror_values) / np.linalg.norm(values)
    assert reflection_residual < 1e-10

    # S-metric projection onto carbon pz AO spans quantifies valence pi character.
    ao_labels = mol.ao_labels()
    # Strip labels rather than depending on PySCF's column padding.
    carbon_pz = [
        i for i, label in enumerate(ao_labels) if " C " in label and label.strip().endswith("pz")
    ]
    carbon_2pz = [i for i in carbon_pz if "2pz" in ao_labels[i]]
    assert len(carbon_2pz) == 10 and len(carbon_pz) == 20

    def projection(indices):
        amplitudes = overlap[indices] @ mf.mo_coeff
        return np.einsum(
            "pi,pi->i", amplitudes, np.linalg.solve(overlap[np.ix_(indices, indices)], amplitudes)
        )

    pz_weight = projection(carbon_pz)
    pz2_weight = projection(carbon_2pz)
    assert np.min(pz_weight[active]) > 0.8
    frozen = [i for i, occ in enumerate(mf.mo_occ) if occ == 2 and i not in active]
    external = [i for i in range(mol.nao_nr()) if i not in frozen and i not in active]
    assert len(frozen) == 31
    canonical_mo = mf.mo_coeff[:, frozen + active.tolist() + external]
    mc = mcscf.CASCI(mf, 10, 10)
    canonical_h1, canonical_ecore = mc.get_h1eff(canonical_mo)
    canonical_h2 = ao2mo.restore(1, ao2mo.kernel(mol, mocas), 10)

    localized_blocks, localization = [], []
    # PySCF's atomic guess and built-in maximum-overlap output sorting are
    # deterministic. Keep the actual kernel output; do not reorder by position.
    for name, ids in (("occupied", occupied), ("virtual", virtual[:5])):
        ids = np.array(sorted(ids, key=lambda i: mf.mo_energy[i]))
        localizer = lo.PM(mol, mf.mo_coeff[:, ids], pop_method="meta_lowdin")
        localizer.init_guess = "atomic"
        localizer.exponent = 2
        localizer.algorithm = "ciah"
        localizer.conv_tol = 1e-10
        localizer.conv_tol_grad = 1e-6
        localizer.max_cycle = 200
        localizer.max_iters = 20
        localizer.max_stepsize = 0.05
        settings = {
            key: getattr(localizer, key)
            for key in (
                "pop_method",
                "exponent",
                "algorithm",
                "init_guess",
                "conv_tol",
                "conv_tol_grad",
                "max_cycle",
                "max_iters",
                "max_stepsize",
                "ah_trust_region",
                "ah_start_tol",
                "ah_start_cycle",
                "ah_level_shift",
                "ah_conv_tol",
                "ah_lindep",
                "ah_max_cycle",
                "kf_interval",
                "kf_trust_region",
            )
        }
        history = []

        def capture(state):
            history.append(
                {
                    "cycle": state["imacro"] + 1,
                    "objective": float(state["e"]),
                    "objective_delta": float(state["de"]),
                    "gradient_norm": float(state["norm_gorb"]),
                    "converged": bool(state["conv"]),
                }
            )

        block = localizer.kernel(callback=capture)
        final_gradient = float(np.linalg.norm(localizer.get_grad()))
        if not history or not history[-1]["converged"] or final_gradient > 1e-6:
            raise RuntimeError(f"{name} Pipek-Mezey did not converge: {history[-1:]}")
        localized_blocks.append(block)
        localization.append(
            {
                "block": name,
                "input_rhf_mo_ids_zero_based": ids.tolist(),
                "settings": settings,
                "history": history,
                "converged": True,
                "final_gradient_norm": final_gradient,
                "output_order": "unmodified PySCF kernel return, including its built-in maximum-overlap mapping to input columns",
            }
        )
    localized = np.column_stack(localized_blocks)
    rotation = mocas.T @ overlap @ localized
    mo = np.column_stack((mf.mo_coeff[:, frozen], localized, mf.mo_coeff[:, external]))
    h1, ecore = mc.get_h1eff(mo)
    h2_full = ao2mo.restore(1, ao2mo.kernel(mol, localized), 10)
    h2 = ao2mo.restore(8, h2_full, 10)

    # Independent paths: directly AO-transformed localized integrals versus a
    # four-index rotation of canonical active integrals (only 10^4 entries).
    transformed_h2 = np.einsum(
        "ap,bq,cr,ds,abcd->pqrs",
        rotation,
        rotation,
        rotation,
        rotation,
        canonical_h2,
        optimize=True,
    )
    core_dm = 2 * mf.mo_coeff[:, frozen] @ mf.mo_coeff[:, frozen].T
    core_j, core_k = mf.get_jk(mol, core_dm)
    core_potential = core_j - 0.5 * core_k
    core_energy = mol.energy_nuc() + np.einsum("ij,ji", core_dm, mf.get_hcore())
    core_energy += 0.5 * np.einsum("ij,ji", core_dm, core_potential)
    occupations = np.diag([2.0] * 5 + [0.0] * 5)
    hf_from_active = ecore + 2 * np.trace(h1[:5, :5])
    hf_from_active += sum(
        2 * h2_full[i, i, j, j] - h2_full[i, j, j, i] for i in range(5) for j in range(5)
    )
    checks = {
        "ao_s_orthonormality_max": float(
            np.max(np.abs(localized.T @ overlap @ localized - np.eye(10)))
        ),
        "active_projector_max": float(
            np.max(np.abs(localized @ localized.T @ overlap - mocas @ mocas.T @ overlap))
        ),
        "occupied_projector_max": float(
            np.max(
                np.abs(
                    localized[:, :5] @ localized[:, :5].T @ overlap
                    - mocas[:, :5] @ mocas[:, :5].T @ overlap
                )
            )
        ),
        "virtual_projector_max": float(
            np.max(
                np.abs(
                    localized[:, 5:] @ localized[:, 5:].T @ overlap
                    - mocas[:, 5:] @ mocas[:, 5:].T @ overlap
                )
            )
        ),
        "block_occupation_rotation_max": float(
            np.max(np.abs(rotation @ occupations @ rotation.T - occupations))
        ),
        "h1_rotated_vs_direct_max_hartree": float(
            np.max(np.abs(rotation.T @ canonical_h1 @ rotation - h1))
        ),
        "h2_rotated_vs_direct_max_hartree": float(np.max(np.abs(transformed_h2 - h2_full))),
        "h1_core_formula_max_hartree": float(
            np.max(np.abs(localized.T @ (mf.get_hcore() + core_potential) @ localized - h1))
        ),
        "core_energy_formula_difference_hartree": float(abs(core_energy - ecore)),
        "core_energy_rotation_difference_hartree": float(abs(canonical_ecore - ecore)),
        "rhf_energy_reconstruction_difference_hartree": float(abs(hf_from_active - mf.e_tot)),
    }
    assert max(checks.values()) < 1e-8, checks
    source = STEM.with_suffix(".fcidump")
    # Each block stays inside A-double-prime; all active Molpro Cs irreps are 2.
    fcidump.from_integrals(str(source), h1, h2, 10, 10, nuc=ecore, ms=0, orbsym=[2] * 10)
    roundtrip = fcidump.read(str(source), verbose=False)
    checks["fcidump_h1_roundtrip_max_hartree"] = float(np.max(np.abs(roundtrip["H1"] - h1)))
    checks["fcidump_h2_roundtrip_max_hartree"] = float(
        np.max(np.abs(ao2mo.restore(1, roundtrip["H2"], 10) - h2_full))
    )
    checks["fcidump_core_roundtrip_difference_hartree"] = float(abs(roundtrip["ECORE"] - ecore))
    assert max(checks.values()) < 1e-8, checks
    candidate = [*occupied, *virtual[:10]]
    return source, {
        "molecule": "idealized planar all-trans decapentaene C10H12",
        "geometry_angstrom": atoms,
        "geometry_recipe": "C-C alternating 1.34/1.46 A; bond headings +30/-30 degrees; C-C-C 120 degrees; planar trigonal C-H 1.09 A",
        "basis": "cc-pvdz",
        "charge": 0,
        "spin_twice": 0,
        "pyscf_version": pyscf.__version__,
        "symmetry": mol.groupname,
        "scf": {
            "method": "RHF",
            "energy_hartree": mf.e_tot,
            "converged": bool(mf.converged),
            "conv_tol": mf.conv_tol,
            "conv_tol_grad": mf.conv_tol_grad,
            "max_cycle": mf.max_cycle,
        },
        "selection": "all five occupied molecular-plane-odd RHF orbitals plus five lowest-energy odd virtuals, in increasing canonical RHF energy order before split localization",
        "active_rhf_mo_ids_zero_based": active.tolist(),
        "frozen_doubly_occupied_count": len(frozen),
        "frozen_rhf_mo_ids_zero_based": frozen,
        "active_occupations": mf.mo_occ[active].tolist(),
        "active_irreps": labels[active].tolist(),
        "active_energies_hartree": mf.mo_energy[active].tolist(),
        "odd_occupied_count": len(occupied),
        "odd_virtual_count": len(virtual),
        "virtual_pi_selection_gap_hartree": float(
            mf.mo_energy[virtual[5]] - mf.mo_energy[virtual[4]]
        ),
        "canonical_fock_residual_max": float(canonical_residual),
        "xy_plane_odd_reflection_relative_residual": float(reflection_residual),
        "carbon_pz_projection": "S-metric orthogonal projection onto all 20 carbon 2pz/3pz AOs (and separately the ten 2pz AOs)",
        "pi_candidates": [
            {
                "rhf_mo_id": int(i),
                "energy_hartree": float(mf.mo_energy[i]),
                "occupation": float(mf.mo_occ[i]),
                "carbon_pz_weight": float(pz_weight[i]),
                "carbon_2pz_weight": float(pz2_weight[i]),
            }
            for i in candidate
        ],
        "localization": {
            "method": "split occupied/virtual Pipek-Mezey, meta-Lowdin atomic populations, exponent 2",
            "reference": "https://pyscf.org/pyscf_api_docs/pyscf.lo.html",
            "initial_guess": "PySCF atomic projection within each energy-ordered canonical block; PySCF deterministic cosine perturbation if gradient < 1e-5; no random seed",
            "initial_order": "unmodified occupied kernel return followed by unmodified virtual kernel return; no spatial sorting or scrambling",
            "blocks": localization,
            "canonical_to_localized_rotation": rotation.tolist(),
        },
        "validation": checks,
        "integral_core_energy_hartree": ecore,
        "orbital_symmetries_molpro": [2] * 10,
        "thread_environment": {key: os.environ.get(key) for key in THREAD_ENV},
        "pyscf_config": "empty PYSCF_CONFIG_FILE; no user configuration overrides",
        "integral_generation_wall_seconds": perf_counter() - started,
    }


def ordering_cost(mutual, order):
    """Sum over unordered pairs, with LINEAR chain distances (no wraparound)."""
    import numpy as np

    positions = np.argsort(order)
    distance = positions[:, None] - positions[None, :]
    return float(np.sum(np.triu(np.asarray(mutual) * distance**2, 1)))


def record():
    """One localized initial-order solve; measurements retain input-orbital IDs."""
    # Set before importing NumPy, PySCF or the compiled API.
    for name in THREAD_ENV:
        os.environ[name] = "1"
    import vibemaquis as vm
    from vibemaquis import _core

    # Ignore machine-specific PySCF defaults so the documented command is portable.
    with tempfile.TemporaryDirectory(prefix="polyene-pyscf-") as config_dir:
        config = Path(config_dir) / "empty-config.py"
        config.write_text("")
        os.environ["PYSCF_CONFIG_FILE"] = str(config)
        source, preparation = integrals()
    trials = []
    # Bound the calculation at 256; retain finite-D warnings rather than imply FCI.
    for cap in (128, 256):
        opts = vm.DMRGOpts(max_bond_dims=(cap,), execution=vm.Execution(cpu_threads=1))
        if opts.davidson_tol != 1e-5 or opts.davidson_max_iterations != 1000:
            raise ValueError("Use the standard Davidson controls")
        result = vm.run(source, opts)
        if result.status != vm.Status.CONVERGED:
            raise RuntimeError(f"Solve failed: {result.status}: {result.message}")
        trials.append(
            {
                "max_bond_dim": cap,
                "status": result.status.name,
                "energy_hartree": result.roots[0].energy,
                "warnings": [
                    {"kind": str(warning.kind), "message": warning.message}
                    for warning in result.warnings
                ],
                "solver_wall_seconds": result.wall_seconds,
                "final_maximum_discarded_weight": result.roots[0]
                .sweeps[-1]
                .maximum_discarded_weight,
            }
        )
        if not result.warnings:
            break
    root = result.roots[0]
    started = perf_counter()
    info = vm.orb_q_info(root.wf, execution=vm.Execution(cpu_threads=1))
    measurement_seconds = perf_counter() - started
    if not info.valid:
        raise RuntimeError("Orbital quantum information is invalid")

    # Persist resolved controls, including defaults; enum values have stable names.
    names = (
        "max_bond_dims",
        "min_bond_dims",
        "orbital_order",
        "fiedler_bond_dim",
        "max_sweeps",
        "energy_tol",
        "discarded_weight_cutoff",
        "davidson_tol",
        "davidson_max_iterations",
        "noise",
        "stability_check",
        "cpu_threads",
        "backend",
        "gpu_devices",
        "max_memory",
        "nroots",
        "excited_method",
        "weights",
        "warmup_roots",
        "warmup_sweeps",
        "warmup_bond_dim",
        "restart",
        "chkp",
        "extrapolate",
    )
    controls = {name: getattr(opts, name) for name in names}
    controls.update(
        backend=opts.execution.backend.name,
        excited_method=opts.excited_method.name,
        spin_twice=opts.sector.spin_twice,
        irrep=opts.sector.irrep,
    )
    sweep_fields = (
        "sweep_index",
        "requested_bond_dimension",
        "energy",
        "energy_delta",
        "maximum_independent_residual_norm",
        "maximum_discarded_weight",
        "objective_converged",
        "residual_accepted",
        "converged",
    )
    data = {
        "provenance": {
            "captured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python_version": sys.version,
            "compiled_module": Path(_core.__file__).name,
            "compiled_module_sha256": sha256(Path(_core.__file__)),
            "checkout_revision_at_capture": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
            ).strip(),
            "generator": str(Path(__file__).resolve().relative_to(REPO)),
            "generator_sha256_at_capture": sha256(Path(__file__)),
            "fcidump": str(source.relative_to(REPO)),
            "fcidump_sha256": sha256(source),
            "integral_generation": preparation,
            "bond_dim_trials": trials,
            "bond_dim_selection": "start at 128; retry at 256 only on solver warnings; bounded at 256",
        },
        "controls": controls,
        "result": {
            "status": result.status.name,
            "root_status": root.status.name,
            "energy_hartree": root.energy,
            "norm": root.norm,
            "solver_wall_seconds": result.wall_seconds,
            "measurement_wall_seconds": measurement_seconds,
            "warnings": [
                {"kind": str(warning.kind), "message": warning.message}
                for warning in result.warnings
            ],
            "actual_solver_order": list(result.input.orbital_order),
            "norb": result.input.nsites,
            "nelec": result.input.header_nelec,
            "ms2": result.input.header_ms2,
            "sweeps": [
                {name: getattr(sweep, name) for name in sweep_fields} for sweep in root.sweeps
            ],
        },
        "conventions": {
            "density_matrix": info.convention.name,
            "symmetry": info.symmetry.name,
            "total_spin_twice": info.total_spin_twice,
            "entropy_log": "natural (nats)",
            "mutual_info": "I[i,j] = (s1[i] + s1[j] - s2[i,j]) / 2 for i != j; I[i,i] = 0",
            "orbital_ids": "zero-based original FCIDUMP orbital IDs",
            "panels": "one measured state; only linear chain positions are permuted",
            "fiedler_order": "info.fiedler_order from this state, not an automatic solver prepass",
        },
        "s1": info.s1.tolist(),
        "s2": info.s2.tolist(),
        "mutual_info": info.mutual_info.tolist(),
        "initial_order": list(range(info.norbitals)),
        "fiedler_order": list(info.fiedler_order),
        "display": {
            "node_area_points2_per_nat": 1600,
            "edge_lower_bounds_nats": [0.001, 0.01, 0.03, 0.07],
            "edge_widths_points": [0.5, 0.7, 1.8, 3.0],
            "edge_colors": ["#bdae93", "#a89984", "#076678", "#af3a03"],
            "edge_omission": "I < 0.001 nats omitted identically in both panels",
            "linear_order": "left to right; no wraparound",
        },
    }
    initial_cost = ordering_cost(info.mutual_info, data["initial_order"])
    fiedler_cost = ordering_cost(info.mutual_info, data["fiedler_order"])
    data["ordering_cost"] = {
        "formula": "sum_{i<j} I[i,j] * (position[i] - position[j])**2; linear chain, no wraparound",
        "initial": initial_cost,
        "fiedler": fiedler_cost,
        "relative_reduction": 1 - fiedler_cost / initial_cost,
        "interpretation": "same-state entanglement locality metric; no measured solver speedup",
    }
    return data


def validate(data):
    """Check recorded arrays and both permutations without invoking the solver."""
    import numpy as np

    n = data["result"]["norb"]
    s1 = np.asarray(data["s1"])
    s2 = np.asarray(data["s2"])
    mutual = np.asarray(data["mutual_info"])
    assert n == 10 and data["result"]["nelec"] == 10
    assert s1.shape == (n,) and s2.shape == mutual.shape == (n, n)
    assert all(np.isfinite(array).all() for array in (s1, s2, mutual))
    assert s1.min() >= 0 and mutual.min() >= -1e-12
    assert np.allclose(s2, s2.T, atol=1e-12, rtol=0)
    assert np.allclose(mutual, mutual.T, atol=1e-12, rtol=0)
    expected = (s1[:, None] + s1[None, :] - s2) / 2
    np.fill_diagonal(expected, 0)
    assert np.allclose(mutual, expected, atol=1e-12, rtol=0)
    assert data["result"]["status"] == data["result"]["root_status"] == "CONVERGED"
    assert data["result"]["actual_solver_order"] == data["initial_order"] == list(range(n))
    for key in ("initial_order", "fiedler_order"):
        order = np.asarray(data[key])
        assert np.array_equal(np.sort(order), np.arange(n))
        # Permuting both axes, then undoing, must recover the identical data.
        inverse = np.argsort(order)
        assert np.array_equal(s1[order][inverse], s1)
        assert np.array_equal(mutual[np.ix_(order, order)][np.ix_(inverse, inverse)], mutual)
    for name in ("initial", "fiedler"):
        assert np.isclose(
            ordering_cost(mutual, data[f"{name}_order"]),
            data["ordering_cost"][name],
            rtol=1e-14,
            atol=0,
        )
    assert data["controls"]["davidson_tol"] == 1e-5
    assert data["controls"]["davidson_max_iterations"] == 1000
    preparation = data["provenance"]["integral_generation"]
    assert [[symbol, xyz] for symbol, xyz in preparation["geometry_angstrom"]] == [
        [symbol, xyz] for symbol, xyz in geometry()
    ]
    assert preparation["odd_occupied_count"] == 5
    assert preparation["active_occupations"] == [2] * 5 + [0] * 5
    assert preparation["active_irreps"] == ['A"'] * n
    assert max(preparation["validation"].values()) < 1e-8
    assert all(
        block["converged"] and block["final_gradient_norm"] < 1e-6
        for block in preparation["localization"]["blocks"]
    )
    assert sha256(STEM.with_suffix(".fcidump")) == data["provenance"]["fcidump_sha256"]
    print(f"Validated {n} orbitals, half mutual information, and both permutations")


def plot(data, theme="light"):
    COLORS = theme_colors(theme)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.path import Path as PlotPath
    from matplotlib.patches import PathPatch

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": COLORS["ink"],
            "svg.fonttype": "none",
            "svg.hashsalt": "polyene-orbital-entanglement",
        }
    )
    s1 = np.asarray(data["s1"])
    mutual = np.asarray(data["mutual_info"])
    style = {**data["display"], "edge_colors": COLORS["edges"]}
    lower = np.asarray(style["edge_lower_bounds_nats"])
    areas = s1 * style["node_area_points2_per_nat"]
    fig, axes = plt.subplots(2, 1, figsize=(11.6, 7.8))
    fig.patch.set_facecolor(COLORS["background"])
    fig.subplots_adjust(left=0.065, right=0.96, bottom=0.28, top=0.80, hspace=0.50)
    fig.text(0.065, 0.94, "Orbital ordering", fontsize=20, weight="bold")
    fig.text(
        0.065,
        0.895,
        r"Idealized all-trans decapentaene  ·  CAS(10,10)  ·  cc-pVDZ  ·  localized $\pi$ orbitals (split PM)",
        fontsize=11.5,
    )
    costs = data["ordering_cost"]
    direction = "lower" if costs["relative_reduction"] >= 0 else "higher"
    fig.text(
        0.96,
        0.84,
        f"{abs(costs['relative_reduction']):.1%} {direction} " + r"$C_2$",
        ha="right",
        fontsize=12,
        weight="bold",
        color=COLORS["ink"],
    )
    pairs = sorted((mutual[i, j], i, j) for i in range(len(s1)) for j in range(i))
    for ax, key, title, cost in zip(
        axes,
        ("initial_order", "fiedler_order"),
        ("a   Initial order (occupied then virtual)", "b   Fiedler order"),
        (costs["initial"], costs["fiedler"]),
    ):
        order = np.asarray(data[key])
        positions = np.argsort(order)
        ax.plot([0, len(s1) - 1], [0, 0], color=COLORS["ring"], lw=1, zorder=0)
        # Quadratic Bezier arc height grows with TRUE linear chain separation.
        # Draw weak links first, using identical bins and cutoff in both panels.
        for strength, i, j in pairs:
            if strength < lower[0]:
                continue
            level = np.searchsorted(lower, strength, side="right") - 1
            left, right = sorted((positions[i], positions[j]))
            vertices = [(left, 0), ((left + right) / 2, 0.8 * (right - left)), (right, 0)]
            path = PlotPath(vertices, [PlotPath.MOVETO, PlotPath.CURVE3, PlotPath.CURVE3])
            ax.add_patch(
                PathPatch(
                    path,
                    fill=False,
                    color=style["edge_colors"][level],
                    lw=style["edge_widths_points"][level],
                    zorder=1,
                )
            )
        ax.scatter(
            positions,
            np.zeros(len(s1)),
            s=areas,
            color=COLORS["node"],
            edgecolor=COLORS["ink"],
            linewidth=0.8,
            zorder=3,
            clip_on=False,
        )
        for orbital, position in enumerate(positions):
            ax.annotate(
                str(orbital),
                (position, 0),
                xytext=(0, -23),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=11.5,
                weight="bold",
                clip_on=False,
            )
        ax.set(xlim=(-0.45, len(s1) - 0.55), ylim=(-0.8, 3.8))
        ax.axis("off")
        ax.set_title(
            title + rf"  ·  $C_2 = {cost:.2f}$", loc="left", fontsize=12, weight="bold", pad=10
        )

    # Shared numeric legends reproduce the exact point-area and edge mappings.
    fig.text(0.065, 0.19, r"Node area: $s_i^{(1)}$ (nats)", fontsize=10.5, weight="bold")
    node_handles = [
        plt.scatter(
            [],
            [],
            s=value * style["node_area_points2_per_nat"],
            facecolor=COLORS["node"],
            edgecolor=COLORS["ink"],
            linewidth=0.8,
            label=f"{value:.2f}",
        )
        for value in (0.10, 0.25, 0.40)
    ]
    fig.legend(
        handles=node_handles,
        loc="lower left",
        bbox_to_anchor=(0.062, 0.11),
        frameon=False,
        ncol=3,
        fontsize=10,
        handletextpad=0.8,
        columnspacing=1.7,
    )
    fig.text(
        0.52,
        0.19,
        r"Links: $I_{ij} = \frac{1}{2}(s_i^{(1)} + s_j^{(1)} - s_{ij}^{(2)})$, nats",
        fontsize=10.5,
        weight="bold",
    )
    labels = (r"$10^{-3}$–$10^{-2}$", r"$0.01$–$0.03$", r"$0.03$–$0.07$", r"$\geq 0.07$")
    edge_handles = [
        Line2D([], [], color=color, lw=width, label=label)
        for color, width, label in zip(style["edge_colors"], style["edge_widths_points"], labels)
    ]
    fig.legend(
        handles=edge_handles,
        loc="lower left",
        bbox_to_anchor=(0.515, 0.095),
        frameon=False,
        ncol=2,
        fontsize=10,
        columnspacing=1.4,
        handlelength=2.0,
    )
    fig.text(
        0.065,
        0.065,
        r"$C_2=\sum_{i<j} I_{ij}(p_i-p_j)^2$; $p_i$: linear chain position. Same state, original orbital IDs.",
        fontsize=10,
        color=COLORS["muted"],
    )
    fig.text(
        0.065,
        0.025,
        r"Links with $I < 10^{-3}$ omitted. Pipek–Mezey: occupied and virtual blocks localized separately.",
        fontsize=9.5,
        color=COLORS["muted"],
    )
    for suffix in ("svg", "png"):
        output = HERE / f"{STEM.name}{'-dark' if theme == 'dark' else ''}.{suffix}"
        fig.savefig(output, dpi=240, metadata={"Date": None} if suffix == "svg" else {})
        if suffix == "svg":
            output.write_text(
                "\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n"
            )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record", action="store_true", help="Solve, measure and replace JSON; do not plot"
    )
    parser.add_argument(
        "--check", action="store_true", help="Validate recorded arrays without plotting"
    )
    parser.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    args = parser.parse_args()
    if args.record:
        data = record()
        validate(data)
        STEM.with_suffix(".json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        data = json.loads(STEM.with_suffix(".json").read_text())
        validate(data)
        if not args.check:
            for theme in ("light", "dark") if args.theme == "both" else (args.theme,):
                plot(data, theme)


if __name__ == "__main__":
    main()
