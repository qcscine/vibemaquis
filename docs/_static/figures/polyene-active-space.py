"""Measured active-space illustration; rendering needs only NumPy and matplotlib.

    python docs/_static/figures/polyene-active-space.py --record
    python docs/_static/figures/polyene-active-space.py

Recording needs PySCF and compiled VibeMaquis. It forces one CPU thread and an
empty PySCF configuration; cap 128, then 256 only on solver warnings. Geometry
is imported from the sibling ordering illustration, whose files stay unchanged.
The ten pi orbitals use the same split Pipek-Mezey settings and raw output order;
the highest occupied and lowest virtual plane-even RHF orbitals stay canonical.
The threshold plot is an AutoCAS-style diagnostic, not the full AutoCAS protocol
or a claim of a universally optimal active space. The retained-space Fiedler
order uses the selected submatrix of the same candidate-state mutual information;
it is not a new CAS(10,10) solve or a change to public info.fiedler_order. Sources:
https://scine.ethz.ch/static/download/documentation/autocas/v2.3.1/py/plots.html
https://scine.ethz.ch/static/download/documentation/autocas/v3.0.0/py/_modules/scine_autocas/cas_selection/autocas.html
"""

import argparse
import hashlib
import importlib.util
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
STEM = HERE / "polyene-active-space"
SIBLING = HERE / "polyene-orbital-entanglement.py"
spec = importlib.util.spec_from_file_location("polyene_ordering", SIBLING)
ordering = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ordering)
geometry, sha256 = ordering.geometry, ordering.sha256
THREAD_ENV, COLORS = ordering.THREAD_ENV, ordering.COLORS


def integrals():
    """Select pi plus two sigma candidates, then split-localize only the pi blocks."""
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
    even = np.flatnonzero(labels == "A'")
    sigma_occ = int(max(even[mf.mo_occ[even] == 2], key=lambda i: mf.mo_energy[i]))
    sigma_virt = int(min(even[mf.mo_occ[even] == 0], key=lambda i: mf.mo_energy[i]))
    # Natural block order: five localized occupied pi, occupied sigma,
    # five localized virtual pi, virtual sigma. No index scrambling.
    active = np.array([*occupied, sigma_occ, *virtual[:5], sigma_virt])
    mocas = mf.mo_coeff[:, active]
    overlap = mf.get_ovlp()
    fock = mf.get_fock()
    canonical_residual = np.max(np.abs(fock @ mocas - (overlap @ mocas) * mf.mo_energy[active]))
    assert canonical_residual < 1e-7
    assert np.max(np.abs(mocas.T @ overlap @ mocas - np.eye(12))) < 1e-10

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
    assert np.min(pz_weight[[*occupied, *virtual[:5]]]) > 0.8
    frozen = [i for i, occ in enumerate(mf.mo_occ) if occ == 2 and i not in active]
    external = [i for i in range(mol.nao_nr()) if i not in frozen and i not in active]
    assert len(frozen) == 30
    canonical_mo = mf.mo_coeff[:, frozen + active.tolist() + external]
    mc = mcscf.CASCI(mf, 12, 12)
    canonical_h1, canonical_ecore = mc.get_h1eff(canonical_mo)
    canonical_h2 = ao2mo.restore(1, ao2mo.kernel(mol, mocas), 12)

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
    localized = np.column_stack(
        (
            localized_blocks[0],
            mf.mo_coeff[:, sigma_occ],
            localized_blocks[1],
            mf.mo_coeff[:, sigma_virt],
        )
    )
    # Quantify sigma valence character using an S-metric projection onto
    # C 2s/2px/2py and H 1s (the minimal in-plane valence AO span).
    valence = [
        i
        for i, label in enumerate(ao_labels)
        if (" C " in label and label.strip().endswith(("2s", "2px", "2py")))
        or (" H " in label and label.strip().endswith("1s"))
    ]
    valence_weight = projection(valence)
    assert len(valence) == 42
    sigma_values = mol.eval_gto("GTOval_sph", points) @ mf.mo_coeff[:, [sigma_occ, sigma_virt]]
    sigma_mirror = mol.eval_gto("GTOval_sph", reflected) @ mf.mo_coeff[:, [sigma_occ, sigma_virt]]
    even_residual = np.linalg.norm(sigma_values - sigma_mirror) / np.linalg.norm(sigma_values)
    assert even_residual < 1e-10
    print(
        "SIGMA CANDIDATES",
        [sigma_occ, sigma_virt],
        "valence weights",
        valence_weight[[sigma_occ, sigma_virt]].tolist(),
        flush=True,
    )
    rotation = mocas.T @ overlap @ localized
    mo = np.column_stack((mf.mo_coeff[:, frozen], localized, mf.mo_coeff[:, external]))
    h1, ecore = mc.get_h1eff(mo)
    h2_full = ao2mo.restore(1, ao2mo.kernel(mol, localized), 12)
    h2 = ao2mo.restore(8, h2_full, 12)

    # Independent paths: directly AO-transformed localized integrals versus a
    # four-index rotation of canonical active integrals (12^4 entries).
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
    occupations = np.diag([2.0] * 6 + [0.0] * 6)
    hf_from_active = ecore + 2 * np.trace(h1[:6, :6])
    hf_from_active += sum(
        2 * h2_full[i, i, j, j] - h2_full[i, j, j, i] for i in range(6) for j in range(6)
    )
    checks = {
        "ao_s_orthonormality_max": float(
            np.max(np.abs(localized.T @ overlap @ localized - np.eye(12)))
        ),
        "active_projector_max": float(
            np.max(np.abs(localized @ localized.T @ overlap - mocas @ mocas.T @ overlap))
        ),
        "occupied_projector_max": float(
            np.max(
                np.abs(
                    localized[:, :6] @ localized[:, :6].T @ overlap
                    - mocas[:, :6] @ mocas[:, :6].T @ overlap
                )
            )
        ),
        "virtual_projector_max": float(
            np.max(
                np.abs(
                    localized[:, 6:] @ localized[:, 6:].T @ overlap
                    - mocas[:, 6:] @ mocas[:, 6:].T @ overlap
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
    fcidump.from_integrals(
        str(source), h1, h2, 12, 12, nuc=ecore, ms=0, orbsym=[2] * 5 + [1] + [2] * 5 + [1]
    )
    roundtrip = fcidump.read(str(source), verbose=False)
    checks["fcidump_h1_roundtrip_max_hartree"] = float(np.max(np.abs(roundtrip["H1"] - h1)))
    checks["fcidump_h2_roundtrip_max_hartree"] = float(
        np.max(np.abs(ao2mo.restore(1, roundtrip["H2"], 12) - h2_full))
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
        "selection": "five occupied molecular-plane-odd RHF orbitals and five lowest-energy odd virtuals; additionally highest-energy occupied plane-even RHF MO and lowest-energy plane-even virtual; pi blocks split-PM localized, sigma singletons unchanged",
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
            "initial_order": "occupied pi kernel return, occupied sigma, virtual pi kernel return, virtual sigma; no spatial sorting or scrambling",
            "blocks": localization,
            "canonical_to_localized_rotation": rotation.tolist(),
        },
        "validation": checks,
        "integral_core_energy_hartree": ecore,
        "orbital_symmetries_molpro": [2] * 5 + [1] + [2] * 5 + [1],
        "sigma_selection": {
            "definition": "highest-energy occupied and lowest-energy virtual A-prime canonical RHF MOs; unchanged singletons",
            "rhf_mo_ids_zero_based": [sigma_occ, sigma_virt],
            "fcidump_orbital_ids": [5, 11],
            "energies_hartree": mf.mo_energy[[sigma_occ, sigma_virt]].tolist(),
            "valence_projection": "S-metric projection onto 30 C 2s/2px/2py and 12 H 1s AOs",
            "valence_weights": valence_weight[[sigma_occ, sigma_virt]].tolist(),
            "carbon_pz_weights": pz_weight[[sigma_occ, sigma_virt]].tolist(),
            "character": "occupied is valence-like; the virtual has minority projection onto the minimal in-plane valence AO span (recorded weights); no pure-valence sigma-star assignment",
            "xy_plane_even_reflection_relative_residual": float(even_residual),
        },
        "orbital_ids": {
            "occupied_pi": list(range(5)),
            "occupied_sigma": [5],
            "virtual_pi": list(range(6, 11)),
            "virtual_sigma": [11],
        },
        "thread_environment": {key: os.environ.get(key) for key in THREAD_ENV},
        "pyscf_config": "empty PYSCF_CONFIG_FILE; no user configuration overrides",
        "integral_generation_wall_seconds": perf_counter() - started,
    }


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
            "geometry_source_sha256": sha256(SIBLING),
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
            "panels": "left: threshold selection from all candidate-state s1 values; right: retained-submatrix Fiedler arrangement with unchanged retained s1 and mutual_info values and original FCIDUMP IDs",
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
            "edge_omission": "I < 0.001 nats omitted from circular panel",
            "circular_order": "clockwise from 12 oclock; derived retained_space_fiedler.order from the selected submatrix of the same candidate-state mutual_info",
        },
    }
    data["threshold_selection"] = threshold_selection(data["s1"])
    data["retained_space_fiedler"] = retained_space_fiedler(data)
    return data


def threshold_selection(entropies):
    """Strict threshold counts; first nontrivial >=10 percentage-point plateau."""
    import numpy as np

    s1 = np.asarray(entropies)
    percent = np.arange(101)
    counts = (s1[:, None] > percent[None, :] / 100 * s1.max()).sum(axis=0)
    plateaus = []
    for start in range(101):
        if start and counts[start] == counts[start - 1]:
            continue
        end = start
        while end < 100 and counts[end + 1] == counts[start]:
            end += 1
        if 0 < counts[start] < len(s1) and end - start >= 10:
            selected = np.flatnonzero(s1 > start / 100 * s1.max()).tolist()
            excluded = sorted(set(range(len(s1))) - set(selected))
            plateaus.append(
                {
                    "grid_start_percent": start,
                    "grid_end_percent": end,
                    "grid_width_percentage_points": end - start,
                    "count": int(counts[start]),
                    "selected_ids": selected,
                    "excluded_ids": excluded,
                    "exact_start_percent_inclusive": float(100 * s1[excluded].max() / s1.max()),
                    "exact_end_percent_exclusive": float(100 * s1[selected].min() / s1.max()),
                }
            )
    return {
        "definition": "N(t) = sum_i [s1_i > t * max(s1)]; strict >; t from 0 to 1",
        "threshold_percent": percent.tolist(),
        "counts": counts.tolist(),
        "grid_step_percentage_points": 1,
        "minimum_width_percentage_points": 10,
        "rule": "first nontrivial constant-count run spanning >=10 percentage points on the 1% grid; illustrative AutoCAS-style diagnostic, not full AutoCAS selection",
        "qualifying_plateaus": plateaus,
        "chosen_plateau": plateaus[0] if plateaus else None,
        "references": [
            "https://scine.ethz.ch/static/download/documentation/autocas/v2.3.1/py/plots.html",
            "https://scine.ethz.ch/static/download/documentation/autocas/v3.0.0/py/_modules/scine_autocas/cas_selection/autocas.html",
        ],
    }


def retained_space_fiedler(data):
    """Derive an order from the retained candidate-state graph, without solving."""
    import numpy as np

    selected = data["threshold_selection"]["chosen_plateau"]["selected_ids"]
    mutual = np.asarray(data["mutual_info"])[np.ix_(selected, selected)].copy()
    np.fill_diagonal(mutual, 0)
    laplacian = np.diag(mutual.sum(axis=1)) - mutual
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    vector = eigenvectors[:, 1]
    # This recorded retained graph has a simple second eigenvalue.
    gap = min(eigenvalues[1] - eigenvalues[0], eigenvalues[2] - eigenvalues[1])
    assert gap > 64 * np.finfo(float).eps * max(1, abs(eigenvalues[-1]))
    if vector[np.argmax(np.abs(vector))] < 0:
        vector = -vector
    order = sorted(range(len(selected)), key=lambda i: (vector[i], selected[i]))
    return {
        "source": "mutual_info submatrix indexed by threshold_selection.chosen_plateau.selected_ids; same measured CAS(12,12) candidate state, no new CAS(10,10) solve; original measured fiedler_order and public info.fiedler_order unchanged",
        "selected_ids": selected,
        "method": "weighted Laplacian L = diag(W.sum(axis=1)) - W, W = retained mutual_info with zero diagonal; second-smallest eigenvector",
        "sign_and_ties": "largest-absolute component positive (first selected index on magnitude tie); ascending component then original orbital ID",
        "order": [selected[i] for i in order],
        "eigenvalues": eigenvalues.tolist(),
        "fiedler_vector_in_selected_id_order": vector.tolist(),
        "eigenpair_residual_norm": float(
            np.linalg.norm(laplacian @ vector - eigenvalues[1] * vector)
        ),
        "adjacent_eigenvalue_gap": float(gap),
    }


def validate(data):
    """Solver-free checks on measured state, preparation and derived selection."""
    import numpy as np

    n = data["result"]["norb"]
    s1, s2, mutual = (np.asarray(data[key]) for key in ("s1", "s2", "mutual_info"))
    assert n == 12 and data["result"]["nelec"] == 12
    assert s1.shape == (n,) and s2.shape == mutual.shape == (n, n)
    assert all(np.isfinite(a).all() for a in (s1, s2, mutual))
    assert s1.min() >= 0 and mutual.min() >= -1e-12
    assert np.allclose(s2, s2.T, atol=1e-12, rtol=0)
    expected = (s1[:, None] + s1[None, :] - s2) / 2
    np.fill_diagonal(expected, 0)
    assert np.allclose(mutual, expected, atol=1e-12, rtol=0)
    assert data["result"]["status"] == data["result"]["root_status"] == "CONVERGED"
    assert data["result"]["actual_solver_order"] == data["initial_order"] == list(range(n))
    order = np.asarray(data["fiedler_order"])
    assert np.array_equal(np.sort(order), np.arange(n))
    inverse = np.argsort(order)
    assert np.array_equal(s1[order][inverse], s1)
    assert np.array_equal(mutual[np.ix_(order, order)][np.ix_(inverse, inverse)], mutual)
    assert data["threshold_selection"] == threshold_selection(s1)
    selection = data["threshold_selection"]
    counts = np.asarray(selection["counts"])
    assert counts[0] == n and counts[-1] == 0 and np.all(np.diff(counts) <= 0)
    plateau = selection["chosen_plateau"]
    if plateau:
        ids = plateau["selected_ids"]
        for percent in range(plateau["grid_start_percent"], plateau["grid_end_percent"] + 1):
            assert np.flatnonzero(s1 > percent / 100 * s1.max()).tolist() == ids
        assert plateau["grid_width_percentage_points"] >= 10
        assert 0 < len(ids) < n
        lo, hi = (
            plateau[key] for key in ("exact_start_percent_inclusive", "exact_end_percent_exclusive")
        )
        assert lo <= plateau["grid_start_percent"] <= plateau["grid_end_percent"] < hi
    derived = data["retained_space_fiedler"]
    expected = retained_space_fiedler(data)
    for key in ("source", "selected_ids", "method", "sign_and_ties", "order"):
        assert derived[key] == expected[key]
    for key in (
        "eigenvalues",
        "fiedler_vector_in_selected_id_order",
        "eigenpair_residual_norm",
        "adjacent_eigenvalue_gap",
    ):
        assert np.allclose(derived[key], expected[key], atol=1e-12, rtol=1e-10)
    retained_order = derived["order"]
    assert sorted(retained_order) == sorted(plateau["selected_ids"])
    assert derived["eigenpair_residual_norm"] < 1e-12
    assert derived["adjacent_eigenvalue_gap"] > 1e-10
    assert data["controls"]["davidson_tol"] == 1e-5
    assert data["controls"]["davidson_max_iterations"] == 1000
    assert max(t["max_bond_dim"] for t in data["provenance"]["bond_dim_trials"]) <= 256
    preparation = data["provenance"]["integral_generation"]
    assert [[symbol, xyz] for symbol, xyz in preparation["geometry_angstrom"]] == [
        [symbol, xyz] for symbol, xyz in geometry()
    ]
    assert preparation["active_occupations"] == [2] * 6 + [0] * 6
    assert preparation["active_irreps"] == ['A"'] * 5 + ["A'"] + ['A"'] * 5 + ["A'"]
    assert max(preparation["validation"].values()) < 1e-8
    assert all(
        block["converged"] and block["final_gradient_norm"] < 1e-6
        for block in preparation["localization"]["blocks"]
    )
    assert all(
        0 <= weight <= 1 + 1e-10 for weight in preparation["sigma_selection"]["valence_weights"]
    )
    assert sha256(STEM.with_suffix(".fcidump")) == data["provenance"]["fcidump_sha256"]
    print(
        f"Validated {n} candidates, {len(retained_order)} retained orbitals, same-state retained Fiedler eigenpair and strict threshold counts"
    )


def plot(data, theme="light"):
    COLORS = ordering.theme_colors(theme)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "svg.fonttype": "none",
            "svg.hashsalt": "polyene-active-space",
        }
    )
    s1, mutual = np.asarray(data["s1"]), np.asarray(data["mutual_info"])
    selection = data["threshold_selection"]
    plateau = selection["chosen_plateau"]
    if plateau is None:
        raise ValueError(
            "No genuine nontrivial plateau; report measurements before expanding candidates"
        )
    order = np.asarray(data["retained_space_fiedler"]["order"])
    angle = np.pi / 2 - 2 * np.pi * np.arange(len(order)) / len(order)
    xy = np.column_stack((np.cos(angle), np.sin(angle)))
    style = {**data["display"], "edge_colors": COLORS["edges"]}
    orange = COLORS["accent"]
    fig = plt.figure(figsize=(12, 7.1), facecolor=COLORS["background"])
    left = fig.add_axes((0.08, 0.32, 0.365, 0.43), facecolor=COLORS["background"])
    right = fig.add_axes((0.555, 0.27, 0.40, 0.49))
    fig.text(0.055, 0.94, "Orbital quantum information", fontsize=21, weight="bold")
    fig.text(
        0.055,
        0.887,
        r"Idealized decapentaene  ·  CAS(12,12)  ·  cc-pVDZ  ·  localized $\pi$ + 2 plane-even candidates",
        fontsize=11.5,
    )
    fig.text(
        0.08,
        0.785,
        "a) Select active space using\n    AutoCas style threshold",
        fontsize=12,
        weight="bold",
    )
    fig.text(
        0.555,
        0.785,
        "b) Reorder Selected Active Space\n    using Fiedler Ordering",
        fontsize=12,
        weight="bold",
    )
    start, end = plateau["grid_start_percent"], plateau["grid_end_percent"]
    left.axvspan(start, end, color=COLORS["node"], alpha=0.17, lw=0)
    left.step(
        selection["threshold_percent"], selection["counts"], where="post", color=COLORS["ink"], lw=2
    )
    left.plot([start, end], [plateau["count"]] * 2, color=COLORS["node"], lw=4)
    occupations = data["provenance"]["integral_generation"]["active_occupations"]
    active_electrons = int(sum(occupations[i] for i in plateau["selected_ids"]))
    left.annotate(
        f"Selected active space\nCAS({active_electrons}, {plateau['count']})",
        xy=((start + end) / 2, plateau["count"]),
        xytext=(45, 5.4),
        ha="center",
        fontsize=11,
        color=COLORS["ink"],
        arrowprops={"arrowstyle": "-", "color": COLORS["node"], "lw": 1.3},
    )
    left.set(
        xlim=(0, 100),
        ylim=(-0.3, 12.5),
        xticks=np.arange(0, 101, 20),
        yticks=np.arange(0, 13, 2),
        xlabel=r"Threshold (% of maximum $s_i^{(1)}$)",
        ylabel="Orbitals above threshold",
    )
    left.grid(axis="y", color=COLORS["ring"], lw=0.7)
    left.set_axisbelow(True)
    for name, spine in left.spines.items():
        spine.set_visible(name in ("left", "bottom"))
        spine.set_color(COLORS["muted"])
    fig.text(
        0.08,
        0.20,
        "Excluded IDs: " + ", ".join(map(str, plateau["excluded_ids"])) + " (plane-even)",
        fontsize=10,
        color=orange,
    )

    theta = np.linspace(0, 2 * np.pi, 200)
    right.plot(np.cos(theta), np.sin(theta), lw=0.8, color=COLORS["ring"], zorder=0)
    lower = np.asarray(style["edge_lower_bounds_nats"])
    for strength, i, j in sorted(
        (mutual[order[i], order[j]], i, j) for i in range(len(order)) for j in range(i)
    ):
        if strength < lower[0]:
            continue
        level = np.searchsorted(lower, strength, side="right") - 1
        right.plot(
            xy[[i, j], 0],
            xy[[i, j], 1],
            color=style["edge_colors"][level],
            lw=style["edge_widths_points"][level],
            zorder=1,
        )
    right.scatter(
        *xy.T,
        s=s1[order] * style["node_area_points2_per_nat"],
        c=COLORS["node"],
        edgecolor=COLORS["ink"],
        linewidth=0.8,
        zorder=3,
    )
    for orbital_id, point in zip(order, xy):
        right.text(
            *(point * 1.21),
            str(orbital_id),
            ha="center",
            va="center",
            fontsize=11.5,
            color=COLORS["ink"],
            weight="bold",
        )
    right.set(xlim=(-1.36, 1.36), ylim=(-1.36, 1.36), aspect="equal")
    right.axis("off")
    fig.text(0.57, 0.215, r"Node area: $s_i^{(1)}$ (nats)", fontsize=10.5, weight="bold")
    node_handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            color=COLORS["ink"],
            markerfacecolor=COLORS["node"],
            markeredgewidth=0.8,
            markersize=np.sqrt(v * style["node_area_points2_per_nat"]),
            label=f"{v:.2f}",
        )
        for v in (0.10, 0.30)
    ]
    fig.legend(
        handles=node_handles,
        loc="lower left",
        bbox_to_anchor=(0.565, 0.137),
        ncol=2,
        frameon=False,
        fontsize=10,
        columnspacing=2,
    )
    fig.text(0.57, 0.105, r"Links: $I_{ij}$ (nats)", fontsize=10.5, weight="bold")
    labels = (r"$10^{-3}$–$10^{-2}$", r"$0.01$–$0.03$", r"$0.03$–$0.07$", r"$\geq 0.07$")
    handles = [
        Line2D([], [], color=c, lw=w, label=label)
        for c, w, label in zip(style["edge_colors"], style["edge_widths_points"], labels)
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.565, 0.035),
        ncol=2,
        frameon=False,
        fontsize=9.5,
        columnspacing=1.8,
        handlelength=1.8,
    )
    fig.text(
        0.055,
        0.017,
        r"Same measured state; zero-based FCIDUMP IDs. Links $I_{ij}<10^{-3}$ nats omitted.",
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
        "--record", action="store_true", help="Solve and measure; replace JSON without plotting"
    )
    parser.add_argument(
        "--check", action="store_true", help="Validate recorded data without plotting"
    )
    parser.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    args = parser.parse_args()
    if args.record:
        data = record()
        STEM.with_suffix(".json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        validate(data)
        print("Measured single-orbital entropies:", data["s1"])
        print("Plateau:", data["threshold_selection"]["chosen_plateau"])
    else:
        data = json.loads(STEM.with_suffix(".json").read_text())
        validate(data)
        if not args.check:
            for theme in ("light", "dark") if args.theme == "both" else (args.theme,):
                plot(data, theme)


if __name__ == "__main__":
    main()
