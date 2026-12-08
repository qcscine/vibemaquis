# Measurements

[Examples and conventions](../user/features.md#measurements)

TOML uses the same measurement names as explicit selectors: diagonal booleans with
`measure.roots`, and independent `[bra, ket]` lists for `trdm12`, `trdm3` and `trdm3_fock`.
Only Fock selectors require orbital energies. See the [input controls](../user/input.md#measure)
and [HDF5 field reference](../user/output.md#hdf5-measurements).

## Compression

```{eval-rst}
.. autoapifunction:: vibemaquis.compress
```

## Overlap

`overlap(bra, ket)` returns the real normalized overlap
`<bra|ket> / sqrt(<bra|bra><ket|ket>)`; `overlap(wf, wf)` is one for every valid WF.

```{eval-rst}
.. autoapifunction:: vibemaquis.overlap
```

## Reduced density matrices

```{eval-rst}
.. autoapifunction:: vibemaquis.rdm1
```

```{eval-rst}
.. autoapifunction:: vibemaquis.rdm2
```

```{eval-rst}
.. autoapifunction:: vibemaquis.rdm12
```

```{eval-rst}
.. autoapifunction:: vibemaquis.rdm3
```

```{eval-rst}
.. autoapifunction:: vibemaquis.rdm3_fock
```

## Transition density matrices

```{eval-rst}
.. autoapifunction:: vibemaquis.trdm12
```

```{eval-rst}
.. autoapifunction:: vibemaquis.trdm3
```

```{eval-rst}
.. autoapifunction:: vibemaquis.trdm3_fock
```

## Selected elements

```{eval-rst}
.. autoapifunction:: vibemaquis.selected_rdms
```

## Orbital quantum information

```{eval-rst}
.. autoapifunction:: vibemaquis.orb_q_info
```

## Bond spectra

[Definitions and spin conventions](../user/python.md#bond-dimensions-and-spectra).
`SchmidtSector.spin_twice` is the prefix spin multiplied by two; `irrep` uses the
same FCIDUMP ORBSYM (Molpro) numbering (1-8) as `SU2Sector.irrep`.

```{eval-rst}
.. autoapifunction:: vibemaquis.schmidt_spectrum

.. autoapiclass:: vibemaquis.SchmidtSpectrum
   :members:

.. autoapiclass:: vibemaquis.SchmidtSector
   :members:
```
