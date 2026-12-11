# Runs

[Examples](../user/python.md#runs) · [Input controls](../user/input.md)

## Running a calculation

```{eval-rst}
.. autoapifunction:: vibemaquis.run
```

## Options

```{eval-rst}
.. autoapiclass:: vibemaquis.DMRGOpts
   :members: from_toml
```

```{eval-rst}
.. autoapiclass:: vibemaquis.Execution
   :members:
```

## Results

`result.warnings` contains `RunWarning` entries with a `WarningKind` and a `message`.
Filter by kind (for example `WarningKind.MAX_SWEEPS`), without parsing message text.
`str(warning.kind)` uses the core's serialized category spelling.
Result YAML represents each entry as `{kind: max_sweeps, message: ...}`.

```{eval-rst}
.. autoapiclass:: vibemaquis.DMRGResult
   :members:
```

```{eval-rst}
.. autoapiclass:: vibemaquis.RootResult
   :members: energy, wf, status
```

```{eval-rst}
.. autoapiclass:: vibemaquis.RunWarning
   :members:

.. autoapiclass:: vibemaquis.WarningKind
   :members:
```

## Checkpoints

```{eval-rst}
.. autoapifunction:: vibemaquis.load_wf
```

## Several nodes

```{eval-rst}
.. autoapifunction:: vibemaquis.set_communicator
```

## Errors

```{eval-rst}
.. autoapiexception:: vibemaquis.RunError
```
