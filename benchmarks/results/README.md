# Measured results

The machine-readable records behind the table in `../README.md`. One
self-contained JSON per run: the configuration that produced it, the rationale
for its non-obvious settings, the oracle's registry entry, the budget
accounting, the sampled trajectory, the best molecules, and the provenance
(versions, platform, starting-set digest, UTC timestamp).

Each record also carries an `interpretation` block stating `"seeds": 1` and
`"comparable_to_published_table": false`. That is deliberate: a caveat written
only in prose gets dropped when a number is quoted elsewhere.

Regenerate any of these with:

```
python -m benchmarks run <oracle> --preset full --seed 20261226 -o benchmarks/results
```

The runs are reproducible from the seed; `celecoxib_rediscovery` was executed
twice and produced byte-identical scores, call counts and best molecules.

`*_tuned-divquota2_*` is the declared tuned variant discussed in `../README.md`
(`diversity_quota=2`, nothing else changed). It is kept beside the untuned run
rather than in place of it.
