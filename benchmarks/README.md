# `benchmarks/` — end-to-end goal-directed validation

This directory is **not** part of the `pepflex` wheel. It is a test *of* the
library, not a feature of it: it depends on an optional, unmaintained
third-party package, ships a compatibility shim for it, and nothing a user
imports from `pepflex` needs any of it. `setuptools` is configured with
`packages.find` restricted to `pepflex*` and `pepflex_lib*`, so this directory
is already excluded with no change to `pyproject.toml`.

## Why it exists

PepFlex reimplements Graph-GA, a method with published benchmark numbers. That
is **not** evidence that the reimplementation is correct. A subtly broken
operator still produces valid molecules and plausible-looking runs — the exact
failure mode this project has hit repeatedly (a ring cut that duplicated atoms,
a mutation operator set in which four of twelve rules were dead code, a peptide
assembler that silently branched). Unit tests ask "does this operator emit a
valid molecule"; only an end-to-end optimisation asks "do the operators work as
a system".

## Is `guacamol` usable offline? Yes, with one shim

```
python -m benchmarks probe
```

The findings, because they are not obvious:

* The **goal-directed** scoring functions need **no ChEMBL dataset and no
  trained model**. They are RDKit descriptor and fingerprint arithmetic. Only
  the *distribution-learning* half of GuacaMol needs the training set and the
  FCD network.
* Every released `guacamol` (checked to 0.5.5, the latest) nevertheless fails to
  import on a current stack, because `guacamol/utils/chemistry.py` opens with
  `from scipy import histogram` — an alias **removed in SciPy 1.3 (2019)**.
  The failure has nothing to do with data; the package is simply unmaintained
  against its own dependency floor.
* `guacamol==0.5.5` additionally pins `rdkit-pypi`, retired in favour of
  `rdkit`, with no wheel for Python 3.11+. It installs only with `--no-deps`.
* `guacamol==0.5.2` resolves but drags in `FCD` and therefore **TensorFlow
  (~635 MB)**, which no goal-directed benchmark uses.

`benchmarks/_compat.py` restores the one alias — rebinding `scipy.histogram` to
`numpy.histogram`, which is exactly what SciPy's alias was — before `guacamol`
is imported. It patches no GuacaMol source file, and `histogram` is reached only
by distribution-learning helpers that no oracle here calls, so **the shim cannot
influence a score; it only lets the module import.**

The oracles used are therefore **GuacaMol's own, unmodified**, obtained by
calling its `goal_directed_benchmark_suite("v2")` and looking the task up by its
published name. Nothing is reimplemented or reparameterised. Install with:

```
pip install --no-deps 'guacamol>=0.5.2'
```

Two further oracles (`qed_local`, `aspirin_tanimoto_local`) are defined *here*
with RDKit only, so the test suite runs on a clean install. They are **not
GuacaMol oracles**, they are named so, and a number from them must never appear
in a sentence containing the word GuacaMol.

### One documented deviation

GuacaMol returns its `corrupt_score` sentinel of **-1.0** for a structure RDKit
cannot parse. That is outside the `[0, 1]` interval every metric here is defined
on, so `build_oracle` maps it to `0.0`, the worst attainable score. It fires only
for unparseable input — never for a parsable molecule — and PepFlex's filter
pipeline removes such structures before scoring anyway. See
`GUACAMOL_CORRUPT_SCORE` in `oracles.py`.

## Does a cache hit consume budget? **No**

The budget counts **distinct molecules scored**. This is the single most
consequential choice in the package, and it is PMO's and `mol_ga`'s convention:
PMO defines consumed budget as the size of its SMILES-keyed `mol_buffer`. A real
oracle is paid per structure evaluated; re-asking about a structure whose answer
is written down costs nothing and yields no new information, so charging for it
would measure the GA's memory rather than its search.

The risk that creates is the opposite one — a cache making a run *look* cheap
while the oracle was hammered — and it is closed by **counting at the oracle, not
at the call site**. `BudgetedOracle` owns its own dedup memory and increments
only where it is about to invoke the wrapped function, so `calls` *is* the number
of real oracle invocations. PepFlex's `ScoreCache` still sits above it (the real
scoring path is part of what is being tested) but cannot change the accounting:
`tests/test_benchmarks.py` runs the same seed with the cache on and off and
asserts identical consumption, identical scores and identical best molecules.

At exhaustion the oracle **saturates** rather than raising — a new structure
scores 0.0 and `exhausted` flips — because raising mid-round would leave the
population half-scored. The invariant is `calls <= budget` always, and
`calls == budget` for any run long enough to reach it.

## The largest caveat: the starting population is not ChEMBL

The published Graph-GA results are seeded from a **ChEMBL** sample. This
workspace cannot download it. The starting pool here is
`rdkit/Data/NCI/first_5K.smi` — the first 5,000 NCI Open Database entries shipped
with RDKit under its BSD-3 licence — which cleans down to **4,422 distinct
structures** with no download.

The NCI Open set is not ChEMBL and is not drug-like in the same way: an older,
broader screening collection, richer in nitroaromatics, quinones and
polyhalogenated aromatics, with a smaller median entry (15 heavy atoms). On
**rediscovery** and **similarity** tasks — where the target *is* a marketed drug
and the job is to walk to it — this is a real handicap of unknown size in the
**unfavourable** direction. On **isomer** tasks it is near-neutral. See
`starting_sets.py`. A user with network access can substitute GuacaMol's own
ChEMBL file via `load_starting_set("file", path=...)`.

## Measured results

Four tasks, one per family, at the **full PMO convention budget of 10,000 oracle
calls**, population 100, seed 20261226, Graph-GA elitist mutation (p=0.9) plus
crossover (50 attempts/round, p=0.9), `elite_size=5`, no diversity quota.
Reproduced from `benchmarks/configs.py::full_config`.

| Task | Family | top-1 | top-10 | top-100 | **mean** | AUC-10 | rounds | wall |
|---|---|---|---|---|---|---|---|---|
| Celecoxib rediscovery | rediscovery | 0.6477 | 0.6341 | 0.6106 | **0.6308** | 0.5647 | 265 | 370 s |
| Aripiprazole similarity | similarity | 0.9544 | 0.8752 | 0.8050 | **0.8782** | 0.6408 | 117 | 244 s |
| C11H24 | isomer | 1.0000 | 1.0000 | 0.9927 | **0.9976** | 0.9303 | 565 | 668 s |
| Osimertinib MPO | mpo | 0.9025 | 0.8974 | 0.8882 | **0.8961** | 0.8322 | 105 | 227 s |

Every run consumed its budget exactly: `calls == distinct_molecules == 10000`.

Best structure found, per task:

| Task | Best molecule | Score |
|---|---|---|
| Celecoxib rediscovery | `Cc1ccc(-c2cnc(C(F)(F)F)cc2-c2ccc(S(N)(=O)=O)cc2)cc1` | 0.6477 |
| Aripiprazole similarity | `c1cc2c(c(N3CC3)c1)Nc1cc(OCCCCN3CC3)ccc1CC2` | 0.9544 |
| C11H24 | `CC(C)(C)CCCC(C)(C)C` | 1.0000 |
| Osimertinib MPO | `COc1ccccc1-c1ccc(NC(=O)C(CN(C)C)[NH2+]CO)c(OC)c1-c1ccnc(N)n1` | 0.9025 |

The celecoxib result is worth reading structurally: the GA recovered the
*p*-tolyl, the trifluoromethyl and the benzenesulfonamide — all three of
celecoxib's substituents — and got the core wrong, building a pyridine where the
target has an N-aryl pyrazole. That is a search that works and a connectivity it
could not reach, not a broken operator.

### A declared tuned variant

Celecoxib's 0.818 cache-hit rate indicated diversity loss: the GA was
regenerating the same structures. Re-running with `diversity_quota=2` (at most
two survivors per Bemis-Murcko scaffold), **changing nothing else**:

| Celecoxib rediscovery | top-1 | top-10 | top-100 | mean | AUC-10 | hit rate | rounds |
|---|---|---|---|---|---|---|---|
| untuned (reported above) | 0.6477 | 0.6341 | 0.6106 | 0.6308 | **0.5647** | 0.818 | 265 |
| `diversity_quota=2` | **0.7108** | 0.6613 | 0.6286 | **0.6669** | 0.5375 | 0.577 | 112 |

The quota raises final quality and *lowers* AUC: it buys a better endpoint by
exploring longer before committing. **Both numbers are reported, and the untuned
one is the headline**, because tuning until the number looks good and then
presenting only that is the failure this benchmark exists to prevent.

## Reproducibility and timings

The full-budget celecoxib run was executed twice and produced **byte-identical**
scores, call counts, round counts and best molecules; only wall clock differed.
A seed fixes the run.

Timings are on **2 cores, no GPU**, RDKit 2026.09.3, two tasks running
concurrently (so roughly one core each). Oracle time is a rounding error — 2–16 s
of a 227–668 s run — so these benchmarks are **operator-bound, not
oracle-bound**: the cost is RDKit reaction application, sanitization and the
filter pipeline, not scoring. Budget accordingly:

| Budget | Approximate wall clock per task |
|---|---|
| 240 calls (smoke) | ~3 s |
| 2,000 calls | ~40 s |
| 10,000 calls (convention) | 4–11 min |

The complete 20-task v2 suite at 10,000 calls is therefore roughly **1.5–3.5
core-hours for a single seed**, and a publishable result needs several seeds.
`configs.FULL_SUITE()` returns those twenty configurations; running them is a
user's job, not a test suite's.

## What a run here can and cannot establish

**It can** establish that the operators work as a system: that a population
moves up a published objective, reproducibly, without degenerating, and that
three of four families reach a range consistent with the published Graph-GA
line.

**It cannot** establish a published result. These are **single-seed** runs from a
**non-ChEMBL** starting pool. The published figures are means over several seeds
from ChEMBL. GA variance across seeds on these tasks is not small. Quote the JSON
records, which carry `"seeds": 1` and
`"comparable_to_published_table": false` in machine-readable form precisely so
the caveat cannot be dropped in transit.

## Usage

```
python -m benchmarks list                     # the registry and the presets
python -m benchmarks probe                    # is guacamol usable here?
python -m benchmarks run celecoxib_rediscovery --preset full -o results/
python -m benchmarks run qed_local --preset smoke     # no optional package
```

`--preset smoke` is what the test suite runs (240 calls, local oracle, ~3 s);
`--preset full` is the 10,000-call convention; `--preset measured --budget N` is
anything in between.

## References

- **Brown, N.; Fiscato, M.; Segler, M. H. S.; Vaucher, A. C.** *GuacaMol:
  Benchmarking Models for De Novo Molecular Design.* **J. Chem. Inf. Model.**
  2019, 59, 1096–1108. DOI
  [10.1021/acs.jcim.8b00839](https://doi.org/10.1021/acs.jcim.8b00839) — MIT
  licensed; the oracles used here are its own implementation.
- **Gao, W.; Fu, T.; Sun, J.; Coley, C. W.** *Sample Efficiency Matters: A
  Benchmark for Practical Molecular Optimization.* **NeurIPS** 2022 — the
  10,000-call budget, the unique-molecule accounting and the AUC top-10 metric.
- **Tripp, A.; Hernández-Lobato, J. M.** *Genetic algorithms are strong baselines
  for molecule generation.* arXiv:[2310.09267](https://arxiv.org/abs/2310.09267)
  — `mol_ga`, source of the InChIKey oracle-cache idea.
- **Jensen, J. H.** *A graph-based genetic algorithm and generative model/Monte
  Carlo tree search for the exploration of chemical space.* **Chem. Sci.** 2019,
  10, 3567. DOI [10.1039/C8SC05372C](https://doi.org/10.1039/C8SC05372C) — the
  Graph-GA method under test.
- **Bemis, G. W.; Murcko, M. A.** *The properties of known drugs. 1. Molecular
  frameworks.* **J. Med. Chem.** 1996, 39, 2887 — the scaffold the diversity
  quota groups on.
- **Bickerton, G. R. et al.** *Quantifying the chemical beauty of drugs.*
  **Nat. Chem.** 2012, 4, 90 — the QED behind `qed_local`.
- **Rogers, D.; Hahn, M.** *Extended-connectivity fingerprints.* **J. Chem. Inf.
  Model.** 2010, 50, 742 — the ECFP4 behind `aspirin_tanimoto_local`.
- **National Cancer Institute Open Database**, as redistributed in RDKit's
  `Data/NCI` directory (RDKit, BSD-3) — the starting pool.
