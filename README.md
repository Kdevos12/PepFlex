# PepFlex: A Modular Framework for Molecular Screening and Evolution

PepFlex is a Python framework for *in silico* screening and evolutionary studies. It began life as a peptide toolkit, and that heritage is intact; but **PepFlex is no longer about peptides only**. It now evolves small organic molecules as first-class citizens — anything up to roughly 40 heavy atoms and a few aromatic rings — with a graph-based operator set, a principled scaffold-hopping layer, and the guard rails a molecular genetic algorithm needs if it is not to drift into unbuildable monsters.

What did *not* change is the part you already know. The round processor, the evaluator pipeline, the pool manager: all of them run small molecules exactly as they ran peptides, unmodified. That is not a happy accident, and the next section explains why it was almost inevitable.

## The Shape of the Framework: Three Layers

The single module became a package of three layers, and the dividing line between them is the single most useful thing to understand about PepFlex.

```mermaid
graph TD
    subgraph core["pepflex.core - knows no chemistry"]
        RP["RoundProcessor"]
        EV["Evaluator"]
        PM["PoolManager"]
        IND["Individual (abstract)<br/>get_state / set_state / from_state"]
    end
    RP --> EV
    RP --> PM
    PM --> IND
    IND --> PEP["Peptide<br/>state = list of residue SMILES<br/>pepflex.peptide"]
    IND --> MOL["Molecule<br/>state = canonical SMILES<br/>pepflex.molecule"]
    PEP --> POPS["12 sequence operators, peptide_crossover<br/>+ 3 macrocycle operators"]
    MOL --> MOPS["graph, scaffold, SELFIES, CReM,<br/>shape/3D and reaction operators"]
```

**`pepflex.core` never touches chemistry.** The round processor does not know what a peptide is; neither does the evaluator. They move opaque `Individual` objects around, read and write their state through a four-method protocol (`get_state`, `set_state`, `from_state`, `default_crossover`), and call user-supplied callables for everything else. The evaluator is even blunter about it: it converts a population into a DataFrame and then applies `DataFrame -> DataFrame` functions.

This is worth stating plainly, because it is the whole argument of the extension: **adding small molecules required no change whatsoever to the round processor or the evaluator.** A `Peptide` whose state is a list of residue SMILES and a `Molecule` whose state is one canonical SMILES string are equally opaque to a component that only ever calls `get_state`. The orchestration layer was already general; it had simply never been asked.

**`pepflex.peptide`** is the original capability, unchanged in behaviour: the amino acid table, the `Peptide` individual, the twelve sequence operators, the single-point crossover, the peptide assembly reaction.

**`pepflex.molecule`** is new: the `Molecule` individual, **six** families of operator, a filter layer, and an optional 3D layer of conformers, shape and pharmacophore similarity.

## Guiding Evolution: The Round Processor

At the heart of PepFlex's evolutionary capabilities lies **the RoundProcessor** (still importable under its historical name, `PoolRoundProcessor`). This sophisticated component acts as the orchestrator for a single generation of evolution, seamlessly guiding a population through a series of transformative steps. It's like the conductor of an orchestra, ensuring each genetic operation and selection pressure plays its part in shaping the next generation. The true power of the round processor lies in its completely configurable nature; you, the user, define the exact sequence and even the repetition of events within each round. This allows for tailored evolutionary pathways that mimic natural selection or explore specific design spaces with unparalleled precision.

When you initiate a round of evolution, the round processor takes the current population, encapsulated within a **pool manager instance**, as its input. After meticulously applying all the defined steps — mutation, crossover, evaluation, replenishment, and truncation — it then yields a new, evolved pool manager instance as its primary output, representing the next generation. **Additionally, it provides a detailed log of the round's events**, offering valuable insights into the evolutionary progress.

<img width="400" height="400" alt="poolroundprocessor" src="https://github.com/user-attachments/assets/2e2815b9-1120-4335-a662-32c604cef9e1" />

One addition is worth knowing about before you build anything serious: the round processor now takes an explicit `numpy.random.Generator`, as do the operators and the peptide mutator. Pass a seeded generator and a run reproduces exactly, which is what a published result requires.

### Shaping Diversity: Mutation

The **Mutation** step introduces genetic variation into the population, mirroring the random changes that occur in nature. For a peptide, individual amino acids within a sequence can be altered, inserted, or deleted. For a small molecule, the graph itself is edited: an atom appears or vanishes, a bond changes order, a ring opens, a fragment is grafted on. You can define specific types of mutations and strategically place mutation steps at any point in your round, or even apply multiple, distinct mutation stages. This crucial step ensures that the pool constantly explores new chemical possibilities, preventing stagnation and fostering innovation in the search for desired properties.

One convention differs between the two chemistries, and it matters. A sequence mutation essentially always succeeds. A graph mutation frequently does not: you cut a bond, you try to sanitize the product, and RDKit tells you it is not a molecule. **Failure is therefore an ordinary outcome, not an exception.** Every molecule operator returns a *list* of children, which may be empty, and a failure is not warned about. How often that happens is **per operator and per molecule**, not a single band: measured success rates span 0.48 to 1.00, and the low ones are usually structural impossibilities rather than chemistry failures (see [the validation section](#validation-and-what-is-and-is-not-proven)). An operator raises only for a programming error — a misspelled operator name, a bad parameter — never for "the chemistry did not work out".

#### Keeping the parents: the elitist mutation step

There is a detail in the plain mutation step that will cost you a good molecule if you do not know about it. `_execute_mutation_step` **replaces** each parent with its mutant: the pool size does not change, and the parent is gone. For a peptide sequence that is a reasonable default — a sequence mutation is a small, usually survivable edit, and the population is meant to drift. For a molecular optimisation it is destructive. The best structure you have found is thrown away the instant it is picked for mutation, and nothing guarantees the child is as good, so **the best score in your pool can go down from one generation to the next**. We measured exactly that during development: best QED falling from 0.865 to 0.707 over five rounds, with an otherwise sensible configuration.

So there is a second step, `_execute_elitist_mutation_step`, which **keeps each parent and appends its child next to it**. A mutation can then only ever *add* information to the pool, and the evaluation and truncation steps decide what survives. It is configured identically — same `step_type='mutation'`, same `mutator=`, same `probability_of_application=` — so switching is one line:

```py
processor.add_pipeline_step(
    'mutation', processor._execute_elitist_mutation_step, 'Mutate',
    mutator=GraphMutator(graph_mutate, rng=rng),
    probability_of_application=0.9)
```

Two things to keep in mind. **The step roughly doubles the pool**, so a round that uses it needs a truncation step after its evaluation; without one the pool grows every round until the run is unusable. And a mutation that fails — a routine outcome, at a rate that depends on the operator and the molecule — returns the state unchanged, and the step then adds nothing at all, so an unproductive operator does not silently duplicate your population.

The truncation step gained a companion parameter, `elite_size`, for the same reason. Truncation keeps the top scorers only while the score list still lines up with the population; if anything has changed the population since the evaluation — a replenishment step, an extra operator — it falls back to a *random* cull, and your best individual goes with the rest. `elite_size=4` keeps the four best whatever happens, and says so in a warning when it has to fall back on list order rather than scores.

Which to choose: use the plain step when you want the population to drift, or when you are reproducing earlier work that depends on it; use the elitist step whenever you are optimizing a score and would be unhappy to see it go down. Here is the same configuration run both ways, QED as the oracle, one seed, five rounds:

```py
import numpy as np
import pandas as pd
from rdkit.Chem import QED

from pepflex import Evaluator, Molecule, PoolManager, RoundProcessor, graph_mutate
from pepflex.molecule import GraphMutator

START = [
    "CC(=O)Nc1ccc(O)cc1",            # paracetamol
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",    # ibuprofen
    "O=C(O)c1ccccc1OC(C)=O",         # aspirin
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",  # caffeine
    "c1ccc(-c2ccccc2)cc1",           # biphenyl
    "CC(=O)Oc1ccccc1C(=O)OC",
]


def add_qed(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluator step: a cheap, deterministic stand-in oracle."""
    df = df.copy()
    df["qed"] = [QED.qed(m.mol) if (m := Molecule(s)).mol is not None else 0.0
                 for s in df["smiles"]]
    return df


def rank_by_qed(df: pd.DataFrame, n_to_keep: int = 12):
    if df.empty:
        return [], None
    top = df.sort_values("qed", ascending=False).head(n_to_keep)
    return ([Molecule.from_dict(r.to_dict()) for _, r in top.iterrows()],
            top["qed"].tolist())


def best_qed(pool) -> float:
    return max((QED.qed(m.mol) for m in pool.get_all_individuals() if m.mol), default=0.0)


def run(elitist: bool, seed: int = 2026, rounds: int = 5):
    """Runs the same configuration with either mutation step."""
    rng = np.random.default_rng(seed)

    pool = PoolManager(individual_cls=Molecule)
    for smi in START:
        pool.add_individual(Molecule(smi))

    processor = RoundProcessor(rng=rng)
    processor.set_generation_function(
        lambda n: [Molecule(START[int(rng.integers(len(START)))]) for _ in range(n)])

    # The only line that differs between the two runs.
    mutation_step = (processor._execute_elitist_mutation_step if elitist
                     else processor._execute_mutation_step)

    processor.add_pipeline_step(
        'mutation', mutation_step, 'Mutate',
        mutator=GraphMutator(graph_mutate, rng=rng),
        probability_of_application=0.9)
    processor.add_pipeline_step(
        'evaluation', processor._execute_evaluation_step, 'Score',
        evaluator_instance=Evaluator(evaluation_pipeline=[add_qed],
                                     ranker_function=rank_by_qed))
    # The elitist step roughly doubles the pool, so truncation after the
    # evaluation is not optional. elite_size=4 keeps the four best whatever
    # happens -- including when a later step leaves the scores misaligned.
    processor.add_pipeline_step(
        'truncation', processor._execute_truncation_step, 'Keep the best',
        max_size=12, elite_size=4)

    trajectory = [best_qed(pool)]
    for i in range(rounds):
        pool, logs = processor.run_round(pool, round_name=f"Round_{i+1}")
        trajectory.append(best_qed(pool))
        grew = logs[logs["stage"] == "Step_1_Mutate"].iloc[0]
        print(f"  round {i+1}: mutation {grew['pool_size_before']:2d} -> "
              f"{grew['pool_size_after']:2d}, pool={pool.get_pool_size():2d}, "
              f"best QED={trajectory[-1]:.3f}")
    return trajectory


print("elitist mutation step (parents kept):")
elitist = run(elitist=True)
print("\nplain mutation step (parents replaced):")
plain = run(elitist=False)

print(f"\nelitist : {' -> '.join(f'{v:.3f}' for v in elitist)}")
print(f"plain   : {' -> '.join(f'{v:.3f}' for v in plain)}")
```

Real output:

```
elitist mutation step (parents kept):
  round 1: mutation  6 -> 12, pool=12, best QED=0.862
  round 2: mutation 12 -> 23, pool=12, best QED=0.862
  round 3: mutation 12 -> 21, pool=12, best QED=0.862
  round 4: mutation 12 -> 24, pool=12, best QED=0.862
  round 5: mutation 12 -> 22, pool=12, best QED=0.887

plain mutation step (parents replaced):
  round 1: mutation  6 ->  6, pool= 6, best QED=0.862
  round 2: mutation  6 ->  6, pool= 6, best QED=0.733
  round 3: mutation  6 ->  6, pool= 6, best QED=0.733
  round 4: mutation  6 ->  6, pool= 6, best QED=0.714
  round 5: mutation  6 ->  6, pool= 6, best QED=0.757

elitist : 0.822 -> 0.862 -> 0.862 -> 0.862 -> 0.862 -> 0.887
plain   : 0.822 -> 0.862 -> 0.733 -> 0.733 -> 0.714 -> 0.757
```

Read that honestly. The elitist trajectory is flat for three rounds in the middle: elitism does not *find* anything, it only stops you from losing what you found, and on a pool of twelve over five rounds that is most of what there is to see. The plain run reaches the same 0.862 in round 1 and then spends four rounds below it, which is the failure this step exists to remove. Note also that its pool stays at six — no replenishment in this minimal configuration — while the elitist pool is pushed back to twelve by truncation each round. Neither run is a benchmark result.

### Blending Traits: Crossover

The **Crossover** step allows for the recombination of genetic material between two parents. Imagine two promising candidates, each with valuable characteristics; crossover enables parts of them to be exchanged, creating entirely new "child" structures that inherit traits from both. For peptides this is a single-point cut through the sequence. For molecules it is graph surgery: bonds are cut in both parents and the pieces recombined, with ring and non-ring cuts handled separately, because cutting a ring bond does not disconnect the graph and so needs a different recombination scheme. That distinction is exactly what lets the algorithm invent ring systems rather than merely shuffle the ones it started with.

### Measuring Success: Evaluation

The **Evaluation** phase is where the "fitness" of each individual is assessed. This is the selective pressure that drives the evolutionary process towards your desired outcomes. At its core, the **Evaluator is a powerful, customizable pipeline** composed of a series of user-defined functions (often referred to as E0 to En steps). The process begins by converting the population into a structured dataset. Then, each function in your defined pipeline takes this dataset as input and can perform virtually any operation: from calculating simple features like length or molecular weight, to running complex machine learning models predicting activity or binding affinity, to filtering out candidates that don't meet certain criteria. Each step transforms or enriches the data, leading to a comprehensive understanding of each candidate's potential. Finally, a dedicated "ranker" function uses this refined information to score and order them, identifying the most promising. This modularity means you have complete freedom to define precisely how "success" is measured.

<img width="594" height="177" alt="evaluator structure" src="https://github.com/user-attachments/assets/ea55cf6a-30b8-45ad-8139-cd751fc00fcd" />

Two practical notes on the evaluator as it now stands. It **writes nothing to disk by default** — intermediate frames are saved only if you ask for them with `save_intermediate=True`, and you choose the directory. And the molecular filters described below are `DataFrame -> DataFrame` functions, which means **they are already valid evaluator steps**; no separate filtering machinery exists, or is needed.

### Sustaining the Pool: Replenishment

To maintain a healthy and vibrant evolutionary population, the **Replenishment** step ensures that the pool never dwindles too low. If the population size falls below a desired threshold, this mechanism introduces new individuals into the mix. Crucially, **the way these are generated is entirely up to you.** While a basic random peptide generator is provided, you can define your own function — seeding from a fragment library, from a vendor catalogue, from a set of known actives. This influx of fresh material prevents premature convergence, broadens diversity, and ensures that the process continues to explore novel regions of chemical space.

### Refining the Elite: Truncation

The **Truncation** step is where the principle of "survival of the fittest" comes into play. After other operations have taken place, the population is sorted on the fitness scores the ranker returned. Truncation then prunes the pool, removing the least promising and retaining only the top performers. This ensures that the limited resources of the simulation are focused on the most promising candidates. Like evaluation, you can use truncation multiple times within a round, perhaps to aggressively filter early on, then to perform a final selection at the end.

Two cautions, both covered in the mutation sub-section above. The plain mutation step *replaces* each parent with its mutant, so the best structure found so far can be mutated away before truncation ever sees it; `_execute_elitist_mutation_step` keeps the parents instead, which is what lets truncation act as elitist selection. And truncation keeps the top scorers only while the score list still lines up with the population — after a replenishment step, for instance, it does not, and the step falls back to a random cull. Pass `elite_size=` to retain the best unconditionally; the fallback then warns instead of culling in silence.

### Keeping the Pool Diverse: The Scaffold Quota

Truncation on score alone has a failure mode that no amount of tuning fixes: within a few generations every survivor descends from the same lucky ancestor, the pool collapses onto one core, and the rest of your oracle budget is spent re-exploring a single neighbourhood. `pepflex.core.diversity` is the counterweight, and it is driven by one abstraction — a **diversity key**, a callable `individual -> hashable` that assigns each individual to a group. Nothing in `core` knows what a scaffold is; the chemistry lives in `pepflex.molecule.diversity_keys`, which supplies `scaffold_key`, `generic_scaffold_key`, `inchikey_key`, `inchikey_skeleton_key` and `ring_count_key`.

The quota is a parameter on the truncation step you already have:

```py
processor.add_pipeline_step(
    'truncation', processor._execute_truncation_step, 'Keep the best',
    max_size=30, elite_size=4,
    diversity_quota=2, diversity_key=scaffold_key)
```

**Precedence matters and is easy to get backwards: elites are selected first, and they are exempt from the quota.** The top `elite_size` individuals are kept whatever their scaffold, and they do not consume their group's allowance. The guarantee about your best molecules would be worthless if a quota could override it.

A quota of *q* over *g* groups can fill only *q × g* slots, so what happens to the leftovers is a real decision rather than an implementation detail. `BACKFILL_MODES` is the table of answers, and it holds exactly `('score', 'none', 'round_robin')`. The default, `diversity_backfill="score"`, fills the remaining slots by score and logs that some groups ended above quota — so the quota is a *pressure*, not a cap, and your pool stays the size you asked for. `"none"` makes it a hard constraint and lets the pool shrink. `"round_robin"` walks the groups.

Here is the question that actually matters, which is whether diversity is bought at the cost of optimisation. Twelve generations, pool of 30, seed 31415, with an ECFP4 Tanimoto to celecoxib as the oracle — a deliberately peaked objective, because a broad one like QED does not force a collapse in the first place:

```
12 generations, pool 30, seed 31415, oracle = ECFP4 Tanimoto to celecoxib
  starting distinct Murcko scaffolds: 4
  no quota         : scaffolds per generation [7, 11, 8, 9, 11, 10, 9, 8, 7, 7, 7, 5]
                     final  5 distinct scaffolds, best similarity 0.4500
  diversity_quota=2: scaffolds per generation [7, 11, 22, 19, 18, 19, 17, 17, 17, 18, 18, 18]
                     final 18 distinct scaffolds, best similarity 0.4500
```

Read the two trajectories side by side. Both arms peak at eleven scaffolds in the second generation. Without the quota the count then slides steadily back to five; with it the count climbs to eighteen and stays there. **And both arms reach exactly the same best score, 0.4500.** On this run the diversity was not bought with optimisation power — it came out of the slots that would otherwise have gone to near-duplicates of the leader. That is one seed on one objective and not a general law, but it is the measurement, and it is the reason the quota is cheap enough to recommend.

There is a trap in the acyclic case that will cost you a pool if you meet it unprepared. **An acyclic molecule has an *empty* Murcko scaffold** — there are no ring systems to keep — so every acyclic molecule in a pool shares the same key. A quota of 2 over that single group would wipe out all but two of them. This is exactly why every key in `diversity_keys` falls back to `pepflex.core.diversity.state_key` rather than returning the empty scaffold: an individual that is not a `Molecule`, or whose SMILES does not parse, or that has no scaffold at all, is grouped by its own state instead. A mixed or partly broken pool is grouped conservatively rather than aborting the round, and the GuacaMol isomer tasks — which are *entirely* acyclic alkanes — run without the quota collapsing them.

The classical alternative, **fitness sharing**, ships as `shared_fitness` and is deliberately **not wired in by default**. It needs a distance and a niche radius `sigma_share`, and the result is famously sensitive to it. The deeper objection is that it *rewrites the score*. In a framework where scores come from a docking oracle or a Pareto rank, silently discounting one because its neighbourhood is crowded is a surprising thing to do: the number in your results table would no longer be the number your oracle returned. A quota changes only *which* individuals are kept, never what they are worth. If you want the classical behaviour, apply `shared_fitness` to the scores yourself, before ranking, as an explicit opt-in.

### Many Objectives at Once: Pareto Ranking

Real molecular design is never single-objective. Potency, selectivity, solubility, synthetic accessibility and toxicity are optimised together, and collapsing them into one weighted sum forces an arbitrary choice of weights and hides the trade-off surface entirely. `pepflex.core.pareto` is the standard answer — non-dominated sorting with the NSGA-II crowding distance as the within-front tie-break — offered as a first-class *alternative* to a scalar ranker rather than a replacement for one.

The maths (`non_dominated_sort`, `crowding_distance`, `pareto_front`, `hypervolume`) operates on plain `(n, m)` arrays and knows nothing about chemistry. The glue is `ParetoRanker`, which reads objective columns out of the evaluator's final frame and emits the `(ranked_individuals, scores)` pair the contract asks for. On the molecule side, `molecular_pareto_evaluation` builds both halves for you from descriptor names:

```py
from pepflex.core import Evaluator
from pepflex.molecule import molecular_pareto_evaluation

steps, ranker = molecular_pareto_evaluation(
    maximize=["qed"], minimize=["sa_score", "molecular_weight"])
evaluator = Evaluator(evaluation_pipeline=steps, ranker_function=ranker)
```

Now the part you must internalise before you plot anything. Truncation is scalar, so a multi-objective order has to be projected onto one number, and `ParetoRanker` emits a **Pareto fitness**, `-front_index + crowding_fraction`. Sorting by it descending reproduces the ranker's own order exactly. But **the emitted score is a rank artefact, not a property.** It is dimensionless. It is bounded above by `+1` and below by minus the number of fronts. And it is comparable *only within one generation*: a score of `-0.1` in generation 5 means "non-dominated, in a crowded part of the front", not "better than the `-1.2` of generation 4".

The practical consequence is the one that catches people out. **A "best score per generation" log under a Pareto ranker will be flat forever**, because the best individual is always in front 0 by definition, so the best score is always a little under `+1` no matter how much the objectives have improved. Nothing is broken; the number simply cannot express progress. Plot the objectives themselves, or plot the `hypervolume` of front 0, which is the indicator designed for the job.

`hypervolume` is **exact for up to three objectives and raises `NotImplementedError` beyond them**:

```
>>> hypervolume(points_4d, directions=["max"] * 4, reference=[0.0] * 4)
NotImplementedError: hypervolume is implemented exactly for up to 3 objectives; got 4.
Use a dedicated indicator package (or report the per-objective fronts) for higher
dimensions rather than trusting an approximation here.
```

That refusal is deliberate. Approximate hypervolume estimators exist and are useful, but shipping one under an exact indicator's name would mean that a number in somebody's paper was an estimate they never chose. Up to three objectives you get the exact value; past three the function tells you to reach for a dedicated indicator package or to report the per-objective fronts.

Finally, the NaN policy, which matters far more than it sounds. In IEEE arithmetic every comparison with NaN is `False`, so a failed oracle call that writes a NaN produces an individual that dominates nothing *and is dominated by nothing* — which lands it in front 0 and ranks a scoring failure as one of your best molecules. The behaviour here is explicit, never silent, and selected by `nan_policy`:

```
>>> vals = np.array([[1.0, 1.0], [0.5, 0.5], [np.nan, 2.0]])   # row 2 lost its score
>>> non_dominated_sort(vals, directions=["max", "max"], nan_policy="worst")   # default
array([0, 1, 2])        # the NaN row lands in the last front, culled first
>>> non_dominated_sort(vals, directions=["max", "max"], nan_policy="drop")
array([ 0,  1, -1])     # front index -1: excluded from the sort, ranked last
>>> non_dominated_sort(vals, directions=["max", "max"], nan_policy="raise")
ValueError: Objective table holds NaN in rows [2]; pass nan_policy='worst' to rank
them last or 'drop' to exclude them.
```

Under the default, a row holding any NaN is dominated by every fully finite row, so such rows collect in one front *after* every finite front. Their crowding distance is 0.0 as well — they carry no reliable spread information and must not be protected as boundary points. And `+/-inf` is *not* NaN: it is an ordinary extreme value and compares normally.

## The Molecule Module

### A Molecule Is Its Graph

Where a `Peptide` carries a *list*, a `Molecule` carries a *graph*, and that single difference drives every design decision in the module.

The **canonical SMILES string is the truth**, and the RDKit `Mol` is a lazy cache that is never serialized. The reason is concrete: the round processor deep-copies the whole population once per round, and an RDKit `Mol` is both expensive to copy and awkward to serialize. Derived descriptors — the Bemis-Murcko scaffold ([Bemis & Murcko 1996](#references)) and the InChIKey — are computed on first access and invalidated whenever the state changes.

The **InChIKey is the deduplication key**, and this is not a detail. A genetic algorithm regenerates the same structures constantly; keying an oracle cache on the InChIKey is the single largest performance win available to this module, as `mol_ga` ([Tripp & Hernández-Lobato 2023](#references)) notes explicitly.

```python
>>> from pepflex import Molecule
>>> m = Molecule("CC(=O)Nc1ccc(O)cc1")
>>> m.smiles
'CC(=O)Nc1ccc(O)cc1'
>>> m.scaffold
'c1ccccc1'
>>> m.num_heavy_atoms
11
```

### The Operator Families

Six families ship, two of them needing an optional dependency. Twenty-eight operators are registered in all, and `pepflex list-operators` prints them grouped by family.

```mermaid
graph TD
    M["Molecule<br/>canonical SMILES"]
    M --> G["graph_ops<br/>Graph-GA"]
    M --> S["scaffold_ops<br/>hops 1-3"]
    M --> SH["shape_ops<br/>hop 4, partial"]
    M --> R["reaction_ops<br/>synthesis-aware"]
    M --> F["selfies_ops<br/>STONED"]
    M --> C["crem_ops<br/>CReM"]
    G --> GO["11 operators"]
    S --> SO["6 operators"]
    SH --> SHO["topology_hop"]
    R --> RO["2 operators"]
    F --> FO["pepflex[selfies]"]
    C --> CO["pepflex[crem]<br/>+ your own DB"]
    classDef bundled fill:#e8eef7,stroke:#33527a,color:#17243a
    classDef extra fill:#fff6da,stroke:#b8860b,color:#4a3a0b
    class G,S,SH,R bundled
    class F,C extra
```

Every operator is registered under a stable string key in `OPERATOR_REGISTRY`, so a configuration file can name one the same way `PeptideMutator.add_mutation_rule` already accepts a string.

#### Graph-GA — the standard baseline

`pepflex.molecule.graph_ops` is a clean-room reimplementation of the graph-based genetic algorithm of [Jensen (2019)](#references). Every transformation is an RDKit reaction SMARTS applied to the molecular graph: `crossover_nonring` and `crossover_ring` for recombination, and seven mutations — `atom_insertion`, `atom_deletion`, `atom_substitution`, `bond_order_change`, `ring_bond_change`, `append_fragment`, `delete_fragment` — reachable individually or through `graph_mutate`, which draws one at random with optional weights.

Graph-GA is the operator set the field keeps reimplementing because it keeps working; [Tripp & Hernández-Lobato (2023)](#references) make the case that it remains a very strong baseline. We have aimed at correctness and inspectability rather than cleverness. Every rule is exposed in a module-level dictionary — `CUT_REACTIONS`, `JOIN_REACTIONS`, `MUTATION_REACTIONS`, `BUILDING_BLOCKS` — so you can read, extend or replace the rule set, which is rather the point of an open-source implementation.

#### Scaffold hopping — organised by the four degrees

This is where PepFlex earns its keep, and where you should read carefully. Rather than inventing a private taxonomy, the operators are mapped one-to-one onto the reference classification of scaffold hopping into four degrees ([Sun et al. 2012](#references)), so you can tell from the operator name alone how large a structural jump is being attempted.

**All four degrees are now addressed — but the fourth only partially, and the partial part is named precisely below.**

```mermaid
graph TD
    H["Scaffold hopping<br/>four degrees - Sun et al. 2012"]
    H --> D1["1st degree<br/>heterocycle replacement"]
    H --> D2["2nd degree<br/>ring opening / closure"]
    H --> D3["3rd degree<br/>peptidomimetic replacement"]
    H --> D4["4th degree<br/>topology-based hopping"]
    D1 --> I1["heterocycle_swap<br/>IMPLEMENTED"]
    D2 --> I2["ring_open, ring_close<br/>IMPLEMENTED"]
    D3 --> I3["peptidomimetic_swap<br/>IMPLEMENTED<br/>the peptide bridge"]
    D4 --> I4["topology_hop<br/>PARTIAL<br/>3D measurement genuine,<br/>2D candidate walk"]
    D4 --> I5["ring_system_swap_2d<br/>declared 2D surrogate<br/>measures no shape"]
    classDef done fill:#dff5e1,stroke:#2e7d32,color:#1b3c22
    classDef partial fill:#fff6da,stroke:#b8860b,color:#4a3a0b
    class I1,I2,I3 done
    class I4,I5 partial
```

> **The fourth degree is now measured, but its candidate *search* is still a 2D neighbourhood walk, and `ring_system_swap_2d` is still only a declared surrogate.** A true topology-based hop is *defined* by 3D shape and pharmacophore similarity between cores of different connectivity. Evaluating that needs conformer generation and shape alignment, and `pepflex.molecule.shape_ops` now has both: `topology_hop` enforces high 3D similarity *and* low 2D similarity, with the 2D check impossible to switch off. What it cannot do is *propose* a core from a shape — its candidates come from a random walk over the already-registered 2D operators, so it is a 3D re-scoring of a 2D neighbourhood rather than a search of chemical space. The [section below](#measuring-in-three-dimensions-shape-pharmacophore-and-the-fourth-degree) states exactly where the line falls. Meanwhile `ring_system_swap_2d` is unchanged and remains a **declared 2D surrogate**: it exchanges one ring system for another of comparable heavy-atom size and the same attachment pattern, using a hand-curated table of literature ring surrogates. It never measures a shape, a volume or a pharmacophore, and it cannot discover a topology that is not already written in its table. Treat it as a cheap enumeration of known core replacements, and **do not report it as fourth-degree scaffold hopping.**

Alongside the degrees sits `decorate_scaffold`, which is the operation most used in real hit-to-lead work: it freezes the Bemis-Murcko scaffold and mutates only the substituents. The guarantee is **verified, not assumed** — every candidate's scaffold is recomputed and compared with the parent's, and any product whose scaffold differs is discarded.

The three bioisostere tables (`RING_BIOISOSTERE_RULES`, `PEPTIDOMIMETIC_RULES`, `RING_SYSTEM_SURROGATE_RULES_2D`) and the decoration table are module-level and user-overridable, each rule carrying its reaction SMARTS and a prose description. **They are a curated starting set, not an exhaustive enumeration**; medicinal-chemistry bioisostere compilations run to hundreds of ring pairs, and serious work is expected to extend them or to pair them with a data-driven source such as CReM.

#### The peptide bridge

`peptidomimetic_swap` is the third degree, and it is the most distinctive thing in the project. Replacing a backbone amide with a 1,2,3-triazole, an olefin, a sulfonamide, an ester, a retro-amide or an N-methyl amide is exactly the medicinal-chemistry route *out* of peptide space: it removes the protease-labile, poorly permeable amide while keeping the pharmacophore's spacing.

Because a peptide assembled by `assemble_peptide` is just a molecule, its SMILES goes straight into this operator, and what comes back is a peptidomimetic that the small-molecule operators can continue to evolve. **A peptide and a small molecule can live in the same pool, and a peptide can be evolved toward a small molecule.** PepFlex holds both ends of that transition in one API. There is a worked example below.

#### SELFIES / STONED — validity for free *(optional)*

SELFIES ([Krenn et al. 2020](#references)) is a string representation whose grammar is semantically robust: every well-formed SELFIES string decodes to a valid molecule. The consequence for a genetic algorithm is the whole point of `selfies_ops` — a random change to a SELFIES string still decodes to a valid molecule, so mutation is free and no validity check is needed. Where `graph_ops` loses some fraction of every batch to sanitization, these operators lose none. `selfies_point_mutation` and `selfies_interpolate` implement the STONED approach of [Nigam et al. (2021)](#references); the interpolation is the more valuable of the two, since walking token by token from one molecule's SELFIES to another's traces a chemical path in which every point is a valid molecule sharing features of both parents, which is what a crossover is supposed to deliver — obtained without any graph surgery at all.

The limitation deserves to be stated as plainly as the strength: **SELFIES mutations guarantee validity, not chemical reasonableness.** A single token change can give you a strained bridgehead, a peroxide or a cumulated diene: parseable, sanitizable, and not a molecule anyone would order. Run the filters over everything these operators produce.

#### CReM — the synthesizability route *(optional)*

CReM ([Polishchuk 2020](#references)) turns the matched-molecular-pair idea into a generator. Instead of cutting a graph and hoping the product sanitizes, it looks the molecule's own chemical context up in a database of fragment/context pairs mined from ChEMBL and swaps in a fragment that has been *observed* in that same context. Products are valid by construction and far more plausibly synthesizable, because every substitution has a literature precedent behind it. `crem_mutate`, `crem_grow`, `crem_link` and `crem_make_cycle` are thin, documented pass-throughs, and **scaffold protection is first class**: pass `protect_scaffold=True` and the parent's Murcko scaffold is matched onto its atoms and handed to CReM as `protected_ids`.

Two constraints, both deliberate. `crem` is an optional extra. And `db_name` is a **required argument with no default**: CReM needs a multi-gigabyte SQLite fragment database that this package neither ships nor downloads, and a silent default would be a silent wrong answer. Precompiled ChEMBL databases are published alongside CReM at <https://github.com/DrrDom/crem>; point `db_name` at one, or build your own with CReM's fragmentation tools. Pass a path that does not exist and you get an actionable `FileNotFoundError`, not a mysterious empty result.

#### Reaction operators — building the molecule the way a chemist would

Nothing in Graph-GA constrains a product to be *makeable*. The operators of this very package demonstrably produce cyclopropane fused to an arene, polyenes from an opened aromatic ring, and phosphorus grafted on by `graph_mutate`. The SA-score filter removes the worst of that *after the fact*, which is a penalty, not a guarantee.

`pepflex.molecule.reaction_ops` is the fifth family and takes the other route, the one SYNOPSIS ([Vinkers et al. 2003](#references)) formulated and the modern reaction-space generators took up: build molecules the way a chemist does, by starting from compounds you can buy and applying reactions that reliably work. The product is then synthesizable **by construction**, because the route is the thing that was enumerated. Two operators ship — `reaction_decorate`, which elaborates the parent at a compatible functional group, and `route_mutate`, which swaps the block or the reaction of the parent's last step and re-enumerates.

Behind them sit two tables. `REACTION_RULES` holds **fourteen forward templates** covering the classes that dominate real medicinal-chemistry output: amide coupling and reductive amination in both directions, SNAr, Suzuki, Sonogashira, two Buchwald-Hartwig variants, sulfonamide and ester formation, CuAAC, Williamson ether synthesis and urea formation. `DEFAULT_BUILDING_BLOCKS` holds **sixty-seven** reagents. Both are **curated starting sets, not a catalogue.** They say nothing whatever about what any vendor has in stock, and nothing here checks availability or price; the blocks are common *purchasable-class* reagents chosen to exercise the templates. For real work, `load_building_blocks` is the supported path to your own list, and it is the one the test suite uses.

How this differs from CReM is worth one paragraph, because both are labelled "synthesizability" and they are complementary rather than redundant. CReM mines fragment/context pairs from ChEMBL and answers *"has anyone ever made this substitution, in this chemical context?"* — its evidence is literature precedent, and it needs a multi-gigabyte database you supply. The reaction operators answer *"name the reaction and name the two reagents"* — the evidence is an explicit named transformation plus a purchasable-class partner, and nothing needs downloading. Neither implies the other. A substitution with a thousand precedents may have no single clean forward route; a textbook Suzuki may never have been run on your exact substrate.

The claim that this buys anything over Graph-GA is measured rather than asserted. Both families were run over the same ten-member drug-like panel, three lineages each, five generations, from seed 424242:

```
panel of 10 drug-like parents, 3 lineages each, 5 generations, seed 424242
  graph_mutate         n= 30  median SA 3.30  median heavy atoms 11.0
       strained_fused_small_ring        6.7 %
       acyclic_triene                   0.0 %
       allene_or_cumulene               0.0 %
       exotic_heteroatom                0.0 %
  reaction_decorate    n= 30  median SA 1.72  median heavy atoms 19.0
       strained_fused_small_ring        0.0 %
       acyclic_triene                   0.0 %
       allene_or_cumulene               0.0 %
       exotic_heteroatom                0.0 %
```

The direction is clear and the size is not marginal: a median SA of 1.72 against 3.30, and no strained fused small rings at all against 6.7%. The detail that strengthens it is the size column. **The reaction products are the larger molecules — 19 heavy atoms against 11 — and still score lower**, which matters because the SA score penalises size; a family that won by making smaller molecules would not have shown anything.

Now the caveats, which travel with those numbers rather than after them. The SA score is a weak proxy for synthesizability, and it is *also* precisely the heuristic this module is meant to improve on, so using it as the referee is close to circular; the structural-motif rates are the harder evidence, and the strained-fused-small-ring row is the one doing real work. And on this panel **no exotic heteroatoms appeared in either family** — 0.0% for both — so that row is reported as a tie, not as a win for the reaction operators. Two of the four motifs came out at zero on both sides, which is a smaller result than four clean sweeps would have been.

Then there is the state decision, which is what will surprise users most, so it is stated plainly here rather than left in a docstring. **A synthetic route is provenance, not evolvable state.** `Molecule`'s state is a single canonical SMILES string, and `Molecule.__init__` runs whatever it is given through `canonical_smiles` — so a reserved token smuggled into the state, the trick the macrocycle module uses successfully on a peptide's `List[str]`, would simply be destroyed on the first `from_state`. (A `RouteIndividual` subclass is no better: `_execute_mutation_step` deep-copies and calls `set_state`, and never changes an individual's class, so such a subclass could never be *reached* by a mutation step.) The route therefore lives in `source_generation_params`, in the history entry, and in a process-local `ROUTE_CACHE` keyed by product SMILES. That choice has exactly four costs:

* **The route does not survive a restart.** Serialize a pool, restart, reload: the history entry still names the route, but `ROUTE_CACHE` is empty. `route_mutate` falls back to `recover_routes`, which re-derives candidate routes by retro-matching the shipped templates — a real recovery, but only for bonds those fourteen templates can cleave.
* **Only the last step is recorded, not a tree.** A molecule elaborated three times carries three independent single-step records, one per generation, not a three-step route. So route mutation mutates *the last step*; it cannot re-run the route from block 1 with a different block 2.
* **Nothing enforces that a parent arriving here is itself synthesizable.** A molecule that came in from `graph_mutate` keeps whatever unmakeable motif it had, and decorating it adds one defensible bond to an indefensible scaffold. This module makes its *own* step synthesizable and claims nothing more.
* **There is no route crossover.** Recombining two routes — the core of one, the blocks of the other — is the natural reaction-space crossover, and without a route in the state there is nothing to recombine for a parent whose route is unknown.

A version that genuinely evolves routes needs the state to *be* the route, which is a change to `molecule.py` and arguably to `core`.

#### Measuring in three dimensions: shape, pharmacophore, and the fourth degree

`pepflex.molecule.conformers` and `pepflex.molecule.shape_ops` are the optional 3D layer, and they are what finally lets the fourth degree of the scaffold-hopping taxonomy be *measured* rather than stood in for.

Everything else in `pepflex.molecule` is two-dimensional on purpose. The state contract says the canonical SMILES is the truth and the RDKit `Mol` is a lazy cache, and **nothing three-dimensional is ever serialized**. A conformer ensemble is therefore not part of an individual at all: it is a derived, expensive, throwaway artefact, produced on demand and kept in a *process-level* LRU cache keyed on the InChIKey — the same deduplication key the rest of the package already uses. `generate_conformers` is ETKDGv3 embedding, then MMFF94s optimisation where the molecule is parameterised and UFF where it is not (checked with `MMFFHasAllMoleculeParams`, not assumed — the graph operators do build boron and arsenic), then RMSD pruning to a small diverse ensemble rather than a large redundant one. Embedding failure is an ordinary outcome: ETKDG fails on strained bridgeheads and impossible ring fusions, which a GA produces routinely, and every public function returns an **empty ensemble** with a debug log rather than raising.

Two numbers before you wire any of this into a fitness function. The cache's bound is a count of ensembles, not of bytes, because the count is what can be enforced cheaply and exactly; at the default `DEFAULT_CACHE_MAXSIZE` of 256 entries the worst case is on the order of **40 MB** and the typical drug-like case 5–15 MB. And the cost: **a drug-sized molecule runs roughly 60 ms per conformer** on the 2-core box these timings were taken on. A fitness function that embeds ten conformers of every child in a population of 100 therefore adds about a minute per generation on one core. That is the figure to budget against, and it is why `generate_conformers` defaults to a small ensemble.

On top of that sit three similarity functions. `shape_similarity` aligns with Open3DAlign (`GetO3A`, falling back to `GetCrippenO3A` when MMFF cannot type a molecule) and scores with `ShapeTanimotoDist` converted to a similarity; because the grid makes the score symmetric only to within its spacing and the alignment itself is directional, it scores **both directions and returns the better overlay**, so the public metric is symmetric by construction rather than by luck. `pharmacophore_similarity` reduces RDKit's own perceived features to 3D centroids on the *aligned* conformers and matches them family by family within a tolerance — deliberately not a pharmacophore fingerprint, because a fingerprint bins distances *within* each molecule, whereas a hop needs to know whether the two molecules' features land in the same place once overlaid. `combined_similarity` is the convex blend of the two, and the overlay returned is the one maximising the blend.

> **One hazard worth knowing about before it bites you.** `GetO3A().Align()` **mutates the probe molecule's coordinates in place.** An alignment is not a read-only comparison: it moves one of your conformers. That is why `ConformerEnsemble.copy()` exists, and why you should reach for it before handing an ensemble you intend to keep to anything that aligns.

Why the alignment has to be O3A rather than `AlignMol` is the whole problem in one sentence: `AlignMol` needs an atom map, which it derives from a common substructure, and **two cores of different connectivity do not have one.** O3A matches atoms by MMFF type and local property instead, which is exactly the right primitive for comparing a benzene with a bicyclo[1.1.1]pentane.

The thresholds are calibrated against a reference hop rather than chosen by feel. Paracetamol against its bicyclo[1.1.1]pentane analogue — the Stepan et al. 2012 hop — and paracetamol against hexadecane, which has a comparable heavy-atom count and an unrelated shape:

```
paracetamol vs its bicyclo[1.1.1]pentane analogue
   3D combined      0.7262  (shape 0.7155, pharmacophore 0.7368)
   2D ECFP4 Tanimoto 0.2188

paracetamol vs hexadecane (unrelated)
   3D combined      0.3666  (shape 0.3628, pharmacophore 0.3704)
   2D ECFP4 Tanimoto 0.0370
```

A genuine hop sits at 0.73 in 3D while being only 0.22 in 2D; an unrelated pair sits near 0.37 in 3D. `DEFAULT_MIN_3D_SIMILARITY = 0.55` is the line between those two, and `DEFAULT_MAX_2D_SIMILARITY = 0.40` is the conventional reading of an ECFP4 Tanimoto above roughly 0.4 as "close analogue". (Embedding is stochastic, so these move by a point or two between runs; the module's own docstring records 0.38 for the hexadecane pair where this run gave 0.37. The gap to 0.55 is what the threshold rests on, and it is not close.)

##### `topology_hop`, and exactly how partial it is

This is the most delicate thing in the module to describe accurately, and the module's own docstrings carry the careful wording with a test asserting it. **The genuine fourth-degree operator now exists, and it is a *partial* capability — but the part that is partial is the search, not the measurement.**

`topology_hop` enforces both halves of the definition, and both are real. High 3D similarity to the parent, after alignment, shape and pharmacophore together. And **low 2D similarity** — Morgan Tanimoto below the threshold — which is the condition that is easy to omit and fatal to omit, because an operator proposing a close 2D analogue with a near-identical shape has proposed a first-degree bioisostere wearing a fourth-degree label. Every product is checked against the 2D threshold and discarded if it fails, with **no option to turn the check off**. There is a heavy-atom guard too, because without it the candidate walk happily proposes a *fragment* of the parent, which scores beautifully on pharmacophore agreement — its features are a subset of the parent's, all in the right places — and is plainly not a hop.

What is partial is where the candidates come from. They come from an iterated random walk over the **already-registered 2D operators** — the first-, second- and third-degree scaffold operators, the 2D ring-system surrogate table, the Graph-GA mutations, and the SELFIES point mutation when `selfies` is installed — applied `walk_steps` times in sequence so that the accumulated 2D distance is large enough to clear the fingerprint threshold. Each survivor is then embedded and scored in 3D against the parent. So:

* it **can** find a core replacement reachable by composing two or three of those transformations, and it verifies in 3D that the result really does occupy the parent's shape and present the parent's features;
* it **cannot** discover a core that none of those generators can reach. **Nothing here proposes an atom placement from a shape.** There is no 3D-driven construction step. A topology needing an unusual ring system absent from `RING_SYSTEM_SURROGATE_RULES_2D` and unreachable by a few Graph-GA edits will not be found, however well it would have scored;
* it is therefore **not a search of chemical space. It is a 3D re-scoring of a 2D neighbourhood.** A shape-based virtual screen over a multi-million-compound library — what commercial ROCS-style tools do — would find hops this operator structurally cannot, and nothing here substitutes for one.

That is the honest statement: the *measurement* of fourth-degree character is genuine and complete; the *generation* of candidates is a 2D neighbourhood walk; the limiting factor is the generation.

And `ring_system_swap_2d` has not changed and must not be re-described. It remains a **declared 2D surrogate**: a hand-curated table of literature ring surrogates of comparable heavy-atom size and the same attachment pattern. It never measures a shape, a volume or a pharmacophore, and it cannot discover a topology that is not already written in its table. **It is not fourth-degree hopping and must never be reported as such.**

Cost, so you can plan: every candidate costs one conformer embedding plus `n_probe * n_ref * 2` alignments, and with the defaults — three conformers either side, 24 candidates screened — a single hop on a drug-sized parent takes a few seconds on two cores. Use it sparingly, with a low weight, and lean on the conformer cache.

#### Docking: an interface, and deliberately no score

A fitness function in structure-based design is usually a docking score, so `pepflex.molecule.docking` gives one somewhere to plug in. What it must not do is invent one, and it does not.

`DockingBackend` is deliberately thin, because the only thing every docking program agrees on is "molecule in, number out". It takes a molecule **and its conformer ensemble**, so the expensive embedding stays under the conformer cache instead of being repeated inside each backend. It **declares its polarity**: `higher_is_better` is an abstract property rather than a convention, because a Vina affinity in kcal/mol improves as it becomes more negative while an ML rescorer usually reports a probability where higher wins — and a selection operator that guesses wrong optimises for the *worst* binders in your pool while looking like it is working. Use `fitness()`, which flips the sign where needed, not `score()`.

Failure is loud here, unlike everywhere else in the package. An operator that cannot transform a molecule has found ordinary chemistry and returns an empty list; a backend that cannot score one has a configuration or installation problem, and silently returning `0.0` or `nan` from it would corrupt an entire campaign. Per-molecule failure comes back as a `DockingResult` with `ok=False` through `score_many`, so one bad structure does not abort a generation; setup failure raises.

> **This module has never been run against a real docking binary.** The environment PepFlex was developed in has no vina, smina, qvina or gnina executable and no network route to obtain one. What is tested is exactly what can be tested without one: the command line `SubprocessDockingBackend` constructs, the working directory and input files it prepares, and the parsing of recorded output text written by hand from the documented formats. **The adapter is unvalidated against real output and must be verified against your own binary before any result from it is trusted** — treat the parsing in particular as a starting point, since Vina's table format has changed between releases and smina's `--score_only` output differs from its docking output. `NullDockingBackend` raises with installation instructions. **Nothing in PepFlex fabricates a docking score.**

#### One Contract for Every Operator

Whichever family an operator comes from, it plugs into a round the same way. Every `Mutator` — `GraphMutator`, `DecorateScaffold`, `HeterocycleSwap`, `SelfiesPointMutator`, `CremMutator`, and the peptide operators too — carries a state-in / state-out adapter, `apply_mutations(state) -> state`, defined once on the `Mutator` base class. So an operator class from any family can be handed straight to a mutation step as `mutator=`, with no wrapper:

```py
round_processor.add_pipeline_step(
    step_type='mutation',
    step_function=round_processor._execute_mutation_step,
    name='Decorate the scaffold',
    mutator=DecorateScaffold(rng=rng),      # any family, no wrapper needed
    probability_of_application=0.9,
)
```

The adapter lives in `core`, yet `core` imports nothing chemical: each family simply declares `individual_cls = Molecule`, which is the public hook that keeps the agnostic layer agnostic. A mutation that fails returns the input state unchanged rather than raising, because a failed chemical edit is an ordinary outcome and the round processor detects a no-op by comparing before and after.

Two things worth knowing. Operator classes take no constructor-level default parameters yet, so a **CReM** operator driven as a pipeline step needs its `db_name` bound first — the simplest route is a thin subclass overriding `__call__`, as the test suite does. And every family registers into `OPERATOR_REGISTRY` non-destructively: a duplicate key raises `KeyError` rather than letting whichever module imported last win in silence. Use `OPERATOR_REGISTRY.register(..., overwrite=True)` when you mean to replace one.

### Guard Rails: The Filter Layer

A molecular genetic algorithm left unconstrained reliably drifts toward large, greasy, unsynthesizable structures: every operator that can add an atom will, and a fitness function based on a single property does not push back. `pepflex.molecule.filters` is the counterweight, and it slots into the evaluator you already have.

```mermaid
flowchart TD
    P["Pool of Molecules"] --> OP["Operators<br/>mutation and crossover<br/>0..n children, failure is normal"]
    OP --> E0["E0: individuals to DataFrame"]
    E0 --> V["validity + single fragment"]
    V --> HA["heavy-atom window<br/>default 8 to 40"]
    HA --> PR["property profile<br/>MW, clogP, HBD/HBA, TPSA, rotatable"]
    PR --> SA["SA score ceiling"]
    SA --> AL["structural alerts - PAINS"]
    AL --> U["InChIKey uniqueness"]
    U --> SC["your scoring step<br/>docking, ML model, oracle"]
    SC --> R["ranker - scores + ordering"]
    R --> T["truncation keeps the best"]
    T --> P
```

`default_filter_steps()` returns that chain, cheapest filter first, ready to prepend to your evaluation pipeline. The synthetic accessibility score is the one of [Ertl & Schuffenhauer (2009)](#references), reached through RDKit's own `Contrib` directory; the structural alerts come from RDKit's `FilterCatalog`, so no substructure SMARTS are vendored here. Property bounds live in an overridable `PropertyProfile` rather than as magic numbers — `DEFAULT_PROFILE`, `FRAGMENT_PROFILE` and `LEAD_LIKE_PROFILE` ship, and a campaign targeting fragments differs from one targeting lead-like matter by a single argument.

Two defaults are chosen rather than inherited, and you may disagree with them. The heavy-atom window is 8–40, matching the design note's target of "a few aromatic rings at most". And **BRENK is deliberately not part of the default alert set**: it is a screening-library cleanliness filter and it flags approved drugs — aspirin and paracetamol both fail it. Turn it on when you are building a screening deck; leave it off when you are optimizing a known drug.

There is also a predicate-level `FilterPipeline` for use inside an operator loop, which counts what each stage rejected — because a GA that suddenly produces nothing is otherwise impossible to debug:

```
FilterPipeline: 1/5 passed
  rejected by validity: 1 (20.0%)
  rejected by single_fragment: 1 (20.0%)
  rejected by heavy_atoms: 1 (20.0%)
  rejected by properties: 0 (0.0%)
  rejected by sa_score: 0 (0.0%)
  rejected by structural_alerts: 0 (0.0%)
  rejected by uniqueness: 1 (20.0%)
```

## The Peptide Module, Revisited

The peptide half of PepFlex gained a capability and two corrections today. The capability is macrocyclization. The corrections are chemical, and they are the kind you want to hear about plainly, because output you generated before them may be wrong.

### Closing the Ring: Macrocyclization

`assemble_peptide` builds *linear* peptides; `pepflex.peptide.macrocycle` closes them. Macrocyclization is the standard medicinal-chemistry route to protease resistance, conformational preorganisation and — in a handful of celebrated cases — oral bioavailability, so a peptide framework that cannot express a ring cannot express most peptide drugs.

```mermaid
flowchart TD
    L["linear Peptide<br/>state = residue SMILES"]
    L -->|cyclize| CY["cyclic Peptide<br/>state + reserved topology token"]
    CY -->|open, exact| L
    CY --> M["head_to_tail - ring 3n atoms<br/>disulfide Cys i/j - ring 3(j-i)+5<br/>sidechain_lactam<br/>head_to_sidechain<br/>sidechain_to_tail"]
    CY -.->|sequence operators refuse<br/>on a cyclic state| X["sanctioned route:<br/>open, mutate, re-cyclize"]
    classDef tok fill:#e8eef7,stroke:#33527a,color:#17243a
    classDef warn fill:#fff6da,stroke:#b8860b,color:#4a3a0b
    class CY tok
    class X warn
```

Five modes ship, and `CYCLIZATION_MODES` names them in this order: `head_to_tail` (the N-terminal alpha-amine onto the C-terminal alpha-carboxyl, the canonical macrolactam), `disulfide` (two cysteine thiols, with the pairing **always explicit**, because disulfide connectivity is not guessable), `sidechain_lactam` (a Lys side-chain amine onto an Asp/Glu side-chain carboxyl, the classical i,i+4 staple surrogate), `head_to_sidechain`, and `sidechain_to_tail`. The last two fall out of the same machinery for free: every mode is the same three steps — locate an amine, locate a carboxyl, condense — so the only thing that differs is which locator runs. Three operators are registered, `peptide_cyclize`, `peptide_open_macrocycle` and `peptide_introduce_cysteine_pair`, and they appear in `pepflex list-operators` like any other.

The ring sizes are verified rather than asserted. A head-to-tail cyclic peptide of *n* residues closes a ring of **3n** atoms, and a disulfide between Cys(*i*) and Cys(*j*) closes one of **3(j−i)+5**:

```
  head_to_tail n=4: largest ring 12   3n = 12
  head_to_tail n=5: largest ring 15   3n = 15
  head_to_tail n=6: largest ring 18   3n = 18
  head_to_tail n=7: largest ring 21   3n = 21
  disulfide Cys(0)/Cys(3): largest ring 14   3(j-i)+5 = 14
  disulfide Cys(0)/Cys(4): largest ring 17   3(j-i)+5 = 17
  disulfide Cys(1)/Cys(4): largest ring 14   3(j-i)+5 = 14
```

Stereochemistry is preserved in all five modes — every alpha-carbon keeps the configuration the residue table gave it.

What is **not** implemented is named rather than quietly absent. All-hydrocarbon staples by ring-closing metathesis need the alpha,alpha-disubstituted non-natural residues (S5, R8) that `AMINO_ACID_DF` does not contain, and the stapling olefin's cis/trans geometry is a real stereochemical outcome this module could not assign honestly; adding the residues is a one-line `add_amino_acid` call, after which forming the olefin is an ordinary `graph_ops` reaction rather than a peptide operation. Thioether, click and bicyclic scaffolds are declined on the same grounds. And **nothing here makes any 3D judgement**: "the ring size is plausible" is a graph statement, not a strain calculation.

#### Why a topology token, and what it costs

A cyclic peptide is represented by a **reserved topology token appended to the residue list**:

```py
["N[C@@H](C)C(=O)O", ..., "!topology:head_to_tail"]
["N[C@@H](CS)C(=O)O", ..., "!topology:disulfide:0-3"]
```

That looks like a hack until you see what forced it, so it is worth being explicit: **the representation was forced by the round processor, not chosen for elegance.** `RoundProcessor._execute_mutation_step` does `copy.deepcopy(individual)` and then `set_state(new_state)`, and it **never changes an individual's class**. A `MacrocyclicPeptide(Peptide)` subclass could therefore never be *reached* by a mutation step — only constructed outside the GA, where it would be useless. A parallel `topology` attribute fails for the same reason: it is not part of the state the processor copies and compares, so it would be silently dropped. Encoding the topology inside the state's own string list is the only representation that survives `get_state` → operator → `set_state`, deep copy, `!=` comparison, `from_state` and Parquet/JSON round-tripping without touching `core`.

`Peptide` splits the tokens off, so `smiles_sequence`, `length` and the 1L/3L representations stay *pure residues* and every linear code path is untouched. The costs are real and worth stating:

* **A state element is no longer necessarily a residue.** Third-party code assuming `all(Chem.MolFromSmiles(s) for s in peptide.get_state())` breaks on a cyclic individual. `smiles_sequence` stays clean, so only code reading `get_state()` directly is affected.
* **Topology is declarative, not verified at assignment.** The token says the ring exists; only `build_peptide_mol` proves it. The operators here call that function before emitting a token, so any state *this module* produces is constructible — but a hand-written token can lie.
* **Bridge indices are positional**, so a length-changing sequence operator would invalidate them.

That last point is why the sequence operators **refuse** on a cyclic state rather than corrupting it. `PeptideMutator.apply_mutations` logs an error naming the topology and returns the state untouched:

```
ERROR: Refusing to apply 1 sequence rule(s) to a macrocyclic peptide
(!topology:head_to_tail). The twelve predefined rules insert, delete, reverse and
move residues, all of which renumber the positions a bridge refers to, and deleting
a bridged residue would remove one half of a bond the state still declares. Open the
macrocycle first -- the 'peptide_open_macrocycle' operator does it exactly and for
free -- then mutate, then re-cyclize. The sequence is returned unchanged.
```

**The sanctioned route is open → mutate → re-cyclize**, and each of those is a single registered operator.

The benefit that pays for all of it is that **opening a macrocycle is exact and free**. Because the residue list is retained unchanged beside the token, `open_state(cyclize_state(x))` returns a state *equal* to the original, element for element:

```
token           : !topology:head_to_tail
is_cyclic_state : True
topologies      : (('head_to_tail', ()),)
open(cyclize(x)) == x : True
```

Representing a cyclized peptide as a `Molecule` instead — the other serious option — would have made the move one-way. A head-to-tail cyclo-pentapeptide has five chemically indistinguishable backbone amides and five different linear sequences behind them, so a ring in a flat graph cannot be reopened at the bond it was closed at. That ambiguity is chemistry, not an implementation gap, and it is why ring opening is done on the *state* here, and why `reduce_disulfides` — where the bond to break is unambiguous — is the only molecule-level opening offered.

### Two Chemical Corrections, and Why They Matter to Old Output

Both of these were silent. Both produced output that sanitized, had the right formula, and was wrong.

#### `assemble_peptide` was not regiospecific

The old peptide-bond SMARTS was `[C:1](=O)[OH].[N:2]>>[C:1](=O)[N:2]` — it matched **any** free acid against **any** free amine and took the first product. A residue list containing aspartate, glutamate or lysine could therefore condense through a **side chain** instead of the alpha-carboxyl/alpha-amine pair, giving a *branched* isomer with the correct molecular formula and the correct number of amide bonds. The old tests could not catch it because they used Ala-Gly-Ser, which has no reactive side chain at all. Whether it misfired depended on RDKit atom ordering, so it was sequence- and length-dependent, which is the worst kind of bug to have in a library.

`backbone_only=True` is now the default, and it uses `BACKBONE_PEPTIDE_BOND_SMARTS`, which constrains the acid to be an alpha-carboxyl (its carbon bonded to an sp3 carbon that itself carries a nitrogen — which an Asp/Glu side-chain acid is not) and the amine to be a non-amide, non-guanidine alpha-amine of a residue that still has a free carboxyl (which a Lys side-chain amine is not). Both constraints are recursive SMARTS, so no atom outside the reacting pair appears in the reactant template and none is deleted from the product.

Here is the correction, live. `backbone_only=False` reproduces the old behaviour, and exists only so that a result produced before the default changed can be reproduced for comparison:

```
Ala-Gly-Phe            same=True
   backbone_only=True  C[C@H](N)C(=O)NCC(=O)N[C@@H](Cc1ccccc1)C(=O)O
   backbone_only=False C[C@H](N)C(=O)NCC(=O)N[C@@H](Cc1ccccc1)C(=O)O
Ala-Gly-Ser            same=True
   backbone_only=True  C[C@H](N)C(=O)NCC(=O)N[C@@H](CO)C(=O)O
   backbone_only=False C[C@H](N)C(=O)NCC(=O)N[C@@H](CO)C(=O)O
Ala-Glu-Ala-Ala-Ala    same=False
   backbone_only=True  C[C@H](N)C(=O)N[C@@H](CCC(=O)O)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)O
   backbone_only=False C[C@H](N)C(=O)N[C@@H](CCC(=O)N[C@@H](C)C(=O)O)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)O
Lys-Asp-Gly            same=True
   backbone_only=True  NCCCC[C@H](N)C(=O)N[C@@H](CC(=O)O)C(=O)NCC(=O)O
   backbone_only=False NCCCC[C@H](N)C(=O)N[C@@H](CC(=O)O)C(=O)NCC(=O)O
Ile-Thr-Ala            same=True
   backbone_only=True  CC[C@H](C)[C@H](N)C(=O)N[C@H](C(=O)N[C@@H](C)C(=O)O)[C@@H](C)O
   backbone_only=False CC[C@H](C)[C@H](N)C(=O)N[C@H](C(=O)N[C@@H](C)C(=O)O)[C@@H](C)O
```

Look at `Ala-Glu-Ala-Ala-Ala`, the only row where the two differ. Under the old pattern the fifth alanine is hanging off the glutamate's **side-chain** carboxyl — `C(=O)N[C@@H](C)C(=O)O` appears inside the Glu branch — while the backbone-only product runs cleanly N-to-C. Both have five residues and four amides. Only one is a peptide.

The coupling is now **proven** unambiguous rather than hoped to be: `tests/test_assembly.py::test_backbone_coupling_is_unambiguous_for_every_residue_pair` checks all 400 ordered pairs of canonical residues. And if the backbone pattern ever fails to identify a unique acid/amine pair, the function **raises** rather than taking `products[0][0]` as a silent guess — the message template being *"Ambiguous backbone coupling between residue i (0-indexed) and i+1: N distinct products [...]. Refusing to guess which one is the peptide."*

#### Isoleucine and threonine were missing their beta configuration

`AMINO_ACID_DF` carried isoleucine as `N[C@@H](C(C)CC)C(=O)O` and threonine as `N[C@@H](C(C)O)C(=O)O`. Both specify the alpha centre and leave CB **unassigned** — but Ile and Thr are the two proteinogenic amino acids with a second stereocentre, so **every peptide containing either was an epimeric mixture at CB.** They are now assigned:

```
Ile N[C@@H]([C@@H](C)CC)C(=O)O -> [(1, 'S'), (2, 'S')]
Thr N[C@@H]([C@@H](C)O)C(=O)O -> [(1, 'S'), (2, 'R')]
```

that is, (2S,3S)-isoleucine and (2S,3R)-threonine, which are the natural L-residues.

Residue SMILES saved before the fix still resolve: `LEGACY_SMILES_ALIASES` maps the two old strings to their residues and a warning is emitted, so an old pool loads rather than failing. It holds exactly those two entries and nothing else.

It is worth saying why there is **no** general "ignore unassigned stereocentres" fallback, because that is the obvious-looking fix and it is a trap. Such a rule would accept allo-isoleucine, allo-threonine and every D-residue as their L counterparts — it would treat a genuinely different molecule as the one you asked for. That is the same class of silent error being fixed here, so a narrow alias table for two known historical strings is the right scope, and a broad tolerance rule is not.

## Running a Real Campaign

Everything above is about *what* a round does. This section is about the four things that decide whether a 200-generation run against an expensive oracle is practical: not paying the oracle twice, deciding whether more processes help, surviving a crash, and being able to answer afterwards what actually happened.

### Paying the Oracle Once: The Score Cache

A genetic algorithm rediscovers the same structures constantly. Crossover recombines two parents into a child one of them already was; a mutation that deletes the atom another mutation just added hands the parent straight back. Every one of those duplicates is scored again from scratch, and when the objective is a docking run or a trained model that is the dominant cost of the whole search.

`pepflex.core.cache` keys scores on the **structure**, never on the object:

```py
from pepflex.core.cache import ScoreCache, attribute_key

cache = ScoreCache(max_size=50_000, key_function=attribute_key("inchikey"))
```

Two `Molecule` instances with different `individual_id` values and the same graph produce the same key and hit the same entry, which is the entire point. The key function is a **plug**, exactly as `Mutator.individual_cls` is the plug that keeps the operator layer agnostic: nothing in this module imports RDKit or knows what an InChIKey is. The default `state_key` serializes whatever `get_state()` returns and works for any individual; `attribute_key("inchikey")` reads an identity attribute a domain class chooses to expose, and `Molecule.inchikey` exists for precisely this.

```mermaid
flowchart TD
    B["one generation's DataFrame<br/>the whole population at once"]
    B --> C{"in the ScoreCache?"}
    C -->|hit| S["score reused<br/>no oracle call, no budget spent"]
    C -->|miss| U["collapse duplicates<br/>within this batch"]
    U --> O["the oracle<br/>once per distinct structure"]
    O -->|"batch_native"| OB["all inputs in one call"]
    O -->|"n_jobs > 1"| OP["across processes<br/>serial by default"]
    OB --> W["scores written back"]
    OP --> W
    S --> W
    classDef hit fill:#dff5e1,stroke:#2e7d32,color:#1b3c22
    classDef cost fill:#fde7e7,stroke:#c62828,color:#5c1a1a
    class S hit
    class O cost
```

**The key is exact** — an InChIKey, a residue sequence or a canonical SMILES state, never a fingerprint and never a rounded property. A cache that returns a near-miss corrupts a whole study invisibly: the run completes and the numbers are wrong. Nothing here ever compares keys approximately.

**The bound is explicit.** `max_size` entries, least-recently-used eviction, because an unbounded dict over a 200-generation run is a memory leak:

```
max_size=3 after 5 puts: keys=['c', 'd', 'e'] evictions=2
```

Statistics come with it, because without them nobody can tell a cache that is saving 90% of an expensive run from one that is saving nothing: `stats.lookups`, `hits`, `misses`, `hit_rate` and `evictions`.

Persistence is **JSON, never pickle**, and that is a deliberate refusal rather than an oversight. A score cache is exactly the kind of file people mail each other and commit next to results, and a pickle is a code-execution hazard that also breaks the moment PepFlex's classes change shape:

```
{"format": "pepflex-score-cache", "version": 1, "oracle_id": "dc1fbe7ab7119682e7867bbf345eb1e4",
 "max_size": 1000, "n_entries": 2, "entries": [["AAA", 1.0], ["BBB", 2.0]]}
```

Note the `oracle_id`. A persistent cache's worst failure mode is being reloaded against a *different* scoring function, and `oracle_fingerprint` is the guard: reusing a file with a changed function raises `StaleCacheError` rather than silently serving the old answers.

```
reload with the same function : 1.0  (2 entries)
reload with a changed function: StaleCacheError: '/tmp/.../scores.json' was filled by a
different scoring function (file stamp 'dc1fbe7ab7119682e7867bbf345eb1e4', expected
'c002b92d7cbe59623d9bd60703b99ff2'). ...
```

> **The honest limit of that guard, which you must know before relying on it.** The fingerprint is taken from the scoring function's **source text**. Source text cannot see a new set of model weights, a re-trained checkpoint, a changed docking grid or a different receptor file — your Python is byte-identical and the answers it gives are not. The fingerprint will happily accept the stale cache. **That is what `version=` is for**: pass anything that identifies the thing the source cannot see, and the stamp changes with it.
>
> ```
> fingerprint(dock_v1)                  = dc1fbe7ab7119682e7867bbf
> fingerprint(dock_v1) again            = dc1fbe7ab7119682e7867bbf
> fingerprint(dock_v1, version='grid-2')= 55e0fcd5ebf23a773843e41b
> ```

Is it worth it? Eight generations of elitist Graph-GA on a pool of 24, with an oracle that is QED plus a 4 ms sleep — a stand-in for something genuinely expensive:

```
8 generations, elitist Graph-GA, pool 24, oracle = QED + 4 ms sleep
  cache off :    1.89 s
  cache on  :    1.13 s
  speed-up  :    1.68x wall clock
  lookups=308  hits=158  misses=150  hit rate=0.513
```

A 51.3% hit rate and a 1.68× wall-clock gain. **Note that the wall clock gains considerably less than the hit rate would suggest, and understand why before you budget on it.** Eliminating 51.3% of the oracle calls would be a 2.05× speed-up *if the oracle were the only cost*. It is not. Mutation, the deep copy of the whole population once per round, the DataFrame round trip and the ranking are fixed costs that the cache cannot touch, and they set the floor. The cache's leverage is exactly proportional to how much of your wall clock the oracle owns — which for a 4 ms oracle is a lot less than for a 40-second docking run, where the hit rate and the speed-up converge.

The hit rate itself climbs a long way above that on a real campaign, because a short run has barely begun to revisit anything. The full-budget celecoxib benchmark in `benchmarks/` — 10,000 distinct molecules over 265 rounds — recorded **45,155 hits against 55,219 lookups, a hit rate of 0.818**. Worth knowing in both directions: on an expensive oracle that is four fifths of the bill, and it is also a diversity-loss warning, since a GA hitting its cache four times in five is regenerating structures it has already seen. The benchmark notes take it as exactly that, and the tuned variant discussed under [validation](#validation-and-what-is-and-is-not-proven) brought it down to 0.577 by imposing a scaffold quota.

Finally, note how this relates to the uniqueness filters, because they sound like the same thing and are not. `UniquenessFilter` and `uniqueness_step` deduplicate *within* one pool: they **drop rows**, so a population of 500 with 120 repeats becomes 380 individuals. The cache deduplicates *across time*: it **keeps every row** and its score, and merely declines to call the oracle twice for the same structure, whether the repeat is in this generation or was first seen forty generations ago. They compose, and both are worth having.

### More Processes, and When They Are Worth It

`pepflex.core.parallel` parallelizes scoring and offspring generation over processes with `joblib`. **Serial is the default everywhere, and the numbers are the reason.**

Scoring, 100 distinct inputs on two cores — distinct, because `scoring_step` collapses duplicates within a batch and repeats would measure the deduplication rather than the parallelism:

```
rows=100 distinct=100  effective_n_jobs(2)=2
  expensive oracle, 20 ms/call
     n_jobs=1   2.0170 s   n_jobs=2   1.2157 s   -> 1.66x FASTER with 2 processes
  cheap oracle, microseconds/call
     n_jobs=1   0.0008 s   n_jobs=2   0.0120 s   -> 15x SLOWER with 2 processes
```

That is the whole policy in one table. A 20 ms oracle gains 1.66× on two cores; a microsecond oracle loses **a factor of fifteen**, because every call pays pickling and queue transit that dwarf the work. Parallelism pays only when a single call is expensive — a docking run, a neural network, a conformer search — and the honest advice is to measure before switching it on.

Operator parallelism via `parallel_mutation_step` is the same story and, on this box, a less happy one. Graph-GA mutation over a population of 120 ran 0.140 s serially against 1.078 s on two processes, and at a population of 1000 it was 1.169 s against 2.233 s — **serial won at both sizes.** An RDKit reaction costs milliseconds, which is simply not enough to amortise a process boundary on two cores; whether it crosses over on a machine with sixteen is a measurement nobody here has made, and you should make it on yours rather than take a figure from this README.

What parallelism here *does* guarantee is reproducibility, and that is worth more than the speed-up. Seeding every worker identically makes every worker draw the same numbers — a silent, catastrophic loss of diversity in which *n* children become *n* copies of a few. Handing each worker a live `Generator` is no better, since each process gets a copy of the same state. The correct tool is `numpy.random.SeedSequence.spawn`, and each unit of work gets a child stream **keyed to its position in the population**, never to which worker picked it up or in what order work completed. So a parallel run and a serial run with the same seed agree bit for bit, and `n_jobs=2` and `n_jobs=8` agree too:

```
population 1000, Graph-GA mutation, 2 cores
  n_jobs=1 1.169 s    n_jobs=2 2.233 s    -> 0.52x
  identical results across n_jobs: True
```

The one configuration where that cannot hold is a step handed a live `Generator` instead of an integer seed, since the draws would then depend on consumption order. **That configuration is refused**, loudly, rather than quietly producing a number nobody can reproduce. There are three real failure modes and all three are caught up front rather than surfacing from deep inside joblib:

```
  seed=None with n_jobs=2 -> IrreproducibleParallelError: parallel_mutation_step was asked
     for 2 workers with no seed. Each unit of work needs its own random stream derived from
     a parent seed; with no parent ...
  a lambda                -> UnpicklableFunctionError: The scoring function '<lambda>' cannot
     be sent to a worker process. It is a lambda. A lambda has no importable name, so a
     worker process cannot find i...
```

1. **Unpicklable callables** — a lambda, a closure, or a function defined inside another function. `check_picklable` is called *before* dispatch and names the offending object and what to do about it, instead of letting an inscrutable `PicklingError` come back from a pool that has already started.
2. **The random stream**, handled by `SeedSequence.spawn` as above, with `n_jobs != 1` and `seed=None` refused outright.
3. **RDKit `Mol` objects.** A `Mol` pickles only through RDKit's own serializer, drops properties and conformers unless they are explicitly enabled, and is expensive to move. **Nothing in this module ever sends one to a worker.** Every parallel entry point ships the *evolvable state* — a SMILES string, a list of residue SMILES — and the worker parses it locally. That is not a workaround; it is the reason `Molecule` keeps the canonical SMILES as the truth and the `Mol` as a lazy cache in the first place. Operators are likewise built *inside* the worker from a factory, so a mutator holding a CReM database handle or a loaded model never has to cross a process boundary at all.

### Surviving a Crash: Checkpoints

A 200-generation run against a docking oracle takes days. If it dies at generation 180, restarting from a saved *pool* is not the same run: the generator restarts from a different point, so the sequence of mutations after the restart is not the sequence the uninterrupted run would have produced, and the study is no longer reproducible from its seed. `pepflex.core.checkpoint` saves the **evolving state** instead — the population, the exact `bit_generator.state` of the processor's `rng`, the round counter, the last selection scores and the cumulative round logs.

```mermaid
flowchart TD
    CK0["checkpoint<br/>state restored here"]:::ck
    CK0 --> R0

    subgraph R0["one round - run_round"]
        direction TB
        MU["mutation<br/>elitist appends children"] --> CR["crossover"]
        CR --> EV["evaluation<br/>filters, oracle, ranker"]
        EV --> RP["replenishment"]
        RP --> TR["truncation<br/>elite_size, diversity_quota"]
    end

    R0 --> CK1["checkpoint<br/>state snapshotted here"]:::ck
    CK1 --> NEXT["next round"]

    classDef ck fill:#e8eef7,stroke:#33527a,color:#17243a
```

Note where the checkpoints sit in that diagram. **State is snapshotted *between* rounds, never inside one.** A round is the atomic unit; there is no resuming halfway through a crossover step.

> **The contract, which is the single most important thing on this page:**
> **you reconstruct the pipeline; the checkpoint restores the population and the generator into it.**

That is explicit because it cannot be otherwise. A round pipeline holds *callables* — bound methods, operator instances carrying RDKit reaction objects, evaluator steps, ranker functions and your own lambdas. A lambda is not picklable, an RDKit reaction is not something anyone wants on disk, and a pickled bound method silently embeds an object graph that will not survive a library upgrade. Pretending otherwise would produce checkpoints that load and are wrong. So a resume is three lines: build the processor and pipeline exactly as the original script did, build an empty pool manager, call `load_checkpoint`.

Because that contract is only as good as your memory of the original script, a checkpoint also stores a **fingerprint** of the pipeline it was written from — step types, names, the qualified names of the step functions, and a description of each step's parameters including operator classes, operator names and mutation rules — and `load_checkpoint` refuses by default on a mismatch:

```
resume into a different pipeline -> PipelineMismatchError: The pipeline this checkpoint was
written from differs from the one being resumed into (1 difference(s)):
  step 1 ('Mutate') param 'mutator': {'class': 'pepflex.molecule.graph_ops.GraphMutator', ...
```

A study corrupted by resuming a `GraphMutator` run into a `SelfiesPointMutator` pipeline is exactly what that prevents. The stated limit is that **lambdas fingerprint by name**: two different `<lambda>` steps in the same position look identical to the fingerprint, so a pipeline that differs only in the body of a lambda will not be caught. Name your functions if you want the check to bite.

The format is a **directory, not a binary blob**, and there is **no pickle anywhere**:

```
checkpoint is a directory, no pickle anywhere:
   manifest.json  (955 bytes)
   pool.json  (2779 bytes)
   round_logs.csv  (824 bytes)

manifest keys: ['format_version', 'individual_class', 'last_selection_scores', 'metadata',
 'pipeline_fingerprint', 'pool_file', 'pool_format', 'pool_manager_class', 'pool_size',
 'rng_state', 'round_counter', 'round_log_rows', 'written_at']
```

`manifest.json` is plain JSON, so a failed run can be inspected with `cat` and a corrupted field fixed by hand. **Parquet is never required.** `PoolManager.save_pool` defaults to parquet, which needs the `pepflex[parquet]` extra, and checkpointing must not depend on an extra — so `pool_format` defaults to `"json"`, which pandas writes with nothing extra at all. Ask for `pool_format="parquet"` without the engine installed and the pool is written as JSON instead, **with the fallback recorded in the manifest**, so what you read back always matches what is on disk.

> ### ⚠️ The RNG-in-place subtlety, and the quietest way to break a resume
>
> The generator's state is restored **in place**, into the very `Generator` object the processor holds. That is what makes a resume exact for every component *sharing that object* — the mutators, the generation function, the crossover — as every example in this README does, because every example passes one `rng` to the processor and to each operator.
>
> ```
> resumed: pool=3 molecules
>    rng next draw after resume : 4565
>    rng next draw, original run: 4565
> ```
>
> **A user who gives each mutator its own generator gets a correct pool and a wrong sequence.** The pool loads, the round counter is right, the logs are right, nothing raises, nothing warns — and the operators resume from wherever their private generators happened to be, so the run after the restart is not the run the seed describes. This is the single most likely way to end up with a silently non-reproducible resume, and the only defence is the convention: **one generator, shared, passed to everything.**

### Reading Back What a Run Did: Provenance

Every PepFlex individual has always recorded where it came from. The mutation steps write a `round_mutation` history entry naming the `parent_id` and the `mutator_applied`; the crossover step writes a `crossover` entry naming both parents; replenishment stamps `reason=replenishment`. Until `pepflex.core.provenance`, **nothing read any of it** — so a user who had just burned a week of GPU time on 200 generations could not answer the questions a paper requires.

Those questions are the right way into this module, rather than its API:

* **Which starting molecule did the winner descend from?** `ancestry(winner, lookup)` walks it back, where `lookup` comes from `index_individuals(*snapshots)`. `descendants(founder, lookup)` goes the other way.
* **Which of my operators actually did anything?** `operator_attribution`, and `idle_operators` on its result.
* **How did score and diversity move?** `trajectory`, or `TrajectoryRecorder` while the run is still going.
* **All of it at once, for the lab notebook?** `run_report` and `format_run_report`; `write_provenance` puts the whole set on disk.

It writes nothing new into an individual and changes nothing about what a round records. It only reconstructs, summarises and exports. And like the rest of `core` it knows no chemistry: where a grouping is needed it takes a *diversity key*, the same `individual -> hashable` callable the diversity module defines.

#### Two facts you will otherwise misread as bugs

**A broken chain is the normal outcome over a truncated run.** Truncation culls most of a generation, so the parent named by a survivor's history is very often no longer in the pool, and an ancestry walk meets a dangling identifier as the *normal* case. The walk stops there, records a `missing_parent` issue naming it, and reports `Lineage.complete is False`. **`complete == False` means "this is a lower bound on the ancestry", not "something is broken."** A function that hung or silently truncated on incomplete data would be worse than one that says the chain is broken, which is why the broken chain is a first-class, queryable result.

**Self-parentage is expected data, not corruption.** The non-elitist mutation step *replaces* a parent with its mutant: it deep-copies the individual, so the mutant keeps the **same** `individual_id`, and then writes a history entry whose `parent_id` is that very identifier. In a peptide run the majority of `round_mutation` entries therefore name the individual itself. Following such a link would loop forever, so it is recorded as a self link, reported as a `self_parent` issue, and **never traversed** — which is also what makes it visible, because an in-place mutation is genuine provenance even though it is not an edge in the genealogy.

#### The elitist / non-elitist provenance difference

This is the most surprising thing in the module, and it follows entirely from the two mutation steps behaving differently:

| | elitist mutation step | plain (non-elitist) mutation step |
|---|---|---|
| child's `individual_id` | **new** | **the parent's**, kept |
| what the record is | real genealogy: parent → child | a self-link |
| history growth | O(1) — a child starts with a fresh history | one entry per individual per round, forever |
| what `ancestry` can draw | a genuine tree of distinct individuals | the operator trail of one individual |

So the elitist step gives you genealogy and a bounded history, and the plain step gives you an audit trail that grows linearly in `population × generations` and that nothing ever removes. That growth is measurable, and `history_footprint` measures it rather than estimating — it walks the actual objects:

```
non-elitist mutation step, population 100, 40 rounds
  individuals            100
  history entries        3798
  entries per individual 38.0
  total history          1.7 MB
  bytes per entry        459
  prune_history(keep_last=1), dry run:
     entries 3798 -> 100
     bytes   1.7 MB -> 0.11 MB (93.9 % reduction)

  projection from the measured 459 bytes/entry:
     500 individuals x 200 rounds -> 45.9 MB
```

A hundred individuals over forty rounds already costs 1.7 MB of pure bookkeeping, and at the measured 459 bytes per entry a 500-individual, 200-round run projects to roughly **46 MB** — a projection from a measured per-entry cost, not a measured total, since the run itself was not executed at that size. `prune_history` is the escape hatch, and it cut this population by **93.9%** of its history bytes; the reduction grows with the number of entries per individual, so a 200-round run would see more.

`prune_history` is **opt-in and never automatic** — a user who wants the full audit trail of a 200-generation run must be able to have it. What makes it safe is that it **never touches `source_generation_params`**, where an individual's creation parentage lives, so **genealogy survives pruning whatever else is dropped.** What is lost is the per-round trail of one individual's own in-place mutations, which matters for operator attribution and not for ancestry — hence `crossover` entries are kept by default, and an attribution run over pruned data under-counts and should say so.

#### Why GraphML rather than Newick

Anyone who has done phylogenetics will ask this within about ten seconds, so: **a crossover genealogy is a DAG, not a tree.** Newick is a tree format — every node has exactly one parent — and a crossover child has two. Expressing a two-parent event in Newick means either duplicating a subtree under each parent, which inflates the data and makes every descendant count wrong, or dropping one parent, which is exactly the information somebody doing provenance came for. GraphML carries arbitrary directed graphs with typed attributes on both nodes and edges, which is what a run genuinely is. `to_dot` is offered alongside for the common case of piping one winner's ancestry straight into Graphviz, and `edge_list` is the format most people should actually start from — one row per parentage claim, no graph library needed.

`write_provenance` adds its files **beside** the CLI's, and the two layers deliberately do not overlap:

```mermaid
flowchart TD
    D["results/"]
    D --> CLI["written by 'pepflex run'"]
    D --> PRV["added by write_provenance"]
    CLI --> C["config.resolved.yaml<br/>final_pool.csv<br/>round_logs.csv<br/>summary.json"]
    PRV --> P["provenance.json<br/>provenance.txt<br/>trajectory.csv<br/>operator_attribution.csv<br/>lineage_edges.csv<br/>lineage.graphml"]
    classDef cli fill:#e8eef7,stroke:#33527a,color:#17243a
    classDef prv fill:#dff5e1,stroke:#2e7d32,color:#1b3c22
    class C cli
    class P prv
```

```
write_provenance wrote:
   lineage.graphml  (25372 bytes)
   lineage_edges.csv  (8589 bytes)
   operator_attribution.csv  (195 bytes)
   provenance.json  (1804 bytes)
   provenance.txt  (1018 bytes)
   trajectory.csv  (1293 bytes)
```

Finally, plotting. It needs the `plot` extra — `pip install pepflex[plot]` — and `plot_trajectory` and `plot_operator_attribution` are **headless by construction**: they import `matplotlib.figure.Figure` and never `pyplot`, so there is no global pyplot state to collide with, no backend to configure on a cluster node with no display, and no `plt.show()` to call by accident. They **return a `Figure`** rather than writing a file, so saving it, embedding it in a notebook or restyling it is yours to decide.

## What PepFlex Brings to the Researcher: Empowering Discovery, Not Rebuilding

PepFlex is designed to be an enabling platform for discovery, not a toolkit that forces you to rebuild from scratch. For researchers, it dramatically lowers the barrier to entry for conducting sophisticated in silico evolutionary studies. Instead of engineering complex simulation infrastructures, managing data flow between disparate scripts, and developing every genetic operator or evaluation metric from the ground up, PepFlex provides a robust, pre-built backbone.

**So its modular architecture means you get the best of both worlds**:

First, Ready-to-Use Components: PepFlex comes with essential components — generators, mutation operators for two chemistries, a pool manager, a filter layer and a powerful evaluator framework — already established. This means you can get a basic evolutionary simulation up and running with minimal effort and without writing hundreds of lines of boilerplate code.

Next, Points of Customization: When your research demands unique approaches, PepFlex offers specific, well-defined points where you can inject your own logic. Whether it's a novel scoring function, an innovative mutation rule, a custom bioisostere table or a specialized way to generate new candidates, you only need to build that specific piece, not the entire evolutionary engine.

This approach means you can rapidly prototype and test different hypotheses about molecular design, explore chemical space efficiently, and tailor your search to very specific therapeutic or industrial targets. PepFlex empowers you to focus directly on your scientific questions, dedicating your valuable time to designing insightful experiments and interpreting results, rather than to the tedious work of framework development.

## Installation

This is **version 0.1.0**.

```
pip install pepflex
```

That gives you the core, the peptide module including macrocyclization, the whole of Graph-GA and scaffold hopping, the reaction operators, the filter layer, the configuration layer and the `pepflex` command. RDKit, pandas, numpy and PyYAML are the only hard dependencies.

**PyYAML is a hard dependency rather than an extra, deliberately.** The `pepflex` console script is installed unconditionally, and `pepflex.config` reads YAML — a `pepflex` command that cannot read its own configuration format would be worse than one more dependency. PyYAML is MIT, pure Python with an optional C accelerator, about 200 kB, and already a transitive dependency of most scientific stacks. None of that is true of the extras, which is why they stay optional:

```
pip install pepflex[selfies]    # STONED operators (selfies, Apache-2.0)
pip install pepflex[crem]       # CReM operators (crem, BSD-3) - you supply the fragment DB
pip install pepflex[parquet]    # pyarrow, for PoolManager.save_pool's parquet default
pip install pepflex[plot]       # matplotlib, for the provenance figures
pip install pepflex[all]        # all of the above
pip install pepflex[dev]        # pytest, build, twine
```

`crem` wants a multi-gigabyte database and must never be forced on someone who only wants Graph-GA. `pyarrow` is not a hard dependency because CSV and JSON pool serialization need nothing extra, and because **checkpointing must not depend on an extra** — it writes JSON by default and falls back to JSON with a note in the manifest if parquet is asked for without the engine. `matplotlib` stays out because a scientific library should not drag a plotting stack into every install; `pepflex.core.provenance` imports it lazily and raises an actionable error naming this extra when it is absent. The 3D layer needs **no** extra at all: conformers, shape and pharmacophore similarity and `topology_hop` are built on RDKit alone.

Installing also puts a command on your path:

```
pepflex run study.yaml -o results/    # build and execute a configuration
pepflex validate study.yaml           # check it without running a round
pepflex list-operators                # what you may name in a config
pepflex list-scorers                  # ditto for scoring functions
```

> **One compatibility note that now has teeth.** The operator registry's **string keys are a public interface** from this release on. They were always string-keyed, but until configuration files existed, nothing outside the library depended on the spelling. Now anyone's `study.yaml` names them, so **renaming a registry key is a breaking change** and will be treated as one. `pepflex list-operators` is the discoverable surface; the 28 keys it prints are the contract.

### Migrating from `pepflex_lib`

If you have code written against `pip install pepflex==0.0.4`, it keeps working. `pepflex_lib` remains importable as a shim that re-exports every name the old single-file module exported and emits a `DeprecationWarning` pointing at the new package. Migration is a one-line change:

```python
from pepflex_lib import Peptide, PeptideMutator   # old, still works
from pepflex import Peptide, PeptideMutator       # new
```

Names moved but did not disappear. `PoolRoundProcessor` is an alias of `RoundProcessor`; `PeptidePoolManager` is a thin subclass of `PoolManager` bound to `Peptide`; `peptide.peptide_id` still resolves, now alongside the generic `individual_id`; and `add_peptide` / `get_all_peptides` remain as aliases on the pool manager.

Three behaviours changed deliberately, and all three are improvements you may need to know about: the evaluator **no longer writes CSVs to the current directory** unless you ask it to; the library uses `logging` instead of `print`, so you see nothing until you configure a handler; and operators take an explicit `rng`.

```python
import logging
logging.basicConfig(level=logging.INFO)                 # round-level milestones
logging.getLogger("pepflex").setLevel(logging.DEBUG)    # per-mutation traces
```

## Worked Examples

Every example below was run against this repository, and the output shown is the output it produced.

### Example 1: the peptide pipeline (the project's heritage)

Unchanged in behaviour, updated to the new import path. This is the example that has always been in this README.

```py
import numpy as np

from pepflex import (
    Peptide, PeptidePoolManager, PeptideMutator, PeptideGenerator,
    Evaluator, PoolRoundProcessor,
    add_length_feature, add_dummy_score_feature, filter_by_length_in_df,
    rank_by_dummy_score_and_reconstruct,
)

rng = np.random.default_rng(12345)

# 1. Initialize the peptide generator (yours can replace it; this one is for reference)
peptide_gen = PeptideGenerator(rng=rng)

# 2. Create an initial pool of peptides
initial_smiles_lists = peptide_gen.generate_random_peptides(
    num_peptides=50, min_length=5, max_length=15)
initial_pool_manager = PeptidePoolManager()
for i, smiles_list in enumerate(initial_smiles_lists):
    initial_pool_manager.add_individual(Peptide(smiles_list, peptide_id=f"initial_pep_{i}"))

print(f"Initial pool size: {initial_pool_manager.get_pool_size()}")

# 3. Configure the mutator
mutator = PeptideMutator(rng=rng)
mutator.add_mutation_rule(mutation_type='n_terminal_addition', probability=0.3)
mutator.add_mutation_rule(mutation_type='inter_mutation', probability=0.5)

# 4. Configure the evaluator: a pipeline of DataFrame -> DataFrame steps, then a ranker
evaluator = Evaluator(
    evaluation_pipeline=[
        add_length_feature,
        add_dummy_score_feature,
        lambda df: filter_by_length_in_df(df, min_len=7),
    ],
    ranker_function=lambda df: rank_by_dummy_score_and_reconstruct(df, n_to_keep=20),
)

# 5. Set up the round processor
round_processor = PoolRoundProcessor(rng=rng)
round_processor.set_generation_function(
    lambda num: [Peptide(s, source_generation_params={"type": "replenishment"})
                 for s in peptide_gen.generate_random_peptides(num, 5, 15)])

round_processor.add_pipeline_step('mutation', round_processor._execute_mutation_step,
                                  'Apply Mutations', mutator=mutator,
                                  probability_of_application=0.8)
round_processor.add_pipeline_step('crossover', round_processor._execute_crossover_step,
                                  'Perform Crossover', num_crossovers=10,
                                  crossover_probability_per_pair=0.7)
round_processor.add_pipeline_step('evaluation', round_processor._execute_evaluation_step,
                                  'Evaluate and Rank Peptides', evaluator_instance=evaluator)
round_processor.add_pipeline_step('replenishment', round_processor._execute_replenishment_step,
                                  'Replenish Pool', target_size=50)
round_processor.add_pipeline_step('truncation', round_processor._execute_truncation_step,
                                  'Truncate Pool', max_size=50)

# 6. Run several rounds of evolution
current = initial_pool_manager
for i in range(3):
    current, logs = round_processor.run_round(current, round_name=f"Round_{i+1}")
    print(f"End of Round {i+1}. Current pool size: {current.get_pool_size()}")

# 7. Display the results
print("\nFinal top peptides:")
for peptide in current.get_all_individuals()[:5]:
    print(f"- {peptide.peptide_id[:8]}  1L={peptide.one_letter_sequence}  len={peptide.length}")
```

Real output:

```
Initial pool size: 50
End of Round 1. Current pool size: 50
End of Round 2. Current pool size: 50
End of Round 3. Current pool size: 50

Final top peptides:
- 0c1c6fd3  1L=QKQMKAFCTHL  len=11
- d07fb351  1L=NRQHRWHGHVAN  len=12
- d58cc7c0  1L=KFETYAY  len=7
- a087b5b4  1L=HRPWQWSRS  len=9
- dd557aa4  1L=LWHQHGKCQTP  len=11
```

The pool sizes are stable, but the sequences above are not reproducible from the seed, and it is worth knowing why: `add_dummy_score_feature` is a demonstration placeholder, and when called with no generator it falls back to the *global* `numpy.random` rather than the one you seeded. Pass it one explicitly — `lambda df: add_dummy_score_feature(df, rng=rng)` — or, better, replace it with your real scoring function, which is the point of it. Either way the run becomes as reproducible as the next example.

### Example 2: optimizing small molecules

A pool of `Molecule`s, Graph-GA mutation and crossover, the filter chain inside the `Evaluator`, five rounds. The oracle here is RDKit's QED, which is cheap and deterministic — a stand-in for the docking score or trained model you would actually use.

```py
import numpy as np
import pandas as pd
from rdkit.Chem import QED

from pepflex import Evaluator, RoundProcessor, PoolManager, Molecule, graph_crossover, graph_mutate
from pepflex.molecule import GraphMutator, default_filter_steps

rng = np.random.default_rng(2026)

START = [
    "CC(=O)Nc1ccc(O)cc1",            # paracetamol
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",    # ibuprofen
    "O=C(O)c1ccccc1OC(C)=O",         # aspirin
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",  # caffeine
    "c1ccc(-c2ccccc2)cc1",           # biphenyl
    "CC(=O)Oc1ccccc1C(=O)OC",
]

pool = PoolManager(individual_cls=Molecule)
for smi in START:
    pool.add_individual(Molecule(smi))
print(f"Initial pool size: {pool.get_pool_size()}")


def add_qed(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluator step: a cheap, deterministic stand-in oracle."""
    df = df.copy()
    df["qed"] = [QED.qed(m) if (m := Molecule(s).mol) is not None else 0.0
                 for s in df["smiles"]]
    return df


def rank_by_qed(df: pd.DataFrame, n_to_keep: int = 12):
    if df.empty:
        return [], None
    top = df.sort_values("qed", ascending=False).head(n_to_keep)
    return ([Molecule.from_dict(r.to_dict()) for _, r in top.iterrows()],
            top["qed"].tolist())


# Guard rails first, the oracle last: filters are DataFrame -> DataFrame, so they
# are already valid Evaluator steps.
evaluator = Evaluator(
    evaluation_pipeline=list(default_filter_steps(max_sa_score=4.5)) + [add_qed],
    ranker_function=rank_by_qed,
)

processor = RoundProcessor(rng=rng)
processor.set_generation_function(
    lambda n: [Molecule(START[int(rng.integers(len(START)))],
                        source_generation_params={"type": "replenishment"})
               for _ in range(n)])

mutator = GraphMutator(graph_mutate, rng=rng)


def propose_mutants(individuals, n_offspring=12):
    """Custom step: append mutated children, leaving the parents in the pool.

    The plain mutation step *replaces* each parent with its mutant, which is
    right for a peptide but loses the best molecule found so far. Appending
    instead lets the truncation step act as elitist selection. A hand-written
    step like this one also controls *how many* children are drawn, which is why
    it is kept here; if you only want "keep the parents too", reach for
    ``_execute_elitist_mutation_step`` instead and save yourself the function.
    """
    children = []
    for _ in range(n_offspring):
        parent = individuals[int(rng.integers(len(individuals)))]
        children.extend(mutator(parent, rng))
    return list(individuals) + children


processor.add_pipeline_step('custom', propose_mutants,
                            'Graph-GA mutation', n_offspring=12)
processor.add_pipeline_step('crossover', processor._execute_crossover_step,
                            'Graph-GA crossover', num_crossovers=12,
                            crossover_probability_per_pair=0.8,
                            crossover_function=graph_crossover)
processor.add_pipeline_step('evaluation', processor._execute_evaluation_step,
                            'Filter and score', evaluator_instance=evaluator)
processor.add_pipeline_step('replenishment', processor._execute_replenishment_step,
                            'Replenish', target_size=12)
processor.add_pipeline_step('truncation', processor._execute_truncation_step,
                            'Keep the best', max_size=12)

for i in range(5):
    pool, logs = processor.run_round(pool, round_name=f"Round_{i+1}")
    best = max((QED.qed(m.mol) for m in pool.get_all_individuals() if m.mol), default=0.0)
    print(f"Round {i+1}: pool={pool.get_pool_size():3d}  best QED={best:.3f}")

print("\nBest molecules after 5 rounds:")
scored = sorted(((QED.qed(m.mol), m) for m in pool.get_all_individuals() if m.mol),
                reverse=True, key=lambda t: t[0])
for score, m in scored[:5]:
    print(f"  QED={score:.3f}  {m.smiles}")
    print(f"           scaffold={m.scaffold or '(none)'}  heavy_atoms={m.num_heavy_atoms}")
```

Real output:

```
Initial pool size: 6
Round 1: pool= 12  best QED=0.822
Round 2: pool= 12  best QED=0.848
Round 3: pool= 12  best QED=0.866
Round 4: pool= 12  best QED=0.809
Round 5: pool= 12  best QED=0.896

Best molecules after 5 rounds:
  QED=0.896  CC(C(=O)O)c1ccc(C(C)C2=CC(N)=CCCN=C2)cc1
           scaffold=C1=CCCN=CC(Cc2ccccc2)=C1  heavy_atoms=22
  QED=0.824  OCCCc1ccccc1-c1ccccc1
           scaffold=c1ccc(-c2ccccc2)cc1  heavy_atoms=16
  QED=0.815  OCCCc1ccccc1C1=CC=CCC1
           scaffold=C1=CCCC(c2ccccc2)=C1  heavy_atoms=16
  QED=0.810  O=C(O)c1ccc(CCCS)c(-c2ccccc2)c1
           scaffold=c1ccc(-c2ccccc2)cc1  heavy_atoms=19
  QED=0.782  CC(C(=O)CO)c1ccc(CCC(=O)O)cc1
           scaffold=c1ccccc1  heavy_atoms=17
```

This run is **exactly reproducible from the single seed** — every stochastic choice, in the processor and in the operators, is drawn from that generator.

Two things in that trace are instructive rather than embarrassing. The best score is **not monotone**: it dips in round 4, because the guard rails can reject the current best molecule when it strays outside the property profile or the SA ceiling. And five rounds on a pool of twelve is a demonstration, not an optimization campaign; nothing here is a benchmark result.

### Running the same study from a configuration file

Example 2 is about thirty lines of imperative wiring, and that is a fine library API and a poor *experimental record*. Every study becomes a bespoke script, and a reviewer cannot diff two scripts the way they can diff two configuration files. So the same run is also this:

```
pepflex run examples/small_molecule_qed.yaml -o results/
```

(From a source checkout that has not been installed, `python -m pepflex run ...` is the equivalent entry point — `pepflex/__main__.py` exists for exactly that, and is what the test suite invokes as a subprocess. The transcript below was produced that way.)

```
PepFlex 0.1.0  run 'small-molecule-qed'
  config      : examples/small_molecule_qed.yaml
  seed        : 2026
  population  : 6 molecules
  max rounds  : 5
  output      : results/
  round   1/5   pool=  12  best= 0.862
  round   2/5   pool=  12  best= 0.796
  round   3/5   pool=  12  best= 0.905
  round   4/5   pool=  12  best= 0.926
  round   5/5   pool=  12  best= 0.941
Finished after 5 round(s); final pool 12 molecules, best score 0.9409.
  wrote results/config.resolved.yaml
  wrote results/final_pool.csv
  wrote results/round_logs.csv
  wrote results/summary.json
```

That side-by-side is the whole argument for the layer, and it is not a claim about resemblance: `tests/test_config.py::TestFaithfulness::test_config_driven_run_matches_the_imperative_setup` runs three rounds of mutation, crossover, filtering, QED scoring, replenishment and elitist truncation **twice from the same seed** — once from a configuration file and once from hand-written library calls — and asserts the two final populations are identical, molecule for molecule and in the same order. The configuration layer is a front end onto the same objects, and that test is what licenses saying so. (The shipped example differs from Example 2 in one deliberate way: where the script hand-writes a `custom` step to append twelve children, the configuration uses the built-in elitist mutation step, which is the thing Example 2's own comment recommends. Hence the different trajectory.)

`config.resolved.yaml` is the file that matters afterwards. It is the **normalized** form, with every default made explicit and the provenance of this machine recorded — PepFlex, RDKit and Python versions, the resolved seed, a timestamp — and `RunConfig.from_dict(cfg.to_dict()) == cfg` for every configuration the module accepts. It reproduces the run on its own. The serializer **refuses to omit the provenance block**, because a configuration without it cannot reproduce anything.

Three more subcommands come with it. `pepflex validate` loads and fully validates a configuration, **including building its objects**, without running a round; exit code 0 means the file is usable. `pepflex list-operators` prints the registry grouped by family, marking which operators need an optional extra and whether that extra is importable right now — the registry has always been string-keyed and was never discoverable, and this is how you find out what you may write in a configuration. `pepflex list-scorers` does the same for scoring functions, plugins included.

#### The trust model, stated for users rather than implied

A configuration file is meant to be *shared*: attached to a paper, pasted into an issue, committed next to the results. That only works if reading one is safe, so the trust model is a design property rather than a convention, and it is worth being able to rely on in so many words.

**A configuration names registered keys only.** Operators by their `OPERATOR_REGISTRY` key, scorers by their name in `SCORER_REGISTRY`, filters as the parameters of `default_filter_steps`. **A dotted import path is *rejected*, not merely unsupported** — the obvious alternative, `function: my_package.oracles:dock` resolved with `importlib`, was considered and refused, because if loading a configuration could import an arbitrary module then reading somebody's configuration would execute their code, and the file would silently become a trust boundary:

```
pepflex: configuration error: evaluation.scoring[0].function: 'my_package.oracles:dock'
looks like a dotted import path, and a PepFlex configuration may not name one. Importing a
module named in a shared configuration file would make reading somebody's config execute
their code, so a config names only registered keys. To use your own scoring function, put
it in a module that calls pepflex.config.register_scorer(), and name that module on the
command line: pepflex run CONFIG --plugin my_module.py. Registered scoring functions:
['clogp', 'constant', 'hba', 'hbd', 'molecular_weight', 'num_fragments', 'num_heavy_atoms',
 'qed', 'rotatable_bonds', 'sa_score', 'tpsa'].
```

**`yaml.safe_load` is used**, precisely so that `!!python/object` tags cannot instantiate anything. And **the `--plugin` route is the single import a run performs, and it is named on the command line rather than inside the data** — by the person running it, who can read it first:

```
pepflex run study.yaml --plugin my_oracle.py
```

Which adds up to the sentence that is the point of all of it: **`pepflex validate` on a configuration from a stranger executes nothing in it.** The cost of that property is one extra command-line flag.

#### What a configuration cannot express

Reach for the library API rather than filing a bug when you want any of these, because they are out of scope by design rather than missing:

* **Peptide runs.** The configuration layer builds `Molecule` populations. Peptides are a library-API affair.
* **Per-round-varying parameters.** A configuration describes *one* round pipeline that every round executes. A schedule — mutation probability decaying over generations, a quota that tightens late — is a loop in Python.
* **Bespoke pipeline steps.** The hand-written `custom` step in Example 2 has no configuration equivalent, and neither does any other arbitrary callable. A configuration contains no Python, which is exactly the property the section above is about.
* **The diversity quota.** A truncation step in a configuration accepts `max_size` and `elite_size` only — `diversity_quota` and `diversity_key` are not among its keys, and naming one is an error: `round.steps[4]: unknown key 'diversity_quota'. Valid keys: ['elite_size', 'max_size', 'name', 'type']`. This is worth flagging because the benchmark's own tuned variant in the validation section turns the quota on, so it is a natural thing to reach for; for now it is a library-API parameter.
* **Caching and parallelism.** `ScoreCache`, `scoring_step` and `n_jobs` are library-level choices, not configuration keys.

A full annotated schema reference is in `DOCUMENTATION.md`.

### Example 3: a scaffold-constrained run

Hit optimization at constant scaffold, contrasted with the first- and third-degree hops that deliberately change the core.

```py
import numpy as np

from pepflex import Molecule
from pepflex.molecule import decorate_scaffold, heterocycle_swap, peptidomimetic_swap

rng = np.random.default_rng(7)

hit = Molecule("O=C(Nc1ccccc1)c1ccncc1")
print(f"hit      : {hit.smiles}")
print(f"scaffold : {hit.scaffold}\n")


def collect(operator, n_attempts):
    """Runs an operator repeatedly and returns the distinct products."""
    products = set()
    for _ in range(n_attempts):
        products.update(operator(hit.smiles, rng, n_products=1))
    return sorted(products)


print("decorate_scaffold -- the core is frozen, only the periphery moves:")
for smi in collect(decorate_scaffold, 40)[:6]:
    child = Molecule(smi)
    print(f"  {smi:42s} scaffold preserved: {child.scaffold == hit.scaffold}")

print("\nheterocycle_swap (first degree) -- the core itself changes:")
for smi in collect(heterocycle_swap, 20):
    print(f"  {smi:42s} scaffold: {Molecule(smi).scaffold}")

print("\npeptidomimetic_swap (third degree) -- amide to a bioisostere:")
for smi in collect(peptidomimetic_swap, 30):
    print(f"  {smi}")
```

Real output:

```
hit      : O=C(Nc1ccccc1)c1ccncc1
scaffold : O=C(Nc1ccccc1)c1ccncc1

decorate_scaffold -- the core is frozen, only the periphery moves:
  COc1ccc(NC(=O)c2ccncc2)cc1                 scaffold preserved: True
  COc1cccc(NC(=O)c2ccncc2)c1                 scaffold preserved: True
  COc1ccccc1NC(=O)c1ccncc1                   scaffold preserved: True
  Cc1ccc(NC(=O)c2ccncc2)cc1                  scaffold preserved: True
  Cc1cccc(NC(=O)c2ccncc2)c1                  scaffold preserved: True
  Cc1ccccc1NC(=O)c1ccncc1                    scaffold preserved: True

heterocycle_swap (first degree) -- the core itself changes:
  O=C(Nc1ccccc1)c1ccccc1                     scaffold: O=C(Nc1ccccc1)c1ccccc1
  O=C(Nc1ccccc1)c1ccncn1                     scaffold: O=C(Nc1ccccc1)c1ccncn1
  O=C(Nc1ccccc1)c1ccnnc1                     scaffold: O=C(Nc1ccccc1)c1ccnnc1
  O=C(Nc1ccccn1)c1ccncc1                     scaffold: O=C(Nc1ccccn1)c1ccncc1
  O=C(Nc1cccnc1)c1ccncc1                     scaffold: O=C(Nc1cccnc1)c1ccncc1
  O=C(Nc1ccncc1)c1ccncc1                     scaffold: O=C(Nc1ccncc1)c1ccncc1
  O=C(Nc1ccsc1)c1ccncc1                      scaffold: O=C(Nc1ccsc1)c1ccncc1

peptidomimetic_swap (third degree) -- amide to a bioisostere:
  C(=Cc1ccncc1)c1ccccc1
  CN(C(=O)c1ccncc1)c1ccccc1
  O=C(Nc1ccncc1)c1ccccc1
  O=C(Oc1ccccc1)c1ccncc1
  O=S(=O)(Nc1ccccc1)c1ccncc1
  c1ccc(-n2cc(-c3ccncc3)nn2)cc1
```

Read the three blocks together and the taxonomy becomes concrete. Decoration leaves the scaffold column identical throughout. The first-degree swaps change exactly one ring — pyridine to pyrimidine, to pyridazine, to benzene; aniline to aminopyridine or to aminothiophene. The third-degree swaps replace the amide itself, giving in turn the olefin, the N-methyl amide, the retro-amide, the ester, the sulfonamide and the 1,4-disubstituted triazole.

### Example 4: crossing the peptide / small-molecule bridge

```py
import numpy as np
from rdkit import Chem

from pepflex import Molecule, assemble_peptide
from pepflex.molecule import peptidomimetic_swap

rng = np.random.default_rng(11)

tripeptide = assemble_peptide("Ala-Gly-Phe", input_type=1)
smiles = Chem.MolToSmiles(tripeptide)
print(f"assembled tripeptide : {smiles}")

parent = Molecule(smiles)
print(f"as a Molecule        : {parent.num_heavy_atoms} heavy atoms, "
      f"scaffold {parent.scaffold or '(none)'}")

print("\npeptidomimetics of the same sequence:")
products = set()
for _ in range(40):
    products.update(peptidomimetic_swap(parent.smiles, rng, n_products=1))
for smi in sorted(products)[:6]:
    print(f"  {smi}")
```

Real output:

```
assembled tripeptide : C[C@H](N)C(=O)NCC(=O)N[C@@H](Cc1ccccc1)C(=O)O
as a Molecule        : 21 heavy atoms, scaffold c1ccccc1

peptidomimetics of the same sequence:
  C[C@H](N)C(=O)N(C)CC(=O)N[C@@H](Cc1ccccc1)C(=O)O
  C[C@H](N)C(=O)NCC(=O)N(C)[C@@H](Cc1ccccc1)C(=O)O
  C[C@H](N)C(=O)NCC(=O)O[C@@H](Cc1ccccc1)C(=O)O
  C[C@H](N)C(=O)NCC=C[C@@H](Cc1ccccc1)C(=O)O
  C[C@H](N)C(=O)NCNC(=O)[C@@H](Cc1ccccc1)C(=O)O
  C[C@H](N)C(=O)NCS(=O)(=O)N[C@@H](Cc1ccccc1)C(=O)O
```

Ala-Gly-Phe is built by the peptide module, handed to a small-molecule operator as a plain SMILES, and comes back as six peptidomimetics — the ester and olefin isosteres at the first amide, the N-methylated and retro variants, the sulfonamide — with stereochemistry preserved throughout. Both halves of that round trip are PepFlex, and the products are ordinary `Molecule`s that the graph and scaffold operators can go on evolving.

## Validation, and What Is and Is Not Proven

The headline item in this section used to be a missing one. It is not missing any more, which is why the section is retitled — but what has arrived needs reading carefully, because it establishes something narrower than "PepFlex is a good optimizer".

**What exists.** A unit test suite covering the core protocol, the peptide operators, every molecule operator family, the filters, serialization, the round pipeline, the configuration layer and the import surface. Each operator is tested for producing valid SMILES, for being deterministic at a fixed `rng`, and — this is the correction to what this section used to claim — for **productivity**: the tests assert `successes > 0`, not that a failure rate falls inside a band. The "30–60% failure rate" this README once announced as a fact was simply wrong as a general claim. Measured per-operator success spans **0.48 to 1.00**, and the residual zeros, read molecule by molecule, are not chemistry failures but **structural impossibilities**: `bond_order_change` correctly returns nothing on benzene, because all its rules are written with an explicit single, double or triple bond symbol, which in SMARTS cannot match an aromatic bond — a benzene has no bond whose order is changeable, and the operator is right to decline. Likewise `atom_deletion` returns nothing on biphenyl and `crossover_nonring` sits at 0.48 because benzene has no acyclic bond to cut. Failure remains an ordinary outcome; the numbers attached to it were not.

**What now also exists: an end-to-end goal-directed benchmark.** PepFlex reimplements Graph-GA, a method with published numbers, and that is **not** evidence the reimplementation is correct. A subtly broken operator still produces valid molecules and plausible-looking runs — the exact failure mode this project has hit repeatedly, including a ring cut that duplicated atoms, a mutation operator set in which four of twelve rules were dead code, and the peptide assembler documented above that silently branched. Unit tests ask "does this operator emit a valid molecule". Only an end-to-end optimisation asks **"do the operators work as a system"**, and that is precisely and only what these runs establish.

The oracles are **GuacaMol's own implementation, unmodified**, obtained by calling its `goal_directed_benchmark_suite("v2")` and looking each task up by its published name. Nothing is reimplemented or reparameterised. Two facts about using it offline are worth recording because they are not obvious: the **goal-directed** scoring functions need **no ChEMBL dataset and no trained model** — they are RDKit descriptor and fingerprint arithmetic, and only the *distribution-learning* half of GuacaMol needs the training set and the FCD network — and every released `guacamol` nevertheless fails to import on a current stack, because `guacamol/utils/chemistry.py` opens with `from scipy import histogram`, an alias **removed in SciPy 1.3 back in 2019**. `benchmarks/_compat.py` restores that one alias, rebinding `scipy.histogram` to `numpy.histogram`, which is exactly what SciPy's alias was. It patches no GuacaMol source file, and `histogram` is reached only by distribution-learning helpers that no oracle here calls, so **the shim cannot influence a score; it only lets the module import.**

Four tasks, one per family, were run at the **full PMO convention budget of 10,000 oracle calls**, population 100, seed 20261226:

| Task | Family | top-1 | top-10 | top-100 | **mean** | rounds |
|---|---|---|---|---|---|---|
| Celecoxib rediscovery | rediscovery | 0.6477 | 0.6341 | 0.6106 | **0.6308** | 265 |
| Aripiprazole similarity | similarity | 0.9544 | 0.8752 | 0.8050 | **0.8782** | 117 |
| C11H24 | isomer | 1.0000 | 1.0000 | 0.9927 | **0.9976** | 565 |
| Osimertinib MPO | mpo | 0.9025 | 0.8974 | 0.8882 | **0.8961** | 105 |

Every run consumed its budget exactly, `calls == distinct_molecules == 10000`. The budget counts **distinct molecules scored**, which is PMO's and `mol_ga`'s convention, and it is counted *at the oracle* rather than at the call site — `BudgetedOracle` increments only where it is about to invoke the wrapped function, so `calls` is the number of real invocations and PepFlex's own `ScoreCache` cannot flatter the accounting. The test suite runs the same seed with the cache on and off and asserts identical consumption, identical scores and identical best molecules.

The celecoxib result is worth reading structurally rather than as a number: the GA recovered the *p*-tolyl, the trifluoromethyl and the benzenesulfonamide — all three of celecoxib's substituents — and got the core wrong, building a pyridine where the target has an N-aryl pyrazole. That is a search that works and a connectivity it could not reach, not a broken operator.

**And now the caveats, which do not go away and must travel with every one of those numbers.**

* **Single seed.** Each figure above is one run. GA variance across seeds on these tasks is not small, and the published figures this method is known for are means over several seeds. The machine-readable records in `benchmarks/results/` each carry `"seeds": 1` and `"comparable_to_published_table": false` in machine-readable form, exactly so that a caveat written only in prose cannot be dropped when a number is quoted elsewhere.
* **Four tasks of twenty.** The complete v2 suite has twenty, and running it at this budget is roughly 1.5–3.5 core-hours for a single seed. Four tasks chosen one per family show the families work; they are not a suite result.
* **The starting population is not ChEMBL**, and this is the largest caveat. The published Graph-GA results are seeded from a ChEMBL sample, which this workspace cannot download. The pool here is `rdkit/Data/NCI/first_5K.smi` — the first 5,000 NCI Open Database entries shipped with RDKit under its BSD-3 licence — cleaned down to **4,422 distinct structures**. The NCI Open set is an older, broader screening collection, richer in nitroaromatics, quinones and polyhalogenated aromatics, with a smaller median entry at 15 heavy atoms. On **rediscovery** and **similarity** tasks, where the target *is* a marketed drug and the job is to walk to it, that is a real handicap of unknown size in the **unfavourable** direction — which is to say it handicaps exactly the two families that scored lowest. On isomer tasks it is near-neutral.

**No published Graph-GA figure is quoted here on purpose.** Comparing the table above against remembered numbers would be the natural next sentence, and it is one this documentation will not write: the paper could not be reached from this environment to verify such figures, and baking a remembered number into documentation is how a wrong comparison becomes permanent. If you want the comparison, fetch the paper and make it yourself, with the three caveats above in hand.

One further honesty note, because it is the failure this benchmark exists to prevent. Celecoxib's 0.818 cache-hit rate indicated diversity loss — the GA was regenerating the same structures — and re-running with `diversity_quota=2` and **nothing else changed** gave top-1 0.7108 and mean 0.6669, better than the 0.6477 and 0.6308 reported above, while *lowering* AUC-10 from 0.5647 to 0.5375: the quota buys a better endpoint by exploring longer before committing. **Both numbers are in the repository and the untuned one is the headline**, because tuning until the number looks good and then presenting only that is precisely what a benchmark is supposed to stop.

So: treat the molecule module as a well-tested implementation of published operators which has now been shown to **work as a system** on four goal-directed tasks, from a single seed and a non-ChEMBL starting pool. That is more than this section could say yesterday and less than a validated optimizer.

## Licensing

PepFlex is **MIT**. The dependencies are compatible: RDKit is BSD-3, `crem` is BSD-3, and `selfies` is Apache-2.0 (whose NOTICE requirement is met by the attribution in `selfies_ops` and here). No code from any of them is vendored into this project; they are used as dependencies, the optional ones genuinely optional.

One decision deserves to be stated outright rather than buried. **The Graph-GA implementation in `graph_ops` is a clean-room reimplementation written from Jensen's published method, not a port of any existing source tree.** The historical `jensengroup` GB-GA repositories and their forks carry no clear license file, and an MIT project cannot responsibly absorb code of unknown status. The paper describes the reaction SMARTS, so the method was reimplemented from the paper and the paper is cited. The package layout of `mol_ga` (MIT) was consulted as a reference for *structure* only; no code from it is reproduced here. This was a deliberate choice with a real cost in effort, and it is the reason you can use this module without a licensing question hanging over it.

## References

The methods this project implements are other people's. Where an operator family, a selection scheme or a benchmark is named above, this is what it is named after. Full per-operator references, including the sources of individual bioisostere rules, remain in the module docstrings; this list is the curated set the README itself leans on.

A note on identifiers: a DOI is given wherever the project's own source records one or it could be verified from this environment. A handful of entries below carry full bibliographic details and no DOI, because the identifier could not be checked from here and an unverified DOI is worse than none.

**The operator families**

- **Jensen, J. H.** *A graph-based genetic algorithm and generative model/Monte Carlo tree search for the exploration of chemical space.* **Chem. Sci.** 2019, 10, 3567. DOI [10.1039/C8SC05372C](https://doi.org/10.1039/C8SC05372C) — the Graph-GA method reimplemented in `graph_ops`.
- **Nigam, A.; Pollice, R.; Krenn, M.; dos Passos Gomes, G.; Aspuru-Guzik, A.** *Beyond generative models: STONED algorithm for molecules using SELFIES.* **Chem. Sci.** 2021, 12, 7079. DOI [10.1039/D1SC00231G](https://doi.org/10.1039/D1SC00231G) — the mutation and interpolation strategy in `selfies_ops`.
- **Krenn, M.; Häse, F.; Nigam, A.; Friederich, P.; Aspuru-Guzik, A.** *Self-referencing embedded strings (SELFIES): a 100% robust molecular string representation.* **Mach. Learn.: Sci. Technol.** 2020, 1, 045024. DOI [10.1088/2632-2153/aba947](https://doi.org/10.1088/2632-2153/aba947) — the representation that makes those mutations valid by construction.
- **Polishchuk, P.** *CReM: chemically reasonable mutations framework for structure generation.* **J. Cheminform.** 2020, 12, 28. DOI [10.1186/s13321-020-00431-w](https://doi.org/10.1186/s13321-020-00431-w) — the fragment/context approach in `crem_ops`.
- **Sun, H.; Tawa, G.; Wallqvist, A.** *Classification of scaffold-hopping approaches.* **Drug Discov. Today** 2012, 17, 44–57 — the four-degree taxonomy `scaffold_ops` and `shape_ops` are organised around.
- **Schneider, G.; Neidhart, W.; Giller, T.; Schmid, G.** *"Scaffold-hopping" by topological pharmacophore search.* **Angew. Chem. Int. Ed.** 1999, 38, 2894 — the term itself, and the 3D-pharmacophore basis of the fourth degree that `topology_hop` now measures.
- **Patani, G. A.; LaVoie, E. J.** *Bioisosterism: a rational approach in drug design.* **Chem. Rev.** 1996, 96, 3147, and **Meanwell, N. A.** **J. Med. Chem.** 2011, 54, 2529 — sources of the classical ring and amide replacements in the shipped tables.
- **Subbaiah, M. A. M.; Meanwell, N. A.** *Bioisosteres of the phenyl ring.* **J. Med. Chem.** 2021, 64, 14046 — basis of the 2D ring-system surrogate table.
- **Vagner, J.; Qu, H.; Hruby, V. J.** *Peptidomimetics, a synthetic tool of drug discovery.* **Curr. Opin. Chem. Biol.** 2008, 12, 292 — the amide bioisostere set behind `peptidomimetic_swap`.

**Synthesis-aware generation (`reaction_ops`)**

- **Vinkers, H. M. et al.** *SYNOPSIS: SYNthesize and OPtimize System in Silico.* **J. Med. Chem.** 2003, 46, 2765–2773 — evolutionary design restricted to products of forward reactions from available starting materials; the direct ancestor of this family.
- **Hartenfeller, M. et al.** *A collection of robust organic synthesis reactions for in silico molecule design.* **J. Chem. Inf. Model.** 2011, 51, 3093–3098 — the reference argument that in-silico design should be restricted to a small set of *robust*, high-yielding reactions. The fourteen templates were written here from the named chemistry and validated substrate by substrate; no template file is vendored.
- **Roughley, S. D.; Jordan, A. M.** *The medicinal chemist's toolbox: an analysis of reactions used in the pursuit of drug candidates.* **J. Med. Chem.** 2011, 54, 3451–3479 — the measurement of which reactions actually dominate med-chem output, with amide formation and Suzuki coupling at the top, which is how the templates were chosen.
- **Brown, D. G.; Boström, J.** *Analysis of past and present synthetic methodologies on medicinal chemistry.* **J. Med. Chem.** 2016, 59, 4443–4458 — the same analysis a decade later, with the same conclusion.
- **Gao, W.; Coley, C. W.** *The synthesizability of molecules proposed by generative models.* **J. Chem. Inf. Model.** 2020, 60, 5714–5723 — the statement of the problem this family addresses, and the warning that heuristic scores are a weak proxy for it.
- **Ertl, P.; Schuffenhauer, A.** *Estimation of synthetic accessibility score of drug-like molecules based on molecular complexity and fragment contributions.* **J. Cheminform.** 2009, 1, 8. DOI [10.1186/1758-2946-1-8](https://doi.org/10.1186/1758-2946-1-8) — the SA score used by the filters and as the (acknowledged weak) referee of the measurement above, via RDKit's `Contrib` implementation.

**The 3D layer (`conformers`, `shape_ops`, `docking`)**

- **Riniker, S.; Landrum, G. A.** *Better informed distance geometry.* **J. Chem. Inf. Model.** 2015, 55, 2562–2574. DOI [10.1021/acs.jcim.5b00654](https://doi.org/10.1021/acs.jcim.5b00654) — ETKDG.
- **Wang, S.; Witek, J.; Landrum, G. A.; Riniker, S.** *Improving conformer generation for small rings and macrocycles.* **J. Chem. Inf. Model.** 2020, 60, 2044–2058. DOI [10.1021/acs.jcim.0c00025](https://doi.org/10.1021/acs.jcim.0c00025) — ETKDGv3, the variant used here.
- **Halgren, T. A.** *Merck molecular force field. I.* **J. Comput. Chem.** 1996, 17, 490, and *MMFF VI. MMFF94s option for energy minimization studies.* **J. Comput. Chem.** 1999, 20, 720 — the force field and the `MMFF94s` variant, which is the right default for shape work. **Rappé, A. K. et al.** *UFF.* **J. Am. Chem. Soc.** 1992, 114, 10024 — the documented fallback.
- **Tosco, P.; Balle, T.; Shiri, F.** *Open3DALIGN: an open-source software aimed at unsupervised ligand alignment.* **J. Comput. Aided Mol. Des.** 2011, 25, 777–783. DOI [10.1007/s10822-011-9462-9](https://doi.org/10.1007/s10822-011-9462-9) — the O3A algorithm used for every alignment.
- **Grant, J. A.; Gallardo, M. A.; Pickup, B. T.** *A fast method of molecular shape comparison.* **J. Comput. Chem.** 1996, 17, 1653 — the Gaussian shape-overlap formulation that shape Tanimoto approximates. **Rush, T. S. et al.** **J. Med. Chem.** 2005, 48, 1489 — shape-based scaffold hopping as a method.
- **Stepan, A. F. et al.** *Application of the bicyclo[1.1.1]pentane motif as a nonclassical phenyl ring bioisostere.* **J. Med. Chem.** 2012, 55, 3414–3424 — the reference hop the 3D thresholds are calibrated against.
- **Rogers, D.; Hahn, M.** *Extended-connectivity fingerprints.* **J. Chem. Inf. Model.** 2010, 50, 742. DOI [10.1021/ci100050t](https://doi.org/10.1021/ci100050t) — the ECFP4 behind the 2D dissimilarity guard. **Maggiora, G. et al.** **J. Med. Chem.** 2014, 57, 3186 — the basis for reading an ECFP4 Tanimoto below roughly 0.4 as "not a close analogue".
- **Trott, O.; Olson, A. J.** *AutoDock Vina.* **J. Comput. Chem.** 2010, 31, 455–461. DOI [10.1002/jcc.21334](https://doi.org/10.1002/jcc.21334) — the output format the default parser targets; see also **Eberhardt, J. et al.** **J. Chem. Inf. Model.** 2021, 61, 3891 (Vina 1.2, whose header differs) and **Koes, D. R. et al.** **J. Chem. Inf. Model.** 2013, 53, 1893 (smina).
- **Tran-Nguyen, V.-K. et al.** *A practical guide to machine-learning scoring for structure-based virtual screening.* **Nat. Protoc.** 2023, 18, 3460–3511 — why the polarity of a score must be declared rather than assumed.

**Selection, diversity and multi-objective ranking**

- **Deb, K.; Pratap, A.; Agarwal, S.; Meyarivan, T.** *A fast and elitist multiobjective genetic algorithm: NSGA-II.* **IEEE Trans. Evol. Comput.** 2002, 6, 182–197. DOI [10.1109/4235.996017](https://doi.org/10.1109/4235.996017) — the non-dominated sort and the crowding distance.
- **Zitzler, E.; Thiele, L.** **IEEE Trans. Evol. Comput.** 1999, 3, 257. DOI [10.1109/4235.797969](https://doi.org/10.1109/4235.797969), and **Fonseca, C. M.; Paquete, L.; López-Ibáñez, M.** *An improved dimension-sweep algorithm for the hypervolume indicator.* **IEEE CEC** 2006, 1157. DOI [10.1109/CEC.2006.1688440](https://doi.org/10.1109/CEC.2006.1688440) — the hypervolume indicator, exact here to three objectives.
- **Goldberg, D. E.; Richardson, J.** *Genetic algorithms with sharing for multimodal function optimization.* **Proc. 2nd Int. Conf. on Genetic Algorithms** 1987, 41–49 — fitness sharing, which `shared_fitness` implements and which is deliberately not enabled by default. See also **Mahfoud, S. W.** *Niching Methods for Genetic Algorithms*, PhD thesis, University of Illinois at Urbana-Champaign, 1995.
- **Bemis, G. W.; Murcko, M. A.** *The properties of known drugs. 1. Molecular frameworks.* **J. Med. Chem.** 1996, 39, 2887. DOI [10.1021/jm9602928](https://doi.org/10.1021/jm9602928) — the scaffold definition used for `Molecule.scaffold`, for scaffold protection, for `decorate_scaffold` and for the diversity quota's default grouping.
- **Nicolaou, C. A.; Brown, N.** *Multi-objective optimization methods in drug design.* **Drug Discov. Today Technol.** 2013, 10, e427. DOI [10.1016/j.ddtec.2013.02.001](https://doi.org/10.1016/j.ddtec.2013.02.001) — why the trade-off surface is worth keeping.

**Provenance**

- **Brandes, U.; Eiglsperger, M.; Herman, I.; Himsolt, M.; Marshall, M. S.** *GraphML Progress Report: Structural Layer Proposal.* **Graph Drawing 2001**, LNCS 2265, 501–512. DOI [10.1007/3-540-45848-4_59](https://doi.org/10.1007/3-540-45848-4_59) — the export format chosen because a crossover genealogy is a DAG and not a tree.

**Macrocyclization**

- **White, C. J.; Yudin, A. K.** *Contemporary strategies for peptide macrocyclization.* **Nat. Chem.** 2011, 3, 509–524. DOI [10.1038/nchem.1062](https://doi.org/10.1038/nchem.1062) — the survey the mode taxonomy follows.
- **Davies, J. S.** *The cyclization of peptides and depsipeptides.* **J. Pept. Sci.** 2003, 9, 471–501. DOI [10.1002/psc.491](https://doi.org/10.1002/psc.491) — the ring-size/difficulty analysis behind the default minimum residue count.
- **Góngora-Benítez, M.; Tulla-Puche, J.; Albericio, F.** *Multifaceted roles of disulfide bonds.* **Chem. Rev.** 2014, 114, 901–926. DOI [10.1021/cr400031z](https://doi.org/10.1021/cr400031z) — the disulfide-connectivity problem that makes explicit pairing mandatory.
- **Felix, A. M. et al.** **Int. J. Pept. Protein Res.** 1988, 32, 441. DOI [10.1111/j.1399-3011.1988.tb01375.x](https://doi.org/10.1111/j.1399-3011.1988.tb01375.x), and **Taylor, J. W.** **Biopolymers** 2002, 66, 49. DOI [10.1002/bip.10203](https://doi.org/10.1002/bip.10203) — the i,i+4 side-chain lactam bridge this module reproduces.
- **Schafmeister, C. E.; Po, J.; Verdine, G. L.** *An all-hydrocarbon cross-linking system.* **J. Am. Chem. Soc.** 2000, 122, 5891. DOI [10.1021/ja000563a](https://doi.org/10.1021/ja000563a) — the hydrocarbon staple this module declines to implement, and why.
- **Nielsen, D. S. et al.** *Orally absorbed cyclic peptides.* **Chem. Rev.** 2017, 117, 8094. DOI [10.1021/acs.chemrev.6b00838](https://doi.org/10.1021/acs.chemrev.6b00838), **Driggers, E. M. et al.** **Nat. Rev. Drug Discov.** 2008, 7, 608. DOI [10.1038/nrd2590](https://doi.org/10.1038/nrd2590), and **Hill, T. A. et al.** **Angew. Chem. Int. Ed.** 2014, 53, 13020. DOI [10.1002/anie.201401058](https://doi.org/10.1002/anie.201401058) — why the ring is worth forming at all.

**Filters, benchmarks and the substrate**

- **Baell, J. B.; Holloway, G. A.** *New substructure filters for removal of pan assay interference compounds (PAINS).* **J. Med. Chem.** 2010, 53, 2719 — the default structural-alert catalog.
- **Brenk, R. et al.** *Lessons learnt from assembling screening libraries for drug discovery for neglected diseases.* **ChemMedChem** 2008, 3, 435 — the BRENK catalog, available but off by default.
- **Bickerton, G. R. et al.** *Quantifying the chemical beauty of drugs.* **Nat. Chem.** 2012, 4, 90. DOI [10.1038/nchem.1243](https://doi.org/10.1038/nchem.1243) — the QED used as the stand-in oracle throughout the examples.
- **Brown, N.; Fiscato, M.; Segler, M. H. S.; Vaucher, A. C.** *GuacaMol: Benchmarking Models for De Novo Molecular Design.* **J. Chem. Inf. Model.** 2019, 59, 1096–1108. DOI [10.1021/acs.jcim.8b00839](https://doi.org/10.1021/acs.jcim.8b00839) — MIT licensed; the oracles in `benchmarks/` are its own implementation, unmodified.
- **Gao, W.; Fu, T.; Sun, J.; Coley, C. W.** *Sample Efficiency Matters: A Benchmark for Practical Molecular Optimization.* **NeurIPS** 2022 — the 10,000-call budget, the unique-molecule accounting and the AUC top-10 metric, and the benchmark that established how strong a baseline Graph-GA is.
- **Tripp, A.; Hernández-Lobato, J. M.** *Genetic algorithms are strong baselines for molecule generation.* arXiv:[2310.09267](https://arxiv.org/abs/2310.09267) — `mol_ga`, source of the InChIKey oracle-cache idea, the joblib parallel-offspring pattern, and a structural reference.
- **National Cancer Institute Open Database**, as redistributed in RDKit's `Data/NCI` directory (BSD-3) — the benchmark starting pool, and the subject of the largest caveat in the validation section.
- **RDKit: Open-source cheminformatics.** <https://www.rdkit.org> — the chemistry substrate for all of the above.

`DOCUMENTATION.md` is the reference guide to the API itself.
