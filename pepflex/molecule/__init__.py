# -*- coding: utf-8 -*-

"""
The small-molecule chemistry module.

Where :mod:`pepflex.peptide` evolves a *list* of amino acids, this module
evolves a *graph*: a :class:`~pepflex.molecule.molecule.Molecule` carries a
canonical SMILES string as its state, parses an RDKit ``Mol`` lazily, and is
deduplicated by InChIKey. Everything else here is an operator over that state
or a guard rail applied to its products.

The four operator families
--------------------------

====================  ==================================================  ==========
Family                What it does                                        Dependency
====================  ==================================================  ==========
``graph_ops``         Graph-GA: SMARTS surgery on the molecular graph --   none
                      ring and non-ring crossover, atom insertion and
                      deletion, atom substitution, bond-order change,
                      ring opening and closing, fragment grafting and
                      pruning. The de facto standard operator set and a
                      strong baseline; expect a 30-60% sanitization
                      failure rate, which is normal and not an error.
``scaffold_ops``      Scaffold hopping, mapped one-to-one onto the four    none
                      degrees of Sun et al.: heterocycle swap (1st),
                      ring opening and closure (2nd), peptidomimetic
                      amide-bioisostere swap (3rd -- the bridge to the
                      peptide module), a declared 2D surrogate for
                      topology hopping (4th), plus
                      ``decorate_scaffold``, which freezes the
                      Bemis-Murcko core and mutates only substituents.
``selfies_ops``       STONED: point mutation and interpolation over the    ``selfies``
                      SELFIES string. Products are valid *by
                      construction*, so there is no failure rate at all
                      -- but validity is not chemical reasonableness,
                      so pair these with :mod:`~pepflex.molecule.filters`.
``crem_ops``          CReM: fragment replacement from a database of        ``crem``
                      fragment/context pairs mined from ChEMBL, so every
                      substitution has literature precedent. The
                      synthesizability route, with native scaffold
                      protection. Needs a multi-gigabyte fragment
                      database, passed explicitly as ``db_name``.
====================  ==================================================  ==========

:mod:`~pepflex.molecule.filters` is the counterweight to all four: validity,
single-fragment, heavy-atom and property bounds, synthetic accessibility and
PAINS alerts, as both cheap predicates and ``DataFrame -> DataFrame`` steps
that drop straight into an :class:`~pepflex.core.evaluator.Evaluator` pipeline.

Optional dependencies
---------------------

``selfies`` and ``crem`` are extras (``pip install pepflex[selfies,crem]``, or
``pepflex[all]``), never hard requirements: ``crem`` needs a multi-gigabyte
database and neither is wanted by someone who only runs Graph-GA. Both modules
import their dependency *lazily, inside the operators*, so **importing this
package succeeds with neither installed**; the operators are importable objects
that raise an ``ImportError`` naming the right extra only when called. This
contract is enforced by ``tests/test_integration.py``, which blocks both
imports and re-imports the package.

Two names collide between modules and are resolved here:

* ``scaffold_atom_indices`` exists in both ``scaffold_ops`` (``mol -> Set[int]``)
  and ``crem_ops`` (``(molecule, strict=False) -> Tuple[int, ...]``). The
  ``scaffold_ops`` version is the one re-exported; reach the CReM variant, which
  returns the tuple CReM wants for ``protected_ids``, as
  ``crem_ops.scaffold_atom_indices``.
* ``DEFAULT_MIN_HEAVY_ATOMS`` and ``DEFAULT_MAX_HEAVY_ATOMS`` are declared by
  ``graph_ops``, ``scaffold_ops`` and ``filters`` with the same values (8 and
  40); the ``filters`` definitions are re-exported as the single source of
  truth, and the test suite asserts the three stay in agreement.

References:
    Jensen, J. H. A graph-based genetic algorithm and generative model/Monte
    Carlo tree search for the exploration of chemical space. *Chem. Sci.* 2019,
    10, 3567. DOI: 10.1039/C8SC05372C

    Nigam, A. et al. Beyond generative models: STONED algorithm for molecules
    using SELFIES. *Chem. Sci.* 2021, 12, 7079. DOI: 10.1039/D1SC00231G

    Polishchuk, P. CReM: chemically reasonable mutations framework for
    structure generation. *J. Cheminform.* 2020, 12, 28.
    DOI: 10.1186/s13321-020-00431-w

    Sun, H. et al. Classification of scaffold-hopping approaches.
    *Drug Discov. Today* 2012, 17, 44-57.
"""

from typing import Tuple

from . import (conformers, crem_ops, docking, filters, graph_ops, objectives,
               reaction_ops, scaffold_ops, selfies_ops, shape_ops)
from .crem_ops import (CREM_INSTALL_HINT, CremGrowMutator, CremLinkCrossover,
                       CremMakeCycleMutator, CremMutator,
                       crem_available, crem_grow, crem_link, crem_make_cycle, crem_mutate,
                       decoration_atom_indices, require_crem)
from .filters import (DEFAULT_MAX_HEAVY_ATOMS, DEFAULT_MAX_SA_SCORE, DEFAULT_MIN_HEAVY_ATOMS,
                      DEFAULT_PROFILE, FRAGMENT_PROFILE, LEAD_LIKE_PROFILE, FilterPipeline,
                      PropertyProfile, UNSTABLE_GROUP_NAMES, UNSTABLE_GROUP_RULES,
                      UNSTABLE_GROUP_RULES_BY_NAME, UniquenessFilter, UnstableGroupRule,
                      compute_properties,
                      default_filter_pipeline, default_filter_steps, heavy_atom_step,
                      in_heavy_atom_range, inchikey_of, is_chemically_plausible,
                      is_single_fragment, is_valid,
                      make_dataframe_step, passes_property_profile, passes_sa_score,
                      passes_structural_alerts, property_step, sa_score, sa_score_available,
                      sa_score_step, structural_alert_step, structural_alerts, to_mol,
                      uniqueness_step, unstable_group_audit, unstable_group_step,
                      unstable_groups, validity_step)
from .graph_ops import (BUILDING_BLOCKS, CUT_REACTIONS, JOIN_REACTIONS, MUTATION_OPERATORS,
                        MUTATION_REACTIONS, GraphCrossover, GraphMutator, append_fragment,
                        atom_deletion, atom_insertion, atom_substitution, bond_order_change,
                        crossover_nonring, crossover_ring, delete_fragment, graph_crossover,
                        graph_mutate, register_graph_operators, ring_bond_change)
from .molecule import Molecule, canonical_smiles

# --- Additive export block: chemistry-aware diversity keys -------------------
from . import diversity_keys
from .diversity_keys import (MOLECULE_DIVERSITY_KEYS, generic_scaffold_key, inchikey_key,
                             inchikey_skeleton_key, ring_count_key, scaffold_key)
from .objectives import (DEFAULT_MOLECULAR_OBJECTIVES, DESCRIPTOR_NAMES, PREFERRED_DIRECTIONS,
                         PROPERTY_DESCRIPTORS, compute_objective_values, descriptor_step,
                         molecular_objectives, molecular_pareto_evaluation,
                         molecular_pareto_ranker, qed_score)
from .scaffold_ops import (DECORATION_RULES, PEPTIDOMIMETIC_RULES, RING_BIOISOSTERE_RULES,
                           RING_CLOSE_RULES, RING_OPEN_RULES, RING_SYSTEM_SURROGATE_RULES_2D,
                           SCAFFOLD_OPERATOR_NAMES, DecorateScaffold, HeterocycleSwap,
                           PeptidomimeticSwap, RingClose, RingOpen, RingSystemSwap2D,
                           ScaffoldRule, decorate_scaffold, heterocycle_swap,
                           peptidomimetic_swap, ring_close, ring_open, ring_system_swap_2d,
                           scaffold_atom_indices)
from .reaction_ops import (BLOCK_CLASSES, DEFAULT_BUILDING_BLOCKS, REACTION_OPERATOR_NAMES,
                          REACTION_RULES, BuildingBlock, ReactionDecorator, ReactionRule,
                          RouteMutator, RouteRecord, apply_reaction, compatible_rules,
                          load_building_blocks, lookup_route, reaction_decorate,
                          recover_routes, route_mutate)
from .shape_ops import (DEFAULT_MAX_2D_SIMILARITY, DEFAULT_MIN_3D_SIMILARITY,
                        DEFAULT_ON_FAILURE, ON_FAILURE_MODES,
                        SHAPE_OPERATOR_NAMES, ShapeResult, TopologyHop,
                        combined_similarity, pharmacophore_similarity,
                        shape_similarity, topology_candidates, topology_hop)
from .conformers import (ConformerEnsemble, ConformerParams, conformer_cache_info,
                        conformer_ensemble, generate_conformers)
from .docking import DockingBackend, DockingResult, NullDockingBackend
from .selfies_ops import (SELFIES_INSTALL_HINT, SelfiesInterpolationCrossover,
                          SelfiesPointMutator, require_selfies, selfies_alphabet,
                          selfies_available, selfies_interpolate, selfies_point_mutation,
                          smiles_to_selfies_tokens, tokens_to_smiles)

#: Registry keys published by the Graph-GA family, in registration order.
GRAPH_OPERATOR_NAMES: Tuple[str, ...] = tuple(graph_ops.REGISTERED_OPERATORS)

#: Registry keys published by the STONED (SELFIES) family.
SELFIES_OPERATOR_NAMES: Tuple[str, ...] = (
    SelfiesPointMutator.name,
    SelfiesInterpolationCrossover.name,
)

#: Registry keys published by the CReM family.
CREM_OPERATOR_NAMES: Tuple[str, ...] = (
    CremMutator.name,
    CremGrowMutator.name,
    CremMakeCycleMutator.name,
    CremLinkCrossover.name,
)

#: Every registry key this module's four operator families publish in
#: :data:`pepflex.core.operators.OPERATOR_REGISTRY` at import time, sorted. The
#: families register independently and these keys are disjoint; the test suite
#: asserts that, since a collision would silently shadow one family's operator.
MOLECULE_OPERATOR_NAMES: Tuple[str, ...] = tuple(sorted(
    set(GRAPH_OPERATOR_NAMES)
    | set(SCAFFOLD_OPERATOR_NAMES)
    | set(SELFIES_OPERATOR_NAMES)
    | set(CREM_OPERATOR_NAMES)
    | set(SHAPE_OPERATOR_NAMES)
    | set(REACTION_OPERATOR_NAMES)
))

__all__ = [
    # submodules
    "crem_ops",
    "filters",
    "graph_ops",
    "scaffold_ops",
    "selfies_ops",
    # the individual
    "Molecule",
    "canonical_smiles",
    # graph_ops: state-level operators
    "graph_crossover",
    "crossover_nonring",
    "crossover_ring",
    "graph_mutate",
    "atom_insertion",
    "atom_deletion",
    "atom_substitution",
    "bond_order_change",
    "ring_bond_change",
    "append_fragment",
    "delete_fragment",
    # graph_ops: operator classes, rule tables and registration
    "GraphMutator",
    "GraphCrossover",
    "register_graph_operators",
    "CUT_REACTIONS",
    "JOIN_REACTIONS",
    "MUTATION_REACTIONS",
    "MUTATION_OPERATORS",
    "BUILDING_BLOCKS",
    # scaffold_ops: state-level operators
    "heterocycle_swap",
    "ring_open",
    "ring_close",
    "peptidomimetic_swap",
    "ring_system_swap_2d",
    "decorate_scaffold",
    "scaffold_atom_indices",
    # scaffold_ops: operator classes and rule tables
    "HeterocycleSwap",
    "RingOpen",
    "RingClose",
    "PeptidomimeticSwap",
    "RingSystemSwap2D",
    "DecorateScaffold",
    "ScaffoldRule",
    "RING_BIOISOSTERE_RULES",
    "PEPTIDOMIMETIC_RULES",
    "RING_SYSTEM_SURROGATE_RULES_2D",
    "DECORATION_RULES",
    "RING_OPEN_RULES",
    "RING_CLOSE_RULES",
    # selfies_ops [extra: selfies]
    "selfies_point_mutation",
    "selfies_interpolate",
    "SelfiesPointMutator",
    "SelfiesInterpolationCrossover",
    "selfies_available",
    "require_selfies",
    "selfies_alphabet",
    "smiles_to_selfies_tokens",
    "tokens_to_smiles",
    "SELFIES_INSTALL_HINT",
    # crem_ops [extra: crem]
    "crem_mutate",
    "crem_grow",
    "crem_link",
    "crem_make_cycle",
    "CremMutator",
    "CremGrowMutator",
    "CremMakeCycleMutator",
    "CremLinkCrossover",
    "crem_available",
    "require_crem",
    "decoration_atom_indices",
    "CREM_INSTALL_HINT",
    # filters: profiles and predicates
    "PropertyProfile",
    "DEFAULT_PROFILE",
    "FRAGMENT_PROFILE",
    "LEAD_LIKE_PROFILE",
    "DEFAULT_MIN_HEAVY_ATOMS",
    "DEFAULT_MAX_HEAVY_ATOMS",
    "DEFAULT_MAX_SA_SCORE",
    "to_mol",
    "compute_properties",
    "sa_score",
    "sa_score_available",
    "inchikey_of",
    "is_valid",
    "is_single_fragment",
    "in_heavy_atom_range",
    "passes_property_profile",
    "passes_sa_score",
    "structural_alerts",
    "passes_structural_alerts",
    # filters: unstable / implausible functional groups
    "UnstableGroupRule",
    "UNSTABLE_GROUP_RULES",
    "UNSTABLE_GROUP_RULES_BY_NAME",
    "UNSTABLE_GROUP_NAMES",
    "unstable_groups",
    "is_chemically_plausible",
    "unstable_group_audit",
    # filters: pipeline and DataFrame steps
    "FilterPipeline",
    "UniquenessFilter",
    "default_filter_pipeline",
    "default_filter_steps",
    "make_dataframe_step",
    "validity_step",
    "heavy_atom_step",
    "property_step",
    "sa_score_step",
    "structural_alert_step",
    "unstable_group_step",
    "uniqueness_step",
    # objectives: multi-objective descriptor columns
    "qed_score",
    "compute_objective_values",
    "descriptor_step",
    "molecular_objectives",
    "molecular_pareto_ranker",
    "molecular_pareto_evaluation",
    "DESCRIPTOR_NAMES",
    "PROPERTY_DESCRIPTORS",
    "PREFERRED_DIRECTIONS",
    "DEFAULT_MOLECULAR_OBJECTIVES",
    # registry keys
    "GRAPH_OPERATOR_NAMES",
    "SCAFFOLD_OPERATOR_NAMES",
    "SELFIES_OPERATOR_NAMES",
    "CREM_OPERATOR_NAMES",
    "MOLECULE_OPERATOR_NAMES",
    "SHAPE_OPERATOR_NAMES",
    "REACTION_OPERATOR_NAMES", "reaction_ops",
    "ReactionRule", "BuildingBlock", "REACTION_RULES", "DEFAULT_BUILDING_BLOCKS",
    "BLOCK_CLASSES", "ReactionDecorator", "RouteMutator", "RouteRecord",
    "apply_reaction", "compatible_rules", "load_building_blocks",
    "lookup_route", "reaction_decorate", "recover_routes", "route_mutate",
    "conformers", "shape_ops", "docking",
    "ConformerEnsemble", "ConformerParams", "conformer_cache_info",
    "conformer_ensemble", "generate_conformers",
    "DockingBackend", "DockingResult", "NullDockingBackend",
    "ShapeResult", "TopologyHop", "DEFAULT_MAX_2D_SIMILARITY",
    "DEFAULT_MIN_3D_SIMILARITY", "DEFAULT_ON_FAILURE", "ON_FAILURE_MODES",
    "combined_similarity",
    "pharmacophore_similarity", "shape_similarity",
    "topology_candidates", "topology_hop",
    # diversity_keys: chemistry-aware diversity keys
    "diversity_keys",
    "scaffold_key",
    "generic_scaffold_key",
    "inchikey_key",
    "inchikey_skeleton_key",
    "ring_count_key",
    "MOLECULE_DIVERSITY_KEYS",
]
