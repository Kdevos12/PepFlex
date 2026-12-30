# **PepFlex: A Modular Framework for Molecular Screening and Evolution**

PepFlex is a Python package providing a flexible and extensible framework for in silico screening and evolutionary studies. **It is no longer restricted to peptides:** it handles small organic molecules (up to roughly 40 heavy atoms) as first-class citizens, alongside the original peptide capability. It offers tools for managing amino acid data, assembling peptides, evolving molecular graphs, applying genetic operations (mutations and crossovers), filtering candidates, and processing evolutionary rounds through a customizable evaluation pipeline.

This file is the API reference. `README.md` is the narrative introduction, and carries the architecture diagrams, the worked examples and the bibliography.

### **0\. Package Layout and Public API**

The package is split into three layers:

* **pepflex.core** — chemistry-agnostic. The Individual base class, PoolManager, Evaluator, RoundProcessor, and the Mutator/Crossover operator contracts with OPERATOR\_REGISTRY; plus the campaign machinery — ScoreCache and scoring steps (18), parallelism (19), Pareto ranking (20), diversity-aware selection (21), checkpointing (22) and provenance (23). Nothing here knows what a peptide or a molecule is, which is why extending the framework to small molecules required no change to the round processor or the evaluator, and why every one of those additions takes its chemistry through a plug — a key function, a diversity key, an `individual_cls`.
* **pepflex.peptide** — the original peptide chemistry, unchanged in behaviour for linear peptides, plus macrocyclization (26). Two chemical corrections landed in this layer and are described in the README: `assemble_peptide` is now regiospecific by default (`backbone_only=True`), and isoleucine and threonine carry their beta configuration.
* **pepflex.molecule** — small organic molecules: the Molecule individual, **six** operator families (graph, scaffold, SELFIES, CReM, shape/3D, reaction — 25 registered operators), the filter layer, the Pareto descriptors (20), the chemistry-aware diversity keys (21) and the optional 3D layer of conformers, shape and pharmacophore similarity (24).

The main names are re-exported at package top level:

```py
from pepflex import (
    Individual, PoolManager, Evaluator, RoundProcessor,
    Mutator, Crossover, OperatorRegistry, OPERATOR_REGISTRY,
    Peptide, PeptideMutator, PeptideGenerator, PeptidePoolManager,
    AMINO_ACID_DF, assemble_peptide, peptide_crossover,
    Molecule, canonical_smiles, graph_mutate, graph_crossover,
)
```

Everything in the molecule module is also reachable from `pepflex.molecule`, and the submodules (`graph_ops`, `scaffold_ops`, `selfies_ops`, `crem_ops`, `shape_ops`, `conformers`, `docking`, `reaction_ops`, `objectives`, `diversity_keys`, `filters`) can be imported directly.

**Note on RDKit:** PepFlex uses RDKit for all chemical functionality — SMILES canonicalization, peptide assembly, every molecular operator and every filter. RDKit is a hard dependency. The `selfies` and `crem` packages are **optional extras** (`pip install pepflex[selfies]`, `pepflex[crem]`, `pepflex[parquet]`, `pepflex[plot]`, `pepflex[all]`, `pepflex[dev]`), imported lazily: importing their modules without them installed succeeds, and only calling an operator raises an actionable ImportError. **PyYAML is a hard dependency, not an extra**, because the `pepflex` console script is installed unconditionally and must be able to read its own configuration format. The 3D layer needs **no** extra: it is built on RDKit alone.

**Note on logging:** PepFlex uses the `logging` module and installs a NullHandler on its root logger; it never calls `logging.basicConfig` at import time. You see nothing until you configure a handler.

**Note on randomness:** operators, the peptide mutator, the peptide generator and the round processor all accept an explicit `numpy.random.Generator` (`rng`). Pass a seeded generator and a run reproduces exactly.

### **1\. Amino Acid DataFrame Utilities and Conversions**

PepFlex maintains a global DataFrame, AMINO\_ACID\_DF, which stores information about standard amino acids, including their one-letter, three-letter, and SMILES representations. This DataFrame can be extended to include non-canonical or modified amino acids.

* **AMINO\_ACID\_DF (Global DataFrame)**  
  * **Description:** A pandas DataFrame indexed by the 3-letter code, containing 1L (one-letter code), SMILES (original SMILES string), and SMILES\_Canon (canonical RDKit SMILES).  
  * **Purpose:** Serves as the central repository for amino acid data, facilitating conversions and lookups.  
  * > ⚠️ **A second chemical correction, which also affects old output.** Isoleucine and threonine were carried as `N[C@@H](C(C)CC)C(=O)O` and `N[C@@H](C(C)O)C(=O)O` — the alpha centre specified and **CB left unassigned.** They are the two proteinogenic residues with a second stereocentre, so **every peptide containing either was an epimeric mixture at CB.** They are now `N[C@@H]([C@@H](C)CC)C(=O)O` → (2S,3S) and `N[C@@H]([C@@H](C)O)C(=O)O` → (2S,3R), the natural L-residues.  
* **LEGACY\_SMILES\_ALIASES (Dict\[str, str\])**  
  * **Description:** Maps the two pre-fix residue SMILES above to `Ile` and `Thr`, so a pool saved before the correction still resolves — with a warning — rather than failing. It holds exactly those two entries.  
  * **Why there is no general "ignore unassigned stereocentres" fallback:** such a rule would accept allo-isoleucine, allo-threonine and every D-residue as their L counterparts, treating a genuinely different molecule as the one you asked for. That is the same class of silent error being fixed, so a narrow table for two known historical strings is the right scope and a broad tolerance rule is not.  
* **\_canonicalize\_smiles(smiles: str) \-\> str**  
  * **Description:** Converts a SMILES string to its canonical RDKit form for reliable comparison. This is an internal helper function.  
  * **Arguments:**  
    * smiles (str): The SMILES string to canonicalize.  
  * **Returns:** str: The canonical SMILES string, or an empty string if invalid or RDKit is not available.  
* **add\_amino\_acid(three\_letter\_code: str, one\_letter\_code: str, smiles: str)**  
  * **Description:** Adds a new amino acid or updates an existing one in the AMINO\_ACINO\_DF using its 3-letter code as the primary key.  
  * **Arguments:**  
    * three\_letter\_code (str): The 3-letter code (e.g., "Ala", "Cys").  
    * one\_letter\_code (str): The 1-letter code (e.g., "A", "C").  
    * smiles (str): The SMILES string representation.  
  * **Behavior:** Prints a warning if the code already exists and updates it. Prints an error if the provided SMILES is invalid.  
* **get\_smiles\_from\_3L(three\_letter\_code: str) \-\> str**  
  * **Description:** Retrieves the original SMILES for a given 3-letter code.  
  * **Arguments:**  
    * three\_letter\_code (str): The 3-letter code of the amino acid.  
  * **Returns:** str: The SMILES string.  
  * **Raises:** ValueError: If the 3-letter code is not found.  
* **get\_1L\_from\_3L(three\_letter\_code: str) \-\> str**  
  * **Description:** Retrieves the 1-letter code for a given 3-letter code.  
  * **Arguments:**  
    * three\_letter\_code (str): The 3-letter code of the amino acid.  
  * **Returns:** str: The 1-letter code.  
  * **Raises:** ValueError: If the 3-letter code is not found.  
* **get\_smiles\_from\_1L(one\_letter\_code: str) \-\> str**  
  * **Description:** Retrieves the SMILES for a given 1-letter code.  
  * **Arguments:**  
    * one\_letter\_code (str): The 1-letter code of the amino acid.  
  * **Returns:** str: The SMILES string.  
  * **Raises:** ValueError: If the 1-letter code is not found.  
* **get\_3L\_from\_1L(one\_letter\_code: str) \-\> str**  
  * **Description:** Retrieves the 3-letter code for a given 1-letter code.  
  * **Arguments:**  
    * one\_letter\_code (str): The 1-letter code of the amino acid.  
  * **Returns:** str: The 3-letter code.  
  * **Raises:** ValueError: If the 1-letter code is not found.  
* **get\_1L\_from\_smiles(smiles: str) \-\> str**  
  * **Description:** Retrieves the 1-letter code for a given SMILES, using its canonical form for lookup.  
  * **Arguments:**  
    * smiles (str): The SMILES string of the amino acid.  
  * **Returns:** str: The 1-letter code.  
  * **Raises:** ValueError: If the SMILES is invalid or not found.  
* **get\_3L\_from\_smiles(smiles: str) \-\> str**  
  * **Description:** Retrieves the 3-letter code for a given SMILES, using its canonical form for lookup.  
  * **Arguments:**  
    * smiles (str): The SMILES string of the amino acid.  
  * **Returns:** str: The 3-letter code.  
  * **Raises:** ValueError: If the SMILES is invalid or not found.  
* **save\_amino\_acid\_data(file\_path: str, file\_format: str \= 'csv')**  
  * **Description:** Saves the AMINO\_ACID\_DF to a specified file.  
  * **Arguments:**  
    * file\_path (str): The path to save the file.  
    * file\_format (str): The format to save the file ('csv' or 'parquet'). Defaults to 'csv'.  
* **load\_amino\_acid\_data(file\_path: str, file\_format: str \= 'csv', overwrite: bool \= True)**  
  * **Description:** Loads amino acid data from a file and updates the global AMINO\_ACID\_DF.  
  * **Arguments:**  
    * file\_path (str): The path to the file.  
    * file\_format (str): The format of the file ('csv' or 'parquet'). Defaults to 'csv'.  
    * overwrite (bool): If True, overwrites the existing AMINO\_ACID\_DF. If False, merges the loaded data, keeping the last duplicate entry.

### **2\. Peptide Assembler (Beta)**

This function allows the construction of a complete peptide molecule from a sequence of amino acid SMILES strings.

> ⚠️ **A chemical correction landed here, and output generated before it may be wrong.** The old SMARTS, `[C:1](=O)[OH].[N:2]>>[C:1](=O)[N:2]`, was **not regiospecific**: it matched *any* free acid against *any* free amine and took the first product, so a sequence containing Asp, Glu or Lys could condense through a **side chain**, giving a *branched* isomer with the right molecular formula and the right amide count. The old tests could not catch it because they used Ala-Gly-Ser, which has no reactive side chain. Whether it misfired depended on RDKit atom ordering, so it was sequence- and length-dependent. See the README for the live before/after on `Ala-Glu-Ala-Ala-Ala`.

* **assemble\_peptide(residue\_list: Union\[List\[str\], str\], input\_type: int \= 0, backbone\_only: bool \= True\) \-\> Optional\[Chem.Mol\]**  
  * **Description:** Assembles a peptide from a list of amino acid SMILES strings (N- to C-terminus order) or a hyphen-separated string of 3-letter codes. Each input SMILES must represent an amino acid with free N and C termini (e.g., N\[C@@H\](R)C(=O)O).  
  * **Arguments:**  
    * residue\_list (Union\[List\[str\], str\]): A list of SMILES strings or a string of 3-letter codes (e.g., "Ala-Glu-Asp-Gly").  
    * input\_type (int): 0 for a list of SMILES (default), 1 for a 3-letter code string.  
    * backbone\_only (bool): **True by default.** Condenses with **BACKBONE\_PEPTIDE\_BOND\_SMARTS**, which constrains the acid to be an alpha-carboxyl (its carbon bonded to an sp3 carbon that itself carries a nitrogen — which an Asp/Glu side-chain acid is not) and the amine to be a non-amide, non-guanidine alpha-amine of a residue that still has a free carboxyl (which a Lys side-chain amine is not). Both are recursive SMARTS, so no atom outside the reacting pair appears in the reactant template and none is deleted from the product. The coupling is **proven** unambiguous over all 400 ordered residue pairs by `tests/test_assembly.py::test_backbone_coupling_is_unambiguous_for_every_residue_pair`. Pass **False** only to reproduce a pre-fix result for comparison: it restores the legacy **PEPTIDE\_BOND\_SMARTS** and is almost certainly not what you want.  
  * **Returns:** Optional\[Chem.Mol\]: An RDKit Mol object representing the assembled peptide, or None if the input list is empty.  
  * **Raises:**  
    * ValueError: If RDKit is not installed, SMILES cannot be parsed, or a 3-letter code is not found.  
    * RuntimeError: If peptide bond formation fails between residues, **or — under `backbone_only=True` — if the backbone pattern does not identify a unique acid/amine pair at some step.** Taking `products[0][0]` there would be a silent guess, so it refuses instead: *"Ambiguous backbone coupling between residue i (0-indexed) and i+1: N distinct products \[...\]. Refusing to guess which one is the peptide."*

### **3\. Miscellaneous Utilities**

This section includes functions for converting peptide sequences between different amino acid representations and a function for performing genetic crossover operations.

* **convert\_1L\_to\_smiles\_list(one\_letter\_str: str) \-\> List\[str\]**  
  * **Description:** Converts a string of 1-letter amino acid codes to a list of their corresponding SMILES strings.  
  * **Arguments:**  
    * one\_letter\_str (str): A string of 1-letter codes (e.g., "AEDG").  
  * **Returns:** List\[str\]: A list of SMILES strings.  
* **convert\_smiles\_list\_to\_3L(smiles\_list: List\[str\]) \-\> str**  
  * **Description:** Converts a list of SMILES strings to a hyphen-separated string of 3-letter amino acid codes.  
  * **Arguments:**  
    * smiles\_list (List\[str\]): A list of SMILES strings.  
  * **Returns:** str: A string of 3-letter codes (e.g., "Ala-Glu-Asp-Gly").  
* **convert\_1L\_str\_to\_3L(one\_letter\_str: str) \-\> str**  
  * **Description:** Converts a 1-letter amino acid string to a hyphen-separated 3-letter amino acid string. This only works for canonical amino acids present in the global DataFrame.  
  * **Arguments:**  
    * one\_letter\_str (str): A string of 1-letter codes (e.g., "AEDG").  
  * **Returns:** str: A string of 3-letter codes (e.g., "Ala-Glu-Asp-Gly").  
* **convert\_3L\_str\_to\_1L(three\_letter\_str: str) \-\> str**  
  * **Description:** Converts a hyphen-separated 3-letter amino acid string to a 1-letter amino acid string. This only works for canonical amino acids present in the global DataFrame.  
  * **Arguments:**  
    * three\_letter\_str (str): A string of 3-letter codes (e.g., "Ala-Glu-Asp-Gly").  
  * **Returns:** str: A string of 1-letter codes (e.g., "AEDG").  
* **convert\_smiles\_list\_to\_1L(smiles\_list: List\[str\]) \-\> str**  
  * **Description:** Converts a list of SMILES strings to a 1-letter amino acid string. This only works for canonical amino acids present in the global DataFrame.  
  * **Arguments:**  
    * smiles\_list (List\[str\]): A list of SMILES strings.  
  * **Returns:** str: A string of 1-letter amino acid codes (e.g., "AEDG").  
* **peptide\_crossover(parent1\_smiles: List\[str\], parent2\_smiles: List\[str\], rng: Optional\[np.random.Generator\] \= None) \-\> Tuple\[List\[str\], List\[str\]\]**  
  * **Description:** Performs a single-point crossover operation between two parent peptides. The cut-off point is determined as the middle of each peptide, with a random choice for odd-length peptides. The segments are then exchanged to form two child peptides. Handles empty or very short peptides.  
  * **Arguments:**  
    * parent1\_smiles (List\[str\]): The SMILES sequence of the first parent.  
    * parent2\_smiles (List\[str\]): The SMILES sequence of the second parent.  
    * rng (Optional\[numpy.random.Generator\]): Generator used for the odd-length cut decision. Defaults to a fresh default generator.  
  * **Returns:** Tuple\[List\[str\], List\[str\]\]: A tuple containing the SMILES sequences of the two child peptides.

### **4\. Peptide Mutator**

The PeptideMutator class enables the application of various mutation rules to peptide sequences. It supports predefined mutation types and allows for custom user-defined mutation functions.

* **class PeptideMutator**  
  * **\_\_init\_\_(self, rng: Optional\[np.random.Generator\] \= None)**  
    * **Description:** Initializes the PeptideMutator with an empty list of mutation rules and sets the default amino acid DataFrame.  
    * **Arguments:**  
      * rng (Optional\[numpy.random.Generator\]): The generator used for every stochastic choice. Defaults to numpy.random.default\_rng(). Pass a seeded generator for reproducibility.  
  * **add\_mutation\_rule(self, mutation\_type: Union\[str, Callable\], probability: float, \*\*kwargs)**  
    * **Description:** Adds a mutation rule to the mutator.  
    * **Arguments:**  
      * mutation\_type (Union\[str, Callable\]): The type of mutation. Can be a string for predefined rules or a callable function for custom rules.  
        * **Predefined Types:** 'intra\_sequence\_suppression', 'n\_terminal\_suppression', 'c\_terminal\_suppression', 'n\_terminal\_addition', 'c\_terminal\_addition', 'intra\_sequence\_addition', 'inter\_mutation', 'n\_terminal\_mutation', 'c\_terminal\_mutation', 'segment\_duplication', 'segment\_inversion', 'segment\_translocation'.  
        * **Custom Functions:** Should accept smiles\_list: List\[str\] as the first argument and \*\*kwargs for additional parameters, returning a List\[str\].  
      * probability (float): The probability (0.0 to 1.0) of applying this rule.  
      * \*\*kwargs: Additional parameters specific to the mutation rule. For predefined rules, these might include allowed\_amino\_acids\_df, source\_amino\_acids\_df, target\_amino\_acids\_df, min\_length, max\_length.  
    * **Raises:**  
      * ValueError: If probability is out of range or mutation type is unknown.  
      * TypeError: If DataFrame parameters are not pandas.DataFrame.  
  * **apply\_mutations(self, initial\_smiles\_list: list) \-\> list**  
    * **Description:** Applies all configured mutation rules to a given peptide SMILES sequence based on their defined probabilities.  
    * **Arguments:**  
      * initial\_smiles\_list (List\[str\]): The initial SMILES sequence of the peptide.  
    * **Returns:** List\[str\]: The mutated SMILES sequence.

### **5\. Peptide Class**

The Peptide class encapsulates all information related to a single peptide, including its sequence, unique identifier, creation date, and a history of events. **It is now a subclass of Individual** (section 11), which is what lets the generic round processor drive it. Its evolvable state is the list of residue SMILES strings, N to C.

Backwards compatibility is preserved: `peptide_id` remains available as a property aliasing the generic `individual_id`, and the serialized identifier field is still `peptide_id`.

* **class Peptide(Individual)**  
  * **\_\_init\_\_(self, smiles\_sequence: list, peptide\_id: str \= None, creation\_date: datetime \= None, history: list \= None, source\_generation\_params: dict \= None, individual\_id: str \= None)**  
    * **Description:** Initializes a Peptide object.  
    * **Arguments:**  
      * smiles\_sequence (list): A list of SMILES strings representing the amino acid sequence.  
      * peptide\_id (str, optional): Unique identifier for the peptide. Generated if None.  
      * creation\_date (datetime, optional): Timestamp of peptide creation. Defaults to now.  
      * history (list, optional): A list of dictionaries detailing events in the peptide's lifecycle.  
      * source\_generation\_params (dict, optional): Parameters related to how the peptide was generated.  
  * **set\_sequences\_from\_global\_converter(self)**  
    * **Description:** Sets the 1-letter and 3-letter sequence representations using global conversion functions. Handles cases where SMILES might not be recognized by marking them as "N/A" and logging.  
  * **one\_letter\_sequence (property)**  
    * **Description:** Returns the 1-letter code sequence of the peptide.  
  * **three\_letter\_sequence (property)**  
    * **Description:** Returns the 3-letter code sequence of the peptide.  
  * **add\_history\_entry(self, event\_type: str, details: dict)**  
    * **Description:** Adds an entry to the peptide's history log.  
    * **Arguments:**  
      * event\_type (str): The type of event (e.g., "mutation", "crossover", "replenishment").  
      * details (dict): A dictionary containing event-specific details.  
  * **to\_dict(self) \-\> Dict**  
    * **Description:** Converts the Peptide object to a dictionary representation.  
    * **Returns:** Dict: A dictionary containing all peptide attributes.  
  * **from\_dict(cls, data: Dict) \-\> 'Peptide' (classmethod)**  
    * **Description:** Creates a Peptide object from a dictionary representation.  
    * **Arguments:**  
      * data (Dict): A dictionary containing peptide data.  
    * **Returns:** Peptide: A new Peptide instance.  
  * **\_\_repr\_\_(self) \-\> str**  
    * **Description:** Provides a string representation of the Peptide object for debugging.  
  * **\_\_eq\_\_(self, other: object) \-\> bool**  
    * **Description:** Defines equality comparison based on peptide\_id.  
  * **\_\_hash\_\_(self) \-\> int**  
    * **Description:** Defines the hash for the object based on peptide\_id.  
  * **get\_state(self) \-\> List\[str\]**  
    * **Description:** Returns the evolvable state: an independent copy of the residue SMILES list.  
  * **set\_state(self, state: List\[str\])**  
    * **Description:** Replaces the residue sequence in place and refreshes the derived 1L/3L representations and the cached length.  
  * **from\_state(cls, state: List\[str\], \*\*kwargs) \-\> 'Peptide' (classmethod)**  
    * **Description:** Builds a new Peptide from a bare residue SMILES list.  
  * **default\_crossover(cls, state\_a: List\[str\], state\_b: List\[str\], rng \= None) \-\> List\[List\[str\]\] (classmethod)**  
    * **Description:** Single-point crossover between two residue sequences, returning the two child sequences. This is the hook the generic crossover step calls when no explicit crossover\_function is configured.

### **6\. PeptidePoolManager Class**

The PeptidePoolManager class manages a collection of Peptide objects, providing functionalities to add, retrieve, remove, and persist the pool. **It is now a thin subclass of the generic PoolManager** (section 11) bound to Peptide, kept so that existing code calling add\_peptide / get\_all\_peptides, and expecting from\_dataframe to rebuild peptides without being told which class to use, keeps working. Every method below exists on PoolManager too, under a chemistry-neutral name (add\_individual, get\_individual, get\_all\_individuals, remove\_individual).

* **class PeptidePoolManager(PoolManager)**  
  * **\_\_init\_\_(self, individual\_cls: Optional\[Type\[Individual\]\] \= None)**  
    * **Description:** Initializes an empty dictionary to store Individual objects, keyed by their identifier. Defaults to rebuilding Peptide objects.  
  * **add\_peptide(self, peptide: Peptide)**  
    * **Description:** Adds a Peptide object to the pool.  
    * **Arguments:**  
      * peptide (Peptide): The Peptide object to add.  
    * **Raises:** TypeError: If the object is not a Peptide instance.  
  * **get\_peptide(self, peptide\_id: str) \-\> Optional\[Peptide\]**  
    * **Description:** Retrieves a peptide by its ID.  
    * **Arguments:**  
      * peptide\_id (str): The ID of the peptide.  
    * **Returns:** Optional\[Peptide\]: The Peptide object if found, else None.  
  * **get\_all\_peptides(self) \-\> List\[Peptide\]**  
    * **Description:** Returns a list of all Peptide objects currently in the pool.  
    * **Returns:** List\[Peptide\]: A list of Peptide objects.  
  * **remove\_peptide(self, peptide\_id: str)**  
    * **Description:** Removes a peptide from the pool by its ID.  
    * **Arguments:**  
      * peptide\_id (str): The ID of the peptide to remove.  
  * **clear\_pool(self)**  
    * **Description:** Clears all peptides from the pool.  
  * **get\_pool\_size(self) \-\> int**  
    * **Description:** Returns the current number of peptides in the pool.  
    * **Returns:** int: The number of peptides.  
  * **to\_dataframe(self) \-\> pd.DataFrame**  
    * **Description:** Converts the peptide pool into a pandas DataFrame. History and source generation parameters are serialized to JSON strings for storage.  
    * **Returns:** pd.DataFrame: A DataFrame representation of the pool.  
  * **from\_dataframe(self, df: pd.DataFrame)**  
    * **Description:** Loads peptides into the pool from a pandas DataFrame. History and source generation parameters are deserialized from JSON strings.  
    * **Arguments:**  
      * df (pd.DataFrame): The DataFrame containing peptide data.  
  * **save\_pool(self, file\_path: str, file\_format: str \= 'parquet')**  
    * **Description:** Saves the current peptide pool to a file.  
    * **Arguments:**  
      * file\_path (str): The path to save the file.  
      * file\_format (str): The format to save the file ('parquet', 'csv', or 'json'). Defaults to 'parquet'.  
  * **load\_pool(self, file\_path: str, file\_format: str \= 'parquet', individual\_cls: Optional\[Type\[Individual\]\] \= None)**  
    * **Description:** Loads a pool from a file into the current manager, replacing its contents.  
    * **Arguments:**  
      * file\_path (str): The path to the file to load.  
      * file\_format (str): The format of the file ('parquet', 'csv', or 'json'). Defaults to 'parquet'. **Parquet requires the `pepflex[parquet]` extra** (pyarrow); csv and json need nothing beyond pandas.  
      * individual\_cls (Optional\[Type\[Individual\]\]): The class to rebuild the individuals with. Defaults to the manager's own individual\_cls.

### **7\. Evaluator**

The Evaluator class manages the evaluation pipeline for peptides. It converts peptides to DataFrames, applies user-defined processing steps (En), and ranks them using a specified ranker function. Intermediate DataFrames can be saved for logging and debugging.

* **class Evaluator**  
  * **\_\_init\_\_(self, evaluation\_pipeline: List\[Callable\[\[pd.DataFrame\], pd.DataFrame\]\], ranker\_function: Callable\[\[pd.DataFrame\], Tuple\[List\['Individual'\], Optional\[List\[float\]\]\]\], save\_intermediate: bool \= False, output\_dir: Optional\[str\] \= None):**  
    * **Description:** Initializes the Evaluator with a pipeline of evaluation steps and a ranker function. The Evaluator is entirely agnostic to the kind of individual it evaluates: it works equally on peptides and on molecules.  
    * **Arguments:**  
      * evaluation\_pipeline (List\[Callable\[\[pd.DataFrame\], pd.DataFrame\]\]): A list of functions (En steps). Each function takes a DataFrame and returns a DataFrame. These functions define the sequence of data processing and feature generation.  
      * ranker\_function (Callable\[\[pd.DataFrame\], Tuple\[List\['Individual'\], Optional\[List\[float\]\]\]\]): A function that takes the final processed DataFrame and returns a tuple: (list of ranked individuals, optional list of their corresponding scores). This function is responsible for the final selection/ordering.  
      * save\_intermediate (bool): If True, every intermediate DataFrame is written as a CSV file. **Defaults to False, which writes nothing to disk at all** — a change from earlier versions, which always wrote a CSV per step into the current directory.  
      * output\_dir (Optional\[str\]): Directory the CSV files are written to when save\_intermediate is True. Created if it does not exist. Defaults to the current working directory.  
  * **\_e0\_to\_dataframe(self, peptides: List\['Peptide'\]) \-\> pd.DataFrame**  
    * **Description:** Converts a list of Peptide objects into the initial DataFrame (E0 step). Each row represents a peptide, with its full data. This is an internal helper function.  
    * **Arguments:**  
      * peptides (List\['Peptide'\]): The list of Peptide objects.  
    * **Returns:** pd.DataFrame: The initial DataFrame for evaluation.  
  * **\_save\_dataframe(self, df: pd.DataFrame, step\_name: str, round\_identifier: str \= None) \-\> Optional\[str\]**  
    * **Description:** Saves an intermediate DataFrame to a CSV file, **only if save\_intermediate is True**; otherwise it returns None and does nothing. The filename includes the individual count, feature count, round identifier, step name, and a short content digest. The digest is a truncated SHA-256 of the frame's head, so it is reproducible across processes, unlike Python's builtin hash(). This is an internal helper function.  
    * **Arguments:**  
      * df (pd.DataFrame): The DataFrame to save.  
      * step\_name (str): The name of the evaluation step (for filename).  
      * round\_identifier (str, optional): An identifier for the current round (for filename).  
  * **evaluate(self, peptides: List\['Peptide'\], round\_identifier: str \= None) \-\> Tuple\[List\['Peptide'\], Optional\[List\[float\]\]\]**  
    * **Description:** Executes the evaluation pipeline on a list of peptides and returns the ranked peptides.  
    * **Arguments:**  
      * peptides (List\['Peptide'\]): The list of Peptide objects to evaluate.  
      * round\_identifier (str, optional): An identifier for the current round, used for logging.  
    * **Returns:** Tuple\[List\['Peptide'\], Optional\[List\[float\]\]\]: A tuple containing:  
      * A list of Peptide objects, ranked according to the ranker\_function.  
      * An optional list of scores corresponding to the ranked peptides (used for truncation).

### **8\. Round Processor (Evolution Logic)**

The RoundProcessor orchestrates a single round of evolution, applying a sequence of mutation, crossover, evaluation, replenishment, and truncation steps as defined by its pipeline. **It is chemistry-agnostic**: it manipulates opaque Individual objects through the state protocol (get\_state / set\_state / from\_state / default\_crossover) and calls user-supplied callables for everything else, which is precisely why the same processor runs peptides and small molecules unchanged.

**PoolRoundProcessor** is kept as a plain alias of **RoundProcessor**, so existing code and the published documentation keep working.

* **class RoundProcessor** (alias: **PoolRoundProcessor**)  
  * **\_\_init\_\_(self, rng: Optional\[np.random.Generator\] \= None)**  
    * **Description:** Initializes the round processor with an empty pipeline and no generation function set.  
    * **Arguments:**  
      * rng (Optional\[numpy.random.Generator\]): The generator used for every stochastic choice made by the processor itself — which parents are sampled for crossover, and the shuffle used when truncating without scores. Defaults to numpy.random.default\_rng().  
  * **add\_pipeline\_step(self, step\_type: str, step\_function: Callable, name: str, \*\*params)**  
    * **Description:** Adds a step to the round processing pipeline.  
    * **Arguments:**  
      * step\_type (str): The type of step ('mutation', 'crossover', 'evaluation', 'replenishment', 'truncation', 'custom').  
      * step\_function (Callable): The function to execute for this step. Its signature depends on step\_type.  
      * name (str): A descriptive name for the step.  
      * \*\*params: Parameters specific to the step\_function.  
    * **Raises:** TypeError: If step\_function is not callable.  
  * **set\_generation\_function(self, gen\_func: Callable\[\[int\], list\['Peptide'\]\])**  
    * **Description:** Sets a function to generate new peptides if the pool is too small (used by the replenishment step).  
    * **Arguments:**  
      * gen\_func (Callable\[\[int\], list\['Peptide'\]\]): A function that takes the number of peptides to generate and returns a list of Peptide objects.  
  * **\_execute\_mutation\_step(self, individuals: List\['Individual'\], mutator, probability\_of\_application: float) \-\> List\['Individual'\]**  
    * **Description:** Internal helper to apply mutations to a list of individuals. The mutator need only expose `apply_mutations(state) -> state`; the state is written back only if it actually changed. **Note that this step replaces each parent with its mutant**, keeping the pool size constant and the parent's identifier. That is right for a peptide sequence, but in a molecular run it can discard the best structure found so far, so the best score can decrease from one round to the next. This behaviour is deliberately frozen -- existing configurations depend on it and the test suite pins it; use \_execute\_elitist\_mutation\_step for score optimization.  
  * **\_execute\_elitist\_mutation\_step(self, individuals: List\['Individual'\], mutator, probability\_of\_application: float) \-\> List\['Individual'\]**  
    * **Description:** The elitist counterpart of \_execute\_mutation\_step: **the parent stays in the pool and its child is appended next to it**, so a mutation can only ever add information and the evaluation and truncation steps decide which survives. Configured identically (step\_type='mutation', the same mutator= and probability\_of\_application=), so switching is a one-line change. Works with any Mutator from any family (peptide, graph, scaffold, SELFIES, CReM) through the same apply\_mutations adapter.  
    * **Arguments:**  
      * individuals (List\['Individual'\]): The parents. They are neither copied nor mutated in place; the very same objects come back, in their original order, with the children interleaved after each parent.  
      * mutator: Any object exposing apply\_mutations(state) \-\> state.  
      * probability\_of\_application (float): Probability, per individual, that the mutator is applied at all.  
    * **Returns:** List\['Individual'\]: The parents plus the children. Each child is a new individual with its own individual\_id, its lineage written into both history (a "round\_mutation" entry naming the parent and the operator) and source\_generation\_params ({"type": "mutation", "parent\_id": ..., "mutator\_applied": ...}), following the same convention as \_execute\_crossover\_step.  
    * **Notes:** A mutation that returns the state unchanged adds **no** child, so an unproductive operator -- an ordinary outcome, at a rate that varies by operator and by molecule -- does not silently double the pool. Conversely a productive one roughly **doubles** the pool: bounding it is the caller's business, and a round using this step needs a truncation step after its evaluation.  
  * **\_execute\_crossover\_step(self, individuals: List\['Individual'\], num\_crossovers: int, crossover\_probability\_per\_pair: float, crossover\_function: Optional\[Callable\] \= None) \-\> List\['Individual'\]**  
    * **Description:** Internal helper to apply crossover to a list of individuals. Children are built from the parents' states through the individual class's default\_crossover and from\_state, and appended to the population. An operator that yields no child is an ordinary outcome, not an error.  
    * **Arguments:**  
      * crossover\_function (Optional\[Callable\]): A function (state\_a, state\_b, rng) \-\> list of states, overriding the individual class's default\_crossover. Pass `graph_crossover` here to recombine molecules.  
  * **\_execute\_evaluation\_step(self, peptides: List\['Peptide'\], evaluator\_instance: 'Evaluator', round\_identifier: str) \-\> Tuple\[List\['Peptide'\], Optional\[List\[float\]\]\]**  
    * **Description:** Internal helper to execute the evaluation pipeline.  
  * **\_execute\_replenishment\_step(self, peptides: List\['Peptide'\], target\_size: int, gen\_func: Callable) \-\> List\['Peptide'\]**  
    * **Description:** Internal helper to replenish the pool to a target size using the provided generation function.  
  * **\_execute\_truncation\_step(self, individuals: List\['Individual'\], max\_size: int, scores: Optional\[List\[float\]\], elite\_size: int \= 0, diversity\_quota: int \= 0, diversity\_key: Optional\[Callable\] \= None, diversity\_backfill: str \= 'score'\) \-\> List\['Individual'\]**  
    * **Description:** Internal helper to truncate the pool to a maximum size, optionally using scores for selection. Sorting by score is correct only while scores still lines up with individuals; when it does not -- a ranker that returned a different count, an operator or a replenishment step inserted after the evaluation, or no evaluation step at all -- the historical behaviour degrades to a **random** cull, which is how a good individual is lost even with an elitist mutation step in place. elite\_size closes that hole.  
    * **Arguments:**  
      * max\_size (int): The maximum number of individuals to keep.  
      * scores (Optional\[List\[float\]\]): Scores aligned with individuals, supplied automatically by run\_round from the last evaluation step.  
      * elite\_size (int): How many top individuals to retain unconditionally, before anything else is considered. Defaults to 0, which reproduces the historical behaviour exactly, random fallback included. Values above max\_size are clamped to max\_size with a warning.  
    * **Behaviour of elite\_size:**  
      * **Aligned scores:** the top elite\_size are by construction already inside the top max\_size, so the result is identical to elite\_size=0. The parameter costs nothing here; it is insurance for the other branch.  
      * **Missing or misaligned scores:** a warning naming the mismatch ("N scores for M individuals") is logged, then the first elite\_size individuals are retained **in their current list order** and the remaining slots are filled at random from the rest. List order is the best proxy available, because the evaluation step returns its population ranked best-first and replenishment appends newcomers after it. This is a *degraded* mode, deliberately explicit rather than silent: if the list is not ranked, the retained "elite" is merely the head of the list, which is why the warning fires every time.  
    * **Diversity arguments (see section 21 for the mechanism and the measured effect):**
      * diversity\_quota (int): At most this many survivors per diversity group. 0 (default) disables it entirely.
      * diversity\_key (Optional\[Callable\]): The `individual -> hashable` grouping. Defaults to `pepflex.core.diversity.state_key`, which groups by the evolvable state and therefore caps **clones**; pass `pepflex.molecule.diversity_keys.scaffold_key` for the chemically meaningful grouping.
      * diversity\_backfill (str): One of **BACKFILL\_MODES = ('score', 'none', 'round\_robin')**. A quota of *q* over *g* groups fills only *q × g* slots, so `'score'` (default) fills the remainder by score and logs that some groups ended above quota — making the quota a *pressure* rather than a cap and keeping the pool at `max_size`; `'none'` makes it a hard constraint and lets the pool shrink; `'round_robin'` walks the groups.
      * **Precedence: elites first, and elites are exempt.** The top `elite_size` are kept whatever their group and do **not** consume their group's allowance. With **misaligned scores** the quota still applies, ranking within a group by list order.
    * **Scope:** Retention is **per-round**. The step looks only at the population handed to this call and remembers nothing across rounds; there is no hall of fame.  
  * **run\_round(self, input\_pool\_manager: 'PeptidePoolManager', round\_name: str \= "Evolution Round") \-\> Tuple\['PeptidePoolManager', pd.DataFrame\]**  
    * **Description:** Executes a complete evolutionary round on the peptide pool based on the configured pipeline.  
    * **Arguments:**  
      * input\_pool\_manager (PeptidePoolManager): The PeptidePoolManager of the (n-1) pool.  
      * round\_name (str): Name of this round for logs and evaluator logging.  
    * **Returns:** Tuple\[PeptidePoolManager, pd.DataFrame\]: The resulting (n) pool and a DataFrame of logs for this round.

### **9\. Peptide Generator**

The PeptideGenerator class provides a utility to create random peptide SMILES sequences, useful for initializing peptide pools.

* **class PeptideGenerator**  
  * **\_\_init\_\_(self, rng: Optional\[np.random.Generator\] \= None)**  
    * **Description:** Initializes the generator with the default amino acids from AMINO\_ACID\_DF.  
    * **Arguments:**  
      * rng (Optional\[numpy.random.Generator\]): The generator used to draw residues and lengths. Defaults to numpy.random.default\_rng().  
  * **generate\_random\_peptides(self, num\_peptides: int, min\_length: int, max\_length: int) \-\> List\[List\[str\]\]**  
    * **Description:** Generates a list of random peptide SMILES sequences.  
    * **Arguments:**  
      * num\_peptides (int): The number of peptides to generate.  
      * min\_length (int): The minimum length for generated peptides.  
      * max\_length (int): The maximum length for generated peptides.  
    * **Returns:** List\[List\[str\]\]: A list where each element is a list of SMILES strings representing a peptide sequence.

### **10\. Full Pipeline Examples**

This section provides examples of how to use the various components of PepFlex to construct a complete peptide screening or evolution pipeline.

#### **Example 1: Custom Mutation Function**

This demonstrates how to define and use a custom mutation rule with the PeptideMutator.

* **custom\_reverse\_segment(smiles\_list: List\[str\], start\_idx: int \= 0, end\_idx: Optional\[int\] \= None) \-\> List\[str\]**  
  * **Description:** A custom mutation rule that reverses a segment of the peptide. This function illustrates how a user can define their own mutation logic.  
  * **Arguments:**  
    * smiles\_list (List\[str\]): The SMILES sequence of the peptide.  
    * start\_idx (int): The starting index of the segment to reverse.  
    * end\_idx (Optional\[int\]): The ending index (exclusive) of the segment to reverse. Defaults to the end of the list.  
  * **Returns:** List\[str\]: The peptide SMILES sequence with the specified segment reversed.

#### **Example 2: Evaluator Pipeline Steps**

These functions are examples of steps that can be included in the evaluation\_pipeline of the Evaluator class.

* **add\_length\_feature(df: pd.DataFrame) \-\> pd.DataFrame**  
  * **Description:** Evaluator pipeline step: Adds a 'length' column to the DataFrame based on smiles\_sequence length.  
  * **Arguments:**  
    * df (pd.DataFrame): The input DataFrame.  
  * **Returns:** pd.DataFrame: The DataFrame with the 'length' column added.  
* **add\_dummy\_score\_feature(df: pd.DataFrame) \-\> pd.DataFrame**  
  * **Description:** Evaluator pipeline step: Adds a 'dummy\_score' column for demonstration. This simulates calculating a score based on peptide properties or external models.  
  * **Arguments:**  
    * df (pd.DataFrame): The input DataFrame.  
  * **Returns:** pd.DataFrame: The DataFrame with the 'dummy\_score' column added.  
* **filter\_by\_length\_in\_df(df: pd.DataFrame, min\_len: int \= 7\) \-\> pd.DataFrame**  
  * **Description:** Evaluator pipeline step: Filters the DataFrame to keep peptides above a minimum length.  
  * **Arguments:**  
    * df (pd.DataFrame): The input DataFrame.  
    * min\_len (int): The minimum length to filter by.  
  * **Returns:** pd.DataFrame: The filtered DataFrame.

#### **Example 3: Ranker Function for Evaluator**

This is an example of a ranker\_function that can be passed to the Evaluator class.

* **rank\_by\_dummy\_score\_and\_reconstruct(df: pd.DataFrame, n\_to\_keep: int \= 20\) \-\> Tuple\[List\['Peptide'\], Optional\[List\[float\]\]\]**  
  * **Description:** Ranker function: Ranks peptides by 'dummy\_score' and reconstructs Peptide objects. Returns the top N peptides and their scores.  
  * **Arguments:**  
    * df (pd.DataFrame): The final processed DataFrame from the evaluation pipeline.  
    * n\_to\_keep (int): The number of top peptides to return.  
  * **Returns:** Tuple\[List\['Peptide'\], Optional\[List\[float\]\]\]: A tuple containing:  
    * A list of Peptide objects, ranked by score.  
    * A list of their corresponding scores.

#### **Example 4: Setting up and Running an Evolutionary Pipeline**

This example demonstrates how to combine the PeptideGenerator, PeptideMutator, Evaluator, and PoolRoundProcessor to run a multi-round evolutionary simulation.  

```
import pandas as pd
import numpy as np  # Needed for np.random.rand
import random
from datetime import datetime
import copy
import json
import uuid
from typing import List, Tuple, Dict, Callable, Optional, Union

# In a real application, you would import directly from your pepflex module:
# from pepflex import (
#     AMINO_ACID_DF, get_3L_from_smiles, get_1L_from_smiles,
#     Peptide, PeptidePoolManager, PeptideMutator, Evaluator, PoolRoundProcessor, PeptideGenerator,
#     add_length_feature, add_dummy_score_feature, filter_by_length_in_df,
#     rank_by_dummy_score_and_reconstruct, peptide_crossover
# )

# 1. Initialize Peptide Generator ( You can use your own - this one is for reference only )
peptide_gen = PeptideGenerator()

# 2. Create an initial pool of peptides
initial_smiles_lists = peptide_gen.generate_random_peptides(num_peptides=50, min_length=5, max_length=15)
initial_pool_manager = PeptidePoolManager()
for i, smiles_list in enumerate(initial_smiles_lists):
    initial_pool_manager.add_peptide(Peptide(smiles_list, peptide_id=f"initial_pep_{i}"))

print(f"Initial pool size: {initial_pool_manager.get_pool_size()}")

# 3. Configure the Mutator
mutator = PeptideMutator()
mutator.add_mutation_rule(mutation_type='n_terminal_addition', probability=0.3)
mutator.add_mutation_rule(mutation_type='inter_mutation', probability=0.5)

# 4. Configure the Evaluator
# Define the evaluation pipeline steps
evaluation_pipeline_steps = [
    add_length_feature,
    add_dummy_score_feature,
    lambda df: filter_by_length_in_df(df, min_len=7)  # Using a lambda for parameter passing
]
# Define the ranker function
ranker = lambda df: rank_by_dummy_score_and_reconstruct(df, n_to_keep=20)

evaluator = Evaluator(evaluation_pipeline=evaluation_pipeline_steps, ranker_function=ranker)

# 5. Set up the PoolRoundProcessor
round_processor = PoolRoundProcessor()

# Set the generation function for replenishment
round_processor.set_generation_function(
    lambda num: [Peptide(s, source_generation_params={"type": "replenishment"})
                 for s in peptide_gen.generate_random_peptides(num, 5, 15)]
)

# Add pipeline steps to the round processor
round_processor.add_pipeline_step(
    step_type='mutation',
    step_function=round_processor._execute_mutation_step,
    name='Apply Mutations',
    mutator=mutator,
    probability_of_application=0.8  # Probability that a given peptide will be mutated
)

round_processor.add_pipeline_step(
    step_type='crossover',
    step_function=round_processor._execute_crossover_step,
    name='Perform Crossover',
    num_crossovers=10,  # Number of crossover events to attempt
    crossover_probability_per_pair=0.7  # Probability that a selected pair will actually crossover
)

round_processor.add_pipeline_step(
    step_type='evaluation',
    step_function=round_processor._execute_evaluation_step,
    name='Evaluate and Rank Peptides',
    evaluator_instance=evaluator
)

round_processor.add_pipeline_step(
    step_type='replenishment',
    step_function=round_processor._execute_replenishment_step,
    name='Replenish Pool',
    target_size=50  # Maintain a pool size of 50
)

round_processor.add_pipeline_step(
    step_type='truncation',
    step_function=round_processor._execute_truncation_step,
    name='Truncate Pool',
    max_size=50  # Truncate to 50 after all operations
)

# 6. Run multiple rounds of evolution
current_pool_manager = initial_pool_manager
all_round_logs_df = pd.DataFrame()

num_evolution_rounds = 3

print("\n--- Starting Evolutionary Simulation ---")
for i in range(num_evolution_rounds):
    print(f"\n===== Running Evolution Round {i+1} =====")
    new_pool_manager, round_logs = round_processor.run_round(current_pool_manager, round_name=f"Round_{i+1}")
    current_pool_manager = new_pool_manager
    all_round_logs_df = pd.concat([all_round_logs_df, round_logs], ignore_index=True)
    print(f"End of Round {i+1}. Current pool size: {current_pool_manager.get_pool_size()}")

print("\n--- Evolutionary Simulation Finished ---")

# 7. Display final results
print("\nFinal Top Peptides:")
final_peptides = current_pool_manager.get_all_peptides()
for peptide in final_peptides[:10]:  # Display top 10 from final pool
    print(f"- ID: {peptide.peptide_id[:8]}..., 1L: {peptide.one_letter_sequence}, "
          f"3L: {peptide.three_letter_sequence}, Length: {peptide.length}")

print("\nEvolutionary Round Logs:")
print(all_round_logs_df)

```
**Explanation of the Example:**

1. **Initialization:**  
   * A PeptideGenerator is created to generate random peptide sequences.  
   * An initial\_pool\_manager is populated with 50 randomly generated Peptide objects.  
2. **Mutator Configuration:**  
   * A PeptideMutator is initialized.  
   * Two mutation rules are added: n\_terminal\_addition (adds an amino acid to the N-terminus) and inter\_mutation (substitutes an amino acid within the sequence). Each has a defined probability of occurring.  
3. **Evaluator Configuration:**  
   * The evaluation\_pipeline\_steps list defines the sequence of operations the Evaluator will perform on the peptide DataFrame. Here, it adds a 'length' column, a 'dummy\_score' (simulating a real scoring function), and then filters peptides based on a minimum length.  
   * The ranker function is set to rank\_by\_dummy\_score\_and\_reconstruct, which sorts peptides by their 'dummy\_score' and returns the top 20\.  
   * An Evaluator instance is created with these pipeline steps and the ranker.  
4. **PoolRoundProcessor Setup:**  
   * A PoolRoundProcessor is initialized.  
   * A generation\_function is set, which the replenishment step will use to create new random peptides if the pool size drops below a target.  
   * Various pipeline steps are added to the round\_processor:  
     * **mutation**: Applies the configured mutations from the mutator to the peptides.  
     * **crossover**: Performs crossover operations between peptides to generate new genetic combinations.  
     * **evaluation**: Runs the Evaluator to score and rank peptides. This step is crucial for selection.  
     * **replenishment**: Adds new randomly generated peptides if the pool size falls below target\_size.  
     * **truncation**: Reduces the pool size to max\_size by keeping the highest-scoring peptides.  
5. **Running Evolutionary Rounds:**  
   * The code then enters a loop to run num\_evolution\_rounds (e.g., 3 rounds).  
   * In each round, round\_processor.run\_round() is called with the current peptide pool.  
   * The run\_round method orchestrates the execution of all defined pipeline steps in order.  
   * The current\_pool\_manager is updated with the output of each round, simulating evolution.  
   * Logs from each round are collected.  
6. **Displaying Results:**  
   * Finally, the example prints the details of the top 10 peptides from the final evolved pool and a DataFrame containing the logs from all evolutionary rounds.

This example provides a hands-on illustration of how to set up and execute a basic peptide evolution simulation using PepFlex's modular components. Users can easily modify the mutation rules, evaluation criteria, and round parameters to design more complex and targeted screening pipelines.




---

### **11\. Core Abstractions (pepflex.core)**

Nothing in this subpackage knows what a peptide or a molecule is. These are the pieces a new chemistry must implement in order to be evolved by the existing engine.

* **class Individual (abstract base class)**  
  * **Description:** Base class for any member of an evolving pool. It holds what is genuinely generic — identity, creation date, lineage history, generation parameters — and leaves everything chemical to the subclasses.  
  * **\_\_init\_\_(self, individual\_id: Optional\[str\] \= None, creation\_date: Optional\[datetime\] \= None, history: Optional\[list\] \= None, source\_generation\_params: Optional\[dict\] \= None)**  
  * **Class attribute ID\_FIELD (str):** The key the identifier is written under by to\_dict and read by from\_dict. Subclasses override it to keep a historical field name: Peptide uses "peptide\_id", Molecule uses "molecule\_id".  
  * **The evolvable state protocol** — the four methods a subclass must supply:  
    * **get\_state(self) \-\> Any** *(abstract)*: Returns the evolvable state — what operators read and write. A list of residue SMILES for a peptide, a canonical SMILES string for a molecule. It must compare with `==` and be accepted back by set\_state, and must be an independent copy where the state is mutable.  
    * **set\_state(self, state: Any)** *(abstract)*: Replaces the evolvable state in place and refreshes any derived representation (1L/3L sequence, cached RDKit molecule, scaffold, InChIKey).  
    * **from\_state(cls, state: Any, \*\*kwargs) \-\> 'Individual'** *(abstract classmethod)*: Builds a new individual from a bare state.  
    * **default\_crossover(cls, state\_a, state\_b, rng \= None) \-\> List\[Any\] (classmethod)**: Recombines two states into zero or more child states. The base implementation raises NotImplementedError, deliberately, so that a subclass which never defined a crossover fails loudly rather than silently doing nothing.  
  * **add\_history\_entry(self, event\_type: str, details: dict)**  
    * **Description:** Appends a timestamped entry to the lineage history. Subclasses can enrich it by overriding \_history\_state\_fields (Peptide records its length before and after).  
  * **to\_dict(self) \-\> Dict** / **from\_dict(cls, data: Dict) \-\> 'Individual' (classmethod)**  
    * **Description:** Serialization. from\_dict accepts the subclass field name, the generic "individual\_id" and the historical "peptide\_id", so files written by any version load.  
  * **Equality and hashing** are by identifier.

* **class PoolManager**  
  * **Description:** Manages a collection of Individual objects, keyed by identifier, with parquet/csv/json serialization. Accepts any Individual subclass, so the same manager holds peptides or small molecules.  
  * **\_\_init\_\_(self, individual\_cls: Optional\[Type\[Individual\]\] \= None)**  
    * **Arguments:** individual\_cls — the class used to rebuild individuals in from\_dataframe. Defaults to the class attribute DEFAULT\_INDIVIDUAL\_CLS, which subclasses set (PeptidePoolManager sets it to Peptide).  
  * **Methods:** new\_empty, add\_individual, get\_individual, get\_all\_individuals, remove\_individual, clear\_pool, get\_pool\_size, to\_dataframe, from\_dataframe, save\_pool, load\_pool. The legacy peptide-named aliases add\_peptide / get\_peptide / get\_all\_peptides / remove\_peptide and the `peptides` property remain available and operate on the same dictionary.  
  * **Raises:** TypeError if a non-Individual is added; ValueError if from\_dataframe has no class to rebuild with.

* **class Operator** *(abstract)*  
  * **Description:** Base of all genetic operators. An operator is a callable taking one or more Individual objects plus a random generator and returning a list of new Individual objects. Its `name` attribute is the registry key and the label written into the history of the individuals it produces.  

* **class Mutator(Operator)** *(abstract)*  
  * **\_\_call\_\_(self, individual: Individual, rng: np.random.Generator, \*\*params) \-\> List\[Individual\]**  
    * **Description:** Applies the mutation to a single individual, which must be treated as read-only. Returns 0..n children.  

* **class Crossover(Operator)** *(abstract)*  
  * **\_\_call\_\_(self, parent\_a: Individual, parent\_b: Individual, rng: np.random.Generator, \*\*params) \-\> List\[Individual\]**  
    * **Description:** Recombines two read-only parents into 0..n children.  

Two conventions are mandatory for every implementation, and they are the reason the molecule module works at all:

1. **Operators return a list, possibly empty.** Operator failure is a normal outcome, not an exception. A graph crossover routinely fails to produce a sanitizable product, or yields anywhere from 0 to 4 children. Raise only for programming errors (bad parameters, wrong types), never for "the chemistry did not work out".
2. **Randomness is explicit.** Every operator receives a numpy.random.Generator and must draw all its random numbers from it. The global `random` module must not be used, because published results have to be reproducible from a single seed.

* **class OperatorRegistry**  
  * **Description:** A simple name-keyed registry so a pipeline can refer to an operator by string from a configuration file, mirroring the way PeptideMutator.add\_mutation\_rule already accepts either a string or a callable.  
  * **Methods:** register(key, operator, overwrite=False), unregister(key), get(key), resolve(operator) — accepting a name or any callable and always returning something callable — names(), plus `in` and `len`.  
* **OPERATOR\_REGISTRY**  
  * **Description:** The process-wide default registry. Importing `pepflex.molecule` registers all **25** molecule operators into it, and importing `pepflex.peptide.macrocycle` adds 3 more, for **28** in total. Their keys are listed in MOLECULE\_OPERATOR\_NAMES, and per family in GRAPH\_OPERATOR\_NAMES (11), SCAFFOLD\_OPERATOR\_NAMES (6), SELFIES\_OPERATOR\_NAMES (2), CREM\_OPERATOR\_NAMES (3), SHAPE\_OPERATOR\_NAMES (1) and REACTION\_OPERATOR\_NAMES (2), with MACROCYCLE\_OPERATOR\_NAMES (3) in the peptide package. **From 0.1.0 these string keys are a public interface**: configuration files name them, so renaming one is a breaking change. `pepflex list-operators` prints them.

### **12\. Molecule Class (pepflex.molecule)**

Where a Peptide carries a list, a Molecule carries a graph, and that difference drives the design.

* **canonical\_smiles(smiles: str) \-\> str**  
  * **Description:** Converts a SMILES string to its canonical RDKit form.  
  * **Returns:** str: The canonical SMILES, or an **empty string** if the input is not parseable or RDKit is unavailable. It does not raise.

* **class Molecule(Individual)**  
  * **Description:** A small organic molecule stored as a canonical SMILES string. The evolvable state **is** that string, so every graph operator consumes and produces plain strings and the framework never moves RDKit objects around — which matters because the round processor deep-copies the whole population once per round.  
  * **\_\_init\_\_(self, smiles: str, molecule\_id: Optional\[str\] \= None, creation\_date \= None, history: Optional\[list\] \= None, source\_generation\_params: Optional\[dict\] \= None, canonicalize: bool \= True, individual\_id: Optional\[str\] \= None)**  
    * **Arguments:**  
      * smiles (str): The SMILES string. An unparseable input yields an empty state and a logged warning rather than an exception.  
      * canonicalize (bool): Pass False only when the caller has already canonicalized, to skip a redundant parse in a hot loop.  
      * molecule\_id / individual\_id: molecule\_id wins if both are given.  
  * **Properties (all cached, all invalidated by set\_state):**  
    * **mol** \-\> Optional\[Chem.Mol\]: The RDKit molecule, parsed lazily and cached. **Never serialized.** None if the SMILES is invalid.  
    * **is\_valid** \-\> bool: Whether RDKit can build a molecule from the stored SMILES.  
    * **scaffold** \-\> str: The Bemis-Murcko scaffold as canonical SMILES, or "" if unavailable. This is what scaffold-hopping operators mutate and what scaffold protection freezes.  
    * **inchikey** \-\> str: The InChIKey — **the deduplication key for a pool**. A GA regenerates the same structures constantly; keying an oracle cache on this is the single largest available performance win.  
    * **num\_heavy\_atoms** \-\> int: Non-hydrogen atom count, 0 if invalid. The usual size guard.  
    * **molecule\_id** \-\> str: Alias of individual\_id.  
  * **State protocol:** get\_state returns the canonical SMILES; set\_state replaces it and drops every cache; from\_state builds a new Molecule; **default\_crossover** delegates to graph\_crossover and may legitimately return an empty list.  
  * **Serialization:** to\_dict writes smiles, scaffold, inchikey and num\_heavy\_atoms — the cheap derived descriptors are included because they are useful in an exported DataFrame and in the filter steps.

### **13\. Graph-GA Operators (pepflex.molecule.graph\_ops)**

A clean-room reimplementation of the graph-based genetic algorithm of Jensen, *Chem. Sci.* 2019, 10, 3567, written from the published method. Every transformation is an RDKit reaction SMARTS; every attempt is sanitized and silently dropped on failure, logging at debug level. **Failure is an ordinary outcome and is not warned about.** The rate is per operator and per molecule rather than a single band -- measured success spans 0.48 to 1.00, and an operator returning nothing is often structurally correct (`bond_order_change` has no changeable bond on benzene, since its rules all name an explicit bond order that SMARTS cannot match against an aromatic bond).

All state-level functions share one of two signatures and return a list of canonical SMILES, possibly empty:

```
mutation:  (smiles: str, rng: np.random.Generator, **params) -> List[str]
crossover: (smiles_a: str, smiles_b: str, rng: np.random.Generator, **params) -> List[str]
```

* **Crossover:**  
  * **crossover\_nonring(smiles\_a, smiles\_b, rng, \*\*params)** — cuts one acyclic bond in each parent and recombines the halves.  
  * **crossover\_ring(smiles\_a, smiles\_b, rng, \*\*params)** — recombines the ring systems of the two parents. This is the delicate part, and it is what lets the GA create new ring systems rather than only shuffle existing ones.  
  * **graph\_crossover(smiles\_a, smiles\_b, rng, \*\*params)** — the combined operator; this is what Molecule.default\_crossover calls.  
* **Mutation (seven operators):** **atom\_insertion**, **atom\_deletion**, **atom\_substitution** (respecting valence), **bond\_order\_change** (non-aromatic bonds only), **ring\_bond\_change** (opens and closes rings), **append\_fragment** and **delete\_fragment** (grafting from a list of generic building blocks).  
* **graph\_mutate(smiles, rng, \*\*params)**  
  * **Description:** Draws one of the seven mutations at random and applies it; if it yields nothing, up to `n_tries` operators are tried in total before giving up.  
  * **Parameters:** `operators` (sequence of operator names, defaulting to MUTATION\_OPERATORS), `weights` (one non-negative weight per operator, positive sum), `n_tries` (default 3), plus the size guards `min_heavy_atoms` / `max_heavy_atoms`.  
  * **Raises:** KeyError if `operators` names an operator that does not exist, and ValueError on malformed weights — those are configuration errors, not chemistry failures, so they raise.  
* **Inspectable rule tables:** **CUT\_REACTIONS**, **JOIN\_REACTIONS**, **MUTATION\_REACTIONS**, **BUILDING\_BLOCKS** and **MUTATION\_OPERATORS** are module-level and overridable.  
* **DEFAULT\_MIN\_HEAVY\_ATOMS \= 8**, **DEFAULT\_MAX\_HEAVY\_ATOMS \= 40**.  
* **class GraphMutator(Mutator)** / **class GraphCrossover(Crossover)**  
  * **Description:** Lift a state-level function to Molecule objects, which is the signature the round pipeline and the registry expect. Children carry their parent's identifier in source\_generation\_params and a history entry naming the operator.  
  * **GraphMutator.\_\_init\_\_(self, function, name \= None, rng \= None, \*\*default\_params)**; **GraphMutator.apply\_mutations(self, state: str) \-\> str** adapts the operator to the round processor's mutation step, returning the first product or the unchanged state on failure.  
* **register\_graph\_operators(registry \= OPERATOR\_REGISTRY, overwrite \= True) \-\> List\[str\]** — called at import time; the resulting keys are in **REGISTERED\_OPERATORS**.

### **14\. Scaffold Hopping (pepflex.molecule.scaffold\_ops)**

Operators mapped one-to-one onto the four-degree classification of Sun et al., *Drug Discov. Today* 2012, 17, 44–57, so the name tells you how large a structural jump is attempted.

> **The fourth degree now lives in `shape_ops` (section 24.3), not here, and it is partial.** A true topology-based hop is defined by 3D shape and pharmacophore similarity between cores of different connectivity; `topology_hop` now measures exactly that, enforcing high 3D *and* low 2D similarity, but its candidates come from a random walk over the registered 2D operators, so it re-scores a 2D neighbourhood rather than searching chemical space. **Nothing in *this* module measures anything three-dimensional, and `ring\_system\_swap\_2d` remains a declared 2D surrogate only**: it exchanges one ring system for another of comparable heavy-atom size and the same attachment pattern from a hand-curated table of literature surrogates. It never measures a shape, a volume or a pharmacophore, and cannot discover a topology that is not already in its table. **Do not report it as fourth-degree scaffold hopping.**

* **heterocycle\_swap(smiles, rng, \*\*params)** — **1st degree.** Exchanges a core ring for a ring bioisostere (pyridine ↔ pyrimidine ↔ pyrazine, phenyl ↔ thiophene). Ring count is preserved; only ring composition and size change.  
* **ring\_open(smiles, rng, \*\*params)** / **ring\_close(smiles, rng, \*\*params)** — **2nd degree.** Modulate conformational rigidity, directed at the Murcko scaffold's ring systems rather than at an arbitrary bond.  
* **peptidomimetic\_swap(smiles, rng, \*\*params)** — **3rd degree, and the bridge to the peptide module.** Replaces a backbone amide with a classical bioisostere: 1,2,3-triazole, olefin, sulfonamide, ester, retro-amide, N-methyl amide. Because a peptide assembled by assemble\_peptide is just a molecule, its SMILES can be handed here directly and the product evolved on by the small-molecule operators.  
* **ring\_system\_swap\_2d(smiles, rng, \*\*params)** — the declared 2D surrogate described in the warning above.  
* **decorate\_scaffold(smiles, rng, \*\*params)** — **constant-scaffold hit optimization**, the operation most used in practice. Freezes the Bemis-Murcko scaffold and mutates only the substituents. The contract is **verified, not assumed**: every candidate's scaffold is recomputed and compared with the parent's, and any product whose scaffold differs is discarded. A molecule with no ring has no scaffold to freeze and returns nothing rather than silently decorating a chain. Note that adding a substituent to a core atom preserves the Murcko scaffold by construction, since the scaffold definition strips substituents; such products are accepted, correctly.  
* **Common parameters:** `n_products` (maximum products, default 1), `rules` / `rule_names` (override or restrict the table — rule\_names raises KeyError on an unknown name), `max_heavy_atoms` / `min_heavy_atoms`.  
* **Products** are canonicalized, deduplicated, required to be a single connected fragment, required to satisfy the heavy-atom guards, and **required to differ from the input**: a swap that returns its input is a bug, not a result.  
* **scaffold\_atom\_indices(mol)** — the indices of the atoms belonging to the Bemis-Murcko scaffold.  
* **Rule tables (module-level, documented, user-overridable):** **RING\_BIOISOSTERE\_RULES**, **PEPTIDOMIMETIC\_RULES**, **RING\_SYSTEM\_SURROGATE\_RULES\_2D**, **DECORATION\_RULES**, **RING\_OPEN\_RULES**, **RING\_CLOSE\_RULES**, each a list of **ScaffoldRule** (name, smarts, degree, description, reset\_implicit\_h). **They are a curated starting set, not an exhaustive enumeration** — bioisostere compilations run to hundreds of ring pairs, and serious work should extend them or pair them with a data-driven source such as CReM.  
* **Operator classes:** HeterocycleSwap, RingOpen, RingClose, PeptidomimeticSwap, RingSystemSwap2D, DecorateScaffold — registered at import under the names in **SCAFFOLD\_OPERATOR\_NAMES**.

### **15\. SELFIES / STONED Operators (pepflex.molecule.selfies\_ops) \[extra: selfies\]**

Implements the STONED approach of Nigam et al., *Chem. Sci.* 2021, 12, 7079, over the SELFIES representation of Krenn et al., *Mach. Learn.: Sci. Technol.* 2020, 1, 045024. Because every well-formed SELFIES string decodes to a valid molecule, these operators have **no sanitization failure rate at all**.

> **SELFIES mutations guarantee validity, not chemical reasonableness.** A single token change can produce a strained bridgehead, a peroxide or a cumulated diene — parseable, sanitizable, and not a molecule anyone would order. Run the filters of section 17 over everything these operators produce.

* **selfies\_point\_mutation(smiles, rng, n\_children: int \= 1, kinds \= MUTATION\_KINDS, max\_attempts\_per\_child: int \= 20, allow\_parent: bool \= False, extra\_tokens \= (), \*\*params) \-\> List\[str\]**  
  * **Description:** Replaces, inserts or deletes one SELFIES token.  
* **selfies\_interpolate(smiles\_a, smiles\_b, rng, n\_children: Optional\[int\] \= None, include\_endpoints: bool \= False, \*\*params) \-\> List\[str\]**  
  * **Description:** Walks a chemical path from one molecule to another through SELFIES space. Every point on the path is a valid molecule sharing features of both parents — a crossover obtained without any graph surgery.  
* **Helpers:** **smiles\_to\_selfies\_tokens**, **tokens\_to\_smiles**, **selfies\_alphabet(extra\_tokens \= ())**, **selfies\_available() \-\> bool**, **require\_selfies()** (raises an actionable ImportError), **SELFIES\_INSTALL\_HINT**.  
* **Operator classes:** SelfiesPointMutator, SelfiesInterpolationCrossover.  
* **Dependency:** imported lazily inside the operators, never at module import, so `import pepflex.molecule.selfies_ops` succeeds without the extra and only calling an operator fails.

### **16\. CReM Operators (pepflex.molecule.crem\_ops) \[extra: crem\]**

Fragment replacement in matched chemical context, after Polishchuk, *J. Cheminform.* 2020, 12, 28. Products are valid by construction and far more plausibly synthesizable, because every substitution has a literature precedent behind it. This is the synthesizability route of the module.

* **crem\_mutate(smiles, db\_name, rng \= None, protect\_scaffold: bool \= False, protected\_ids \= None, max\_products \= None, radius: int \= 3, min\_size: int \= 0, max\_size: int \= 10, min\_inc: int \= \-2, max\_inc: int \= 2, max\_replacements \= None, \*\*crem\_kwargs)** — replaces a fragment with a contextually interchangeable one.  
* **crem\_grow(smiles, db\_name, ..., min\_atoms: int \= 1, max\_atoms: int \= 2, ...)** — attaches a new fragment at a hydrogen position.  
* **crem\_link(smiles\_a, smiles\_b, db\_name, ..., protected\_ids\_1, protected\_ids\_2, dist \= None, ...)** — joins two molecules through a linker fragment.  
* **crem\_make\_cycle(smiles, db\_name, ..., ring\_size \= None, min\_atoms: int \= 1, max\_atoms: int \= 10, ...)** — closes a new ring between two positions.  
* **Scaffold protection is first class.** Pass `protect_scaffold=True` and the parent's Bemis-Murcko scaffold is matched back onto the parent's atoms and handed to CReM as `protected_ids`; CReM then leaves those atoms alone and mutates only the decoration. **scaffold\_atom\_indices(molecule, strict=False)** and **decoration\_atom\_indices(molecule)** expose the two index sets directly.  
* **db\_name is a required argument with no default.** CReM needs a multi-gigabyte SQLite fragment database which this package neither ships nor downloads; a silent default would be a silent wrong answer. Download a precompiled ChEMBL database from the CReM project (<https://github.com/DrrDom/crem>) or build one with its fragmentation tools. Passing a path that does not exist raises an actionable **FileNotFoundError** naming the path and pointing at that project.  
* **Helpers:** **crem\_available() \-\> bool**, **require\_crem()**, **CREM\_INSTALL\_HINT**.  
* **Operator classes:** CremMutator, CremGrowMutator, CremMakeCycleMutator, registered as "crem\_mutate", "crem\_grow" and "crem\_make\_cycle".

### **17\. Filters and Guard Rails (pepflex.molecule.filters)**

An unconstrained molecular GA drifts toward large, greasy, unsynthesizable structures. This module is the counterweight, in two layers over one chemistry.

**Layer 1 — predicates** (`smiles_or_Molecule_or_Mol -> bool`), cheap enough to call inside an operator loop:

* **is\_valid(obj)**, **is\_single\_fragment(obj)** — parseable, and one connected component (no salts or mixtures).  
* **in\_heavy\_atom\_range(obj, min\_heavy\_atoms \= 8, max\_heavy\_atoms \= 40)**.  
* **passes\_property\_profile(obj, profile \= DEFAULT\_PROFILE)**.  
* **passes\_sa\_score(obj, max\_sa\_score \= 6.0)** — the synthetic accessibility score of Ertl & Schuffenhauer, *J. Cheminform.* 2009, 1, 8, reached through RDKit's own Contrib implementation.  
* **passes\_structural\_alerts(obj, catalogs \= DEFAULT\_ALERT\_CATALOGS)** and **structural\_alerts(obj, catalogs)**, which lists the alerts matched. Catalogs come from RDKit's FilterCatalog, so no substructure SMARTS are vendored here. Available names: PAINS, PAINS\_A, PAINS\_B, PAINS\_C, BRENK, NIH, ZINC.  
* **Helpers:** **to\_mol(obj)**, **compute\_properties(obj)**, **sa\_score(obj)**, **sa\_score\_available()**, **inchikey\_of(obj)**.

* **class PropertyProfile** — an overridable set of physicochemical bounds (molecular\_weight, clogp, hbd, hba, tpsa, rotatable\_bonds), with **bounds()**, **with\_bounds(\*\*overrides)** and **violations(properties)**. Shipped profiles: **DEFAULT\_PROFILE** (MW 100–500, clogP −2–5, HBD 0–5, HBA 0–10, TPSA 0–140, RotB 0–10), **FRAGMENT\_PROFILE**, **LEAD\_LIKE\_PROFILE**. A campaign targeting fragments differs from one targeting lead-like matter by a single argument.  
* **class UniquenessFilter** — a stateful predicate accepting each InChIKey only once, with **reset()**.  
* **class FilterPipeline** — an ordered chain of named predicates that counts what each one rejects, with **add(name, predicate)**, **filter(objects)**, **reset\_counts()** and **report()**. The counting matters: a GA that suddenly produces nothing is otherwise impossible to debug.  
* **default\_filter\_pipeline(...)** — builds the recommended chain, cheapest filter first.

**Layer 2 — Evaluator steps** (`DataFrame -> DataFrame`). This is the key observation of the whole module: an Evaluator step **is** a `DataFrame -> DataFrame` callable, so a filter is already a valid pipeline step and **no parallel filtering machinery is needed**. Every step logs how many rows it dropped.

* **validity\_step(smiles\_column \= 'smiles', require\_single\_fragment \= True)**  
* **heavy\_atom\_step(min\_heavy\_atoms \= 8, max\_heavy\_atoms \= 40, smiles\_column \= 'smiles')**  
* **property\_step(profile \= DEFAULT\_PROFILE, smiles\_column \= 'smiles')**  
* **sa\_score\_step(max\_sa\_score \= 6.0, smiles\_column \= 'smiles')**  
* **structural\_alert\_step(catalogs \= DEFAULT\_ALERT\_CATALOGS, smiles\_column \= 'smiles')**  
* **uniqueness\_step(smiles\_column \= 'smiles', inchikey\_column \= 'inchikey', keep \= 'first', seen\_inchikeys \= None)**  
* **make\_dataframe\_step(predicate, step\_name, smiles\_column \= 'smiles', \*\*predicate\_kwargs)** — turns any single-molecule predicate of your own into a pipeline step.  
* **default\_filter\_steps(profile \= DEFAULT\_PROFILE, min\_heavy\_atoms \= 8, max\_heavy\_atoms \= 40, max\_sa\_score \= 6.0, alert\_catalogs \= DEFAULT\_ALERT\_CATALOGS, unique \= True, smiles\_column \= 'smiles')** — returns the six steps in the order an Evaluator should run them: validity and single fragment, heavy atoms, properties, SA score, alerts, uniqueness. Prepend the result to your own scoring steps.

Two defaults are chosen rather than inherited. The heavy-atom window is 8–40, matching the design target of "a few aromatic rings at most". And **DEFAULT\_ALERT\_CATALOGS is ("PAINS",) only — BRENK is deliberately excluded**: it is a screening-library cleanliness filter and it flags approved drugs (aspirin fails on `phenol_ester`, paracetamol on `hydroquinone`). Enable it when building a screening deck; leave it off when optimizing a known drug.

### **18\. Score Caching and Scoring Steps (pepflex.core.cache, pepflex.core.scoring)**

Nothing here imports RDKit. The key function is the plug that keeps `core` chemistry-agnostic, exactly as `Mutator.individual_cls` is.

* **state\_key(individual) \-\> str**
  * **Description:** The default key function. Serializes whatever `get_state()` returns into an exact string. Works for any Individual.
* **attribute\_key(attribute: str, fallback: Optional\[Callable\] \= state\_key) \-\> Callable**
  * **Description:** Returns a key function reading a named identity attribute — `attribute_key("inchikey")` is the molecular case. Falls back to `fallback` when the attribute is absent or empty, so a mixed pool does not raise.
* **oracle\_fingerprint(scoring\_function \= None, version: Optional\[str\] \= None, extra \= None) \-\> str**
  * **Description:** A stamp identifying the scoring function that fills a cache, taken from its **source text**.
  * **The limit, which must be understood before relying on it:** source text cannot see new model weights, a re-trained checkpoint, a changed docking grid or a different receptor. Your Python is byte-identical and the answers differ, and the fingerprint will accept the stale file. **`version=` exists for exactly this** — pass anything identifying what the source cannot see. `extra=` takes arbitrary JSON-serializable context.
* **class CacheStats**
  * **Description:** `hits`, `misses`, `evictions`, `stores`, `invalidations`, `size`, `max_size`, plus the derived `lookups` and `hit_rate` properties and `as_dict()`. Without these nobody can tell a cache that is saving 90% of a run from one saving nothing.
* **class ScoreCache**
  * **\_\_init\_\_(self, max\_size: int \= DEFAULT\_CACHE\_SIZE, key\_function: Callable \= state\_key, enabled: bool \= True, oracle\_id: Optional\[str\] \= None, path: Optional\[str\] \= None)**
  * **Description:** A bounded, exact, optionally persistent map from structure to score. **The key is exact** — an InChIKey, a residue sequence or a canonical SMILES state, never a fingerprint and never a rounded property, because a cache returning a near-miss corrupts a study invisibly. **The bound is explicit**: `max_size` entries, least-recently-used eviction.
  * **Lookup:** `key_for(individual)`, `get(key)`, `get_individual(individual)`, `peek(key, default=MISS)`, `lookup_many(keys)`, `keys()`. A miss returns the **`MISS` sentinel**, not `None`, because `None` is a perfectly good cached score.
  * **Insertion:** `put(key, value)`, `put_individual(individual, value)`, `update(mapping)`.
  * **Lifecycle:** `clear()`, `invalidate()`, `reset_stats()`.
  * **Persistence:** `to_payload()`, `save(path=None)`, `flush()`, `load(path, oracle_id=None, on_oracle_mismatch='raise', merge=False)`. **JSON, never pickle** — a cache file is the kind of thing people mail each other, and a pickle is a code-execution hazard that also breaks when classes change shape.
  * **Raises:** **StaleCacheError** when a file was filled by a different scoring function (the default `on_oracle_mismatch='raise'`); **CacheFormatError** when a file is not a PepFlex cache or is of a future version.

* **batch\_native(function) \-\> function**
  * **Description:** Marks a scoring function as wanting *all* the inputs at once and returning *all* the scores, instead of being mapped row by row. An ML model is many times faster per molecule in a batch of 500 than in 500 calls, and the pipeline already has the batch in hand. `is_batch_native(f)` reports the flag; `BATCH_NATIVE_ATTRIBUTE` is the attribute name.
* **scoring\_step(score\_function, input\_column: str, output\_column: str \= 'score', key\_column: Optional\[str\] \= None, cache: Optional\[ScoreCache\] \= None, batch: Optional\[bool\] \= None, n\_jobs: Optional\[int\] \= 1, backend: str \= 'loky', name: Optional\[str\] \= None) \-\> Callable\[\[DataFrame\], DataFrame\]**
  * **Description:** Builds an Evaluator step that composes the three optimisations in the order that saves the most work: **the cache is consulted first, duplicates *within* the batch are collapsed second, and only the remaining distinct unknown structures reach the oracle** — once each, in one batch, optionally in parallel.
  * **Note on measuring it:** because duplicates within a batch are collapsed, a benchmark built from repeated inputs measures the deduplication, not the oracle or the parallelism. Use distinct inputs.
* **resolve\_scores(...)**, **effective\_n\_jobs(n)**, **check\_picklable(f, role)** — re-exported helpers; see section 19.

**Relationship to the uniqueness filters (section 17).** `UniquenessFilter` and `uniqueness_step` deduplicate *within* one pool: they **drop rows**, so 500 individuals with 120 repeats become 380. This module deduplicates *across time*: it **keeps every row** and merely declines to call the oracle twice for the same structure, whether the repeat is in this generation or was first seen forty generations ago. They compose; use both.

### **19\. Parallelism (pepflex.core.parallel)**

**Serial is the default everywhere.** Spawning processes to run a fast oracle costs more than it saves. Measured on two cores with 100 distinct inputs: a 20 ms/call oracle gained 1.66×, a microsecond oracle was **15× slower**. Graph-GA operator parallelism was slower than serial at both population 120 and population 1000 on the same box. Measure before switching it on.

* **spawn\_child\_seeds(seed, n) \-\> List\[int\]**
  * **Description:** Derives provably independent child streams from one parent seed with `numpy.random.SeedSequence.spawn`. Each unit of work gets a stream **keyed to its position in the population**, never to which worker picked it up or in what order work completed — which is what makes a parallel run bit-identical to a serial one at the same seed, and `n_jobs=2` identical to `n_jobs=8`.
* **effective\_n\_jobs(n\_jobs) \-\> int**
  * **Description:** Resolves `None` and negative counts against the machine, the way joblib does.
* **check\_picklable(function, role: str \= 'function')**
  * **Description:** Called *before* dispatch by every parallel entry point. **Raises UnpicklableFunctionError**, naming the object and what to do about it, instead of letting an inscrutable `PicklingError` come back from a pool that has already started.
* **parallel\_map(function, items, n\_jobs \= 1, backend \= 'loky', batch\_size \= 'auto', verbose \= 0, check: bool \= True, role \= 'function') \-\> List**
  * **Description:** The general dispatcher. `n_jobs=1` runs in-process with no joblib involvement at all.
* **parallel\_mutation\_step(mutator\_factory: Callable\[\[Generator\], Any\], probability\_of\_application: float \= 1.0, seed: Optional\[int\] \= None, n\_jobs: Optional\[int\] \= 1, elitist: bool \= True, backend \= 'loky', name \= 'parallel\_mutation') \-\> Callable\[\[List\], List\]**
  * **Description:** A `custom` pipeline step that generates offspring across processes. Note the **factory**: the mutator is built *inside* the worker, so a mutator holding a CReM database handle or a loaded model never crosses a process boundary.
  * **Raises:** **IrreproducibleParallelError** when `n_jobs != 1` and `seed is None`. That configuration would make the draws depend on consumption order, so it is **refused** rather than quietly producing an unreproducible number.

**The three real failure modes, all handled rather than documented away:**

1. **Unpicklable callables** — lambdas, closures, functions defined inside functions. Caught up front by `check_picklable`.
2. **The random stream** — handled by `SeedSequence.spawn` keyed to position, with the seedless parallel case refused.
3. **RDKit `Mol` objects** — **nothing in this module ever sends one to a worker.** A `Mol` pickles only through RDKit's own serializer, drops properties and conformers unless explicitly enabled, and is expensive to move. Every entry point ships the *evolvable state* and the worker parses it locally. That is the reason `Molecule` keeps the canonical SMILES as the truth and the `Mol` as a lazy cache.

### **20\. Multi-Objective Ranking (pepflex.core.pareto, pepflex.molecule.objectives)**

The maths operates on plain `(n, m)` arrays and knows no chemistry; `ParetoRanker` is the framework glue; the descriptors live in the molecule package because `core` must import with no RDKit at all.

* **Constants:** `MAXIMIZE = 'max'`, `MINIMIZE = 'min'`, `NAN_POLICIES = ('worst', 'drop', 'raise')`, `SCORE_MODES = ('fitness', 'front', 'rank')`, `HYPERVOLUME_MAX_DIM = 3`.
* **normalize\_directions(directions, n\_objectives)**, **dominates(a, b, directions \= MAXIMIZE)** — the primitives.
* **non\_dominated\_sort(objectives, directions \= MAXIMIZE, nan\_policy \= 'worst') \-\> ndarray**
  * **Description:** Front index per row, 0 being non-dominated.
* **crowding\_distance(objectives, front\_indices \= None) \-\> ndarray** — the NSGA-II within-front tie-break. Rows holding NaN get 0.0: they carry no reliable spread information and must not be protected as boundary points.
* **pareto\_front(objectives, ...)** / **pareto\_front\_indices(objectives, ...)** — front 0.
* **hypervolume(points, reference, directions \= MAXIMIZE, nan\_policy \= 'worst') \-\> float**
  * **Description:** The run-quality indicator to plot instead of the ranker's score.
  * **Raises: NotImplementedError beyond three objectives** — *"hypervolume is implemented exactly for up to 3 objectives; got 4. Use a dedicated indicator package (or report the per-objective fronts) for higher dimensions rather than trusting an approximation here."* This is deliberate: approximate estimators exist and are useful, but shipping one under an exact indicator's name would mean a number in somebody's paper was an estimate they never chose.
* **class ParetoRanker**
  * **\_\_init\_\_(self, objectives, individual\_factory, n\_to\_keep \= None, score\_mode \= 'fitness', nan\_policy \= 'worst', missing\_column\_policy \= 'raise')**
  * **Description:** Reads the objective columns out of the evaluator's final frame, rebuilds the individuals and emits the `(ranked_individuals, scores)` pair the Evaluator contract asks for. `columns`, `directions`, `objective_matrix(df)` and `rank_frame(df)` are the inspectable pieces.

> **The emitted score is a rank artefact, not a property.** `score = -front_index + crowding_fraction`. It is dimensionless, bounded above by `+1` and below by minus the number of fronts, and comparable **only within one generation**. A score of `-0.1` in generation 5 means "non-dominated, in a crowded part of the front", not "better than the `-1.2` of generation 4". Consequently **a "best score per generation" log under a Pareto ranker is flat forever**, because the best individual is always in front 0 — nothing is broken, the number simply cannot express progress. Plot the objectives, or `hypervolume` of front 0.

**The NaN policy and why it matters.** In IEEE arithmetic every comparison with NaN is `False`, so a failed oracle call writing a NaN produces a row that dominates nothing *and is dominated by nothing* — landing it in front 0 and ranking a scoring failure among your best molecules. The behaviour is therefore explicit: `"worst"` (default) makes a NaN row dominated by every finite row, so such rows collect in one front after every finite front and are culled first; `"drop"` gives them front index `-1` and excludes them from the sort; `"raise"` raises a ValueError naming the offending rows. **`±inf` is not NaN** — it is an ordinary extreme value and compares normally.

**`pepflex.molecule.objectives`** supplies the chemistry half. Descriptors are **reused, not recomputed**: `compute_properties` already computes the eight property descriptors in a single RDKit parse and `sa_score` already wraps the Ertl-Schuffenhauer scorer, so this module calls those, adds only QED, and memoises per SMILES within one step call.

* **qed\_score(obj)**, **compute\_objective\_values(obj, names \= DESCRIPTOR\_NAMES)**
* **descriptor\_step(names \= DESCRIPTOR\_NAMES, smiles\_column \= 'smiles', step\_name \= 'molecular\_descriptors', overwrite \= False)** — the DataFrame → DataFrame step.
* **molecular\_objectives(maximize \= (), minimize \= (), names \= None)** — the objective specs.
* **molecular\_pareto\_ranker(...)** and **molecular\_pareto\_evaluation(maximize \= (), minimize \= (), names \= None, extra\_steps \= (), smiles\_column \= 'smiles', n\_to\_keep \= None, score\_mode \= 'fitness', nan\_policy \= 'worst', individual\_factory \= None)** — the latter returns `(steps, ranker)`, both halves of an Evaluator at once.

### **21\. Diversity-Aware Selection (pepflex.core.diversity, pepflex.molecule.diversity\_keys)**

Both niching and fitness sharing are driven by one abstraction: a **diversity key**, a callable `individual -> hashable`.

* **hashable(value)**, **state\_key(individual)** — the chemistry-free default, which groups by the evolvable state, so out of the box a quota caps *clones*.
* **group\_by\_key(individuals, key\_function \= None) \-\> Dict\[Hashable, List\]**
* **count\_distinct\_keys(individuals, key\_function \= None) \-\> int** — what the provenance trajectory counts with.
* **apply\_diversity\_quota(individuals, scores, max\_size, quota, key\_function \= None, backfill \= 'score') \-\> List**
  * **Description:** Caps how many of any one group survive. The quota caps *how many*, never *which*: within a group the best by score are kept.
  * **BACKFILL\_MODES \= ('score', 'none', 'round\_robin')** — a quota of *q* over *g* groups fills only *q × g* slots, so the leftovers are a real decision. `'score'` (default) fills the rest by score and logs that some groups ended above quota, making the quota a *pressure* rather than a cap and keeping the pool at `max_size`; `'none'` makes it a hard constraint and lets the pool shrink; `'round_robin'` walks the groups.
* **shared\_fitness(scores, individuals, key\_function \= None, alpha: float \= 1.0) \-\> List\[float\]**
  * **Description:** Classical Goldberg-Richardson fitness sharing, **shipped but never enabled by default**, to be applied to the scores *before* ranking. The reason it is opt-in is that it **rewrites the score** — in a framework whose scores come from a docking oracle or a Pareto rank, silently discounting one because its neighbourhood is crowded means the number in your results table is no longer the number your oracle returned. It also needs a niche radius the result is famously sensitive to. A quota changes only which individuals are kept, never what they are worth, has one integer to tune, is exact rather than approximate, and costs one dictionary pass.

**Precedence on the truncation step: elites first, and elites are exempt from the quota.** The top `elite_size` individuals are kept whatever their group and do **not** consume their group's allowance, because a guarantee about the best individuals would be worthless if a quota could override it.

**`pepflex.molecule.diversity_keys`** supplies the chemistry-aware keys. All are cheap: `scaffold_key` reads `Molecule.scaffold`, which is computed once per state and cached until `set_state` invalidates it.

| Key | Groups together |
|---|---|
| **scaffold\_key** | A Bemis-Murcko framework. The default answer to "the pool collapsed onto one core". |
| **generic\_scaffold\_key** | A framework *topology* — every atom carbon, every bond single — so pyridine and benzene group together. Coarser; forces genuinely different shapes. |
| **inchikey\_key** | Exact duplicates, stereochemistry included. A quota of 1 is a deduplication pass. |
| **inchikey\_skeleton\_key** | Stereoisomers and tautomer-equivalent forms of one connectivity. |
| **ring\_count\_key** | Same number of rings. Very coarse; useful as a secondary quota. |

> **The acyclic-scaffold trap.** An acyclic molecule has an **empty** Murcko scaffold, so every acyclic molecule would share one group and a quota of 2 would wipe out all but two of them. **Every key here therefore degrades to `state_key`** rather than returning the empty scaffold — as it does for an individual that is not a `Molecule` or whose SMILES does not parse. A mixed or partly broken pool is grouped conservatively instead of aborting the round, and an all-alkane population (the GuacaMol isomer tasks) is not collapsed.

### **22\. Checkpointing (pepflex.core.checkpoint)**

> **The contract: you reconstruct the pipeline; the checkpoint restores the population and the generator into it.** A pipeline holds callables — bound methods, operator instances carrying RDKit reaction objects, ranker functions, your lambdas — and pretending to serialize them would produce checkpoints that load and are wrong.

A checkpoint is a **directory**, with **no pickle anywhere**: `manifest.json` (plain JSON, so a failed run is inspectable with `cat` and a corrupted field fixable by hand), `pool.<ext>`, and `round_logs.csv` if any. Manifest keys: `format_version`, `individual_class`, `last_selection_scores`, `metadata`, `pipeline_fingerprint`, `pool_file`, `pool_format`, `pool_manager_class`, `pool_size`, `rng_state`, `round_counter`, `round_log_rows`, `written_at`.

* **save\_checkpoint(path: str, processor, pool\_manager, \*, pool\_format: str \= 'json', metadata: Optional\[Dict\] \= None) \-\> str**
  * **Description:** Writes the population, the exact `rng.bit_generator.state`, the round counter, the last selection scores and the cumulative logs.
  * **Parquet is never required.** `pool_format` defaults to `'json'`, which pandas writes with nothing extra, because **checkpointing must not depend on an extra**. Ask for `'parquet'` without `pepflex[parquet]` installed and the pool is written as JSON instead **with the fallback recorded in `pool_format` in the manifest**, so what you read back always matches what is on disk. Accepts `'json'`, `'csv'`, `'parquet'`; anything else raises ValueError.
* **read\_manifest(path) \-\> Dict** — inspect without loading.
* **load\_checkpoint(path: str, processor, pool\_manager, \*, on\_mismatch: str \= 'raise', individual\_cls: Optional\[type\] \= None) \-\> Dict**
  * **Description:** Restores, in order: the fingerprint check, the population, the generator state, the round counter, the last selection scores and the logs. `processor.round_pipeline` must **already be configured**, because that is what the fingerprint is checked against; `pool_manager` is ordinarily empty and its contents are replaced.
  * **Raises: PipelineMismatchError** by default when the fingerprint differs. Resuming a `GraphMutator` run into a `SelfiesPointMutator` pipeline is exactly what this prevents.
* **pipeline\_fingerprint(round\_pipeline) \-\> ...**, **describe\_callable(obj)**, **rng\_state(rng)**, **restore\_rng\_state(rng, state)** — the pieces, usable directly.
  * **The stated limit: lambdas fingerprint by name.** Two different `<lambda>` steps in the same position are indistinguishable to the fingerprint, so a pipeline differing only in a lambda body is not caught. Name your functions if you want the check to bite.

> ### ⚠️ **The RNG-in-place subtlety**
> The generator state is restored **in place**, into the very `Generator` object the processor holds. That is what makes a resume exact for every component *sharing that object* — mutators, generation function, crossover — as every documented example does.
>
> **A user who gives each mutator its own generator gets a correct pool and a wrong sequence.** The pool loads, the counter is right, the logs are right, nothing raises and nothing warns, and the operators resume from wherever their private generators happened to be — so the run after the restart is not the run the seed describes. This is the single most likely way to end up with a silently non-reproducible resume. The defence is the convention: **one generator, shared, passed to everything.**

### **23\. Provenance (pepflex.core.provenance)**

A reading layer only. It writes nothing new into an individual and changes nothing about what a round records; it reconstructs, summarises and exports. Chemistry-agnostic: where a grouping is needed it takes a *diversity key*, and it counts with `count_distinct_keys` rather than reimplementing it.

* **Data classes:** **ParentLink** (one recorded parentage *claim* — not a verified edge — with `is_self`), **LineageIssue**, **Lineage** (`complete`, `reaches_founder`, `issues_of(kind)`, `operators()`, `to_frame()`, `describe()`), **GenerationRecord** (`to_dict()`).
* **index\_individuals(\*sources, on\_id\_reuse: str \= 'first') \-\> Tuple\[Dict\[str, Any\], List\[LineageIssue\]\]**
  * **Description:** Builds the identifier lookup a walk needs, from any number of pools, managers, mappings or iterables. **Returns a (lookup, issues) tuple** — pass the lookup, not the tuple, to `ancestry`. Later sources have lower precedence, so the final pool's object wins. Identifier *reuse* — two different individuals under one id — is detected here rather than surfacing deep in a walk as a phantom cycle; two entries with the same id and the same state are the same individual seen twice and are not reuse.
* **parent\_links(individual)**, **operator\_name(individual)**, **operator\_trail(individual)**
* **ancestry(individual, lookup \= None, \*, max\_depth \= DEFAULT\_MAX\_DEPTH) \-\> Lineage** — breadth-first, bounded three ways so it can neither hang nor silently mislead.
* **descendants(founder, lookup \= None, \*, max\_depth \= DEFAULT\_MAX\_DEPTH) \-\> Lineage** — built by inverting the parentage claims in `lookup`.
* **edge\_list(\*sources, include\_self: bool \= True) \-\> DataFrame** — one row per claim, no graph library needed. **The format most users should start from.**
* **to\_graphml(edges, path \= None, \*, node\_attributes \= None)** and **to\_dot(edges, path \= None, \*, name \= 'lineage')**
* **trajectory(generations, \*, key\_function \= None, score\_function \= None, direction \= 'maximize', round\_names \= None) \-\> DataFrame** — population size, distinct diversity groups and score per generation.
* **class TrajectoryRecorder** — collects the same while a run is still going; `observe(...)`, `to_frame()`. The integration point with `pepflex.config.execute_run`.
* **operator\_attribution(produced, survivors \= None, \*, configured\_operators \= None) \-\> DataFrame**
  * **Description:** One row per operator. `produced` / `survived` / `success_rate` is the operator's hit rate; `final_attribution` is how many survivors it was the *last* to touch, which sums to the number of attributable survivors instead of over-counting individuals several operators touched in turn. An operator in `configured_operators` that never appears gets `produced = 0` and `idle = True`.
  * **A pitfall worth stating, because it is easy to hit:** **`configured_operators` takes class names as the round processor records them (`mutator.__class__.__name__`), not registry keys.** Passing `"graph_mutate"` where the record says `"GraphMutator"` marks a hard-working operator idle. And passing only the final pool as `produced` makes `produced == survived` with every rate 1.0 — a warning is logged, because that frame answers the attribution question only for the survivors. Pass every snapshot.
* **idle\_operators(attribution) \-\> ...** — the operators that produced nothing at all.
* **history\_footprint(individuals) \-\> Dict** — **the measurement, not an estimate; it walks the actual objects.** Returns `individuals`, `entries`, `history_bytes`, `params_bytes`, `total_bytes`, `bytes_per_entry`, `entries_per_individual` and `projected_bytes_per_1000_rounds`.
* **prune\_history(individuals, \*, keep\_last: int \= 1, keep\_types \= ('crossover',), dry\_run: bool \= False) \-\> Dict**
  * **Description:** **Opt-in, never automatic** — a user who wants the full audit trail of a 200-generation run must be able to have it. Keeps the last `keep_last` entries plus every entry whose type is in `keep_types`. **It never touches `source_generation_params`, where creation parentage lives, so genealogy survives pruning whatever else is dropped.** What is lost is the per-round trail of an individual's own in-place mutations — relevant to attribution, not to ancestry — so an attribution run over pruned data under-counts and should say so. `dry_run=True` measures and changes nothing.
* **run\_report(pool, \*, snapshots \= None, trajectory\_frame \= None, configured\_operators \= None, winner \= None, score\_function \= None, key\_function \= None, direction \= 'maximize', max\_depth \= ...) \-\> Mapping** and **format\_run\_report(report) \-\> str** — a composition of everything above, rendered for a lab notebook with the warnings last.
* **write\_provenance(output\_dir, pool, \*, ..., include\_dot: bool \= False, node\_attributes \= None)**
  * **Description:** Adds the provenance layer **beside** the CLI's own files; the two do not overlap. Writes `provenance.json`, `provenance.txt`, `trajectory.csv`, `operator_attribution.csv`, `lineage_edges.csv` and `lineage.graphml`.
* **plot\_trajectory(frame, \*, figsize \= (8.0, 6.0), title \= None, show\_band \= True) \-\> Figure** and **plot\_operator\_attribution(frame, \*, figsize \= (8.0, 5.0), title \= None) \-\> Figure**
  * **Description:** Need `pip install pepflex[plot]`. **Headless by construction**: they import `matplotlib.figure.Figure` and never `pyplot`, so there is no global pyplot state to collide with, no backend to configure on a display-less cluster node and no `plt.show()` to call by accident. They **return a Figure** rather than writing a file.

**Two facts about real lineage data that read as bugs and are not:**

1. **A broken chain is the normal outcome.** Truncation culls most of a generation, so the parent named by a survivor's history is very often gone, and an ancestry walk meets a dangling identifier as the *normal* case. The walk stops there, records a missing-parent issue naming it, and reports `Lineage.complete is False`. **`complete == False` means "this is a lower bound", not "something is broken."**
2. **Self-parentage is expected data.** The non-elitist mutation step deep-copies the individual, so the mutant keeps the **same** `individual_id`, and then writes a history entry whose `parent_id` is that identifier. In a peptide run most `round_mutation` entries name the individual itself. Such a link is recorded as a self link, reported as a self-parent issue, and **never traversed** — which is also what makes it visible, since an in-place mutation is genuine provenance even though it is not a genealogical edge.

Genuine corruption — a cycle between distinct identifiers, an identifier reused by two different individuals, a history entry that is not a dictionary, a `round_mutation` with no `parent_id` — is handled the same way: bounded, recorded, reported, never raised and never silently dropped.

**The elitist / non-elitist difference, which is the most surprising thing here:**

| | elitist mutation step | plain mutation step |
|---|---|---|
| child's `individual_id` | **new** | the parent's, kept |
| what the record is | real genealogy, parent → child | a self-link |
| history growth | O(1) — a child starts fresh | one entry per individual per round, forever |

Measured with `history_footprint` on a non-elitist peptide run of 100 individuals over 40 rounds: 3,798 entries, 38.0 per individual, **1.7 MB** of history at **459 bytes per entry**. `prune_history(keep_last=1)` cut that to 0.11 MB, a **93.9% reduction**. At that measured per-entry cost a 500-individual, 200-round run **projects** to roughly **46 MB** — a projection from a measured rate, not a measured total.

**Why GraphML and not Newick.** A crossover genealogy is a **DAG, not a tree**: Newick gives every node exactly one parent and a crossover child has two. Expressing a two-parent event in Newick means either duplicating a subtree under each parent — inflating the data and making every descendant count wrong — or dropping one parent, which is exactly the information a provenance user came for. GraphML carries arbitrary directed graphs with typed attributes on both nodes and edges, which is what a run genuinely is.

### **24\. The 3D Layer (pepflex.molecule.conformers, shape\_ops, docking)**

Optional in use, but needing **no extra**: all of it is built on RDKit alone — no external shape engine, no licensed toolkit, no model file.

#### 24.1 Conformers

A conformer ensemble is **not part of an individual**. The state contract says the canonical SMILES is the truth and nothing three-dimensional is ever serialized, so an ensemble is a derived, expensive, throwaway artefact produced on demand and kept in a *process-level* LRU cache keyed on the InChIKey.

* **class ConformerParams** *(frozen dataclass)* — `num_confs = 5`, `prune_rms_thresh = 0.5`, `optimize = True`, `force_field = 'auto'`, `max_iters = 200`, `random_seed = 61453`, `max_attempts = 0`, `use_random_coords = False`, `add_hs = True`, `num_threads = 1`; `cache_key()` is what the cache keys on alongside the InChIKey. `DEFAULT_CONFORMER_PARAMS` is the shipped instance.
* **class ConformerEnsemble** — `copy()`, `positions(conf_id)`, `heavy_atom_rmsd(conf_a, conf_b)`. `EMPTY_ENSEMBLE` is the shared empty value.
  * > **`copy()` is not decoration.** `GetO3A().Align()` **mutates the probe molecule's coordinates in place** — an alignment is not a read-only comparison, it moves one of your conformers. Copy an ensemble before handing it to anything that aligns, if you intend to keep its geometry.
* **generate\_conformers(obj, params \= None, rng \= None, \*\*overrides) \-\> ConformerEnsemble** — ETKDGv3 embedding, then optimisation, then RMSD pruning. Accepts a SMILES string, a Molecule or a Mol.
* **conformer\_ensemble(obj, params \= None, rng \= None, use\_cache: bool \= True, \*\*overrides)** — the cached entry point. **Use this one** in anything that runs per generation.
* **clear\_conformer\_cache(reset\_stats \= True)**, **conformer\_cache\_info()**, **set\_conformer\_cache\_size(maxsize)**
* **force\_field\_for(mol, requested \= 'auto')** — MMFF94s where the molecule is parameterised, UFF where it is not. **That is checked with `MMFFHasAllMoleculeParams`, not assumed**: the graph operators build boron and arsenic, which have no MMFF parameters, and calling the MMFF optimiser on one is an error rather than a silent no-op.
* **prune\_conformers(mol, rms\_thresh \= 0.5, conf\_ids \= None)**, **seed\_from\_rng(rng)**

**Failure is ordinary.** ETKDG fails on strained bridgeheads, anti-Bredt systems and impossible ring fusions, which a GA produces routinely. Every public function returns an **empty ensemble** with a debug log; no exception escapes, and a molecule is never handed back with a geometry the embedder did not produce.

**Memory.** The bound is a **count of ensembles, not of bytes**, because the count is what can be enforced cheaply and exactly. At `DEFAULT_CACHE_MAXSIZE = 256` the worst case is on the order of **40 MB** and the typical drug-like case 5–15 MB (measured: ~160 kB for a 20-conformer ensemble of a 68-atom molecule, ~5 kB for a 10-conformer paracetamol). Shrink it with `set_conformer_cache_size` if your molecules are larger or `num_confs` higher than the defaults assume.

**Cost.** Measured on a 2-core, no-GPU box, embedding plus MMFF, single-threaded: benzamide 0.021 s for 10 conformers, paracetamol 0.036 s, ibuprofen 0.097 s, an imatinib-like 37-heavy-atom molecule 0.610 s. Read that as **roughly 60 ms per conformer for a drug-sized molecule** — a fitness function embedding 10 conformers of every child in a population of 100 adds about a minute per generation on one core. **That is the number to budget against before wiring this into a fitness function.**

#### 24.2 Shape and pharmacophore

* **shape\_similarity(a, b, rng \= None, metric \= 'tanimoto', align \= True, symmetric \= True, grid\_spacing \= 0.5, vdw\_scale \= 0.8, conformer\_params \= None, full \= False, \*\*overrides)**
  * **Description:** Every conformer of one against every conformer of the other, aligned with Open3DAlign and scored; the best overlay wins. `metric='tanimoto'` (default) answers "are A and B the same shape"; `metric='protrude'` answers "does A fit inside B" and **is asymmetric by design**, documented as such wherever it appears. With `symmetric=True` both role assignments are tried, which removes the directional bias of the alignment and the grid's small asymmetry, so **the public metric is symmetric by construction rather than by luck**. `full=True` returns a `ShapeResult` instead of a float.
* **pharmacophore\_similarity(a, b, rng \= None, tolerance \= 1.5, families \= DEFAULT\_PHARMACOPHORE\_FAMILIES, align \= True, symmetric \= True, ...)**
  * **Description:** RDKit's shipped `BaseFeatures.fdef` features, reduced to 3D centroids on the **aligned** conformers and matched greedily family by family within `tolerance` ångström; the score is Dice-style `2 * matched / (n_probe + n_ref)`. A fingerprint was deliberately *not* used: a fingerprint bins distances *within* each molecule, measuring their internal geometries separately, whereas a hop needs to know whether the features land **in the same place** once overlaid. `GetUSRCAT` was evaluated and rejected as the primary metric — alignment-free and therefore attractive as a pre-screen, but it summarises moments rather than measuring an overlay and cannot say that two molecules' acceptors coincide.
  * `DEFAULT_PHARMACOPHORE_FAMILIES` excludes `ZnBinder`, a metalloenzyme-specific family overlapping heavily with `Acceptor` that would double-count carboxylates and hydroxamates.
* **combined\_similarity(a, b, ..., shape\_weight \= 0.5, ...)** — a convex blend; the overlay returned is the one **maximising the blend**, not shape alone.
* **align\_pair(...)**, **feature\_factory()**, **pharmacophore\_features(...)**, **fingerprint\_similarity\_2d(...)**, **class ShapeResult** (`shape`, `pharmacophore`, `combined`, `shape_weight`, `probe_conf`, `ref_conf`, `n_alignments`, `aligned` — where `aligned=False` means the zeros mean "nothing could be compared", not "the molecules differ").

**Why O3A and not `AlignMol`:** `AlignMol` needs an atom map, which it derives from a common substructure, and **two cores of different connectivity do not have one.** That is not a limitation to work around; it is the whole problem. O3A matches atoms by MMFF type and local property, which is the right primitive for comparing a benzene with a bicyclo[1.1.1]pentane. `GetCrippenO3A` is the fallback when MMFF cannot type a molecule.

#### 24.3 `topology_hop` — the fourth degree, partially

* **topology\_hop(smiles, rng, \*\*params) \-\> List\[str\]** and **topology\_candidates(smiles, rng, walk\_steps \= 3, breadth \= 4, ...)**, **class TopologyHop** (the registered operator, key `topology_hop`).
* **Thresholds, calibrated against a measured reference hop rather than chosen by feel:**
  * `DEFAULT_MIN_3D_SIMILARITY = 0.55` — paracetamol against its bicyclo[1.1.1]pentane analogue (Stepan et al. 2012) measures **0.73** combined; paracetamol against hexadecane, same heavy-atom count and unrelated shape, measures about **0.37** (the module docstring records 0.38; embedding is stochastic and the pair moves by a point or two between runs). 0.55 is the line between them, and the gap is not close.
  * `DEFAULT_MAX_2D_SIMILARITY = 0.40` — the genuine hop above is only **0.22** by ECFP4 Tanimoto, and an ECFP4 Tanimoto above roughly 0.4 is conventionally read as "close analogue".
  * `DEFAULT_MAX_HEAVY_ATOM_CHANGE = 0.25` — without it the candidate walk proposes a *fragment* of the parent, which scores beautifully on pharmacophore agreement (its features are a subset of the parent's, all in the right places) and is plainly not a hop.
  * `DEFAULT_MORGAN_RADIUS = 2` (ECFP4), `DEFAULT_MORGAN_BITS = 2048`, `DEFAULT_FEATURE_TOLERANCE = 1.5`.

> **How partial it is, exactly — and note that the partial part is the *search*, not the measurement.**
>
> **The measurement is genuine and complete.** Both halves of the fourth-degree definition are enforced: high 3D similarity after alignment, **and low 2D similarity**. The second is the condition that is easy to omit and fatal to omit, because an operator proposing a close 2D analogue with a near-identical shape has proposed a first-degree bioisostere wearing a fourth-degree label. Every product is checked and discarded if it fails, with **no option to switch the check off**.
>
> **The generation is a 2D neighbourhood walk.** Candidates come from an iterated random walk over the **already-registered 2D operators** — the 1st/2nd/3rd-degree scaffold operators, the 2D ring-system surrogate table, the Graph-GA mutations, and the SELFIES point mutation when installed — applied `walk_steps` times so the accumulated 2D distance clears the fingerprint threshold. So it **can** find a core replacement reachable by composing two or three of those, and verify in 3D that it really occupies the parent's shape; it **cannot** discover a core none of those generators reach, because **nothing here proposes an atom placement from a shape**. It is therefore **not a search of chemical space — it is a 3D re-scoring of a 2D neighbourhood.** A shape-based virtual screen over a multi-million-compound library would find hops this operator structurally cannot, and nothing here substitutes for one.
>
> **`ring_system_swap_2d` (section 14) is unchanged and remains a declared 2D surrogate.** It never measures a shape, a volume or a pharmacophore, and cannot discover a topology absent from its table. **It must never be described as fourth-degree hopping.**

**Cost:** one conformer embedding per candidate plus `n_probe * n_ref * 2` alignments. With the defaults — 3 conformers either side, 24 candidates screened — a single hop on a drug-sized parent takes a few seconds on two cores. Use it sparingly, with a low weight, and lean on the conformer cache.

#### 24.4 Docking — an interface, and no fakes

* **class DockingBackend** *(abstract)* — `score(smiles, ensemble)`, `ensemble_for(smiles, **params)`, `fitness(smiles, ensemble=None, **params)`, `score_many(smiles_list, **params)`, `check_ready()`, and the abstract properties `higher_is_better` and `score_units`.
  * It takes **a molecule and its conformer ensemble**, so the expensive embedding stays under the conformer cache instead of being repeated inside every backend.
  * It **declares its polarity**. `higher_is_better` is abstract for a reason: a Vina affinity in kcal/mol improves as it becomes more negative while an ML rescorer usually reports a probability where higher wins, and **a selection operator that guesses wrong optimises for the worst binders in the pool while looking like it is working.** **Use `fitness()` in a fitness function, not `score()`** — it flips the sign where needed so a maximising framework consumes any backend uniformly.
* **class DockingResult** — per-molecule outcome with `ok`, so one bad structure does not abort a generation.
* **class NullDockingBackend(DockingBackend)** — raises with installation instructions (`DOCKING_INSTALL_HINT`). **Nothing fabricates a score.**
* **class SubprocessDockingBackend(DockingBackend)** — shells out to a binary *you* supply; `build_command(...)`, `check_ready()`, and the many constructor arguments (`binary`, `receptor`, `box_center`, `box_size`, `command_template`, `workdir`, `parser`, `timeout`, `exhaustiveness`, `num_modes`, `seed`, `cpu`, `higher_is_better`, `score_units`, `keep_poses`, `ligand_writer`).
* **parse\_vina\_output(text)**, **parse\_smina\_score\_only(text)**, **find\_docking\_binary(candidates \= ('vina', 'smina', 'gnina', 'qvina2'))**, **docking\_binary\_available(...)**
* **DockingError** — raised rather than returning a sentinel when the binary is missing, the run fails or the output cannot be parsed. **Failure is loud here, unlike everywhere else in the package**: an operator that cannot transform a molecule has found ordinary chemistry; a backend that cannot score one has a configuration problem, and silently returning `0.0` or `nan` would corrupt a campaign.

> ⚠️ **The subprocess backend has never been run against a real docking binary.** The development environment has no vina, smina, qvina or gnina executable and no network route to obtain one. What is tested is exactly what can be tested without one: the command line constructed, the working directory and input files prepared, and the parsing of recorded output text written by hand from the documented formats. **The adapter is unvalidated against real output and must be verified against your own binary before any result from it is trusted.** Treat the parsing in particular as a starting point: Vina's table format has changed between releases, and smina's `--score_only` output differs from its docking output.

### **25\. Reaction Operators (pepflex.molecule.reaction\_ops)**

The synthesis-aware family: build molecules the way a chemist does, from compounds you can buy and reactions that reliably work, so the product is synthesizable **by construction** because the route is what was enumerated.

* **REACTION\_RULES** — **fourteen** `ReactionRule` entries: `amide_from_acid`, `amide_from_amine`, `reductive_amination_from_amine`, `reductive_amination_from_aldehyde`, `snar_heteroaryl`, `suzuki_coupling`, `buchwald_amination`, `sulfonamide_from_amine`, `ester_from_acid`, `click_triazole_from_alkyne`, `ether_from_alcohol`, `urea_from_amine`, `buchwald_from_amine`, `sonogashira_coupling`.
* **DEFAULT\_BUILDING\_BLOCKS** — **sixty-seven** `BuildingBlock` entries.
  * > **Both are curated starting sets, not a catalogue.** They say nothing about what any vendor has in stock, and nothing here checks availability or price — the blocks are common *purchasable-class* reagents chosen to exercise the templates. **`load_building_blocks` is the supported path for real work** and is what the test suite uses.
* **reaction\_rules(rule\_names \= None, rules \= None)**, **compatible\_rules(smiles, ...)** — which templates a given parent can enter.
* **block\_class\_of(smiles)**, **blocks\_by\_class(blocks \= None)**, **blocks\_for\_class(block\_class, blocks \= None)**
* **load\_building\_blocks(path, block\_class \= None, validate: bool \= True) \-\> List\[BuildingBlock\]**
* **reaction\_decorate(smiles, rng, \*\*params) \-\> List\[str\]** — elaborate the parent at a compatible functional group.
* **route\_mutate(smiles, rng, \*\*params) \-\> List\[str\]** — swap the block or the reaction of the parent's **last** step and re-enumerate.
* **recover\_routes(smiles, rule\_names \= None, rules \= None, max\_routes: int \= 8) \-\> List\[RouteRecord\]** — re-derive candidate routes from a product by retro-matching the shipped templates. The fallback when `ROUTE_CACHE` is cold.
* **class RouteRecord**, **ROUTE\_CACHE** — the process-local memo, keyed by canonical product SMILES.

**How this differs from `crem_ops` (section 16).** CReM mines fragment/context pairs from ChEMBL and answers *"has anyone made this substitution in this context?"* — evidence is literature precedent, and it needs a multi-gigabyte database you supply. This module answers *"name the reaction and the two reagents"* — evidence is an explicit named transformation plus a purchasable-class partner, and nothing needs downloading. Neither implies the other.

**The measurement.** Ten drug-like parents, three lineages each, five generations, seed 424242: `graph_mutate` reached a median SA of **3.30** with **6.7%** of products carrying a strained fused small ring; `reaction_decorate` reached **1.72** with **0%**. The reaction products were the **larger** molecules — median 19 heavy atoms against 11 — and still scored lower, which matters because the SA score penalises size.

> **The caveats travel with those numbers.** The SA score is a weak proxy for synthesizability and is *also* the heuristic this module is meant to improve on, so it is close to a circular referee; the structural-motif rates are the harder evidence and the strained-ring row is the one doing real work. And on this panel **no exotic heteroatoms appeared in either family** — 0% for both — so that row is a tie, not a win. Two of the four motifs were zero on both sides.

> **The state decision, and its four costs.** `Molecule`'s state is one canonical SMILES string which `__init__` runs through `canonical_smiles`, so a reserved token smuggled into it would be destroyed on the first `from_state` (the trick that works for a peptide's `List[str]` in section 26 does not transfer), and a `RouteIndividual` subclass could never be *reached* by a mutation step, which deep-copies and calls `set_state` without ever changing an individual's class. **So the route is provenance, not evolvable state** — it lives in `source_generation_params`, in the history entry, and in `ROUTE_CACHE`. The costs: (1) **the route does not survive a restart** — reload a serialized pool and `ROUTE_CACHE` is empty, so `route_mutate` falls back to `recover_routes`, which recovers only bonds the fourteen templates can cleave; (2) **only the last step is recorded, not a tree** — three elaborations give three independent single-step records, so route mutation mutates the last step and cannot re-run the route from block 1 with a different block 2; (3) **nothing enforces that an incoming parent is itself synthesizable** — a molecule from `graph_mutate` keeps its unmakeable motif, and decorating it adds one defensible bond to an indefensible scaffold; (4) **there is no route crossover**, because without a route in the state there is nothing to recombine for a parent whose route is unknown. A version that genuinely evolves routes needs the state to *be* the route.

### **26\. Peptide Macrocyclization (pepflex.peptide.macrocycle)**

* **CYCLIZATION\_MODES \= ('head\_to\_tail', 'disulfide', 'sidechain\_lactam', 'head\_to\_sidechain', 'sidechain\_to\_tail')**
* **MACROCYCLE\_OPERATOR\_NAMES \= ('peptide\_cyclize', 'peptide\_open\_macrocycle', 'peptide\_introduce\_cysteine\_pair')** — registered classes `CyclizePeptide`, `OpenMacrocycle`, `IntroduceCysteinePair`.
* **Molecule-level:** `cyclize(peptide, mode, **kwargs)`, `cyclize_head_to_tail(peptide, min_residues = 4, max_residues = None)`, `form_disulfide(peptide, pairs, min_ring_size = 8, max_ring_size = None)`, `cyclize_sidechain_lactam`, `cyclize_head_to_sidechain`, `cyclize_sidechain_to_tail`, `reduce_disulfides`. Each accepts a `Mol`, a SMILES string or a residue list and returns an `Optional[Mol]`.
* **State-level:** `cyclize_state(state, mode, *indices, min_residues = 4) -> List[List[str]]`, `open_state(state, mode = None) -> List[List[str]]`, `introduce_cysteine_pair_state`, `is_cyclic_state`, `topologies_of_state`, `split_state`, `join_state`, `strip_topology`, `make_topology_token`, `parse_topology_token`, `is_topology_token`, `build_peptide_mol`.
* **Helpers:** `backbone_residues`, `residue_count`, `side_chain_atoms`, `cysteine_residue_indices`, `enumerate_disulfide_pairings`.
* **Constants:** `TOPOLOGY_PREFIX`, `DEFAULT_MIN_RESIDUES`, `DEFAULT_MIN_RING_SIZE`.

**Verified ring sizes.** Head-to-tail on *n* residues closes a ring of **3n** atoms (n=4→12, 5→15, 6→18, 7→21); a disulfide between Cys(*i*) and Cys(*j*) closes **3(j−i)+5** (0/3→14, 0/4→17, 1/4→14). **Stereochemistry is preserved in all five modes.** Disulfide **pairing is always explicit**, because disulfide connectivity is not guessable.

**Not implemented, and named rather than quietly absent:** all-hydrocarbon staples by ring-closing metathesis need the α,α-disubstituted non-natural residues (S5, R8) that `AMINO_ACID_DF` does not contain, and the olefin's cis/trans geometry is a real stereochemical outcome this module could not assign honestly — adding the residues is a one-line `add_amino_acid` call, after which forming the olefin is an ordinary `graph_ops` reaction rather than a peptide operation. Thioether, click and bicyclic scaffolds are declined on the same grounds. **No 3D judgement is made anywhere:** "the ring size is plausible" is a graph statement, not a strain calculation.

> **The topology token was forced, not chosen.** A cyclic peptide is a reserved token appended to the residue list — `["N[C@@H](C)C(=O)O", ..., "!topology:head_to_tail"]`. `RoundProcessor._execute_mutation_step` deep-copies then calls `set_state`, and **never changes an individual's class**, so a `MacrocyclicPeptide(Peptide)` subclass could never be *reached* by a mutation step; a parallel `topology` attribute would be dropped, not being part of the state the processor copies and compares. Encoding it inside the state's own string list is the only representation surviving `get_state` → operator → `set_state`, deep copy, `!=`, `from_state` and Parquet/JSON round-tripping without touching `core`.
>
> **Its costs:** (1) **a state element is no longer necessarily a residue** — code assuming `all(Chem.MolFromSmiles(s) for s in peptide.get_state())` breaks on a cyclic individual, though `smiles_sequence`, `length` and the 1L/3L forms stay pure residues; (2) **topology is declarative, not verified at assignment** — the token says the ring exists and only `build_peptide_mol` proves it, so a hand-written token can lie; (3) **bridge indices are positional**, so a length-changing operator would invalidate them.
>
> **Which is why the sequence operators refuse on a cyclic state** rather than renumbering, which would be a guess: `PeptideMutator.apply_mutations` **logs an error naming the topology and returns the state untouched**. The sanctioned route is **open → mutate → re-cyclize**, each a single registered operator. Linear peptides are entirely unaffected — a linear state carries no token and is byte-identical to what those operators have always received.
>
> **What pays for all of it: opening a macrocycle is exact and free.** The residue list is retained unchanged beside the token, so `open_state(cyclize_state(x))` returns a state **equal** to the original, element for element. Representing a cyclized peptide as a `Molecule` instead would have made the move one-way: a head-to-tail cyclo-pentapeptide has five chemically indistinguishable backbone amides and five different linear sequences behind them, so a ring in a flat graph cannot be reopened at the bond it was closed at. That ambiguity is chemistry, not an implementation gap — and it is why `reduce_disulfides`, where the bond to break is unambiguous, is the only molecule-level opening offered.

**Failure policy.** A cyclization that cannot be done is an **ordinary outcome**: these functions return `None` (or an empty list for the plural APIs) and log at debug level. Exceptions are reserved for programming errors — a residue index out of range, a disulfide requested on a non-cysteine, an unknown mode.

### **27\. Configuration and CLI (pepflex.config, pepflex.cli)**

A `RunConfig` is the complete description of a run — starting population, round pipeline, evaluation pipeline and ranker, replenishment, truncation, seed and stopping condition — loaded from YAML (or JSON, which is a subset of YAML) and built into the very same objects the imperative examples construct by hand. `tests/test_config.py::TestFaithfulness` runs three rounds from a configuration and three from hand-written library calls at the same seed and asserts the two final populations are **identical, molecule for molecule and in the same order**.

#### 27.1 The trust model

This is a security property users are entitled to rely on, so it is stated rather than implied.

* **A configuration names registered keys only** — operators by `OPERATOR_REGISTRY` key, scorers by `SCORER_REGISTRY` name, filters as `default_filter_steps` parameters.
* **A dotted import path is *rejected*, not merely unsupported.** `function: my_package.oracles:dock` resolved with `importlib` was considered and refused: if loading a configuration could import an arbitrary module, reading somebody's configuration would execute their code and the file would silently become a trust boundary. `_reject_dotted_name` raises with a message naming the offending key and the supported alternative.
* **`yaml.safe_load` is used**, so `!!python/object` tags cannot instantiate anything.
* **`--plugin` is the single import a run performs, and it is named on the command line** — by the person running it, who can read it first — never inside the data. The module calls `register_scorer()` at import time and the configuration then names the scorer like any built-in one.
* Therefore: **`pepflex validate` on a configuration from a stranger executes nothing in it.** The cost of that property is one extra command-line flag.

#### 27.2 Annotated schema reference

Every key below, with its default, as `to_dict()` emits them. `to_dict()` writes the **normalized** form with every default made explicit, and `RunConfig.from_dict(cfg.to_dict()) == cfg` for every configuration the module accepts — which is what makes `config.resolved.yaml` the run's record.

```yaml
schema_version: 1              # SCHEMA_VERSION. Required.
name: small-molecule-qed       # free-text label, used in logs and summary.json
seed: 2026                     # REQUIRED. A run without a recorded seed cannot be
                               # reproduced, which is the entire point of this layer;
                               # omitting it is a configuration error, not a default.
individual: molecule           # INDIVIDUAL_KINDS = ('molecule',). Peptides are
                               # library-API only.

population:                    # exactly one of the two keys
  smiles:                      #   an inline list of starting structures
    - "CC(=O)Nc1ccc(O)cc1"
  # smiles_file: start.smi     #   or a path to one SMILES per line

round:
  steps:                       # STEP_TYPES, in the order they execute
    - type: mutation
      name: Graph-GA mutation  # label in the round logs
      operator: graph_mutate   # an OPERATOR_REGISTRY key; see `pepflex list-operators`
      probability: 0.9         # probability_of_application
      elitist: true            # true -> _execute_elitist_mutation_step (parents kept)
      operator_params: {}      # keyword arguments forwarded to the operator

    - type: crossover
      name: Graph-GA crossover
      operator: graph_crossover
      num_crossovers: 12
      probability_per_pair: 0.8

    - type: evaluation         # keys: type, name only. What it does is set under
      name: Filter and score   # the top-level `evaluation:` block below.

    - type: replenishment      # keys: type, name, target_size
      name: Replenish
      target_size: 12

    - type: truncation         # keys: type, name, max_size, elite_size ONLY
      name: Keep the best
      max_size: 12
      elite_size: 1            # kept unconditionally, exempt from any quota
                               # NOTE: diversity_quota / diversity_key are NOT
                               # accepted here. See 27.4.

evaluation:
  filters:                     # the parameters of default_filter_steps()
    enabled: true
    profile: default           # FILTER_PROFILES = default | fragment | lead_like
    min_heavy_atoms: 8
    max_heavy_atoms: 40
    max_sa_score: 4.5
    alert_catalogs: [PAINS]    # BRENK available, off by default (section 17)
    unique: true
    smiles_column: smiles
    # steps: [validity, heavy_atoms, ...]   # FILTER_STEPS, as an explicit ordered
                                            # list instead of the profile shorthand

  scoring:                     # keys per entry: function, column, on_error
    - function: qed            # a SCORER_REGISTRY name, or a --plugin registration
      column: qed              # where the score is written
      on_error: 0.0            # value used when the scorer fails on a structure

  ranker:                      # RANKER_KINDS = top_n | pareto
    kind: top_n
    column: qed                # top_n: keys are kind, column, direction, n_to_keep
    direction: maximize        # maximize | minimize
    n_to_keep: 12
    # kind: pareto             # pareto: keys are kind, maximize, minimize,
    # maximize: [qed]          #   n_to_keep, score_mode -- and no others.
    # minimize: [sa_score, molecular_weight]
    # score_mode: fitness      # SCORE_MODES = fitness | front | rank
                               # At least one of maximize/minimize must be set, and a
                               # descriptor may not appear in both. `nan_policy` is a
                               # ParetoRanker argument but NOT a configuration key.

  save_intermediate: false     # the Evaluator writes nothing to disk unless asked

stopping:
  max_rounds: 5
  target_score: null           # stop early once the best score reaches this
  patience: null               # stop after N rounds with no improvement

provenance:                    # emitted by to_dict(), never omitted: a configuration
  pepflex_version: 0.1.0       # without provenance cannot reproduce anything, so the
  rdkit_version: 2026.09.3     # serializer refuses to leave it out.
  python_version: 3.13.18      # On load it is informational -- a configuration
  created: '2026-12-26T18:30:30+00:00'   # recorded under another RDKit version loads
                               # with a warning, because that is a fact to report
                               # rather than a reason to stop.
```

* **SCORER\_REGISTRY** currently holds `clogp`, `constant`, `hba`, `hbd`, `molecular_weight`, `num_fragments`, `num_heavy_atoms`, `qed`, `rotatable_bonds`, `sa_score`, `tpsa`. `register_scorer(name, function)` adds to it; `pepflex list-scorers` prints it.
* **load\_config(path)**, **loads\_config(text)**, **class RunConfig** with `to_dict()`, `from_dict(mapping)` and `build()`, and **execute\_run(plan)** are the Python entry points.

#### 27.3 The CLI

```
pepflex run CONFIG -o DIR [--plugin MODULE] [--dry-run] [-v] [-q]
pepflex validate CONFIG
pepflex list-operators
pepflex list-scorers
```

`run` writes `config.resolved.yaml`, `final_pool.csv`, `round_logs.csv` and `summary.json`. `validate` builds every object without running a round. `list-operators` prints the registry grouped by family, marking which operators need an optional extra **and whether that extra is importable right now** — the registry has always been string-keyed and was never discoverable, and this is how you find out what you may write in a configuration.

**Logging discipline:** the library installs a `NullHandler` and never calls `basicConfig`, which is correct for a library and means nothing prints unless an *application* asks. This module is that application, so `_configure_logging` is called once from `main()` and library modules keep their hands off. Progress is plain flushed lines on stdout with no carriage returns or escape codes, so `pepflex run ... | tee log.txt` behaves exactly like a terminal.

**Exit codes:** `0` success; `1` the run failed at execution time; `2` command-line usage error (argparse's own); **`3` the configuration is invalid, and the message names the offending key.**

#### 27.4 What a configuration cannot express

Out of scope by design, not missing. Reach for the library API.

* **Peptide runs.** `INDIVIDUAL_KINDS` is `('molecule',)`.
* **Per-round-varying parameters.** A configuration describes *one* round pipeline that every round executes. A schedule — a mutation probability decaying over generations, a quota that tightens late — is a loop in Python.
* **Bespoke pipeline steps.** The hand-written `custom` step of README Example 2 has no configuration equivalent, and neither does any other arbitrary callable. A configuration contains no Python, which is the whole point of 27.1.
* **The diversity quota.** A truncation step accepts `max_size` and `elite_size` only; naming `diversity_quota` is an error — *"round.steps[4]: unknown key 'diversity\_quota'. Valid keys: \['elite\_size', 'max\_size', 'name', 'type'\]"*. Worth flagging because the benchmark's own tuned variant turns the quota on, so it is a natural thing to reach for.
* **Caching, parallelism and checkpointing.** `ScoreCache`, `scoring_step`, `n_jobs` and `save_checkpoint` are library-level choices, not configuration keys.

### **28\. Backwards Compatibility (pepflex\_lib)**

`pepflex_lib` remains importable as a deprecation shim. It re-exports every name the old single-file module exported, so scripts written against `pip install pepflex==0.0.4` keep working unchanged, and emits a DeprecationWarning pointing at the new package. AMINO\_ACID\_DF is resolved lazily through a module `__getattr__`, so the shim never hands out a stale table after load\_amino\_acid\_data has rebound it.

```py
from pepflex_lib import Peptide, PeptideMutator   # old, still works
from pepflex import Peptide, PeptideMutator       # new
```

Three behaviours changed deliberately and are worth re-reading if you are migrating: the Evaluator no longer writes CSVs unless asked (section 7); the library logs instead of printing (section 0); and operators take an explicit `rng` (sections 4, 8, 9, 11).
