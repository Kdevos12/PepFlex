# PepFlex : extension aux petites molécules organiques

Note de conception, v0.2 — décembre 2026
Cible : petites molécules organiques (≤ ~40 atomes lourds, jusqu'à quelques cycles aromatiques).

---

## Journal de révision

> ⚠️ **Document vivant.** Cette note a été écrite *avant* l'implémentation. Elle a été
> relue et corrigée *après*, parce que le code a réfuté plusieurs de ses affirmations.
> Ce n'est pas une esquisse intacte : les sections corrigées portent la mention
> « corrigé après implémentation ».

| Date | Révision | Contenu |
|---|---|---|
| décembre 2026 | **v0.1** | Rédaction initiale, avant toute ligne de code. |
| 2026-12-26 | **v0.2** | Révision post-implémentation. Corrections : relation réelle entre `ring_bond_change` et `ring_open`/`ring_close` (§3.3) ; taux d'échec mesurés par opérateur au lieu de la fourchette 30–60 % annoncée (§3.3) ; l'ouverture de cycle n'augmente pas toujours la flexibilité (§1.3, §3.3) ; BRENK retiré des catalogues par défaut et plancher de cLogP justifié (§3.4) ; le nombre de cycles n'est pas un invariant de remplacement de système cyclique (§3.3) ; l'insertion SELFIES n'agrandit pas la molécule (§3.3) ; dettes de la §2 soldées et deux dettes supplémentaires découvertes ; plan d'exécution (§4) et questions ouvertes (§5) mis à jour. |

---

## 1. État de l'existant (ce qu'on peut pomper)

### 1.1 Le consensus technique

Depuis Jensen 2019, la littérature a convergé : **l'opérateur de référence pour les petites molécules est Graph-GA (GB-GA)**, qui applique crossover et mutation sur le graphe moléculaire via des réactions SMARTS RDKit, avec distinction cycle / hors-cycle. C'est le baseline que tout le monde réimplémente, et il reste difficile à battre : sur le benchmark PMO (23 oracles, budget de 10 000 appels), `mol_ga` — essentiellement Graph-GA avec un bon échantillonnage de population — bat *toutes* les méthodes du papier PMO original, méthodes d'apprentissage profond comprises.

**Conséquence de conception : on ne réinvente pas les opérateurs. On réimplémente Graph-GA proprement dans le style PepFlex, et on l'étend.**

### 1.2 Les quatre familles de représentation / opérateurs

| Famille | Mécanisme | Validité | Avantages | Limites |
|---|---|---|---|---|
| **Graphe (Graph-GA / GB-GA)** | réactions SMARTS sur le graphe : coupe cycle / hors-cycle, ajout/retrait d'atome, changement d'ordre de liaison, greffe de fragment | garantie par sanitization RDKit (on jette les échecs) | standard de facto, chimiquement raisonnable, rapide | peut produire des structures peu synthétisables |
| **Chaîne SELFIES (STONED)** | mutation de caractères dans la chaîne SELFIES | **100 % valide par construction**, aucune vérification nécessaire | trivial à implémenter, très rapide, idéal pour interpolation entre deux molécules | sauts structuraux non contrôlés, peu « médicinal » |
| **Fragments contextuels (CReM)** | base SQLite de paires fragment↔contexte extraites de ChEMBL : deux fragments dans le même contexte sont interchangeables (idée des *matched molecular pairs*) | validité garantie par construction | synthétisabilité beaucoup plus plausible, protection de scaffold native, modes MUTATE / GROW / LINK / MAKE_CYCLE | nécessite une base de fragments (téléchargeable), plus lent |
| **Réaction / synthèse (SynGA, SynFormer)** | on fait évoluer l'arbre de synthèse, pas la molécule | synthétisable par construction | contrainte de synthèse native | infrastructure lourde (briques + templates), hors scope v1 |

### 1.3 Mutation de scaffold / scaffold hopping

La classification de référence (Sun et al., *Drug Discov. Today* 2012, reprise partout depuis) découpe le scaffold hopping en **quatre degrés** :

1. **1° — Remplacement d'hétérocycle** : échange d'un cœur hétérocyclique contre un bioisostère (pyridine → pyrimidine). Petit saut.
2. **2° — Ouverture / fermeture de cycle** : module la rigidité conformationnelle. La fermeture rigidifie, l'ouverture augmente la flexibilité — *en général seulement*, voir le ⚠️ ci-dessous.
3. **3° — Peptidomimétique** : remplacement du squelette peptidique — **c'est précisément le pont avec le module peptide existant de PepFlex**.
4. **4° — Topologique** : cœurs de connectivité différente mais forme et pharmacophore 3D similaires. Grand saut, le plus difficile.

> ⚠️ **Corrigé après implémentation — « l'ouverture augmente la flexibilité » est une généralité, pas une loi.**
> Ouvrir un cycle réduit le nombre de cycles de un, mais ne rend pas nécessairement
> la molécule plus flexible, et le contre-exemple n'est pas exotique :
>
> * **Cyclopropane.** Sur l'acide 4-cyclopropylbenzoïque (`OC(=O)c1ccc(C2CC2)cc1`,
>   2 cycles, 2 liaisons rotables), couper la liaison du cyclopropane *opposée* au
>   point d'attache donne un isopropyle (`CC(C)c1ccc(C(=O)O)cc1`) : 1 cycle,
>   **toujours 2 liaisons rotables**. Un cycle de moins, zéro flexibilité gagnée.
> * **Amide.** RDKit ne compte pas la liaison C–N amide comme rotable
>   (`CC(=O)NC` → 0 rotable). Ouvrir un petit lactame à l'endroit de l'amide ne
>   gagne donc rien non plus : le β-lactame `O=C1CCN1` (0 rotable) s'ouvre en
>   `CNC(C)=O`, **0 rotable**. Sur un lactame plus grand le gain revient par les
>   liaisons C–C libérées (caprolactame `O=C1CCCCN1`, 0 rotable → `NCCCCC=O`,
>   4 rotables), donc l'effet dépend de la taille du cycle, ce qui est exactement
>   pourquoi on ne peut pas s'en remettre à la règle générale.
>
> **Conséquence d'implémentation :** `ring_open` n'assume pas le gain de
> flexibilité, il l'**impose**. Le produit doit faire baisser le nombre de cycles
> d'exactement un *et* faire monter le compte de liaisons rotables d'au moins
> `min_rotatable_gain` (défaut 1). `min_rotatable_gain=0` rend les produits plats
> visibles, pour inspection. `ring_close` applique la garde symétrique
> (`min_rotatable_loss`, défaut 1).

Cette taxonomie donne directement les catégories d'opérateurs de scaffold à implémenter, et le point 3 est un argument fort : PepFlex est le seul framework open source qui aurait les deux bouts du pont peptide ↔ petite molécule dans la même API.

### 1.4 Briques open source réutilisables, et licences

PepFlex est sous **MIT**. Compatibilités :

| Projet | Licence | Compatible MIT ? | Ce qu'on en prend |
|---|---|---|---|
| **RDKit** | BSD-3 | oui | socle chimie (déjà une dépendance) |
| **`selfies`** (Aspuru-Guzik) | Apache-2.0 | oui (noter NOTICE) | encodage/décodage SELFIES pour l'opérateur STONED |
| **`crem`** (Polishchuk) | BSD-3 | oui | `mutate_mol`, `grow_mol`, `link_mols`, `enumerate_compounds` ; `protected_ids` / `replace_ids` pour la protection de scaffold |
| **`mol_ga`** (Tripp) | MIT | oui | référence d'implémentation Graph-GA propre, échantillonnage par quantiles, cache d'oracle |
| **GB-GA** (jensengroup) | **à vérifier** — plusieurs dépôts/forks sans fichier de licence clair | **non, tant que non vérifié** | ne pas copier le code ; réimplémenter depuis le papier (les SMARTS de réaction y sont décrits) |
| **GuacaMol** | MIT | oui | oracles et benchmarks de validation |

> ⚠️ Point d'attention juridique : le code historique de Jan Jensen circule dans plusieurs dépôts dont le statut de licence n'est pas explicite. Pour un projet MIT qui se veut propre, **réimplémenter plutôt que copier-coller**, en citant le papier (Jensen, *Chem. Sci.* 2019, 10, 3567).

### 1.5 Dépendances optionnelles

`crem` et `selfies` doivent être des **extras** (`pip install pepflex[crem,selfies]` — voir la question 1 de la §5, tranchée : le nom reste `pepflex`), pas des dépendances dures : `crem` requiert une base SQLite de plusieurs Go, et on ne veut pas l'imposer à quelqu'un qui ne fait que du Graph-GA.

---

## 2. Ce que le code actuel permet déjà

Lecture de `pepflex_lib/__init__.py` (1613 lignes, module unique) :

**Générique en réalité, mais couplé au peptide par accident :**
- `PoolRoundProcessor` — orchestrateur de round (mutation → crossover → évaluation → replenishment → troncature, ordre et répétitions configurables). **Ne touche jamais à la chimie.** Il manipule des objets opaques et appelle des callables.
- `Evaluator` — pipeline E0→En de `DataFrame → DataFrame` + fonction de ranking. **Entièrement agnostique.**
- `PeptidePoolManager` — dict `id → objet`, sérialisation parquet/csv/json. Agnostique à un renommage près.

**Spécifique au peptide :**
- `Peptide` : l'état est `smiles_sequence: List[str]` (une liste d'acides aminés), plus `one_letter_sequence` / `three_letter_sequence` dérivés via `AMINO_ACID_DF`.
- `PeptideMutator` : 12 opérateurs prédéfinis, tous des opérations **de liste** (suppression/addition/substitution N-term, C-term, intra ; duplication, inversion, translocation de segment).
- `peptide_crossover` : crossover à un point, coupe au milieu.
- `assemble_peptide` : assemblage par réaction SMARTS de liaison peptidique.

**Verdict :** l'architecture est bonne et l'extension est naturelle. Le pipeline de round et l'évaluateur se réutilisent **tels quels**. Il manque une couche d'abstraction au-dessus de `Peptide`.

### Dettes à corriger au passage — *toutes soldées*

> ⚠️ **Corrigé après implémentation.** Les cinq dettes listées ci-dessous sont
> **corrigées**. Deux autres, absentes de cette note, ont été découvertes en cours
> de route et sont documentées juste après ; la seconde était bloquante pour la
> distribution.

1. ✅ **Fait.** `_canonicalize_smiles` était **appelée ligne 62, définie ligne 65** — ça ne marche que parce que `Chem` est tronqué à `None`... non, en réalité `AMINO_ACID_DF['SMILES_Canon']` lève un `NameError` si RDKit est présent. **Bug réel**, corrigé.
2. ✅ **Fait.** Tout passait par `print()`. Pour un module scientifique, il faut `logging`, sinon une boucle GA de 100 générations × 500 molécules noie le terminal. Chaque module a désormais son `logging.getLogger(__name__)`, et le paquet installe un `NullHandler` : une bibliothèque ne configure pas le logging de l'application qui l'importe.
3. ✅ **Fait.** `Evaluator._save_dataframe` écrivait un CSV **à chaque étape, sans option de désactivation**, dans le répertoire courant. L'écriture est maintenant optionnelle et désactivée par défaut.
4. ✅ **Fait.** `Evaluator._save_dataframe` utilisait `hash()` de Python, non déterministe entre processus (PYTHONHASHSEED). Remplacé par `hashlib`.
5. ✅ **Fait.** Pas de tests, pas de CI, module monofichier. Le monofichier est éclaté en `core/` + `peptide/` + `molecule/`, la CI tourne sur Python 3.9 à 3.13, et la suite compte plusieurs centaines de tests.

### Dettes découvertes pendant l'implémentation (absentes de la note initiale)

6. **Quatre des douze opérateurs de mutation peptidique annoncés étaient du code mort.**
   `PeptideMutator.apply_mutations` résout le nom de l'opérateur en
   `_apply_{nom}` par `getattr`. Pour quatre des douze types annoncés, la méthode
   `_apply_*` correspondante n'existait tout simplement pas : le `ValueError`
   levé en conséquence était **avalé par le `except ValueError` de la boucle**, de
   sorte que l'opérateur se comportait en *no-op silencieux*. L'utilisateur
   configurait une mutation, aucune erreur ne remontait, et rien ne se passait.
   Les douze méthodes `_apply_*` existent désormais réellement, et un test de
   contrat vérifie que chaque type annoncé est résoluble.
7. **Le paquet `pepflex` n'était pas du tout distribué.** `pyproject.toml`
   déclarait `[tool.setuptools] packages = ["pepflex_lib"]`, une liste explicite
   **codée en dur**, écrite à l'époque où le projet était un module unique. Toute
   la nouvelle arborescence — `pepflex`, `pepflex.core`, `pepflex.peptide`,
   `pepflex.molecule` — était absente de cette liste : la roue se serait
   construite sans erreur et aurait expédié **uniquement le shim de
   rétrocompatibilité**. Remplacé par `[tool.setuptools.packages.find]` avec
   `include = ["pepflex*", "pepflex_lib*"]`. Le `namespaces = false` qui
   l'accompagne est **délibéré et n'était pas la cause du problème** : il fait
   échouer la construction si un sous-paquet perd son `__init__.py`, au lieu de
   l'expédier silencieusement comme paquet d'espace de noms vide.

---

## 3. Architecture proposée

### 3.1 Refactor : extraire la couche générique

```
pepflex/
├── core/                    # agnostique au type de molécule
│   ├── individual.py        # Individual (ABC) : id, état, history, params
│   ├── pool.py              # PoolManager
│   ├── evaluator.py         # Evaluator (inchangé)
│   ├── round.py             # RoundProcessor (ex-PoolRoundProcessor)
│   └── operators.py         # Operator / Mutator / Crossover (ABC + registre)
├── peptide/                 # l'existant, inchangé fonctionnellement
│   ├── residues.py          # AMINO_ACID_DF & convertisseurs
│   ├── peptide.py           # Peptide(Individual)
│   ├── mutators.py          # les 12 opérateurs de liste
│   └── assembly.py          # assemble_peptide
└── molecule/                # NOUVEAU
    ├── molecule.py          # Molecule(Individual)
    ├── graph_ops.py         # opérateurs Graph-GA (crossover + mutation)
    ├── selfies_ops.py       # opérateurs STONED       [extra: selfies]
    ├── crem_ops.py          # opérateurs CReM         [extra: crem]
    ├── scaffold_ops.py      # scaffold hopping 1°–4°
    └── filters.py           # validité, PAINS, SA score, bornes de propriétés
```

Rétrocompatibilité : `pepflex_lib/__init__.py` reste un shim qui réexporte tout, avec `DeprecationWarning`. Les utilisateurs de `pip install pepflex==0.0.4` ne cassent pas.

### 3.2 La classe `Molecule`

Différence fondamentale avec `Peptide` : **l'état n'est pas une liste, c'est un graphe.**

```python
class Molecule(Individual):
    """État canonique = SMILES. Mol RDKit mis en cache, jamais sérialisé."""
    def __init__(self, smiles, molecule_id=None, history=None, source_generation_params=None):
        self.smiles = canonical_smiles(smiles)   # vérité
        self._mol = None                         # cache paresseux
        ...

    @property
    def mol(self) -> Chem.Mol: ...               # parse paresseux + cache
    @property
    def scaffold(self) -> str: ...               # Murcko, en cache
    @property
    def inchikey(self) -> str: ...               # pour la déduplication
```

Décisions :
- **SMILES canonique comme vérité**, `Mol` en cache paresseux. Parce que `PoolRoundProcessor` fait des `copy.deepcopy` sur toute la population à chaque round (ligne 1390) ; un `Mol` RDKit est coûteux à copier et ne se sérialise pas.
- **InChIKey pour la déduplication** : un GA régénère massivement les mêmes structures. Un cache mémoire sur l'oracle, indexé par InChIKey, est le gain de perf le plus important du module (`mol_ga` le fait explicitement).
- `history` et `source_generation_params` : identiques au `Peptide`, on garde la traçabilité de lignée.

### 3.3 Les opérateurs

Signature unique, qui généralise celle du `PeptideMutator` actuel :

```python
Mutator:   (Molecule, rng, **params) -> List[Molecule]     # 0..n enfants
Crossover: (Molecule, Molecule, rng, **params) -> List[Molecule]
```

Deux différences assumées avec l'API peptide actuelle :
- **Retour de liste, pas d'objet unique.** Un crossover de graphe peut produire 0 enfant (échec de réaction) comme 4 (le papier de design moléculaire sous contrainte en signale 0 à 4). Il faut que l'échec soit un cas normal, pas une exception.
- **`rng` explicite** (`numpy.random.Generator`), pas le `random` global. Indispensable à la reproductibilité d'un papier.

#### Inventaire des opérateurs v1

**`graph_ops` — Graph-GA (le cœur, sans dépendance externe)**

Crossover :
- `crossover_nonring` — coupe une liaison acyclique dans chaque parent, recombine les moitiés
- `crossover_ring` — coupe deux liaisons de cycle, fusionne les systèmes cycliques (c'est la partie délicate : c'est ce qui permet au GA de créer de nouveaux cycles)

Mutation :
- `atom_insertion` / `atom_deletion`
- `atom_substitution` (C→N, C→O… respectant la valence)
- `bond_order_change` (simple ↔ double ↔ triple, hors aromatique)
- `ring_bond_change` (c'est l'opérateur qui ouvre et ferme les cycles)
- `append_fragment` / `delete_fragment` — greffe depuis une liste de briques génériques

Chaque mutation : tenter → `SanitizeMol` → rejeter silencieusement si échec. D'où le retour de liste.

> ⚠️ **Corrigé après implémentation — la fourchette « 30–60 % d'échec » est fausse au niveau de l'opérateur.**
> Elle confond deux taux. Le taux de rejet **par produit candidat** est bien élevé.
> Mais un opérateur ne tente pas une seule règle : `_apply_mutation_rules` tire une
> permutation de son jeu de règles avec le `rng` et **retourne le premier produit
> accepté**. Le taux de succès **au niveau de l'opérateur** est donc tout autre.
>
> Mesuré avec la méthodologie des tests (`tests/test_graph_ops.py` : 200 tentatives
> seedées sur le panel de sept entrées médicinales — aspirine, benzène, caféine,
> paracétamol, ibuprofène, biphényle, bicyclo fusionné — avec `min_heavy_atoms=5`) :
>
> | Opérateur | Succès / 200 | Taux |
> |---|---|---|
> | `atom_substitution` | 200 | **1.00** |
> | `ring_bond_change` | 200 | **1.00** |
> | `append_fragment` | 200 | **1.00** |
> | `atom_insertion` | 171 | 0.85 |
> | `atom_deletion` | 143 | 0.71 |
> | `delete_fragment` | 143 | 0.71 |
> | `bond_order_change` | 114 | 0.57 |
> | **`graph_mutate`** (l'opérateur de tête) | **194** | **0.97** |
>
> Soit **0.57 à 1.00**, pas 40 à 70 %. Et les zéros résiduels, visibles molécule par
> molécule, ne sont pas des échecs de chimie mais des **impossibilités
> structurelles** : `bond_order_change` ne retourne rien sur le benzène (0/100)
> parce qu'il **refuse correctement les liaisons aromatiques** — toutes ses règles
> sont écrites avec un symbole de liaison simple, double ou triple explicite, qui
> en SMARTS ne peut pas apparier une liaison aromatique. Un benzène n'a aucune
> liaison dont l'ordre soit modifiable ; l'opérateur a raison de ne rien rendre.
> De même `atom_deletion` rend 0 sur le biphényle (aucun atome non aromatique à
> retirer) et `delete_fragment` 0 sur le bicyclo fusionné (aucun fragment
> détachable).
>
> Côté crossover la mesure donne `crossover_ring` 1.00 et `graph_crossover` 1.00,
> mais **`crossover_nonring` 0.48** : plus bas que la fourchette ci-dessus, pour la
> même raison structurelle (le benzène n'a aucune liaison acyclique à couper, et
> les moitiés du biphényle tombent sous le plancher d'atomes lourds).
>
> **Conséquence :** la docstring du module ne doit pas promettre « 30–60 % » comme
> un fait. Les tests l'ont d'ailleurs compris : `test_mutation_is_productive`
> assert `successes > 0`, c'est-à-dire la **productivité**, pas un taux.

**`scaffold_ops` — mutation de scaffold (la valeur ajoutée du module)**

Mappés sur la classification 1°–4° :
- `heterocycle_swap` (1°) — table de bioisostères de cycles, pilotée par un fichier de règles (pyridine↔pyrimidine↔pyrazine, phényl↔thiophène…)
- `ring_open` / `ring_close` (2°) — **dirigé** : on cible explicitement le système cyclique du scaffold de Murcko (voir le ⚠️ ci-dessous : ce n'est *pas* « déjà couvert partiellement » par `ring_bond_change`)
- `peptidomimetic_swap` (3°) — **le pont avec le module peptide** : remplacement d'une liaison amide par ses bioisostères classiques (1,2,3-triazole, oléfine, sulfonamide, ester). Permet de faire évoluer un peptide *vers* une petite molécule dans le même pool.
- `ring_system_swap_2d` (4°, **substitut 2D déclaré**) — échange un système cyclique contre un surrogate de littérature de taille comparable et de même motif d'attache. Ce n'est **pas** du hopping topologique : aucune forme, aucun volume, aucun pharmacophore 3D n'est calculé nulle part dans le module (voir la question 3 de la §5, toujours ouverte).
- `decorate_scaffold` — on gèle le scaffold (`protected_ids`) et on ne fait muter que les substituants. Opération la plus demandée en pratique : optimisation de hit à scaffold constant. Le contrat est **vérifié, pas supposé** : le scaffold de Murcko de chaque candidat est recalculé et comparé à celui du parent.

> ⚠️ **Corrigé après implémentation — la relation réelle entre `ring_bond_change` et `ring_open`/`ring_close`.**
> La formule initiale, « déjà couvert partiellement par `ring_bond_change` », est
> fausse : les deux opérateurs n'ont pas le même contrat, et le second n'est pas une
> version dégradée du premier.
>
> | | `graph_ops.ring_bond_change` | `scaffold_ops.ring_open` |
> |---|---|---|
> | Règle d'ouverture | `[*:1]@[*:2]>>([*:1].[*:2])` | `[C,N,O,S;!a;R:1]-@[C,N,O,S;!a;R:2]>>([*:1].[*:2])` |
> | Liaisons visées | **toute** liaison de cycle, aromatique comprise (la molécule est kékulisée d'abord, un aromatique s'ouvre donc en polyène) | une liaison de cycle **simple et non aromatique** entre C/N/O/S |
> | Ciblage du cœur | **aucun** — un cycle de substituant est aussi légitime que le cœur | les **deux** atomes coupés doivent appartenir au scaffold de Murcko, vérifié en relisant `react_atom_idx` sur le produit et en l'intersectant avec `scaffold_atom_indices` |
> | Garde sur le nombre de cycles | aucune (seulement `max_ring_size`, défaut 9) | le nombre de cycles doit baisser d'**exactement un** |
> | Garde de flexibilité | aucune | gain d'au moins `min_rotatable_gain` liaisons rotables |
> | Peut aussi fermer | oui, tire ouverture/fermeture avec `open_probability` | non, `ring_close` est un opérateur séparé |
>
> Autrement dit `ring_bond_change` est **aveugle au scaffold** : c'est une mutation
> topologique non dirigée, et c'est son rôle dans un Graph-GA. `ring_open` est
> **strictement plus étroit sur tous les axes**. Il n'y a donc pas « couverture
> partielle » : il y a deux contrats disjoints en intention.
>
> **Note sur le piège SMARTS, et sur ce que `ring_bond_change` ne fait pas.** Le
> risque réel existe, mais pas là où on l'attendait. Un gabarit générique écrit
> naïvement comme `[*;R:1]-[*;R:2]` apparie des atomes **appartenant à un cycle**,
> et non une **liaison de cycle** : sur la nicotine (`CN1CCC[C@H]1c1cccnc1`) il
> apparie la liaison biaryle inter-cycles, dont les deux atomes sont chacun dans un
> cycle sans que la liaison elle-même en soit une, et la coupe —  vérifié, il rend
> bien `CN1CCCC1.c1ccncc1`, deux fragments. **Le code expédié ne commet pas cette
> erreur** : `ring_bond_change` utilise `@`, la primitive *liaison de cycle*, qui
> sur la nicotine n'apparie que les onze vraies liaisons de cycle et jamais la
> liaison biaryle ; sur 50 graines, zéro produit déconnecté. `ring_open` va plus
> loin avec `-@` (liaison de cycle **simple**) plus le test d'appartenance au
> scaffold. La leçon à retenir de cette note est donc : **`R` qualifie l'atome,
> `@` qualifie la liaison** — c'est la distinction qui sépare l'ouverture de cycle
> de la fragmentation.
>
> **Et le nombre de cycles n'est pas un invariant sûr pour le remplacement de
> système cyclique.** `ring_open` peut exiger « −1 cycle » parce qu'il ouvre.
> `ring_system_swap_2d` ne le peut pas : le SSSR symétrisé de RDKit compte
> **3 cycles** pour le bicyclo[1.1.1]pentane (`C12CC(C1)C2`) et 4 pour
> l'adamantane. Remplacer un benzène (1 cycle) par un bicyclo[1.1.1]pentane — le
> surrogate non classique du phényle le mieux documenté — fait donc passer le
> compte de 1 à 3. Ce n'est pas un défaut du produit, **c'est le remplacement
> lui-même** ; une garde « nombre de cycles préservé » rejetterait précisément la
> transformation recherchée. Seul `heterocycle_swap` (1°), qui échange un cycle
> contre un cycle de même taille, peut légitimement conserver cet invariant — et
> le fait.

**`selfies_ops` — STONED [extra]**
- `selfies_point_mutation` — remplacement / insertion / délétion d'un token SELFIES, validité garantie
- `selfies_interpolate(a, b)` — chemin chimique entre deux molécules, c'est un crossover déguisé et très efficace

> ⚠️ **Corrigé après implémentation — l'insertion SELFIES n'est pas une opération d'agrandissement.**
> L'intuition « insérer un token ⇒ molécule plus grosse » est fausse, et c'est une
> propriété de la grammaire, pas un bug. Un token SELFIES porte un état de
> dérivation : l'insérer **réinterprète tout ce qui le suit**, et un token qui
> sature une valence ou ferme un cycle tronque la suite de la chaîne.
>
> Mesuré sur l'aspirine (13 atomes lourds), en énumérant les enfants distincts du
> mode `insert` sur 300 graines : **51 des 156 enfants distincts (33 %) sont plus
> *petits* que le parent**, le plus petit tombant à **1 atome lourd** (`C`), avec
> des produits intermédiaires comme `CC(=O)O` (4 atomes). Le maximum observé est
> 14, soit un seul atome de plus que le parent.
>
> **Conséquence :** `selfies_point_mutation` **ne peut pas servir d'opérateur
> « grow »**, quel que soit son mode. Pour faire croître une molécule de façon
> contrôlée, il faut `append_fragment` (`graph_ops`) ou `crem_grow` (`crem_ops`),
> qui opèrent sur le graphe et dont la taille du produit est prévisible. Le
> plancher `min_heavy_atoms` du pipeline de filtres reste la seule protection
> contre la dérive vers le fragment, et il n'est pas facultatif ici.

**`crem_ops` — fragments contextuels [extra]**
- `crem_mutate` / `crem_grow` / `crem_link` — passe-plats sur l'API CReM, avec `protected_ids` câblé sur le scaffold de Murcko. C'est la voie « synthétisabilité » du module.

### 3.4 Filtres et garde-fous

Le GA va dériver vers des monstres (gros, lipophiles, instables) si rien ne l'en empêche. Un `FilterPipeline` appliqué **après chaque opérateur**, avant l'évaluation coûteuse :

- validité RDKit + un seul fragment (pas de sels/mélanges)
- bornes d'atomes lourds (défaut 8–40, aligné sur « quelques cycles aromatiques »)
- bornes de propriétés (MW, cLogP, HBD/HBA, TPSA, rotatables)
- SA score (synthetic accessibility, de RDKit Contrib — ni réécrit ni vendorisé, voir la question 4 de la §5)
- alertes de substructures — **PAINS seulement par défaut, BRENK sur option** (voir le ⚠️ ci-dessous)
- unicité par InChIKey dans le pool

> ⚠️ **Corrigé après implémentation — BRENK ne peut pas être un catalogue d'alertes par défaut.**
> Mettre « PAINS, Brenk » dans le même souffle était une erreur : les deux
> catalogues ne servent pas le même usage. PAINS cible les interférences de
> dosage ; BRENK est une liste de *tri de chimiothèque* bien plus agressive, qui
> recale des médicaments commercialisés. Vérifié contre `FilterCatalog` de RDKit :
>
> | Molécule | PAINS | BRENK |
> |---|---|---|
> | aspirine | — | **`phenol_ester`** |
> | paracétamol | — | **`hydroquinone`** |
> | caféine | — | — |
>
> Un filtre par défaut qui rejette l'aspirine *et* le paracétamol ne filtre pas
> des monstres, il **vide la population de son chimiquement familier** — et sur un
> GA, dont la pression de sélection est déjà forte, c'est une amputation invisible.
> Le défaut expédié est donc `DEFAULT_ALERT_CATALOGS = ("PAINS",)`. BRENK reste
> disponible, nommément et par choix explicite (`catalogs=["PAINS", "BRENK"]`),
> comme NIH et ZINC. Aucun SMARTS n'est vendorisé : tout vient de `FilterCatalog`.
>
> **Même logique pour le plancher de cLogP.** Le défaut est
> `clogp = (-2.0, 5.0)`, et le plancher n'est pas un chiffre rond choisi au
> hasard : la caféine est à **−1.03**, donc un plancher à −1.0 la rejette.
> −2.0 est le prix à payer pour qu'un oracle à saveur de solubilité ne
> transforme pas la population en sucre, *sans* exclure un xanthine d'usage
> courant. Les profils plus serrés (`FRAGMENT_PROFILE`, `LEAD_LIKE_PROFILE`,
> à −1.0) existent et sont opt-in : resserrer est un choix de campagne, pas un
> défaut.

Les filtres sont des `DataFrame → DataFrame` : **ils s'écrivent directement comme étapes de l'`Evaluator` existant**, aucune nouvelle machinerie nécessaire.

### 3.5 Validation

Sans benchmark, personne ne croira le module. Deux niveaux :

1. ✅ **Unitaire — fait.** Chaque opérateur : produit du SMILES valide, préserve la connectivité attendue, est déterministe à `rng` fixé. Dernier point **amendé** : on n'assert pas « un taux d'échec dans une fourchette attendue » mais la **productivité** (`successes > 0`), plus un seuil de majorité sur l'opérateur de tête — voir le ⚠️ de la §3.3, la fourchette annoncée était fausse.
2. ❌ **Bout en bout — PAS FAIT.** C'est le principal reste à faire du module, et il faut le dire sans détour : **PepFlex ne publie aucun score GuacaMol ni PMO, et il ne faut pas en inférer un du fait qu'il réimplémente une méthode qui en a de bons.** Tant que ce benchmark n'existe pas, le module est une implémentation bien testée d'opérateurs publiés, pas un optimiseur validé. Le plan reste celui-ci : rejouer une poignée d'oracles GuacaMol (MIT, réutilisables : rediscovery d'Albuterol / Célécoxib, MPO) et comparer à la ligne Graph-GA publiée. L'objectif n'est pas de battre l'état de l'art, c'est de **prouver qu'on est dans le même ordre de grandeur** — ce qui suffit à valider que les opérateurs sont corrects.

---

## 4. Plan d'exécution — *état réel*

> ⚠️ **Mis à jour après implémentation.** Les étapes 0 à 6 sont faites, **à une
> exception près qu'il ne faut pas enterrer** : le rejeu GuacaMol de bout en bout
> de l'étape 3 n'est **pas** fait et constitue le principal reste à faire du
> module. Voir la §3.5.

| Étape | Contenu | État |
|---|---|---|
| **0** | Corriger le `NameError` ligne 62, passer à `logging`, rendre l'écriture CSV de l'`Evaluator` optionnelle, ajouter pytest + CI | ✅ **fait** |
| **1** | Éclater le monofichier en `core/` + `peptide/`, avec shim de rétrocompatibilité | ✅ **fait** |
| **2** | `molecule/molecule.py` + `graph_ops.py` (Graph-GA complet) + `filters.py` | ✅ **fait** |
| **3a** | Tests unitaires | ✅ **fait** |
| **3b** | **Un oracle GuacaMol de bout en bout** | ❌ **NON FAIT — principal reste à faire** |
| **4** | `scaffold_ops.py` | ✅ **fait** (1°, 2°, 3°, plus le substitut 2D déclaré du 4°) |
| **5** | `selfies_ops.py`, `crem_ops.py` en extras | ✅ **fait** |
| **6** | `peptidomimetic_swap` + exemple peptide→petite molécule | ✅ **fait** (couvert par les tests de coexistence des deux couches) |
| **7** | **Élitisme** dans le processeur de round | 🚧 **en cours** — ajouté en parallèle, hors du périmètre de cette révision ; l'API n'est pas décrite ici |

---

## 5. Questions ouvertes — *état après implémentation*

> ⚠️ **Mis à jour après implémentation.** Deux questions sont tranchées, une est
> partiellement tranchée, une reste entièrement ouverte. Les questions encore
> ouvertes le restent : on ne fabrique pas de résolution.

1. ✅ **Nom — tranché : le projet reste `pepflex`.** « PepFlex » est effectivement
   inexact maintenant que le module couvre les petites molécules, mais renommer
   casserait l'historique d'installation sans rien apporter de technique.
   `MolFlex` est abandonné. Le titre de cette note, qui en v0.1 annonçait
   « PepFlex → MolFlex », a été corrigé en conséquence ; l'extra à installer
   est `pip install pepflex[crem,selfies]` et non `molflex[...]` — la §1.5 a été
   corrigée en conséquence.

2. 🟡 **Pool hétérogène — partiellement tranché.** Ce qui est **implémenté** :
   peptides et petites molécules coexistent dans **un même processus**, dans des
   **pools séparés**, partageant le même `RoundProcessor`, le même `Evaluator` et
   la même sérialisation de pool — et `peptidomimetic_swap` est le **pont
   explicite** entre les deux couches, qui transforme un amide de squelette
   peptidique en bioisostère exploitable ensuite par les opérateurs petite
   molécule. C'est l'option « deux pools + opérateur de pont » de la question
   initiale, et elle est couverte par des tests dédiés.
   Ce qui **reste ouvert** : le *vrai* pool unique hétérogène, c'est-à-dire une
   population contenant simultanément des `Peptide` et des `Molecule` sous une
   même sélection. La difficulté n'a pas changé de nature — le crossover
   inter-type n'a pas de sens par défaut, et il faudrait décider si l'on
   l'interdit, si on le dégrade en mutation, ou si l'on convertit le peptide en
   `Molecule` avant de croiser. Rien de tout cela n'est tranché.

3. ⬜ **Cible 3D — toujours ouverte, et toujours reportée.** Aucune génération de
   conformères (ETKDG) n'est dans le pipeline, et aucun descripteur 3D n'est
   calculé nulle part dans le module. C'est la raison pour laquelle le hopping de
   4° n'existe que sous forme de substitut 2D déclaré (§3.3) : un vrai saut
   topologique est *défini* par la similarité de forme et de pharmacophore 3D.
   La question du cache change effectivement de nature dès qu'un conformère entre
   dans la boucle, et elle n'est pas instruite. **Reportée au-delà de la v1.**

4. ✅ **SA score — tranché : ni réécriture, ni vendorisation.** La troisième option,
   absente de la formulation initiale, est la bonne : le script est **déjà
   installé avec RDKit** et joignable par `RDConfig.RDContribDir` (vérifié :
   `<site-packages>/rdkit/Contrib/SA_Score`, `sascorer.calculateScore` rend 1.58
   sur l'aspirine). Aucun code tiers n'est copié dans l'arbre, aucune divergence
   de maintenance n'est créée, et la question de licence devient sans objet.
   L'import est fait paresseusement et l'absence du script est traitée comme une
   dépendance optionnelle manquante, pas comme une erreur.

---

## Références

- Jensen, J. H. *A graph-based genetic algorithm and generative model/Monte Carlo tree search for the exploration of chemical space.* Chem. Sci. **2019**, 10, 3567. DOI 10.1039/C8SC05372C
- Nigam, A. et al. *Beyond generative models: STONED algorithm for molecules using SELFIES.* Chem. Sci. **2021**, 12, 7079. DOI 10.1039/D1SC00231G
- Polishchuk, P. *CReM: chemically reasonable mutations framework for structure generation.* J. Cheminform. **2020**, 12, 28. DOI 10.1186/s13321-020-00431-w
- Sun, H. et al. *Classification of scaffold-hopping approaches.* Drug Discov. Today **2012**, 17, 44–57.
- Gao, W. et al. *Sample Efficiency Matters: A Benchmark for Practical Molecular Optimization (PMO).* NeurIPS **2022**. github.com/wenhao-gao/mol_opt
- Tripp, A. & Hernández-Lobato, J. M. *Genetic algorithms are strong baselines for molecule generation.* arXiv:2310.09267. github.com/AustinT/mol_ga
- Brown, N. et al. *GuacaMol: Benchmarking Models for De Novo Molecular Design.* J. Chem. Inf. Model. **2019**, 59, 1096.
