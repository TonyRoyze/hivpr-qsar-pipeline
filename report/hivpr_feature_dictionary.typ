// ============================================================
//  HIVPR Feature Dictionary — Grouped Variable Reference
//  One page per group, detailed descriptions per variable
// ============================================================

#set document(
  title: "HIVPR Feature Dictionary",
  author: "HIVPR QSAR Pipeline",
)

#set page(
  paper: "a4",
  margin: (top: 2.4cm, bottom: 2.4cm, left: 2.6cm, right: 2.6cm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8pt, fill: luma(130))
      #grid(
        columns: (1fr, 1fr),
        align(left)[HIVPR Feature Dictionary],
        align(right)[#counter(page).display("1 of 1", both: true)]
      )
      #line(length: 100%, stroke: 0.4pt + luma(180))
    ]
  },
)

#set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.65em)

#show heading.where(level: 1): it => {
  block[
    #set text(size: 20pt, weight: "bold", fill: rgb("#1a3a5c"))
    #it
    #v(0.15em)
    #line(length: 100%, stroke: 1.5pt + rgb("#1a3a5c"))
  ]
  v(0.6em)
}

// ── variable entry block ─────────────────────────────────────
#let var_entry(name, what, measures, calc, notes: none) = {
  block(
    breakable: true,
    inset: (x: 14pt, y: 12pt),
    radius: 5pt,
    fill: luma(250),
    stroke: 0.6pt + luma(210),
    width: 100%,
  )[
    #text(size: 13pt, weight: "bold", font: "New Computer Modern Sans", fill: rgb("#1a3a5c"))[#name]
    #v(8pt)

    #grid(
      columns: (80pt, 1fr),
      row-gutter: 12pt,
      column-gutter: 8pt,
      align: (left, left),
      [#text(size: 9pt, weight: "bold", fill: luma(110))[WHAT IT IS]],
      [#what],

      [#text(size: 9pt, weight: "bold", fill: luma(110))[WHAT IT MEASURES]],
      [#measures],

      [#text(size: 9pt, weight: "bold", fill: luma(110))[HOW IT'S CALCULATED]],
      [#calc],
    )

    #if notes != none [
      #v(7pt)
      #block(fill: rgb("#f0f4f8"), inset: (x: 9pt, y: 6pt), radius: 3pt)[
        #text(size: 9pt)[*Note:* #notes]
      ]
    ]
  ]
  v(8pt)
}

#let group_intro(text_content) = {
  block(
    inset: (x: 14pt, y: 11pt),
    radius: 5pt,
    fill: rgb("#eaf2fa"),
    stroke: 0.6pt + rgb("#1a3a5c"),
    width: 100%,
  )[#text(size: 10pt)[#text_content]]
  v(14pt)
}

// ============================================================
//  TITLE PAGE
// ============================================================

#align(center)[
  #v(3.2cm)
  #text(size: 25pt, weight: "bold", fill: rgb("#1a3a5c"))[
    HIVPR Feature Dictionary
  ]
  #v(0.5em)
  #text(size: 12.5pt, fill: luma(80))[
    Detailed reference for all 43 molecular descriptors \
    used in the HIVPR QSAR pipeline
  ]
  #v(1em)
  #line(length: 55%, stroke: 1pt + rgb("#1a3a5c"))
  #v(0.9em)
  #text(size: 9.5pt, fill: luma(100))[
    Organised by descriptor family — one page per group \
    Target: HIV-1 Protease (HIVPR)
  ]
]

#pagebreak()

// ============================================================
//  1. TOPOLOGICAL DESCRIPTORS
// ============================================================

= Topological Descriptors

#group_intro[
  Topological descriptors are derived purely from the molecular *graph* — how atoms are connected to one another — without needing any 3D coordinates. They capture branching, compactness, and overall connectivity patterns, and are some of the oldest and most established descriptor types in cheminformatics (originating with the Kier–Hall connectivity indices of the 1970s–80s).
]

#var_entry(
  "BalabanJ",
  [A topological index that summarises how compact and linear a molecular graph is.],
  [Molecular compactness and linearity. Higher values mean a structure is highly compact with minimal branching; lower, more spread-out values indicate elongated or sparsely connected structures.],
  [Computed from the average of inverse square-root sums of graph-theoretical distances between all pairs of atoms, normalised by the number of bonds in the molecule. It is one of the few topological indices that is relatively independent of molecular size, which makes it useful for comparing molecules of different sizes on shape alone.],
)

#var_entry(
  "BertzCT",
  [A composite complexity index for the whole molecule.],
  [The overall structural complexity of the molecule, combining both *atomic variety* (how many different element types and environments are present) and *bond connectivity patterns* (how intricately those atoms are linked).],
  [Calculated from information-theoretic principles applied to the molecular graph: it sums contributions from the diversity of atom types/environments and the complexity of the bonding network into a single number. Larger, more elaborately connected molecules with diverse atom environments score higher.],
)

#var_entry(
  "Chi0v",
  [The zero-order term in the Kier–Hall valence connectivity index series.],
  [Overall atomic composition and baseline bonding capacity (valence) of the molecule — but *ignores how those atoms are actually arranged* relative to each other.],
  [Computed atom-by-atom as the sum of the inverse square root of each atom's valence delta value (a count reflecting how many bonds/electrons it can form). Because it only sums over individual atoms with no path information, it behaves more like a weighted atom count than a shape descriptor.],
)

#var_entry(
  "Chi1v",
  [The first-order term in the Kier–Hall valence connectivity index series.],
  [Chemical valence at the *individual bond* level — i.e. how the valence properties of two directly bonded atoms combine. This index strongly tracks real physical properties such as boiling point and fat solubility (lipophilicity).],
  [Calculated by summing, over every bond in the molecule, the inverse square root of the product of the valence delta values of the two atoms forming that bond. Unlike Chi0v, this incorporates actual bond connectivity, not just atom composition.],
)

#var_entry(
  "Chi2v",
  [The second-order term in the Kier–Hall valence connectivity index series.],
  [Short-range branching set-ups, specifically by analysing structural *triplets* of bonded atoms (two-bond paths) rather than single atoms or single bonds.],
  [Extends the same valence-delta connectivity formula used for Chi0v/Chi1v but sums over all paths of length two (three consecutive atoms) in the molecular graph. Increasingly sensitive to local branching patterns compared to the lower-order Chi indices.],
)

#var_entry(
  "Kappa1",
  [The first-order Kier shape index.],
  [The total physical size of the molecule, measured by comparing its actual atom/bond count to what an *equivalent straight chain* of the same atom count would have.],
  [Derived from a formula comparing the number of atoms and the number of bonds in the real molecule against a hypothetical fully linear (unbranched) reference chain with the same atom count. Highly branched, compact molecules deviate further from the linear reference.],
)

#var_entry(
  "Kappa2",
  [The second-order Kier shape index.],
  [The elongation or compression of the molecular skeleton, with particular focus on branching that occurs *one bond away from the centre* of the molecule.],
  [Computed similarly to Kappa1 but using two-bond path counts compared against a linear reference chain. Sensitive to whether the molecule is stretched out (elongated) or pulled inward (compact).],
)

#var_entry(
  "Kappa3",
  [The third-order Kier shape index.],
  [Branching *centrality* — i.e. whether a molecule branches tightly near its centre, or instead branches out at its tips/ends.],
  [Computed using three-bond path counts relative to a linear reference chain, in the same family as Kappa1 and Kappa2. A low Kappa3 indicates central branching; a high Kappa3 indicates branching concentrated near the periphery.],
)

#var_entry(
  "HallKierAlpha",
  [A correction factor applied alongside the Kappa shape indices.],
  [Adjusts the Kappa indices to account for the presence of non-carbon atoms — such as Nitrogen, Oxygen, or Sulfur — which have different covalent radii and bonding behaviour than carbon.],
  [Computed as the sum, over all non-hydrogen atoms, of the difference between each atom's covalent radius and the covalent radius of an sp3 carbon, scaled appropriately. Without this correction, the Kappa indices would implicitly assume every atom behaves like carbon.],
)

#pagebreak()

// ============================================================
//  2. SURFACE AREA DESCRIPTORS
// ============================================================

= Surface Area Descriptors

#group_intro[
  Surface area descriptors partition the molecule's total outer (van der Waals) surface area according to a specific atomic property — charge, polarisability, hydrophilicity, or electronic state — rather than reporting a single bulk number. This gives a more nuanced view of *where* on the molecule certain chemical character is concentrated.
]

#var_entry(
  "LabuteASA",
  [The base surface-area descriptor that the other VSA-family descriptors are derived from.],
  [An approximate calculation of the molecule's *total* outer surface area — its van der Waals surface area — based on the sizes of its constituent atoms.],
  [Computed using an additive atomic-contribution model: each atom contributes an amount of surface area based on its van der Waals radius and bonding environment, and these contributions are summed across the whole molecule. Faster to compute than true 3D surface area calculations while remaining highly correlated with them for drug-like molecules.],
)

#var_entry(
  "PEOE_VSA_pos",
  [A charge-partitioned subset of the total surface area.],
  [The specific portion of the molecule's outer surface area that carries a *positive* electrical charge.],
  [First, partial charges are assigned to every atom using the PEOE (Partial Equalization of Orbital Electronegativities) method. Then, the Labute surface area contribution of each atom is summed, but only for atoms whose partial charge is positive. This isolates the electrophilic (positively charged) surface of the molecule.],
  notes: [Relevant to how the molecule's surface might interact electrostatically with negatively charged or electron-rich regions of a binding pocket.]
)

#var_entry(
  "SMR_VSA1",
  [The first bin of the molar-refractivity-weighted surface area partition.],
  [The surface area contributed specifically by *small, tightly packed atoms with low polarizability* — atoms such as Fluorine are a typical example.],
  [Each atom's Labute surface area contribution is binned according to its Crippen molar refractivity value (a measure of an atom's volume and polarisability). SMR_VSA1 captures the lowest-refractivity bin — i.e. the smallest, least polarisable atoms in the structure.],
)

#var_entry(
  "SlogP_VSA1",
  [The first bin of the lipophilicity-weighted surface area partition.],
  [The surface area of atoms that are *highly hydrophilic* (water-loving), strongly polar, or fully charged.],
  [Each atom's Labute surface area contribution is binned according to its Crippen logP (lipophilicity) contribution. SlogP_VSA1 corresponds to the most hydrophilic bin — atoms whose individual logP contribution is most negative.],
)

#var_entry(
  "EState_VSA1",
  [The first bin of the electrotopological-state-weighted surface area partition.],
  [The surface area of atoms that are *both* electron-poor *and* physically buried deep within the molecular structure.],
  [Each atom's Labute surface area contribution is binned according to its E-State (electrotopological state) index, which jointly encodes electronic character and topological accessibility. EState_VSA1 isolates the bin corresponding to atoms with low E-State values — i.e. electron-poor, structurally buried atoms.],
)

#pagebreak()

// ============================================================
//  3. PHYSICOCHEMICAL PROPERTIES
// ============================================================

= Physicochemical Properties

#group_intro[
  Physicochemical descriptors capture the bulk physical and chemical character of a molecule that is most directly tied to how it behaves in the body — absorption, distribution, and ability to reach and bind its target. Several of these form the basis of well-known drug-likeness heuristics such as Lipinski's Rule of Five.
]

#var_entry(
  "MW",
  [The standard, average molecular weight of the compound.],
  [Acts as a baseline proxy for the structural/physical size of the molecule.],
  [Computed as the sum of the *average* atomic masses of every atom in the molecule, including hydrogens. (Average masses reflect the natural isotopic abundance of each element, as opposed to using only the single most common isotope.)],
)

#var_entry(
  "logP",
  [The calculated octanol–water partition coefficient.],
  [Tracks fat versus water solubility (lipophilicity). Higher numbers mean the molecule dissolves more easily in fats/oils, which generally helps it cross biological membranes; lower or negative numbers indicate greater water solubility.],
  [Estimated using an atomic-contribution method: each atom in the molecule is assigned a contribution value based on its type and environment, and these are summed to give the overall logP estimate — without needing to do an actual physical partitioning experiment.],
)

#var_entry(
  "TPSA",
  [Topological Polar Surface Area.],
  [A predictor of how easily the molecule is absorbed through the gut wall. Calculated by summing the surface area contributed specifically by *polar* atoms.],
  [Computed by summing fragment-based surface area contributions for all Oxygen and Nitrogen atoms, plus any Hydrogens directly attached to them. This is done purely from the 2D structure (the molecular graph), without requiring any 3D conformation.],
)

#var_entry(
  "HBD",
  [Hydrogen Bond Donor count.],
  [The total count of hydrogen bond donor groups — specifically O–H and N–H groups — that are available to bind tightly with a target protein.],
  [Counted directly from the molecular structure by identifying all Oxygen and Nitrogen atoms that have at least one Hydrogen atom attached.],
)

#var_entry(
  "HBA",
  [Hydrogen Bond Acceptor count.],
  [The total count of hydrogen bond acceptor atoms — Nitrogen and Oxygen atoms — that are available for binding interactions with a target.],
  [Counted directly from the molecular structure by identifying qualifying Nitrogen and Oxygen atoms capable of accepting a hydrogen bond (i.e. having a lone electron pair available).],
)

#var_entry(
  "RotBonds",
  [Rotatable bond count.],
  [A measure of molecular flexibility. A high count means the molecule has many bonds that can freely rotate, which can make it "floppy" — too much flexibility can hurt drug absorption and increase the entropic cost of binding to a target.],
  [Counted as the number of single bonds in the molecule that are *not* part of a ring and *not* terminal (i.e. they connect two non-terminal heavy atoms), excluding bonds adjacent to triple bonds.],
)

#var_entry(
  "MolRefractivity",
  [Molar refractivity, an additive physical property.],
  [Tracks the overall volume and *polarizability* of the molecule's electron cloud, which in turn correlates strongly with its total physical size.],
  [Calculated using the same type of atomic-contribution approach as logP: each atom is assigned a refractivity contribution based on type and environment, and the total is summed across the molecule.],
)

#var_entry(
  "FractionCSP3",
  [The fraction of sp3-hybridised carbons (Fsp3).],
  [The ratio of three-dimensionally shaped sp3 carbon atoms to the total number of carbon atoms in the molecule. This measures structural "depth" or sphericality, as opposed to flatness.],
  [Calculated by dividing the count of sp3-hybridised carbon atoms by the total count of carbon atoms in the molecule. A value close to 1 means a highly three-dimensional, saturated structure; a value close to 0 means a flat, largely aromatic structure.],
)

#pagebreak()

// ============================================================
//  4. SIZE & SHAPE
// ============================================================

= Size and Shape

#group_intro[
  These are the simplest and most direct structural descriptors — raw counts of atoms and ring systems — used as basic measures of molecular bulk and architecture.
]

#var_entry(
  "NumHeavyAtoms",
  [A direct atom count.],
  [The total count of all non-hydrogen atoms in the molecule — including Carbons, Nitrogens, Oxygens, Halogens, and any other heavy element present.],
  [Computed by simply counting every atom in the molecular structure that is not Hydrogen.],
)

#var_entry(
  "NumRings",
  [A direct ring-system count.],
  [The total count of all individual ring systems present in the molecule, including both flat/aromatic rings and flexible/aliphatic (non-aromatic) rings.],
  [Computed by identifying the Smallest Set of Smallest Rings (SSSR) in the molecular graph and counting them, regardless of whether each ring is aromatic or saturated.],
)

#pagebreak()

// ============================================================
//  5. ELECTRONIC DESCRIPTORS
// ============================================================

= Electronic Descriptors

#group_intro[
  Electronic descriptors describe the distribution of electrical charge across the molecule's atoms, computed using partial charge assignment methods. They help identify the most reactive, electron-rich or electron-poor sites on a molecule.
]

#var_entry(
  "MaxPartialCharge",
  [The single highest atomic partial charge value in the molecule.],
  [Indicates the most electron-deficient, *electrophilic* site on the molecule — i.e. the atom most likely to attract electron density from elsewhere (such as a nucleophilic residue in a binding pocket).],
  [Computed by assigning a partial charge to every atom in the molecule (using an iterative charge-equalisation method), then taking the single highest (most positive) value across all atoms.],
)

#var_entry(
  "MinPartialCharge",
  [The single lowest atomic partial charge value in the molecule.],
  [Points out the most *nucleophilic* (electron-rich) site on the molecule — the atom most likely to donate electron density in an interaction.],
  [Computed the same way as MaxPartialCharge, but taking the lowest (most negative) partial charge value across all atoms instead of the highest.],
)

#var_entry(
  "MaxAbsPartCharge",
  [The largest charge magnitude in the molecule, regardless of sign.],
  [The absolute maximum charge value found anywhere on the molecule — capturing the single most extreme charge concentration, whether positive or negative.],
  [Computed by taking the absolute value of every atom's partial charge and reporting the largest one. Effectively this is whichever has the larger magnitude: MaxPartialCharge, or the absolute value of MinPartialCharge.],
)

#var_entry(
  "NumRadicalElec",
  [A count of unpaired electrons.],
  [Primarily serves as a *data quality metric* in this pipeline, since this value equals 0 for nearly all stable, closed-shell drug molecules.],
  [Computed directly by counting unpaired (radical) electrons assigned to atoms in the molecular structure. A non-zero value is unusual for typical drug-like compounds and may flag an unstable species or a structure-parsing issue.],
)

#pagebreak()

// ============================================================
//  6. DRUG-LIKENESS DESCRIPTORS
// ============================================================

= Drug-likeness Descriptors

#group_intro[
  These descriptors combine structural information into scores or counts specifically designed to assess how compatible a molecule is with the properties typically seen in successful oral drugs.
]

#var_entry(
  "QED",
  [Quantitative Estimate of Drug-likeness — a single composite score.],
  [A unified score from 0 to 1 checking how *ideally* a molecule fits the typical property profile of an oral drug; the closer to 1, the more "drug-like" the overall property balance.],
  [Computed as a weighted combination (geometric mean) of several underlying desirability functions, each scoring how favourable the molecule's value is for properties such as molecular weight, lipophilicity, polar surface area, hydrogen bonding, and number of aromatic rings.],
)

#var_entry(
  "LipinskiHBD",
  [Hydrogen bond donor count under Lipinski's specific rule definition.],
  [A classic rule-of-thumb count of hydrogen bond donors used specifically for checking compliance with Lipinski's "Rule of Five."],
  [Counted using Lipinski's original definition of a hydrogen bond donor, which may differ slightly in edge cases from the general HBD descriptor depending on how certain atom environments are treated.],
)

#var_entry(
  "LipinskiHBA",
  [Hydrogen bond acceptor count under Lipinski's specific rule definition.],
  [A classic rule-of-thumb count of hydrogen bond acceptors used for checking standard Lipinski drug-likeness rules.],
  [Counted using Lipinski's original definition of a hydrogen bond acceptor, again following the specific convention used in the original Rule of Five publication rather than the general-purpose HBA definition.],
)

#var_entry(
  "NumStereoCenters",
  [A count of chiral (stereo) centres.],
  [The count of chiral centres — three-dimensional focal points in the structure — which is crucial because protein active sites typically only accept one specific 3D shape (one enantiomer) of a molecule.],
  [Counted by identifying tetrahedral atoms in the molecular structure whose four substituents are all different, making that atom a stereocentre with defined or assignable (R/S) configuration.],
)

#var_entry(
  "NumSatRings",
  [A count of fully saturated rings.],
  [The total count of fully saturated, non-flat rings in the molecule. These rings improve target binding selectivity by reducing overall molecular flatness.],
  [Counted by identifying ring systems in the molecular structure that contain no aromatic or other unsaturated (double/triple) bonds — i.e. rings that are entirely single-bonded.],
)

#pagebreak()

// ============================================================
//  7. FUNCTIONAL GROUP COUNTS
// ============================================================

= Functional Group Counts

#group_intro[
  Functional group descriptors are computed by pattern-matching specific substructures (SMARTS patterns) against the molecular graph, returning an integer count of how many times that group occurs. These directly reflect the chemical "vocabulary" of the molecule and are especially relevant for identifying peptide-mimicking scaffolds, common in HIV protease inhibitors.
]

#var_entry(
  "fr_amide",
  [Amide group count.],
  [The direct count of amide groups (–C(=O)–N–) in the molecule. Highly critical for tracking *peptide-like backbones*, which are central to protease inhibitor design.],
  [Counted by matching the amide substructure pattern against the molecular graph wherever a carbonyl carbon is directly bonded to a nitrogen atom.],
)

#var_entry(
  "fr_NH0",
  [Tertiary amine count.],
  [The count of tertiary amine nitrogens — a nitrogen atom attached to three carbon atoms and zero hydrogens.],
  [Counted by matching nitrogen atoms in the structure that have exactly three carbon substituents and no attached hydrogen atoms.],
)

#var_entry(
  "fr_NH1",
  [Secondary amine count.],
  [The count of secondary amine nitrogens — a nitrogen atom attached to exactly one hydrogen (and, implicitly, two other substituents).],
  [Counted by matching nitrogen atoms in the structure carrying exactly one hydrogen substituent.],
)

#var_entry(
  "fr_NH2",
  [Primary amine count.],
  [The count of primary amine nitrogens — basic amino groups. These are relatively rare in advanced drug candidates due to their susceptibility to metabolic oxidation.],
  [Counted by matching nitrogen atoms in the structure carrying exactly two hydrogen substituents (i.e. –NH₂ groups).],
)

#var_entry(
  "fr_C_O",
  [Total carbonyl group count.],
  [The total, cumulative count of *all* carbonyl (C=O) groups in the molecule — across amides, esters, ketones, and acids alike, with no exclusions.],
  [Counted by matching every instance of a carbon atom double-bonded to an oxygen atom anywhere in the structure, regardless of what else that carbon is attached to.],
)

#var_entry(
  "fr_C_O_noCOO",
  [Carbonyl count, excluding carboxylate-type groups.],
  [The count of carbonyl groups isolating *pure* ketones and aldehydes, by deliberately excluding acids, esters, and carbamates from the total.],
  [Counted the same way as fr_C_O, but with an additional filtering step that removes any carbonyl carbon that is also bonded to a second Oxygen (as found in carboxylic acids, esters, and carbamates), leaving only ketone/aldehyde-type carbonyls.],
)

#var_entry(
  "fr_halogen",
  [Halogen atom count.],
  [The count of halogen atoms — Fluorine, Chlorine, Bromine, or Iodine — that are directly attached to a carbon atom.],
  [Counted by matching every instance of a Fluorine, Chlorine, Bromine, or Iodine atom bonded directly to a carbon in the molecular structure.],
)

#var_entry(
  "fr_ArN",
  [Aromatic amine count.],
  [The count of aromatic amines — nitrogen-containing amine functional groups that are bound directly to an aromatic ring system.],
  [Counted by matching nitrogen atoms (in an amine-type environment) that are directly bonded to an atom that is part of an aromatic ring.],
)

#var_entry(
  "fr_Ar_OH",
  [Phenol group count.],
  [The count of phenol groups — hydroxyl (–OH) groups directly bound to an aromatic ring framework.],
  [Counted by matching Oxygen atoms carrying a Hydrogen (–OH) that are directly bonded to an aromatic ring carbon.],
)

#var_entry(
  "fr_sulfonamide",
  [Sulfonamide group count.],
  [The count of sulfonamide groups (–SO₂–NH–), which act as crucial *bioisosteres* (functional substitutes) that match the geometry and binding behaviour of protease active sites.],
  [Counted by matching the sulfonamide substructure pattern: a sulfur atom double-bonded to two oxygens and singly bonded to a nitrogen atom.],
)
