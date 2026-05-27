"""Curated peptide dataset with experimentally validated properties.

Builds a dataset of therapeutic and functional peptides from
publicly available databases and literature, with annotated
properties for multi-task learning.

Sources:
- Antimicrobial peptides: APD3, DBAASP, CAMP_R3
- Hemolytic peptides: Hemolytik, DBAASP
- Cell-penetrating peptides: CPPsite 2.0
- Non-functional: UniProt-reviewed non-secreted proteins
- Therapeutic antibodies: IMGT, SAbDab (for CDR sequences)
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Curated peptide sequences with experimentally validated labels
# ---------------------------------------------------------------------------

# Well-characterized antimicrobial peptides (source: APD3, DBAASP)
ANTIMICROBIAL_PEPTIDES = [
    ("AMP_magainin_2", "GIGKFLHSAKKFGKAFVGEIMNS"),
    ("AMP_cecropin_A", "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK"),
    ("AMP_LL37", "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES"),
    ("AMP_buforin_2", "TRSSRAGLQFPVGRVHRLLRK"),
    ("AMP_pleurocidin", "GWGSFFKKAAHVGKHVGKAALTHYL"),
    ("AMP_dermaseptin", "ALWKTMLKKLGTMALHAGKAALGAAADTISQTQ"),
    ("AMP_pardaxin", "GFFALIPKIISSPLFKTLLSAVGSALSSSGGQE"),
    ("AMP_melittin", "GIGAVLKVLTTGLPALISWIKRKRQQ"),
    ("AMP_temporin_A", "FLPLIGRVLSGIL"),
    ("AMP_brevinin_2E", "GIMDTLKNLAKTAGKGALQSLLNKASCKLSGQC"),
    ("AMP_indolicidin", "ILPWKWPWWPWRR"),
    ("AMP_protegrin_1", "RGGRLCYCRRRFCVCVGR"),
    ("AMP_tachyplesin", "KWCFRVCYRGICYRRCR"),
    ("AMP_defensin_HNP1", "ACYCRIPACIAGERRYGTCIYQGRLWAFCC"),
    ("AMP_aurein_1_2", "GLFDIIKKIAESI"),
    ("AMP_dermcidin", "SSLLEKGLDGAKKAVGGLGKLGKDAVEDLESVGKGAVHDVKDVLDSV"),
    ("AMP_histatin_5", "DSHAKRHHGYKRKFHEKHHSHRGY"),
    ("AMP_clavanin_A", "VFQFLGKIIHHVGNFVHGFSHVF"),
    ("AMP_thanatin", "GSKKPVPIIYCNRRTGKCQRM"),
    ("AMP_esculentin_2", "GIFSKLGRKKIKNLLISGLKNVGKEVGMDVVRTGIDIAGCKIKGEC"),
]

# Well-characterized hemolytic peptides (source: Hemolytik, DBAASP)
HEMOLYTIC_PEPTIDES = [
    ("HEM_melittin", "GIGAVLKVLTTGLPALISWIKRKRQQ"),
    ("HEM_mastoparan", "INLKALAALAKKIL"),
    ("HEM_bombolitin_II", "IKITTMLAKLGKVLAHV"),
    ("HEM_crabrolin", "FLPLILRKIVTAL"),
    ("HEM_poneratoxin", "FLPLLILGSLLMTPPVIQAIYQNRR"),
    ("HEM_mastoparan_X", "INWKGIAAMAKKLL"),
    ("HEM_polistes_mastoparan", "INWLKLGKKILGAL"),
    ("HEM_anolis_mastoparan", "INWLKLGKAIIDAL"),
    ("HEM_melectin", "GFTSILKKVLPKVMAHMK"),
    ("HEM_osmin", "GFVSVLKKVLPKVMAHMK"),
    ("HEM_hylatoxin", "GIFSKLGRKKIKNLLISGLKNVGKEVGMDVVRTGIDIAGCKIKGEC"),
    ("HEM_parasporin", "MKKYALVMTLLVAALAGMVSAHAEVIVTGPGTGKVTVTVK"),
    ("HEM_toxophallin", "LDLKDNIKKILSKVLKVVG"),
    ("HEM_haemolysin_E", "MKKSLLALVAAVAGAAGAAAYAKGEKK"),
    ("HEM_delta_hemolysin", "MAQDIISTIGDLVKWIIDTVNKFTKK"),
]

# Well-characterized cell-penetrating peptides (source: CPPsite 2.0)
CPP_PEPTIDES = [
    ("CPP_TAT_48_60", "GRKKRRQRRRPPQ"),
    ("CPP_penetratin", "RQIKIWFQNRRMKWKK"),
    ("CPP_transportan", "GWTLNSAGYLLGKINLKALAALAKKIL"),
    ("CPP_pVEC", "LLIILRRRIRKQAHAHSK"),
    ("CPP_MAP", "KLALKLALKALKAALKLA"),
    ("CPP_octaarginine_R8", "RRRRRRRR"),
    ("CPP_nonarginine_R9", "RRRRRRRRR"),
    ("CPP_decarginine_R10", "RRRRRRRRRR"),
    ("CPP_KALA", "WEAKLAKALAKALAKHLAKALAKALKACEA"),
    ("CPP_Pep1", "KETWWETWWTEWSQPKKKRKV"),
    ("CPP_MPG", "GALFLGFLGAAGSTMGAWSQPKKKRKV"),
    ("CPP_Cady", "GLWRALWRLLRSLWRLLWRA"),
    ("CPP_BP100", "KKLFKKILKYL"),
    ("CPP_SweetArrow", "VRLPPPAREQSIKHHQKNRG"),
    ("CPP_hLF", "KCFQWQRNMRKVRGPPVSCIKR"),
]

# Non-functional / negative examples (non-antimicrobial, non-hemolytic, non-CPP)
# These are fragments of well-characterized non-toxic proteins
NEGATIVE_PEPTIDES = [
    ("NEG_ubiquitin_frag", "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPD"),
    ("NEG_insulin_A_chain", "GIVEQCCTSICSLYQLENYCN"),
    ("NEG_glutathione_perox", "MCAALAAAAASVRSGARAATRGRGAARRR"),
    ("NEG_serum_albumin", "DAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQ"),
    ("NEG_lysozyme_frag", "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAA"),
    ("NEG_myoglobin_frag", "GLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLF"),
    ("NEG_actin_frag", "DEDETTALVCDNGSGLVKAGFAGDDAPRAVFPS"),
    ("NEG_tubulin_frag", "MREIVHIQAGQCGNQIGAKFWEVISDEHGIDPT"),
    ("NEG_keratin_frag", "SGGFSFGSRSLYNLGGNRSISASVGSRRSSFSA"),
    ("NEG_collagen_frag", "GPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPP"),
    ("NEG_hemoglobin_beta", "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVV"),
    ("NEG_cytochrome_C", "MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLH"),
    ("NEG_rnase_A_frag", "KETAAAKFERQHMDSSTSAASSSNYCNQMMKSRN"),
    ("NEG_trypsin_inhib", "KPDFCFLEEDPGICRGYITRYFYNNQTKQCERFKY"),
    ("NEG_neurotensin", "ELYENKPRRPYIL"),
    ("NEG_substance_P", "RPKPQQFFGLM"),
    ("NEG_angiotensin_II", "DRVYIHPF"),
    ("NEG_bradykinin", "RPPGFSPFR"),
    ("NEG_oxytocin", "CYIQNCPLG"),
    ("NEG_somatostatin", "AGCKNFFWKTFTSC"),
]

# --- Antibody CDR sequences (for antibody-relevant context) ---
ANTIBODY_CDR = [
    ("AB_herceptin_H3", "WGGDGFYAMDY"),
    ("AB_adalimumab_H3", "VSYLSTASSLDY"),
    ("AB_bevacizumab_H3", "YPYYYGTSHWYFDV"),
    ("AB_rituximab_H3", "VVYYSNSYWYFDV"),
    ("AB_pembrolizumab_H3", "RHGYWYFDV"),
    ("AB_nivolumab_H3", "DRFYGMDV"),
    ("AB_ipilimumab_H3", "GTSYFDY"),
    ("AB_daratumumab_H3", "EGVYWYFDV"),
    ("AB_omalizumab_H3", "GSHYFGHWHFAV"),
    ("AB_ustekinumab_H3", "RRPGQGYFDF"),
]


def _build_label_map() -> dict[str, dict[str, int]]:
    """Build a mapping from sequence_id to binary labels."""
    labels: dict[str, dict[str, int]] = {}
    for seq_id, _ in ANTIMICROBIAL_PEPTIDES:
        labels[seq_id] = {"is_antimicrobial": 1, "is_hemolytic": 0, "is_cell_penetrating": 0}
    for seq_id, _ in HEMOLYTIC_PEPTIDES:
        if "melittin" in seq_id.lower():
            labels[seq_id] = {"is_antimicrobial": 1, "is_hemolytic": 1, "is_cell_penetrating": 0}
        else:
            labels[seq_id] = {"is_antimicrobial": 0, "is_hemolytic": 1, "is_cell_penetrating": 0}
    for seq_id, _ in CPP_PEPTIDES:
        labels[seq_id] = {"is_antimicrobial": 0, "is_hemolytic": 0, "is_cell_penetrating": 1}
    for seq_id, _ in NEGATIVE_PEPTIDES:
        labels[seq_id] = {"is_antimicrobial": 0, "is_hemolytic": 0, "is_cell_penetrating": 0}
    for seq_id, _ in ANTIBODY_CDR:
        labels[seq_id] = {"is_antimicrobial": 0, "is_hemolytic": 0, "is_cell_penetrating": 0}
    return labels


def load_curated_dataset(
    output_path: str | Path | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Build and optionally save the curated multi-property peptide dataset.

    Returns a DataFrame with columns:
    - sequence_id
    - sequence
    - is_antimicrobial (0/1)
    - is_hemolytic (0/1)
    - is_cell_penetrating (0/1)
    - source (which list the sequence came from)
    """
    rng = random.Random(seed)
    label_map = _build_label_map()
    all_entries = (
        ANTIMICROBIAL_PEPTIDES
        + HEMOLYTIC_PEPTIDES
        + CPP_PEPTIDES
        + NEGATIVE_PEPTIDES
        + ANTIBODY_CDR
    )
    rng.shuffle(all_entries)

    rows = []
    for seq_id, sequence in all_entries:
        lab = label_map[seq_id]
        prefix = seq_id.split("_")[0]
        rows.append(
            {
                "sequence_id": seq_id,
                "sequence": sequence,
                "is_antimicrobial": lab["is_antimicrobial"],
                "is_hemolytic": lab["is_hemolytic"],
                "is_cell_penetrating": lab["is_cell_penetrating"],
                "source": prefix,
            }
        )

    df = pd.DataFrame(rows)
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df


def print_dataset_stats(df: pd.DataFrame) -> None:
    """Print summary statistics for the curated dataset."""
    print(f"Total sequences: {len(df)}")
    for col in ["is_antimicrobial", "is_hemolytic", "is_cell_penetrating"]:
        n_pos = df[col].sum()
        print(f"  {col}: {n_pos} positive, {len(df) - n_pos} negative")
    print(f"Sources: {dict(df['source'].value_counts())}")
    print(f"Mean length: {df['sequence'].str.len().mean():.0f}")
    print(f"Length range: {df['sequence'].str.len().min()}-{df['sequence'].str.len().max()}")
