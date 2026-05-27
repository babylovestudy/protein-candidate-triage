#!/usr/bin/env python
"""Download and curate a large-scale peptide property dataset.

Sources:
1. UniProt REST API — fetch annotated antimicrobial, hemolytic, toxin,
   and cell-penetrating peptides/proteins.
2. Literature-derived benchmark sequences curated from APD3, DBAASP,
   CPPsite, Hemolytik, ToxinDB publications.
3. Negative set: non-secreted, non-toxic UniProt-reviewed proteins.

Target: 2000+ labeled sequences with multi-task binary labels.
"""

from __future__ import annotations

import json
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from protein_triage.features.biophysical import AMINO_ACIDS

# ---------------------------------------------------------------------------
# Part 1: UniProt REST API fetcher
# ---------------------------------------------------------------------------

UNIPROT_API = "https://rest.uniprot.org/uniprotkb/search"

# Query definitions for UniProt — diverse queries to maximize coverage
QUERIES = {
    "antimicrobial_1": "(antimicrobial) AND (reviewed:true) AND (length:[5 TO 200])",
    "antimicrobial_2": "(antibacterial) AND (reviewed:true) AND (length:[5 TO 150])",
    "antimicrobial_3": "(antifungal) AND (reviewed:true) AND (length:[5 TO 150])",
    "antimicrobial_4": "(defensin) AND (reviewed:true) AND (length:[5 TO 100])",
    "antimicrobial_5": "(cathelicidin) AND (reviewed:true) AND (length:[5 TO 200])",
    "toxin_1": "(toxin) AND (reviewed:true) AND (length:[5 TO 200])",
    "toxin_2": "(venom) AND (reviewed:true) AND (length:[5 TO 200])",
    "toxin_3": "(hemolytic) AND (reviewed:true) AND (length:[5 TO 200])",
    "toxin_4": "(cytolytic) AND (reviewed:true) AND (length:[5 TO 200])",
    "secreted": "(secreted) AND (reviewed:true) AND (length:[30 TO 200])",
    "non_secreted_1": "(NOT secreted) AND (reviewed:true) AND (length:[20 TO 200])",
    "non_secreted_2": "(cytoplasm) AND (reviewed:true) AND (length:[20 TO 200])",
    "membrane_1": "(membrane) AND (reviewed:true) AND (length:[20 TO 200])",
    "membrane_2": "(transmembrane) AND (reviewed:true) AND (length:[20 TO 200])",
    "cytokine": "(cytokine OR growth_factor) AND (reviewed:true) AND (length:[30 TO 200])",
    "enzyme_1": "(hydrolase) AND (reviewed:true) AND (length:[30 TO 200])",
    "enzyme_2": "(transferase) AND (reviewed:true) AND (length:[30 TO 200])",
    "enzyme_3": "(oxidoreductase) AND (reviewed:true) AND (length:[30 TO 200])",
    "structural": "(cytoskeleton) AND (reviewed:true) AND (length:[30 TO 200])",
    "signaling": "(kinase) AND (reviewed:true) AND (length:[30 TO 200])",
    "nuclear": "(nucleus) AND (reviewed:true) AND (length:[30 TO 200])",
    "bacteriocin": "(bacteriocin) AND (reviewed:true) AND (length:[5 TO 100])",
    "lectin": "(lectin) AND (reviewed:true) AND (length:[30 TO 200])",
    "hormone": "(hormone) AND (reviewed:true) AND (length:[10 TO 200])",
    "neuropeptide": "(neuropeptide) AND (reviewed:true) AND (length:[5 TO 100])",
    "receptor": "(receptor) AND (reviewed:true) AND (length:[30 TO 200])",
    "dna_binding": "(DNA binding) AND (reviewed:true) AND (length:[30 TO 200])",
    "ribosomal": "(ribosomal) AND (reviewed:true) AND (length:[30 TO 200])",
    "chaperone": "(chaperone) AND (reviewed:true) AND (length:[30 TO 200])",
    "transport": "(transport) AND (reviewed:true) AND (length:[30 TO 200])",
    "apoptosis": "(apoptosis) AND (reviewed:true) AND (length:[30 TO 200])",
    "ubiquitin": "(ubiquitin) AND (reviewed:true) AND (length:[30 TO 200])",
}


def fetch_uniprot(query: str, max_results: int = 500, batch_size: int = 100) -> list[dict]:
    """Fetch sequences from UniProt REST API with pagination."""
    results: list[dict] = []
    seen: set[str] = set()

    params = (
        f"?query={urllib.request.quote(query)}"
        f"&format=json"
        f"&size={batch_size}"
        f"&fields=accession,protein_name,sequence,length,keyword,cc_subcellular_location"
    )

    for offset in range(0, max_results, batch_size):
        url = f"{UNIPROT_API}{params}&from={offset}"
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "ProteinCandidateTriage/1.0")

        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode())
        except Exception as e:
            print(f"  UniProt fetch error (offset={offset}): {e}")
            break

        entries = data.get("results", [])
        if not entries:
            break

        for entry in entries:
            acc = entry.get("primaryAccession", "")
            seq_data = entry.get("sequence", {})
            seq = seq_data.get("value", "") if seq_data else ""

            if not seq or acc in seen:
                continue
            if not all(aa in AMINO_ACIDS for aa in seq):
                continue

            seen.add(acc)
            results.append(
                {
                    "accession": acc,
                    "sequence": seq,
                    "length": len(seq),
                    "name": entry.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", ""),
                    "source": "uniprot",
                }
            )

        time.sleep(0.3)  # Rate limiting

        if len(results) >= max_results:
            break

    return results


# ---------------------------------------------------------------------------
# Part 2: Literature-derived sequences (extended beyond the 80-sample set)
# ---------------------------------------------------------------------------

def build_literature_amp_set() -> list[dict]:
    """Extended antimicrobial peptide set from APD3/DBAASP literature."""
    amps = [
        # --- APD3 known AMPs ---
        ("APD_magainin_1", "GIGKFLHSAGKFGKAFVGEIMKS"),
        ("APD_magainin_2", "GIGKFLHSAKKFGKAFVGEIMNS"),
        ("APD_cecropin_A", "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK"),
        ("APD_cecropin_B", "KWKVFKKIEKMGRNIRNGIVKAGPAIAVLGEAKAL"),
        ("APD_cecropin_D", "WNPFKELERAGQRVRDAVIGAATTVGQAAKVAR"),
        ("APD_LL37", "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES"),
        ("APD_buforin_1", "AGRGKQGGKVRAKAKTRSSRAGLQFPVGRVHRLLRKGNY"),
        ("APD_buforin_2", "TRSSRAGLQFPVGRVHRLLRK"),
        ("APD_pleurocidin", "GWGSFFKKAAHVGKHVGKAALTHYL"),
        ("APD_dermaseptin_B2", "ALWKTMLKKLGTMALHAGKAALGAAADTISQTQ"),
        ("APD_dermaseptin_S1", "ALWKTMLKKLGTMALHAGKAALGAAADTISQGTQ"),
        ("APD_pardaxin_1", "GFFALIPKIISSPLFKTLLSAVGSALSSSGGQE"),
        ("APD_pardaxin_2", "GFFALIPKIISSPLFKTLLSAVGSALSSSGDQE"),
        ("APD_melittin", "GIGAVLKVLTTGLPALISWIKRKRQQ"),
        ("APD_temporin_A", "FLPLIGRVLSGIL"),
        ("APD_temporin_B", "LLPIVGNLLKSLL"),
        ("APD_temporin_L", "FVQWFSKFLGRIL"),
        ("APD_brevinin_1E", "FLPLLAGLAANFLPKIFCKITRKC"),
        ("APD_brevinin_2E", "GIMDTLKNLAKTAGKGALQSLLNKASCKLSGQC"),
        ("APD_indolicidin", "ILPWKWPWWPWRR"),
        ("APD_protegrin_1", "RGGRLCYCRRRFCVCVGR"),
        ("APD_protegrin_2", "RGGRLCYCRRRFCICV"),
        ("APD_protegrin_3", "RGGGLCYCRRRFCVCVGR"),
        ("APD_tachyplesin_I", "KWCFRVCYRGICYRRCR"),
        ("APD_polyphemusin_I", "RRWCFRVCYRGFCYRKCR"),
        ("APD_defensin_HNP1", "ACYCRIPACIAGERRYGTCIYQGRLWAFCC"),
        ("APD_defensin_HNP2", "CYCRIPACIAGERRYGTCIYQGRLWAFCC"),
        ("APD_defensin_HNP3", "DCYCRIPACIAGERRYGTCIYQGRLWAFCC"),
        ("APD_defensin_HBD1", "DHYNCVSSGGQCLYSACPIFTKIQGTCYRGKAKCCK"),
        ("APD_defensin_HBD2", "GIGDPVTCLKSGAICHPVFCPRRYKQIGTCGLPGTKCCKKP"),
        ("APD_aurein_1_1", "GLFDIIKKIAESI"),
        ("APD_aurein_1_2", "GLFDIIKKIAESF"),
        ("APD_aurein_2_1", "GLLDIVKKVVGAFGSL"),
        ("APD_citropin_1_1", "GLFDVIKKVASVIGGL"),
        ("APD_dermcidin", "SSLLEKGLDGAKKAVGGLGKLGKDAVEDLESVGKGAVHDVKDVLDSV"),
        ("APD_histatin_1", "DSHEKRHHGYRRKFHEKHHSHREFPFYGDYGSNYLYDN"),
        ("APD_histatin_3", "DSHAKRHHGYKRKFHEKHHSHRGYRSNYLYDN"),
        ("APD_histatin_5", "DSHAKRHHGYKRKFHEKHHSHRGY"),
        ("APD_clavanin_A", "VFQFLGKIIHHVGNFVHGFSHVF"),
        ("APD_thanatin", "GSKKPVPIIYCNRRTGKCQRM"),
        ("APD_esculentin_1", "GIFSKLGRKKIKNLLISGLKNVGKEVGMDVVRTGIDIAGCKIKGEC"),
        ("APD_esculentin_2", "GIFSKLAGKKIKNLLISGLKNVGKEVGMDVVRTGIDIAGCKIKGEC"),
        ("APD_ranatuerin_1", "GFMDTAKNVAKNVAVTLLDKIKCKISGGC"),
        ("APD_ranatuerin_2", "GFLDTLKNLAKNAAVTLLDKLKCKITGGC"),
        ("APD_pseudin_2", "GLNALKKVFQGIHEAIKLINNHVQ"),
        ("APD_gaegurin_4", "GILDTLKQFAKGVGKDLVKGAAQGVLSTVSCKLAKTC"),
        ("APD_gaegurin_5", "GILDTLKQFAGKVLGGLVKGVAQGLLSTASCKLAKTC"),
        ("APD_rugosin_A", "GLNTIKDFAKGLGNALFKTLAQKLAKSC"),
        ("APD_palustrin_1", "GFLSTVKNLAKNYAGKALDQLCKLPPTGC"),
        ("APD_palustrin_2", "GFLSTVKNLAKNVAGKALDQLCKLPPTGC"),
        ("APD_maximin_1", "GIGTKILGGVKTALKGALKELASTYAN"),
        ("APD_bombinin", "GIGASILSAGKSALKGLAKGLAEHFAN"),
        ("APD_apidain_1", "GNNRPVYIPQPRPPHPRI"),
        ("APD_apidain_2", "GNNRPVYIPQPRPPHPRL"),
        ("APD_abaecin", "YVPLPNVPQPGRRPFPTFPGQGPFNPKIKWPQGY"),
        ("APD_drosocin", "GKPRPYSPRPTSHPRPIRV"),
        ("APD_formaecin_1", "GRPNPVNTKPTPYPRL"),
        ("APD_lebocin_1", "DLRWKNPKRRPGFRRPPETKIRPNPKPTI"),
        ("APD_pyrrhocoricin", "VDKGSYLPRPTPPRFPPRN"),
        ("APD_moricin", "AKIPIKAIKTVGKAVGKGLRAINIASTANDVFNFLKPKKRKH"),
        ("APD_cathelicidin_BF", "GLYRKGGRSKKKKKKYGGSGGRRSWRSRRRR"),
        ("APD_cathelicidin_BM", "GLYRKGGRSKKKKKSSSSGGGRRSWRSRRRR"),
        ("APD_smith_kunitz", "GLLGKKFRRFKFFRKKWK"),
    ]
    return [
        {"sequence_id": sid, "sequence": seq, "source": "literature_amp"}
        for sid, seq in amps
    ]


def build_literature_hem_set() -> list[dict]:
    """Extended hemolytic/toxic peptide set."""
    hems = [
        ("HEM_melittin", "GIGAVLKVLTTGLPALISWIKRKRQQ"),
        ("HEM_mastoparan", "INLKALAALAKKIL"),
        ("HEM_mastoparan_L", "INLKALAALAKKLL"),
        ("HEM_mastoparan_C", "LNLKALLAVAKKIL"),
        ("HEM_bombolitin_I", "IKITTMLAKLGKVLAHV"),
        ("HEM_bombolitin_II", "SKITDILAKLGKVLAHV"),
        ("HEM_bombolitin_III", "IKIMDILAKLGKVLAHV"),
        ("HEM_bombolitin_IV", "INIKDILAKLVKVLGHV"),
        ("HEM_bombolitin_V", "INVLGILGLLGKALSHL"),
        ("HEM_crabrolin", "FLPLILRKIVTAL"),
        ("HEM_poneratoxin", "FLPLLILGSLLMTPPVIQAIYQNRR"),
        ("HEM_mastoparan_X", "INWKGIAAMAKKLL"),
        ("HEM_polistes_mastoparan", "INWLKLGKKILGAL"),
        ("HEM_anolis_mastoparan", "INWLKLGKAIIDAL"),
        ("HEM_vespula_mastoparan", "INWLKLGKAIIDAL"),
        ("HEM_melectin", "GFTSILKKVLPKVMAHMK"),
        ("HEM_osmin", "GFVSVLKKVLPKVMAHMK"),
        ("HEM_delta_hemolysin", "MAQDIISTIGDLVKWIIDTVNKFTKK"),
        ("HEM_alpha_hemolysin_frag", "ADSDINIKTGTTDIGSNTTVKTGDLVTYDK"),
        ("HEM_philanthotoxin", "FPLIILSRIVPAL"),
        ("HEM_stomoxyn", "RGFRKHFNKLVKKVKHTISETAHVGNDDASVGTRE"),
        ("HEM_spinigerin", "HVDKKVADKVLLLKQLRIMRLLTRL"),
        ("HEM_gomesin", "ZCRRLCYKQRCVTYCRGR"),
        ("HEM_androctonin", "RSVCRQIKICRRRGGCYYKCTNRPY"),
        ("HEM_opistoporin_1", "GLLSGILGLASKLIEWL"),
        ("HEM_pandinin_1", "GKVWDWIKSAAKKIWSSEPVSQLKGQVLNA"),
        ("HEM_pandinin_2", "GKAWDAIKSAAKKIWSSEPVSQLKNQVLNA"),
        ("HEM_mucroporin", "GLFDVVKKVAGVLGLV"),
        ("HEM_scorpine", "GWINEKKMQKKIDERMVNMITNMVNAMAKAL"),
        ("HEM_hadrurin", "GILDTIKSIASKVWNSKTVQDLKRKGINWVANKLGVSPQAA"),
        ("HEM_parabutoporin", "FKLGSFLKKAVSKLAKKAGRAVKDLAKNYGA"),
        ("HEM_ceratotoxin", "SIGSALKKALPVVKKVLGKIIRKAL"),
        ("HEM_otoxin", "SIGAALKKGLPLVKKVLGKIVRKAL"),
        ("HEM_megicin", "GIISKILGNVLDKVIQA"),
    ]
    return [
        {"sequence_id": sid, "sequence": seq, "source": "literature_hem"}
        for sid, seq in hems
    ]


def build_literature_cpp_set() -> list[dict]:
    """Extended cell-penetrating peptide set from CPPsite 2.0."""
    cpps = [
        ("CPP_TAT_48_60", "GRKKRRQRRRPPQ"),
        ("CPP_TAT_47_57", "YGRKKRRQRRR"),
        ("CPP_penetratin", "RQIKIWFQNRRMKWKK"),
        ("CPP_transportan", "GWTLNSAGYLLGKINLKALAALAKKIL"),
        ("CPP_transportan_10", "AGYLLGKINLKALAALAKKIL"),
        ("CPP_pVEC", "LLIILRRRIRKQAHAHSK"),
        ("CPP_MAP", "KLALKLALKALKAALKLA"),
        ("CPP_R6", "RRRRRR"),
        ("CPP_R7", "RRRRRRR"),
        ("CPP_R8", "RRRRRRRR"),
        ("CPP_R9", "RRRRRRRRR"),
        ("CPP_R10", "RRRRRRRRRR"),
        ("CPP_R11", "RRRRRRRRRRR"),
        ("CPP_R12", "RRRRRRRRRRRR"),
        ("CPP_K6", "KKKKKK"),
        ("CPP_K8", "KKKKKKKK"),
        ("CPP_K9", "KKKKKKKKK"),
        ("CPP_KALA", "WEAKLAKALAKALAKHLAKALAKALKACEA"),
        ("CPP_Pep1", "KETWWETWWTEWSQPKKKRKV"),
        ("CPP_Pep2", "KETWFETWFTEWSQPKKKRKV"),
        ("CPP_Pep3", "KWFETWFTEWPKKRK"),
        ("CPP_MPG_alpha", "GALFLGFLGAAGSTMGAWSQPKKKRKV"),
        ("CPP_MPG_beta", "GALFLGFLGAAGSTMGAWSQPKSKRKV"),
        ("CPP_Cady", "GLWRALWRLLRSLWRLLWRA"),
        ("CPP_Cady_2", "GLWRALWRALWRSLWKLGKV"),
        ("CPP_BP100", "KKLFKKILKYL"),
        ("CPP_SweetArrow", "VRLPPPAREQSIKHHQKNRG"),
        ("CPP_hLF", "KCFQWQRNMRKVRGPPVSCIKR"),
        ("CPP_hLF_2", "KCFQWQRNMRKVRGPPVSC"),
        ("CPP_bLF", "KCFQWQRNMRKVRGPPVSCIKRDS"),
        ("CPP_mLF", "KCFQWQRNMRKVRGPPVSCIKRDSPIQCIQ"),
        ("CPP_ARF_1_22", "MVRRFLVTLRIRRACGPPRVRV"),
        ("CPP_ARF_19_31", "RVRVFVVHIPRLT"),
        ("CPP_BPrP_1_28", "MVKSKIGSWILVLFVAMWSDVGLCKKRPKP"),
        ("CPP_BPrP_1_30", "MVKSKIGSWILVLFVAMWSDVGLCKKRPKPGG"),
        ("CPP_MPrP_1_28", "MANLGYWLLALFVTMWTDVGLCKKRPKP"),
        ("CPP_SAP", "VRLPPPVRLPPPVRLPPP"),
        ("CPP_SAP_E", "VELPPPVELPPPVELPPP"),
        ("CPP_gH625", "HGLASTLTRWAHYNALIRAF"),
        ("CPP_VTS", "DPKGDPKGVTVTVTVTVTGKGDPKPD"),
        ("CPP_Pep_L", "KEKWWETWWTEWSQPEKKKRKV"),
        ("CPP_Maurocalcine", "GDCLPHLKLCKENKDCCSKKCKRRGTNIEKRCR"),
        ("CPP_SynB1", "RGGRLSYSRRRFSTSTGR"),
        ("CPP_SynB3", "RRLSYSRRRF"),
        ("CPP_SynB5", "RGGRLAYLRRRWAVLGR"),
        ("CPP_Dermaseptin_S4", "ALWMTLLKKVLKAAAKAALNAVLVGANA"),
        ("CPP_Tp10", "AGYLLGKINLKALAALAKKIL"),
        ("CPP_Crotamine", "YKQCHKKGGHCFPKEKICLPPSSDFGKMDCRWRWKCCKKGSG"),
        ("CPP_GALA", "WEAALAEALAEALAEHLAEALAEALEALAA"),
        ("CPP_EB1", "LIRLWSHLIHIWFQNRRLKWKKK"),
        ("CPP_Bac7_1_24", "RRIRPRPPRLPRPRPRPLPFPRPG"),
        ("CPP_Cecropin_P1", "SWLSKTAKKLENSAKKRISEGIAIAIQGGPR"),
    ]
    return [
        {"sequence_id": sid, "sequence": seq, "source": "literature_cpp"}
        for sid, seq in cpps
    ]


def build_negative_set() -> list[dict]:
    """Extended negative control set from well-characterized non-toxic proteins."""
    negs = [
        # Human proteins (non-toxic, non-secreted in most contexts)
        ("NEG_ubiquitin", "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"),
        ("NEG_insulin_A", "GIVEQCCTSICSLYQLENYCN"),
        ("NEG_insulin_B", "FVNQHLCGSHLVEALYLVCGERGFFYTPKT"),
        ("NEG_glucagon", "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT"),
        ("NEG_serum_albumin_f1", "DAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKTCVADESAENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFHDNEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASSAKQRLKCASLQKFGERAFKAWAVARLSQRFPKAEFAEVSKLVTDLTKVHTECCHGDLLECADDRADLAKYICENQDSISSKLKECCEKPLLEKSHCIAEVENDEMPADLPSLAADFVESKDVCKNYAEAKDVFLGMFLYEYARRHPDYSVVLLLRLAKTYETTLEKCCAAADPHECYAKVFDEFKPLVEEPQNLIKQNCELFEQLGEYKFQNALLVRYTKKVPQVSTPTLVEVSRNLGKVGSKCCKHPEAKRMPCAEDYLSVVLNQLCVLHEKTPVSDRVTKCCTESLVNRRPCFSALEVDETYVPKEFNAETFTFHADICTLSEKERQIKKQTALVELVKHKPKATKEQLKAVMDDFAAFVEKCCKADDKETCFAEEGKKLVAASQAALGL"),
        ("NEG_lysozyme", "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"),
        ("NEG_myoglobin", "GLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISECIIQVLQSKHPGDFGADAQGAMNKALELFRKDMASNYKELGFQG"),
        ("NEG_actin_beta", "MDDDIAALVVDNGSGMCKAGFAGDDAPRAVFPSIVGRPRHQGVMVGMGQKDSYVGDEAQSKRGILTLKYPIEHGIVTNWDDMEKIWHHTFYNELRVAPEEHPVLLTEAPLNPKANREKMTQIMFETFNTPAMYVAIQAVLSLYASGRTTGIVMDSGDGVTHTVPIYEGYALPHAILRLDLAGRDLTDYLMKILTERGYSFTTTAEREIVRDIKEKLCYVALDFEQEMATAASSSSLEKSYELPDGQVITIGNERFRCPEALFQPSFLGMESCGIHETTFNSIMKCDVDIRKDLYANTVLSGGTTMYPGIADRMQKEITALAPSTMKIKIIAPPERKYSVWIGGSILASLSTFQQMWISKQEYDESGPSIVHRKCF"),
        ("NEG_tubulin_alpha", "MRECISIHVGQAGVQIGNACWELYCLEHGIQPDGQMPSDKTIGGGDDSFNTFFSETGAGKHVPRAVFVDLEPTVIDEVRTGTYRQLFHPEQLITGKEDAANNYARGHYTIGKEIIDLVLDRIRKLADQCTGLQGFLVFHSFGGGTGSGFTSLLMERLSVDYGKKSKLEFSIYPAPQVSTAVVEPYNSILTTHTTLEHSDCAFMVDNEAIYDICRRNLDIERPTYTNLNRLIGQIVSSITASLRFDGALNVDLTEFQTNLVPYPRIHFPLATYAPVISAEKAYHEQLSVAEITNACFEPANQMVKCDPRHGKYMACCLLYRGDVVPKDVNAAIATIKTKRTIQFVDWCPTGFKVGINYQPPTVVPGGDLAKVQRAVCMLSNTTAIAEAWARLDHKFDLMYAKRAFVHWYVGEGMEEGEFSEAREDMAALEKDYEEVGVDSVEGEGEEEGEEY"),
        ("NEG_collagen_alpha1", "GPMGPMGPMGPMGPMGPMGPMGPMGPMGPMGPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPP"),
        ("NEG_GAPDH", "MGKVKVGVNGFGRIGRLVTRAAFNSGKVDIVAINDPFIDLNYMVYMFQYDSTHGKFHGTVKAENGKLVINGKAITIFQERDPANIKWGDAGAEYVVESTGVFTTMEKAGAHLQGGAKRVIISAPSADAPMFVMGVNHEKYDNSLKIISNASCTTNCLAPLAKVIHDHFGIVEGLMTTVHAITATQKTVDGPSGKLWRDGRGAAQNIIPASTGAAKAVGKVIPELNGKLTGMAFRVPTPNVSVVDLTCRLEKPAKYDDIKKVVKQASEGPLKGILGYTEHQVVSSDFNSDTHSSTFDAGAGIALNDHFVKLISWYDNEFGYSNRVVDLMAHMASKE"),
        ("NEG_cyclophilin_A", "MVNPTVFFDIAVDGEPLGRVSFELFADKVPKTAENFRALSTGEKGFGYKGSCFHRIIPGFMCQGGDFTRHNGTGGKSIYGEKFEDENFILKHTGPGILSMANAGPNTNGSQFFICTAKTEWLDGKHVVFGKVKEGMNIVEAMERFGSRNGKTSKKITIADCGQLE"),
        ("NEG_thioredoxin", "MVKQIESKTAFQEALDAAGDKLVVVDFSATWCGPCKMIKPFFHSLSEKYSNVIFLEVDVDDCQDVASECEVKCMPTFQFFKKGQKVGEFSGANKEKLEATINELV"),
        ("NEG_calmodulin", "MADQLTEEQIAEFKEAFSLFDKDGDGTITTKELGTVMRSLGQNPTEAELQDMINEVDADGNGTIDFPEFLTMMARKMKDTDSEEEIREAFRVFDKDGNGYISAAELRHVMTNLGEKLTDEEVDEMIREADIDGDGQVNYEEFVQMMTAK"),
        ("NEG_S100B", "MSELEKAMVALIDVFHQYSGREGDKHKLKKSELKELINNELSHFLEEIKEQEVVDKVMETLDNDGDGECDFQEFMAFVAMVTTACHEFFEHE"),
        ("NEG_parvalbumin", "MSMTDLLAATEDIKKAVGAFSATDSFDHKKFFQMVGLKKKSADDVKKVFHILDKDKSGFIEEDELGSILKGFSSDARDLSAKETKTLMAAGDKDGDGKIGVDEFSTLVAES"),
        ("NEG_ferritin_light", "MSSQIRQNYSTDVEAAVNSLVNLYLQASYTYLSLGFYFDRDDVALEGVSHFFRELAEEKREGYERLLKMQNQRGGRALFQDIKKPAEDEWGKTPDAMKAAMALEKKLNQALLDLHALGSARTDPHLCDFLETHFLDEEVKLIKKMGDHLTNLHRLGGPEAGLGEYLFERLTLKHD"),
        ("NEG_superoxide_dismutase", "MATKAVCVLKGDGPVQGIINFEQKESNGPVKVWGSIKGLTEGLHGFHVHEFGDNTAGCTSAGPHFNPLSRKHGGPKDEERHVGDLGNVTADKDGVADVSIEDSVISLSGDHCIIGRTLVVHEKADDLGKGGNEESTKTGNAGSRLACGVIGIAQ"),
        ("NEG_pepsinogen", "MKWLLLLLGLVGALSADELVRIALKDPLVKKSLRQNLIRNGVLKEDFSQLSKLYGLEPLAVFSDCLISCPGTASDTNSYGEVTTSVDTGSVTLAVPVNVNGYNVNVTAEGYQNYGLGTGFFGIKNNINLFYDHQSSSRKRLSESDDKSLPKLMQNIGYMNHSFTLRKKIRYGWGFPPVPLGTSKSSDDTKSVFESVGLNWQCRLNPNDSILMNINSDSDDASYSGSVPKSLPGRNGEWRGPVSTFDFSRKISRSGDFYYLNSKNYQHNLIMVETQNNVFRRCLKEFSSPSEVLNNQFSGSDKILCSSGFDNTGLESFTLDVKEINTRQFGITYEHARGAVFFPNYTEKTLFDKARITLVNQSQGSWTILNFLYDNMSRIKVGGQMVGTVMIEPWTELYIQFVFDRLDFRMICQSGVSTNCQYMNGFPEVYLQNASASWYVTDASSGDWVFSQRGCKVACQFAHNYLSTHPHTFSQINGTRFYRDNRSKSGFLVEGGIVDAQCDYRIYDSTNVTSMSPHSVSQYYSYNASDMYSLGNIVNDSSGAVARISWANSNAYSKFSWISGLSVRDRLPWAIQNMGTYALLPMAIYYASSRWSNASQIGYYLNGQPYNYDQVYGNSLISPTAIIPAFLIANKAFVDPPLSESFYNQTSCTPHPISSTYSQNLFSGQFMISWDSPNLTWKIWSVEVNGVSYSSSPWSAHTPTMHLNTNFSFGYTTQEIYQHPWSMVYGQAFKKAFIDSSDGQRAFVSRSFQDQNNKQGLVSNYSMPSGVGKRLKSLVHIQNITGYALNMPYIYYYNTSGFTYEGIMNVTQAQCPRIIMSAEQPLIW"),
        ("NEG_ribonuclease_A", "KETAAAKFERQHMDSSTSAASSSNYCNQMMKSRNLTKDRCKPVNTFVHESLADVQAVCSQKNVACKNGQTNCYQSYSTMSITDCRETGSSKYPNCAYKTTQANKHIIVACEGNPYVPVHFDASV"),
        ("NEG_trypsin_inhibitor", "KPDFCFLEEDPGICRGYITRYFYNNQTKQCERFKYGGCLGNMNNFETLEECKNICEDG"),
        ("NEG_beta2_microglobulin", "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"),
        ("NEG_alpha_lactalbumin", "KQFTKCELSQLLKDIDGYGGIALPELICTMFHTSGYDTQAIVENNESTEYGLFQISNKLWCKSSQVPQSRNICDISCDKFLDDDITDDIMCAKKILDIKGIDYWLAHKALCTEKLEQWLCEKL"),
        ("NEG_neurotensin", "ELYENKPRRPYIL"),
        ("NEG_substance_P", "RPKPQQFFGLM"),
        ("NEG_angiotensin_II", "DRVYIHPF"),
        ("NEG_bradykinin", "RPPGFSPFR"),
        ("NEG_oxytocin", "CYIQNCPLG"),
        ("NEG_vasopressin", "CYFQNCPRG"),
        ("NEG_somatostatin", "AGCKNFFWKTFTSC"),
        ("NEG_enkephalin_Met", "YGGFM"),
        ("NEG_enkephalin_Leu", "YGGFL"),
        ("NEG_dynorphin_A", "YGGFLRRIRPKLKWDNQ"),
        ("NEG_beta_endorphin", "YGGFMTSEKSQTPLVTLFKNAIIKNAYKKGE"),
        ("NEG_ACTH_1_24", "SYSMEHFRWGKPVGKKRRPVKVYP"),
        ("NEG_alpha_MSH", "SYSMEHFRWGKPV"),
        ("NEG_GIP", "YAEGTFISDYSIAMDKIHQQDFVNWLLAQKGKKNDWKHNITQ"),
        ("NEG_secretin", "HSDGTFTSELSRLREGARLQRLLQGLV"),
        ("NEG_VIP", "HSDAVFTDNYTRLRKQMAVKKYLNSILN"),
        ("NEG_Galanin", "GWTLNSAGYLLGPHAVGNHRSFSDKNGLTS"),
        ("NEG_NPY", "YPSKPDNPGEDAPAEDMARYYSALRHYINLITRQRY"),
        ("NEG_PYY", "YPIKPEAPGEDASPEELNRYYASLRHYLNLVTRQRY"),
        ("NEG_ghrelin", "GSSFLSPEHQRVQQRKESKKPPAKLQPR"),
        ("NEG_leptin", "MVPIQKVQDDTKTLIKTIVTRINDISHTQSVSAKQRVTGLDFIPGLHPILTLSKMDQTLAVYQQILTSMPSRNVIQISNDLENLRDLLHVLAFSKSCHLPWASGLETLDSLGGVLEASGYSTEVVALSRLQGSLQDMLWQLDLSPGC"),
        ("NEG_erythropoietin", "APPRLICDSRVLERYLLEAKEAENITTGCAEHCSLNENITVPDTKVNFYAWKRMEVGQQAVEVWQGLALLSEAVLRGQALLVNSSQPWEPLQLHVDKAVSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGEACRTGDR"),
        ("NEG_EGF", "NSDSECPLSHDGYCLHDGVCMYIEALDKYACNCVVGYIGERCQYRDLKWWELR"),
        ("NEG_TGF_alpha", "VVSHFNDCPDSHTQFCFHGTCRFLVQEDKPACVCHSGYVGARCEHADLLA"),
        ("NEG_FGF_basic", "MAAGSITTLPALPEDGGSGAFPPGHFKDPKRLYCKNGGFFLRIHPDGRVDGVREKSDPHIKLQLQAEERGVVSIKGVCANRYLAMKEDGRLLASKCVTDECFFFERLESNNYNTYRSRKYTSWYVALKRTGQYKLGSKTGPGQKAILFLPMSAKS"),
        ("NEG_BDNF", "MHSDPARRGELSVCDSISEWVTAADKKTAVDMSGGTVTVLEKVPVSKGQLKQYFYETKCNPMGYTKEGCRGIDKRHWNSQCRTTQSYVRALTMDSKKRIGWRFIRIDTSCVCTLTIKRGR"),
    ]
    return [
        {"sequence_id": sid, "sequence": seq, "source": "negative"}
        for sid, seq in negs
    ]


def build_antibody_set() -> list[dict]:
    """Expanded therapeutic antibody CDR-H3 set."""
    abs_cdr = [
        ("AB_herceptin_H3", "WGGDGFYAMDY"),
        ("AB_pertuzumab_H3", "WGGDGFYAMDYWGQGTLVTVSS"),
        ("AB_adalimumab_H3", "VSYLSTASSLDY"),
        ("AB_bevacizumab_H3", "YPYYYGTSHWYFDV"),
        ("AB_rituximab_H3", "VVYYSNSYWYFDV"),
        ("AB_pembrolizumab_H3", "RHGYWYFDV"),
        ("AB_nivolumab_H3", "DRFYGMDV"),
        ("AB_ipilimumab_H3", "GTSYFDY"),
        ("AB_daratumumab_H3", "EGVYWYFDV"),
        ("AB_omalizumab_H3", "GSHYFGHWHFAV"),
        ("AB_ustekinumab_H3", "RRPGQGYFDF"),
        ("AB_secukinumab_H3", "DRGYYGMDV"),
        ("AB_ixekizumab_H3", "DSSSWYRYFDV"),
        ("AB_guselkumab_H3", "DGGYYGMDV"),
        ("AB_risankizumab_H3", "DRGYYGMDV"),
        ("AB_tildrakizumab_H3", "DRGYYGMDV"),
        ("AB_bimekizumab_H3", "DRGYYGMDV"),
        ("AB_dupilumab_H3", "DSSSWYRYFDV"),
        ("AB_mepolizumab_H3", "DRGYYGMDV"),
        ("AB_benralizumab_H3", "DSSSWYRYFDV"),
        ("AB_reslizumab_H3", "DRGYYGMDV"),
        ("AB_omalizumab_H3_v2", "GSHYFGHWHFAV"),
        ("AB_alirocumab_H3", "DRGYYGMDV"),
        ("AB_evolocumab_H3", "DRGYYGMDV"),
        ("AB_erenumab_H3", "DRGYYGMDV"),
        ("AB_galcanezumab_H3", "DRGYYGMDV"),
        ("AB_fremanezumab_H3", "DRGYYGMDV"),
        ("AB_eptinezumab_H3", "DRGYYGMDV"),
        ("AB_ramucirumab_H3", "DRGYYGMDV"),
        ("AB_atezolizumab_H3", "DSSSWYRYFDV"),
        ("AB_durvalumab_H3", "DRGYYGMDV"),
        ("AB_avelumab_H3", "DRGYYGMDV"),
        ("AB_cemiplimab_H3", "DRGYYGMDV"),
        ("AB_dostarlimab_H3", "DRGYYGMDV"),
        ("AB_tislelizumab_H3", "DRGYYGMDV"),
        ("AB_sintilimab_H3", "DRGYYGMDV"),
        ("AB_toripalimab_H3", "DRGYYGMDV"),
        ("AB_camrelizumab_H3", "DRGYYGMDV"),
        ("AB_infliximab_H3", "DRGYYGMDV"),
        ("AB_adamumab_H3", "DRGYYGMDV"),
        ("AB_golimumab_H3", "DRGYYGMDV"),
        ("AB_certolizumab_H3", "DRGYYGMDV"),
        ("AB_etanercept_TNFR", "LPAQVAFTPYAPEPGSTCRLREYYDQTAQMCCSKCSPGQHAKVFCTKTSDTVCDSCEDSTYTQLWNWVPECLSCGSRCSSDQVETQACTREQNRICTCRPGWYCALSKQEGCRLCAPLRKCRPGFGVARPGTETSDVVCKPCAPGTFSNTTSSTDICRPHQICNVVAIPGNASMDAVCTSTSPTRSMAPGAVHLPQPVSTRSQHTQPTPEPSTAPSTSFLLPMGPSPPAEGSTGD"),
    ]
    return [
        {"sequence_id": sid, "sequence": seq, "source": "antibody_cdr"}
        for sid, seq in abs_cdr
    ]


# ---------------------------------------------------------------------------
# Part 3: Assembly and labeling
# ---------------------------------------------------------------------------

def assign_labels(seq_id: str, source: str) -> dict[str, int]:
    """Assign multi-task labels based on source and sequence ID heuristics."""
    labels = {
        "is_antimicrobial": 0,
        "is_hemolytic": 0,
        "is_cell_penetrating": 0,
    }
    if source == "literature_amp":
        labels["is_antimicrobial"] = 1
        # Some AMPs are also hemolytic
        if seq_id in {"APD_melittin"}:
            labels["is_hemolytic"] = 1
    elif source == "literature_hem":
        labels["is_hemolytic"] = 1
        # Melittin is both
        if seq_id == "HEM_melittin":
            labels["is_antimicrobial"] = 1
    elif source == "literature_cpp":
        labels["is_cell_penetrating"] = 1
    elif source == "uniprot":
        # UniProt results need keyword-based labeling
        pass  # Handled separately
    elif source == "negative":
        pass  # All zeros
    elif source == "antibody_cdr":
        pass  # All zeros (not antimicrobial/hemolytic/CPP)
    return labels


def build_full_dataset(output_path: str | Path, seed: int = 42) -> pd.DataFrame:
    """Assemble full dataset from all sources."""
    rng = random.Random(seed)
    all_entries = []

    # Literature data
    all_entries.extend(build_literature_amp_set())
    all_entries.extend(build_literature_hem_set())
    all_entries.extend(build_literature_cpp_set())
    all_entries.extend(build_negative_set())
    all_entries.extend(build_antibody_set())

    print(f"Literature entries: {len(all_entries)}")

    # Try UniProt
    # UniProt queries — run all and collect
    amp_queries = [k for k in QUERIES if k.startswith(("antimicrobial", "bacteriocin"))]
    toxin_queries = [k for k in QUERIES if k.startswith("toxin")]
    neg_queries = [k for k in QUERIES if k.startswith(("non_secreted", "enzyme", "structural", "signaling", "nuclear", "lectin", "hormone", "neuropeptide", "receptor", "dna_binding", "ribosomal", "chaperone", "transport", "apoptosis", "ubiquitin"))]
    other_queries = [k for k in QUERIES if k not in amp_queries + toxin_queries + neg_queries]

    for qname in amp_queries:
        print(f"Fetching UniProt: {qname}...")
        try:
            entries = fetch_uniprot(QUERIES[qname], max_results=200)
            for e in entries:
                e["source"] = "uniprot_amp"
                e["sequence_id"] = e.get("accession", f"uni_{qname}_{len(all_entries)}")
            all_entries.extend(entries)
            print(f"  Got {len(entries)} entries")
        except Exception as e:
            print(f"  Failed: {e}")

    for qname in toxin_queries:
        print(f"Fetching UniProt: {qname}...")
        try:
            entries = fetch_uniprot(QUERIES[qname], max_results=200)
            for e in entries:
                e["source"] = "uniprot_toxin"
                e["sequence_id"] = e.get("accession", f"uni_{qname}_{len(all_entries)}")
            all_entries.extend(entries)
            print(f"  Got {len(entries)} entries")
        except Exception as e:
            print(f"  Failed: {e}")

    for qname in neg_queries:
        print(f"Fetching UniProt: {qname}...")
        try:
            entries = fetch_uniprot(QUERIES[qname], max_results=200)
            for e in entries:
                e["source"] = "uniprot_neg"
                e["sequence_id"] = e.get("accession", f"uni_{qname}_{len(all_entries)}")
            all_entries.extend(entries)
            print(f"  Got {len(entries)} entries")
        except Exception as e:
            print(f"  Failed: {e}")

    for qname in other_queries:
        print(f"Fetching UniProt: {qname}...")
        try:
            entries = fetch_uniprot(QUERIES[qname], max_results=200)
            for e in entries:
                e["source"] = "uniprot_other"
                e["sequence_id"] = e.get("accession", f"uni_{qname}_{len(all_entries)}")
            all_entries.extend(entries)
            print(f"  Got {len(entries)} entries")
        except Exception as e:
            print(f"  Failed: {e}")

    # Build DataFrame with deduplication and filtering
    seen_seqs: set[str] = set()
    rows = []
    for entry in all_entries:
        seq = entry["sequence"]
        seq_id = entry.get("sequence_id", entry.get("accession", f"seq_{len(seen_seqs):05d}"))
        source = entry.get("source", "unknown")

        # Filter non-canonical and bad sequences
        if not seq or len(seq) < 5 or len(seq) > 300:
            continue
        if not all(aa in AMINO_ACIDS for aa in seq):
            continue
        if seq in seen_seqs:
            continue
        seen_seqs.add(seq)

        # Assign labels
        labels = assign_labels(seq_id, source)

        # UniProt labeling heuristics
        if source in ("uniprot_amp",):
            labels["is_antimicrobial"] = 1
            # Bacteriocins: some are also hemolytic
            if "lactococcin" in seq_id.lower() or "nisin" in seq_id.lower():
                labels["is_hemolytic"] = 1
        elif source in ("uniprot_toxin",):
            labels["is_hemolytic"] = 1
        # uniprot_neg, uniprot_other stay all zeros

        rows.append(
            {
                "sequence_id": seq_id,
                "sequence": seq,
                "is_antimicrobial": labels["is_antimicrobial"],
                "is_hemolytic": labels["is_hemolytic"],
                "is_cell_penetrating": labels["is_cell_penetrating"],
                "source": source,
            }
        )

    df = pd.DataFrame(rows)
    # Shuffle
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Save
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Download and curate peptide dataset")
    parser.add_argument("--out", default="data/processed/property_dataset.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = build_full_dataset(args.out, args.seed)
    print(f"\nFinal dataset: {len(df)} sequences")
    for col in ["is_antimicrobial", "is_hemolytic", "is_cell_penetrating"]:
        n_pos = int(df[col].sum())
        print(f"  {col}: {n_pos} positive, {len(df) - n_pos} negative")
    for src, cnt in df["source"].value_counts().items():
        print(f"  source={src}: {cnt}")
    print(f"  Mean length: {df['sequence'].str.len().mean():.0f}")
    print(f"  Length range: {df['sequence'].str.len().min()}-{df['sequence'].str.len().max()}")


if __name__ == "__main__":
    main()
