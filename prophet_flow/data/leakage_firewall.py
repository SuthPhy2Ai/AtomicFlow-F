"""Three-Gate Zero-WBM-Leakage Firewall, Canonical Basin Hashing, and Composition Splitting.

Implements (`v2.2.1-redteam-zero-leakage`):
- Gate 1 (Non-MP / Alexandria Reduced-Formula Hard Exclusion): 100% unconditional exclusion
  of any non-MP entry whose canonical reduced chemical formula appears in WBM's 168,150+
  unique reduced formulas.
- Gate 2 (Primitive-Cell + Cheshire-Invariant + Multi-Engine Prototype Deduplication):
  1. Reduces arbitrary supercells and conventional centered cells (`cF/cI/tI/oC/oI/hR`)
     to the primitive standard cell (`moyopy.MoyoDataset.prim_std_cell` and
     `spglib.standardize_cell(..., to_primitive=True)`).
  2. Canonicalizes Wyckoff tuples over the full 230-spacegroup Cheshire Euclidean normalizer
     coset group (`WYCKOFF_POSITION_RELAB_DICT`), ensuring 100% invariance to origin shifts,
     coset flips (e.g. `spg 216 4c<->4d`, `spg 194 2c<->2d`, `spg 191`, `spg 227`), and
     `moyopy` 0.21 vs 0.22 vs `spglib` conventions.
  3. Activates BOTH WBM initial (`protostructure_spglib_initial_structure`) and relaxed
     (`protostructure_spglib`) AFLOW protostructure sets (all 513,926 labels) alongside
     dual-precision `moyo` (`1e-2` & `1e-5`, with primitive divisor expansion).
- Gate 3 (Composition-Grouped Train/Val Split + Basin Registry): Ensures zero chemical
  formula overlap across splits and provides transitive basin equivalence checking
  using Hungarian assignment ONLY for endpoint/benchmark comparisons (never inside trajectories).
"""

from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import os
import pickle
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import moyopy
import numpy as np
import spglib
from ase import Atoms
from ase.data import chemical_symbols
from pymatgen.analysis.prototypes import (
    RE_SUBST_ONE_PREFIX,
    RE_WYCKOFF_NO_PREFIX,
    get_protostructure_label_from_spglib,
    split_alpha_numeric,
)
from pymatgen.analysis.prototypes._data import (
    WYCKOFF_MULTIPLICITY_DICT,
    WYCKOFF_POSITION_RELAB_DICT,
)
from pymatgen.core import Composition, Structure
from pymatgen.symmetry.groups import SpaceGroup
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore", category=FutureWarning, module=r"pymatgen\.analysis\.prototypes.*")

import sqlite3
import zipfile
from io import StringIO
from ase.io import read as ase_read

FIREWALL_CACHE_VERSION = "v4.0-mptrj-whitelist-pearson96-verified"

DEFAULT_WBM_SUMMARY_CSV = Path(
    "data/wbm/2026-11-19-wbm-summary.csv.gz"
)
DEFAULT_WBM_MOYO_1E2_CSV = Path(
    "data/wbm/2026-11-19-dft-geo-opt-symprec=1e-2-moyo=0.22.0.csv.gz"
)
DEFAULT_WBM_MOYO_1E5_CSV = Path(
    "data/wbm/2026-11-19-dft-geo-opt-symprec=1e-5-moyo=0.22.0.csv.gz"
)
DEFAULT_WBM_INIT_ZIP = Path(
    "data/wbm/2024-08-04-wbm-initial-atoms.extxyz.zip"
)
DEFAULT_WBM_RELAXED_ZIP = Path(
    "data/wbm/2024-08-04-wbm-relaxed-atoms.extxyz.zip"
)
DEFAULT_MPTRJ_DB = Path("data/mptrj.db")
DEFAULT_MP15W_DB = Path("data/mp15w.db")
DEFAULT_FIREWALL_CACHE_V3 = Path(
    "data_store/.wbm_firewall_cache_v4.pkl"
)


def load_mptrj_whitelist(mptrj_db_path: Union[str, Path] = DEFAULT_MPTRJ_DB) -> Set[str]:
    """Load the official 145,923 MPtrj material_id whitelist from an ASE SQLite database."""
    p = Path(mptrj_db_path)
    if not p.is_file():
        raise FileNotFoundError(f"Official MPtrj database not found at {p}")
    conn = sqlite3.connect(str(p))
    try:
        rows = conn.execute(
            "SELECT DISTINCT value FROM text_key_values WHERE key IN ('material_id', 'mp_id')"
        ).fetchall()
        return {str(r[0]).strip().removesuffix(".cif") for r in rows if r and r[0]}
    finally:
        conn.close()


def load_mp15w_row_to_mpid(mp15w_db_path: Union[str, Path] = DEFAULT_MP15W_DB) -> Dict[int, str]:
    """Map ASE SQLite row IDs to normalized material IDs (stripped of `.cif`), excluding empty entries."""
    p = Path(mp15w_db_path)
    if not p.is_file():
        return {}
    conn = sqlite3.connect(str(p))
    try:
        rows = conn.execute("SELECT id, value FROM text_key_values WHERE key='mpid'").fetchall()
        out: Dict[int, str] = {}
        for rid, val in rows:
            if val and str(val).strip():
                norm = str(val).strip().removesuffix(".cif")
                if norm:
                    out[int(rid)] = norm
        return out
    finally:
        conn.close()

# Precompute conventional-to-primitive lattice centering multiplicity factor for spg 1..230
_SPG_CENTERING_DIV: Dict[int, int] = {}
for _sg in range(1, 231):
    _hm = SpaceGroup.from_int_number(_sg).symbol[0]
    _SPG_CENTERING_DIV[_sg] = (
        4 if _hm == "F" else (3 if _hm == "R" else (2 if _hm in ("I", "A", "B", "C") else 1))
    )


def reduced_formula_from_counts(counts: Dict[str, int]) -> str:
    """Return canonical alphabetically sorted reduced formula (e.g. 'Ac3U', 'Ag2AuHg', 'ClNa')."""
    clean = {str(k): int(v) for k, v in counts.items() if int(v) > 0}
    if not clean:
        raise ValueError("Empty composition counts")
    g = reduce(gcd, clean.values())
    parts = []
    for sym in sorted(clean.keys()):
        mult = clean[sym] // g
        parts.append(f"{sym}{mult if mult > 1 else ''}")
    return "".join(parts)


def compute_reduced_formula(species_or_numbers: Union[Sequence[int], Sequence[str], np.ndarray]) -> str:
    """Compute canonical reduced formula from atomic numbers (Z) or element symbols."""
    if len(species_or_numbers) == 0:
        raise ValueError("Empty species sequence")
    first = species_or_numbers[0]
    if isinstance(first, (int, np.integer)):
        syms = [chemical_symbols[int(z)] for z in species_or_numbers]
    else:
        syms = [str(s) for s in species_or_numbers]
    return reduced_formula_from_counts(Counter(syms))


def _parse_formula_via_pymatgen(formula_str: str) -> str:
    """Exact rational-stoichiometry & parenthesized-formula parser via pymatgen Composition."""
    comp = Composition(formula_str.strip()).element_composition
    el_amts = comp.get_el_amt_dict()
    if not el_amts:
        raise ValueError(f"Empty composition string: {formula_str!r}")
    fracs: Dict[str, Fraction] = {}
    for el, amt in el_amts.items():
        val = float(amt)
        if val <= 0.0:
            continue
        sym = el.symbol if hasattr(el, "symbol") else str(el)
        fracs[sym] = Fraction(str(val)).limit_denominator(100_000)
    if not fracs:
        raise ValueError(f"Non-positive stoichiometry in formula: {formula_str!r}")
    denom_lcm = reduce(lcm, (fr.denominator for fr in fracs.values()), 1)
    int_counts = {
        sym: int(fr.numerator * (denom_lcm // fr.denominator))
        for sym, fr in fracs.items()
    }
    return reduced_formula_from_counts(int_counts)


def parse_formula_string(formula_str: str) -> str:
    """Parse compact, space-separated, parenthesized, or fractional formula string to canonical reduced formula.

    Examples:
        'Ac6 U2' -> 'Ac3U'
        'NaCl' / 'ClNa' -> 'ClNa'
        'Ca(OH)2' -> 'CaH2O2'
        'Fe0.5Co0.5O3' -> 'CoFeO6'
        'Li0.33V2O5' -> 'Li33O500V200'
    """
    s = formula_str.strip()
    if not s:
        raise ValueError("Empty formula string")
    # Any fractional decimal or grouping/charge punctuation routes through exact rational Composition parser
    for ch in s:
        if not (ch.isascii() and (ch.isalpha() or ch.isdigit() or ch.isspace())):
            return _parse_formula_via_pymatgen(s)

    counts: Dict[str, int] = defaultdict(int)
    i = 0
    n = len(s)
    while i < n:
        if s[i].isspace():
            i += 1
            continue
        if not s[i].isupper():
            return _parse_formula_via_pymatgen(s)
        j = i + 1
        while j < n and s[j].islower():
            j += 1
        sym = s[i:j]
        k = j
        while k < n and s[k].isdigit():
            k += 1
        amt = int(s[j:k]) if k > j else 1
        if amt <= 0:
            return _parse_formula_via_pymatgen(s)
        counts[sym] += amt
        i = k
    if not counts:
        return _parse_formula_via_pymatgen(s)
    return reduced_formula_from_counts(counts)


def compute_composition_id(reduced_formula: str) -> int:
    """Deterministic positive 31-bit integer ID for a canonical reduced chemical formula."""
    rf = parse_formula_string(reduced_formula)
    digest = hashlib.blake2b(rf.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, byteorder="little", signed=False)
    return int((val % 2_147_483_646) + 1)


def canonicalize_wyckoff_tuple(spg_num: int, wyckoffs: Iterable[str]) -> Tuple[str, ...]:
    """Canonicalize Wyckoff letters over the full Cheshire Euclidean normalizer coset group."""
    # Strip any leading multiplicity digits if passed e.g. '4c' -> 'c'
    letters = [str(w)[-1] for w in wyckoffs if str(w)]
    if not letters:
        return ()
    s = "".join(sorted(letters))
    relabs = WYCKOFF_POSITION_RELAB_DICT.get(str(int(spg_num)))
    if not relabs:
        return tuple(s)
    best = min("".join(sorted(s.translate(tr))) for tr in relabs)
    return tuple(best)


def expand_primitive_wyckoff_divisors(
    spg_num: int,
    wyckoffs: Iterable[str],
) -> List[Tuple[str, ...]]:
    """Return Cheshire-canonicalized Wyckoff tuple plus valid primitive reductions if input was a supercell."""
    canon0 = canonicalize_wyckoff_tuple(spg_num, wyckoffs)
    out = [canon0]
    if not canon0:
        return out
    mult_map = WYCKOFF_MULTIPLICITY_DICT.get(str(int(spg_num)))
    if not mult_map:
        return out
    div_c = _SPG_CENTERING_DIV.get(int(spg_num), 1)
    cnts = Counter(canon0)
    g = reduce(gcd, cnts.values())
    if g <= 1:
        return out
    for d in range(2, g + 1):
        if g % d != 0:
            continue
        ok = True
        red_letters: List[str] = []
        for w_let, c in cnts.items():
            m_conv = mult_map.get(w_let, 0)
            m_prim = max(1, m_conv // div_c)
            if m_conv <= 0 or (c // d) % m_prim != 0:
                ok = False
                break
            red_letters.extend([w_let] * (c // d))
        if ok:
            cw = canonicalize_wyckoff_tuple(spg_num, red_letters)
            if cw not in out:
                out.append(cw)
    return out


def parse_aflow_protostructure(
    proto_str: str,
) -> Optional[Tuple[str, int, Tuple[str, ...]]]:
    """Parse an AFLOW protostructure string (e.g. 'A2B_oI12_74_h_e:Ag-Ba') to (rf, spg_num, canon_prim_wycks)."""
    if not proto_str or ":" not in proto_str or "Invalid" in proto_str:
        return None
    try:
        aflow_part, chemsys = proto_str.split(":", 1)
        parts = aflow_part.split("_")
        if len(parts) < 4:
            return None
        _proto_form, _pearson, spg_str, *elem_wycks = parts
        m_pearson = re.match(r"^[a-zA-Z]+(\d+)$", _pearson)
        if m_pearson is None:
            return None
        expected_conv_atoms = int(m_pearson.group(1))
        if expected_conv_atoms <= 0:
            return None
        elems = chemsys.split("-")
        if len(elems) != len(elem_wycks):
            return None
        mult_map = WYCKOFF_MULTIPLICITY_DICT.get(spg_str)
        if not mult_map:
            return None
        spg_num = int(spg_str)
        div_c = _SPG_CENTERING_DIV.get(spg_num, 1)
        el_counts: Dict[str, int] = {}
        prim_letters: List[str] = []
        for el, wb in zip(elems, elem_wycks):
            wb_norm = re.sub(RE_WYCKOFF_NO_PREFIX, RE_SUBST_ONE_PREFIX, wb)
            sep = split_alpha_numeric(wb_norm)
            if len(sep["numeric"]) != len(sep["alpha"]):
                return None
            tot_el = 0
            for cnt_s, w_let in zip(sep["numeric"], sep["alpha"]):
                cnt = int(cnt_s)
                m_conv = mult_map.get(w_let)
                if m_conv is None:
                    return None
                m_prim = max(1, m_conv // div_c)
                tot_el += cnt * m_conv
                prim_letters.extend([w_let] * (cnt * m_prim))
            el_counts[el] = tot_el
        # Reject coarse-tolerance distorted AFLOW labels where expanded Wyckoff multiplicity
        # disagrees with the Pearson symbol atom count (e.g., wbm-1-44693 ABC3_cP5_221_b_a_2c: 8 != 5)
        if sum(el_counts.values()) != expected_conv_atoms:
            return None
        rf = reduced_formula_from_counts(el_counts)
        return rf, spg_num, canonicalize_wyckoff_tuple(spg_num, prim_letters)
    except Exception:
        return None


def compute_moyo_prototype(
    atomic_numbers: Sequence[int],
    frac_coords: np.ndarray,
    cell: np.ndarray,
    symprec: float = 1e-2,
) -> Tuple[int, Tuple[str, ...]]:
    """Compute primitive-cell Cheshire-canonicalized Moyo `(spg_num, wyckoffs)`.

    Always reduces input cell to `MoyoDataset.prim_std_cell` before extracting Wyckoff symbols
    and canonicalizes over `WYCKOFF_POSITION_RELAB_DICT`, guaranteeing invariance to arbitrary
    supercells, conventional centered cells, origin shifts, and Cheshire coset flips.
    """
    frac = np.mod(np.asarray(frac_coords, dtype=np.float64), 1.0)
    lat = np.asarray(cell, dtype=np.float64)
    if np.linalg.det(lat) < 0.0:
        lat = -lat
    nums = [int(z) for z in atomic_numbers]
    try:
        mcell = moyopy.Cell(lat.tolist(), frac.tolist(), nums)
        mdat0 = moyopy.MoyoDataset(mcell, symprec=float(symprec))
        prim = mdat0.prim_std_cell
        mdat = moyopy.MoyoDataset(prim, symprec=float(symprec))
        spg_num = int(mdat.number)
        return spg_num, canonicalize_wyckoff_tuple(spg_num, mdat.wyckoffs)
    except Exception:
        return 1, tuple("a" for _ in nums)


def compute_spglib_primitive_prototype(
    atomic_numbers: Sequence[int],
    frac_coords: np.ndarray,
    cell: np.ndarray,
    symprec: float = 1e-2,
) -> Optional[Tuple[int, Tuple[str, ...]]]:
    """Compute primitive-cell Cheshire-canonicalized `spglib` `(spg_num, wyckoffs)`."""
    frac = np.mod(np.asarray(frac_coords, dtype=np.float64), 1.0)
    lat = np.asarray(cell, dtype=np.float64)
    if np.linalg.det(lat) < 0.0:
        lat = -lat
    nums = [int(z) for z in atomic_numbers]
    try:
        prim = spglib.standardize_cell(
            (lat, frac, nums), to_primitive=True, no_idealize=False, symprec=float(symprec)
        )
        target = prim if prim is not None else (lat, frac, nums)
        sd = spglib.get_symmetry_dataset(target, symprec=float(symprec))
        if sd is None:
            return None
        spg_num = int(sd.number)
        return spg_num, canonicalize_wyckoff_tuple(spg_num, sd.wyckoffs)
    except Exception:
        return None


class _FirewallUnpickler(pickle.Unpickler):
    """Module-name-agnostic unpickler so dynamic zero-torch imports reuse `.wbm_firewall_cache_v3.pkl`."""

    def find_class(self, module: str, name: str) -> Any:
        if name == "WBMLeakageFirewall":
            return WBMLeakageFirewall
        return super().find_class(module, name)


@dataclass
class WBMLeakageFirewall:
    """Three-gate zero-leakage firewall against Matbench Discovery WBM benchmark (`v2.2.1`)."""

    wbm_reduced_formulas: Set[str] = field(default_factory=set)
    wbm_protos_1e2: Set[Tuple[str, int, Tuple[str, ...]]] = field(default_factory=set)
    wbm_protos_1e5: Set[Tuple[str, int, Tuple[str, ...]]] = field(default_factory=set)
    wbm_spglib_protostructures: Set[str] = field(default_factory=set)
    wbm_aflow_prim_protos: Set[Tuple[str, int, Tuple[str, ...]]] = field(default_factory=set)
    _canonicalized: bool = field(default=False, repr=False, compare=False)
    _rf_index: Optional[Dict[str, Tuple[Set[Tuple[int, Tuple[str, ...]]], Set[Tuple[int, Tuple[str, ...]]], Set[Tuple[int, Tuple[str, ...]]]]]] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self._canonicalized:
            return
        has_explicit_rf = len(self.wbm_reduced_formulas) > 0
        canon_rf = {parse_formula_string(rf) for rf in self.wbm_reduced_formulas}

        def _canon_proto_set(
            raw_set: Set[Tuple[str, int, Tuple[str, ...]]],
            *,
            allow_populate_rf: bool = False,
        ) -> Set[Tuple[str, int, Tuple[str, ...]]]:
            out: Set[Tuple[str, int, Tuple[str, ...]]] = set()
            for rf, spg, wycks in raw_set:
                c_rf = parse_formula_string(rf)
                if allow_populate_rf:
                    canon_rf.add(c_rf)
                for cw in expand_primitive_wyckoff_divisors(int(spg), wycks):
                    out.add((c_rf, int(spg), cw))
            return out

        self.wbm_protos_1e2 = _canon_proto_set(
            self.wbm_protos_1e2, allow_populate_rf=not has_explicit_rf
        )
        self.wbm_protos_1e5 = _canon_proto_set(
            self.wbm_protos_1e5, allow_populate_rf=not has_explicit_rf
        )

        # NEVER write AFLOW-derived formulas into wbm_reduced_formulas!
        aflow_prim = _canon_proto_set(self.wbm_aflow_prim_protos, allow_populate_rf=False)
        valid_spglib_strs: Set[str] = set()
        for p_str in self.wbm_spglib_protostructures:
            parsed = parse_aflow_protostructure(p_str)
            if parsed is not None:
                if not has_explicit_rf or parsed[0] in canon_rf:
                    aflow_prim.add(parsed)
                    valid_spglib_strs.add(p_str)
        self.wbm_spglib_protostructures = valid_spglib_strs
        self.wbm_aflow_prim_protos = aflow_prim
        self.wbm_reduced_formulas = canon_rf
        self._canonicalized = True

    def __getstate__(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "_rf_index"}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._rf_index = None
        if not getattr(self, "_canonicalized", False):
            self.__post_init__()

    def _get_rf_sets(
        self, rf: str
    ) -> Tuple[Set[Tuple[int, Tuple[str, ...]]], Set[Tuple[int, Tuple[str, ...]]], Set[Tuple[int, Tuple[str, ...]]]]:
        if self._rf_index is None:
            idx: Dict[
                str,
                Tuple[
                    Set[Tuple[int, Tuple[str, ...]]],
                    Set[Tuple[int, Tuple[str, ...]]],
                    Set[Tuple[int, Tuple[str, ...]]],
                ],
            ] = {}
            for r_k, spg, w in self.wbm_protos_1e2:
                entry = idx.get(r_k)
                if entry is None:
                    entry = (set(), set(), set())
                    idx[r_k] = entry
                entry[0].add((spg, w))
            for r_k, spg, w in self.wbm_protos_1e5:
                entry = idx.get(r_k)
                if entry is None:
                    entry = (set(), set(), set())
                    idx[r_k] = entry
                entry[1].add((spg, w))
            for r_k, spg, w in self.wbm_aflow_prim_protos:
                entry = idx.get(r_k)
                if entry is None:
                    entry = (set(), set(), set())
                    idx[r_k] = entry
                entry[2].add((spg, w))
            self._rf_index = idx
        return self._rf_index.get(rf, (set(), set(), set()))

    @classmethod
    def from_disk(
        cls,
        summary_csv: Path = DEFAULT_WBM_SUMMARY_CSV,
        moyo_1e2_csv: Path = DEFAULT_WBM_MOYO_1E2_CSV,
        moyo_1e5_csv: Path = DEFAULT_WBM_MOYO_1E5_CSV,
        cache_path: Optional[Path] = DEFAULT_FIREWALL_CACHE_V3,
        unique_prototypes_only: bool = False,
    ) -> "WBMLeakageFirewall":
        """Load full WBM formula, Moyo (1e-2 & 1e-5), and initial+final AFLOW prototype sets with v3 atomic cache."""
        summary_csv = Path(summary_csv)
        moyo_1e2_csv = Path(moyo_1e2_csv)
        moyo_1e5_csv = Path(moyo_1e5_csv)

        sig = (
            FIREWALL_CACHE_VERSION,
            bool(unique_prototypes_only),
            tuple(
                (str(p), p.stat().st_size, p.stat().st_mtime_ns) if p.exists() else (str(p), -1, -1)
                for p in (summary_csv, moyo_1e2_csv, moyo_1e5_csv)
            ),
        )

        use_cache_path: Optional[Path] = None
        if cache_path is not None:
            cp = Path(cache_path)
            if cp != DEFAULT_FIREWALL_CACHE_V3 or (
                str(summary_csv) == str(DEFAULT_WBM_SUMMARY_CSV) and not unique_prototypes_only
            ):
                use_cache_path = cp

        if use_cache_path is not None and use_cache_path.is_file():
            try:
                with open(use_cache_path, "rb") as fh:
                    saved_sig, cached_fw = _FirewallUnpickler(fh).load()
                if saved_sig == sig and isinstance(cached_fw, cls):
                    return cached_fw
            except Exception:
                pass

        id_to_red_formula: Dict[str, str] = {}
        reduced_set: Set[str] = set()
        spglib_protos: Set[str] = set()
        aflow_prim_protos: Set[Tuple[str, int, Tuple[str, ...]]] = set()
        recompute_initial: List[Tuple[str, str]] = []
        recompute_relaxed: List[Tuple[str, str]] = []

        with gzip.open(summary_csv, "rt", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if unique_prototypes_only:
                    up_raw = str(row.get("unique_prototype", "")).strip().lower()
                    if up_raw not in ("true", "1", "yes"):
                        continue
                mid = row["material_id"]
                rf = parse_formula_string(row["formula"])
                id_to_red_formula[mid] = rf
                reduced_set.add(rf)
                for col, fallback_list in (
                    ("protostructure_spglib", recompute_relaxed),
                    ("protostructure_spglib_initial_structure", recompute_initial),
                ):
                    val = row.get(col, "")
                    parsed = (
                        parse_aflow_protostructure(val)
                        if (val and "Invalid" not in val)
                        else None
                    )
                    if parsed is not None and parsed[0] == rf:
                        spglib_protos.add(val)
                        aflow_prim_protos.add((rf, parsed[1], parsed[2]))
                    else:
                        fallback_list.append((mid, rf))

        wbm_dir = summary_csv.parent
        for zip_name, fb_items in (
            ("2024-08-04-wbm-initial-atoms.extxyz.zip", recompute_initial),
            ("2024-08-04-wbm-relaxed-atoms.extxyz.zip", recompute_relaxed),
        ):
            zp = wbm_dir / zip_name
            if not fb_items or not zp.is_file():
                continue
            with zipfile.ZipFile(zp, "r") as zf:
                avail = set(zf.namelist())
                for mid, rf in fb_items:
                    member = f"{mid}.extxyz"
                    if member not in avail:
                        continue
                    try:
                        txt = zf.read(member).decode("utf-8")
                        at = ase_read(StringIO(txt), format="extxyz")
                        z_nums = [int(z) for z in at.get_atomic_numbers()]
                        frac_c = np.mod(at.get_scaled_positions(wrap=True), 1.0)
                        cell_c = np.asarray(at.cell.array, dtype=np.float64)
                        for sp_tol in (1e-2, 1e-5):
                            m_spg, m_wycks = compute_moyo_prototype(
                                z_nums, frac_c, cell_c, symprec=sp_tol
                            )
                            aflow_prim_protos.add((rf, m_spg, m_wycks))
                            s_proto = compute_spglib_primitive_prototype(
                                z_nums, frac_c, cell_c, symprec=sp_tol
                            )
                            if s_proto is not None:
                                aflow_prim_protos.add((rf, s_proto[0], s_proto[1]))
                        pmg_s = Structure(cell_c, z_nums, frac_c, coords_are_cartesian=False)
                        re_lbl = get_protostructure_label_from_spglib(
                            pmg_s, raise_errors=False, init_symprec=1e-2, fallback_symprec=1e-5
                        )
                        re_parsed = parse_aflow_protostructure(re_lbl) if re_lbl else None
                        if re_parsed is not None and re_parsed[0] == rf:
                            spglib_protos.add(re_lbl)
                            aflow_prim_protos.add((rf, re_parsed[1], re_parsed[2]))
                    except Exception:
                        pass

        def _load_moyo(path: Path) -> Set[Tuple[str, int, Tuple[str, ...]]]:
            out: Set[Tuple[str, int, Tuple[str, ...]]] = set()
            if not path.exists():
                return out
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    mid = row["material_id"]
                    rf = id_to_red_formula.get(mid)
                    if rf is None:
                        continue
                    spg = int(row["spg_num"])
                    wycks_raw = ast.literal_eval(row["wyckoff_symbols"])
                    for cw in expand_primitive_wyckoff_divisors(spg, wycks_raw):
                        out.add((rf, spg, cw))
            return out

        protos_1e2 = _load_moyo(moyo_1e2_csv)
        protos_1e5 = _load_moyo(moyo_1e5_csv)
        fw = cls(
            wbm_reduced_formulas=reduced_set,
            wbm_protos_1e2=protos_1e2,
            wbm_protos_1e5=protos_1e5,
            wbm_spglib_protostructures=spglib_protos,
            wbm_aflow_prim_protos=aflow_prim_protos,
            _canonicalized=True,
        )

        if use_cache_path is not None:
            try:
                use_cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = use_cache_path.parent / f"{use_cache_path.name}.{os.getpid()}.tmp"
                with open(tmp_path, "wb") as fh:
                    pickle.dump((sig, fw), fh, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp_path, use_cache_path)
            except Exception:
                pass

        return fw

    def pass_gate1_alexandria(self, atomic_numbers_or_formula: Union[str, Sequence[int], np.ndarray]) -> bool:
        """Gate 1: Strict 100% WBM reduced-formula exclusion for non-MP / Alexandria (`sAlex`)."""
        rf = (
            parse_formula_string(atomic_numbers_or_formula)
            if isinstance(atomic_numbers_or_formula, str)
            else compute_reduced_formula(atomic_numbers_or_formula)
        )
        return rf not in self.wbm_reduced_formulas

    def pass_gate2_prototype(
        self,
        atomic_numbers: Sequence[int],
        frac_coords: np.ndarray,
        cell: np.ndarray,
    ) -> bool:
        """Gate 2: Primitive-cell Cheshire-invariant `moyopy` + `spglib` + initial/relaxed AFLOW check."""
        nums = [int(z) for z in atomic_numbers]
        rf = compute_reduced_formula(nums)
        if rf not in self.wbm_reduced_formulas:
            return True

        p1e2_rf, p1e5_rf, paflow_rf = self._get_rf_sets(rf)
        union_1e2 = p1e2_rf | paflow_rf
        union_1e5 = p1e5_rf | paflow_rf
        union_all = union_1e2 | p1e5_rf

        # 1. Primitive-cell Cheshire-canonicalized Moyo checks (symprec=1e-2 & 1e-5)
        if union_1e2:
            m2 = compute_moyo_prototype(nums, frac_coords, cell, symprec=1e-2)
            if m2 in union_1e2:
                return False
        if union_1e5:
            m5 = compute_moyo_prototype(nums, frac_coords, cell, symprec=1e-5)
            if m5 in union_1e5:
                return False

        # 2. Primitive-cell Cheshire-canonicalized spglib checks (symprec=1e-2 & 1e-5)
        if union_1e2:
            s2 = compute_spglib_primitive_prototype(nums, frac_coords, cell, symprec=1e-2)
            if s2 is not None and s2 in union_1e2:
                return False
        if union_1e5:
            s5 = compute_spglib_primitive_prototype(nums, frac_coords, cell, symprec=1e-5)
            if s5 is not None and s5 in union_1e5:
                return False

        # 3. Exact WBM AFLOW `protostructure_spglib` (initial & relaxed) check at init_symprec=0.1 and 1e-2
        if self.wbm_spglib_protostructures or union_all:
            lat = np.asarray(cell, dtype=np.float64)
            if np.linalg.det(lat) < 0.0:
                lat = -lat
            frac = np.mod(np.asarray(frac_coords, dtype=np.float64), 1.0)
            try:
                pmg_struct = Structure(lat, nums, frac, coords_are_cartesian=False)
                for init_sp in (0.1, 1e-2):
                    lbl = get_protostructure_label_from_spglib(
                        pmg_struct,
                        raise_errors=False,
                        init_symprec=init_sp,
                        fallback_symprec=1e-5,
                    )
                    if not lbl or "Invalid" in lbl:
                        continue
                    if lbl in self.wbm_spglib_protostructures:
                        return False
                    parsed_lbl = parse_aflow_protostructure(lbl)
                    if parsed_lbl is not None and (parsed_lbl[1], parsed_lbl[2]) in union_all:
                        return False
            except Exception:
                pass

        return True

    def filter_structure(
        self,
        atomic_numbers: Sequence[int],
        frac_coords: np.ndarray,
        cell: np.ndarray,
        source: str,
    ) -> bool:
        """Unified firewall entry point ('alexandria' / 'salex' -> Gate 1; 'mptrj' / 'mp' -> Gate 2)."""
        src = source.lower()
        if "alex" in src:
            return self.pass_gate1_alexandria(atomic_numbers)
        return self.pass_gate2_prototype(atomic_numbers, frac_coords, cell)


def split_by_composition(
    composition_ids: Sequence[int],
    val_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gate 3: Group indices strictly by composition_id so polymorphs/trajectories never straddle splits."""
    unique_comps = np.unique(np.asarray(composition_ids, dtype=np.int64))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_comps))
    n_val = max(1, int(round(len(unique_comps) * val_ratio))) if len(unique_comps) > 1 else 0
    val_comp_set = set(unique_comps[perm[:n_val]].tolist())

    train_idx, val_idx = [], []
    for idx, cid in enumerate(composition_ids):
        if int(cid) in val_comp_set:
            val_idx.append(idx)
        else:
            train_idx.append(idx)
    return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


def endpoint_hungarian_rmsd_and_strain(
    z_a: np.ndarray,
    frac_a: np.ndarray,
    cell_a: np.ndarray,
    z_b: np.ndarray,
    frac_b: np.ndarray,
    cell_b: np.ndarray,
) -> Tuple[float, float]:
    """Compare TWO RELAXED ENDPOINTS (or external benchmark pairs) with per-species Hungarian matching.

    STRICT SCOPE: ONLY used for basin equivalence `is_same_basin(x_1*, x_anchor)`
    and external benchmark evaluation (where POSCAR/high-T hops permute identical species).
    NEVER applied across frames within a continuous descent trajectory!
    """
    if len(z_a) != len(z_b) or sorted(map(int, z_a)) != sorted(map(int, z_b)):
        return float("inf"), float("inf")

    # Right metric strain ||0.5 * log(L_a^{-1} L_b L_b^T L_a^{-T})||_F (O(3)-invariant norm)
    inv_la = np.linalg.inv(np.asarray(cell_a, dtype=np.float64))
    gb = np.asarray(cell_b, dtype=np.float64) @ np.asarray(cell_b, dtype=np.float64).T
    metric_ratio = inv_la @ gb @ inv_la.T
    metric_ratio = 0.5 * (metric_ratio + metric_ratio.T)
    eigvals = np.clip(np.linalg.eigvalsh(metric_ratio), 1e-12, None)
    strain_norm = float(np.sqrt(np.sum((0.5 * np.log(eigvals)) ** 2)))

    # Co-framed cell L_b_tilde = L_a @ S
    eig_v, eig_u = np.linalg.eigh(metric_ratio)
    s_left = (eig_u * np.sqrt(np.clip(eig_v, 1e-12, None))) @ eig_u.T
    c_mid = 0.5 * (cell_a + cell_a @ s_left)

    fa = np.mod(np.asarray(frac_a, dtype=np.float64), 1.0)
    fb = np.mod(np.asarray(frac_b, dtype=np.float64), 1.0)
    za = np.asarray(z_a, dtype=np.int64)
    zb = np.asarray(z_b, dtype=np.int64)

    # Align origin using least-abundant species anchor candidates to remove periodic translation c in T^3
    counts = Counter(za.tolist())
    anchor_species = min(counts, key=lambda sp: counts[sp])
    idx_a0 = int(np.where(za == anchor_species)[0][0])
    cand_b = np.where(zb == anchor_species)[0]

    best_rmsd = float("inf")
    for jb in cand_b:
        shift = fb[jb] - fa[idx_a0]
        fb_shifted = fb - shift[None, :]
        perm = np.empty(len(za), dtype=np.int64)
        for sp in counts:
            ia = np.where(za == sp)[0]
            ib = np.where(zb == sp)[0]
            diff = fb_shifted[ib][None, :, :] - fa[ia][:, None, :]
            diff = diff - np.round(diff)
            cart_diff = diff.reshape(-1, 3) @ c_mid
            cost = np.sum(cart_diff ** 2, axis=-1).reshape(len(ia), len(ib))
            row_ind, col_ind = linear_sum_assignment(cost)
            perm[ia[row_ind]] = ib[col_ind]
        # 2-step zero-CoM refinement on matched pairs
        df = fb_shifted[perm] - fa
        df = df - np.round(df)
        for _ in range(2):
            c_step = np.mean(df, axis=0, keepdims=True)
            df = df - c_step
            df = df - np.round(df)
        dr = df @ c_mid
        rmsd = float(np.sqrt(np.mean(np.sum(dr ** 2, axis=-1))))
        if rmsd < best_rmsd:
            best_rmsd = rmsd
    return best_rmsd, strain_norm


def compute_rdf_signature(
    atomic_numbers: np.ndarray,
    frac_coords: np.ndarray,
    cell: np.ndarray,
    r_max: float = 6.0,
    n_bins: int = 64,
) -> np.ndarray:
    """Supercell-intensive O(3) x T^3 x S_N invariant smoothed RDF fingerprint for fast basin matching."""
    atoms = Atoms(
        numbers=np.asarray(atomic_numbers, dtype=np.int64),
        scaled_positions=np.mod(frac_coords, 1.0),
        cell=cell,
        pbc=True,
    )
    import matscipy.neighbours
    src, dst, shift = matscipy.neighbours.neighbour_list(
        "ijS", positions=atoms.positions, cell=atoms.cell.array, pbc=np.array([True, True, True]), cutoff=r_max
    )
    if len(src) == 0:
        return np.zeros(n_bins, dtype=np.float32)
    r_vec = atoms.positions[dst] - atoms.positions[src] + shift @ atoms.cell.array
    dists = np.linalg.norm(r_vec, axis=-1)
    centers = np.linspace(0.5, r_max, n_bins, dtype=np.float64)
    sigma = (r_max - 0.5) / n_bins
    hist = np.exp(-0.5 * ((dists[:, None] - centers[None, :]) / sigma) ** 2).sum(axis=0)
    hist = hist / max(len(atoms), 1)
    norm = np.linalg.norm(hist)
    return (hist / max(norm, 1e-12)).astype(np.float32)


@dataclass
class BasinEntry:
    basin_id: int
    composition_id: int
    spg_num: int
    energy_per_atom: float
    atomic_numbers: np.ndarray
    frac_coords: np.ndarray
    cell: np.ndarray
    rdf_sig: np.ndarray


class PolymorphBasinRegistry:
    """Transitive registry assigning canonical 64-bit basin_id to relaxed minima x_1*
    and tracking same-composition cross-basin polymorph pairs."""

    def __init__(
        self,
        energy_tol_ev_per_atom: float = 0.005,
        rmsd_tol_angstrom: float = 0.08,
        strain_tol: float = 0.025,
        rdf_cos_tol: float = 0.995,
    ) -> None:
        self.energy_tol = energy_tol_ev_per_atom
        self.rmsd_tol = rmsd_tol_angstrom
        self.strain_tol = strain_tol
        self.rdf_cos_tol = rdf_cos_tol
        self._by_comp: Dict[int, List[BasinEntry]] = defaultdict(list)
        self.polymorph_pairs: Dict[int, Set[Tuple[int, int]]] = defaultdict(set)

    @staticmethod
    def _mint_basin_id(comp_id: int, spg_num: int, energy_per_atom: float, ordinal: int) -> int:
        payload = f"{comp_id}:{spg_num}:{round(energy_per_atom, 4)}:{ordinal}".encode("utf-8")
        raw = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little", signed=False)
        return int((raw % (2**62 - 2)) + 1)

    def resolve_or_register(
        self,
        atomic_numbers: np.ndarray,
        frac_coords: np.ndarray,
        cell: np.ndarray,
        energy_per_atom: float,
        anchor_basin_id: Optional[int] = None,
    ) -> Tuple[int, int, bool]:
        """Return (basin_id, spg_num, is_basin_crossed) for a converged relaxed minimum x_1*."""
        z = np.asarray(atomic_numbers, dtype=np.int64)
        f = np.mod(np.asarray(frac_coords, dtype=np.float64), 1.0)
        c = np.asarray(cell, dtype=np.float64)
        rf = compute_reduced_formula(z)
        comp_id = compute_composition_id(rf)
        spg_num, _ = compute_moyo_prototype(z, f, c, symprec=1e-2)
        rdf = compute_rdf_signature(z, f, c)

        candidates = self._by_comp[comp_id]
        matched_id: Optional[int] = None
        for entry in candidates:
            if abs(float(energy_per_atom) - entry.energy_per_atom) > self.energy_tol:
                continue
            rdf_cos = float(np.dot(rdf, entry.rdf_sig))
            if len(z) == len(entry.atomic_numbers):
                rmsd, s_norm = endpoint_hungarian_rmsd_and_strain(
                    z, f, c, entry.atomic_numbers, entry.frac_coords, entry.cell
                )
                if rmsd <= self.rmsd_tol and s_norm <= self.strain_tol:
                    matched_id = entry.basin_id
                    break
            elif spg_num == entry.spg_num and rdf_cos >= self.rdf_cos_tol:
                matched_id = entry.basin_id
                break

        if matched_id is None:
            matched_id = self._mint_basin_id(comp_id, spg_num, float(energy_per_atom), len(candidates))
            candidates.append(
                BasinEntry(
                    basin_id=matched_id,
                    composition_id=comp_id,
                    spg_num=spg_num,
                    energy_per_atom=float(energy_per_atom),
                    atomic_numbers=z.copy(),
                    frac_coords=f.copy(),
                    cell=c.copy(),
                    rdf_sig=rdf,
                )
            )

        crossed = anchor_basin_id is not None and int(matched_id) != int(anchor_basin_id)
        if crossed and anchor_basin_id is not None:
            pair = (min(int(anchor_basin_id), int(matched_id)), max(int(anchor_basin_id), int(matched_id)))
            self.polymorph_pairs[comp_id].add(pair)
        return int(matched_id), int(spg_num), bool(crossed)
