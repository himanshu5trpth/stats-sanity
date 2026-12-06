"""Loaders for CSV/TSV/JSON result tables, YAML/JSON rule specs, raw sample arrays, and APA text."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import yaml_available


@dataclass
class LoadedTable:
    source: str
    headers: list[str]
    rows: list[dict[str, str]]


@dataclass
class ParsedTestClaim:
    label: str
    raw_text: str
    test_type: str  # z, t, F, chi2
    statistic: float | None
    df1: float | None
    df2: float | None
    n: int | None
    reported_p: float | None
    reported_op: str
    tails: str | None = None
    line_no: int = 1
    parse_note: str = ""


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_yaml_scalar(token: str) -> Any:
    val = token.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    low = val.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "none", "~"):
        return None
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part) for part in _split_top_level(inner, ",")]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        out: dict[str, Any] = {}
        if not inner:
            return out
        for pair in _split_top_level(inner, ","):
            if ":" in pair:
                k, v = pair.split(":", 1)
                out[str(_parse_yaml_scalar(k))] = _parse_yaml_scalar(v)
        return out
    try:
        if re.fullmatch(r"[+-]?\d+", val):
            return int(val)
        return float(val)
    except ValueError:
        return val


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_q: str | None = None
    for ch in text:
        if ch in ('"', "'"):
            if in_q is None:
                in_q = ch
            elif in_q == ch:
                in_q = None
            buf.append(ch)
        elif in_q is None and ch in ("[", "{"):
            depth += 1
            buf.append(ch)
        elif in_q is None and ch in ("]", "}"):
            depth = max(0, depth - 1)
            buf.append(ch)
        elif in_q is None and depth == 0 and ch == sep:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return parts


def parse_simple_yaml(text: str) -> Any:
    """Minimal pure-Python YAML parser for rule specs when PyYAML is not installed."""
    if yaml_available():
        import yaml

        loaded = yaml.safe_load(text)
        return {} if loaded is None else loaded

    raw_lines = text.splitlines()
    tokens: list[tuple[int, str]] = []
    for raw in raw_lines:
        cleaned = _strip_yaml_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.strip()))

    if not tokens:
        return {}

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return {}, idx
        indent, content = tokens[idx]
        if content.startswith("- "):
            items: list[Any] = []
            while idx < len(tokens):
                c_ind, c_txt = tokens[idx]
                if c_ind < min_indent or not c_txt.startswith("- "):
                    break
                if c_ind != indent:
                    break
                rest = c_txt[2:].strip()
                idx += 1
                if not rest:
                    val, idx = parse_block(idx, c_ind + 1)
                    items.append(val)
                elif ":" in rest and not (rest.startswith('"') or rest.startswith("'") or rest.startswith("{")):
                    k, v = rest.split(":", 1)
                    item_dict: dict[str, Any] = {k.strip(): _parse_yaml_scalar(v) if v.strip() else None}
                    if not v.strip() and idx < len(tokens) and tokens[idx][0] > c_ind:
                        sub_val, idx = parse_block(idx, c_ind + 1)
                        item_dict[k.strip()] = sub_val
                    # Consume sibling keys belonging to this list-item mapping
                    if idx < len(tokens) and tokens[idx][0] > c_ind and not tokens[idx][1].startswith("- "):
                        more, idx = parse_block(idx, tokens[idx][0])
                        if isinstance(more, dict):
                            item_dict.update(more)
                    items.append(item_dict)
                else:
                    items.append(_parse_yaml_scalar(rest))
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            c_ind, c_txt = tokens[idx]
            if c_ind < min_indent or c_txt.startswith("- "):
                break
            if c_ind != indent:
                break
            if ":" not in c_txt:
                idx += 1
                continue
            k, v = c_txt.split(":", 1)
            key = str(_parse_yaml_scalar(k))
            v_str = v.strip()
            idx += 1
            if v_str:
                mapping[key] = _parse_yaml_scalar(v_str)
            else:
                if idx < len(tokens) and tokens[idx][0] > c_ind:
                    sub, idx = parse_block(idx, tokens[idx][0])
                    mapping[key] = sub
                else:
                    mapping[key] = {}
        return mapping, idx

    parsed, _ = parse_block(0, tokens[0][0])
    return parsed


def load_rules(path: str | Path | None) -> dict[str, Any]:
    """Load JSON or YAML rule specification file."""
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Rules file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        data = parse_simple_yaml(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Rules file must decode to a JSON/YAML object: {p}")
    return data


def load_result_table(path: str | Path) -> LoadedTable:
    """Load a CSV, TSV, or JSON results table while preserving exact raw string decimals."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Results table not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".json":
        raw_obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw_obj, dict):
            for key in ("rows", "results", "data", "records"):
                if isinstance(raw_obj.get(key), list):
                    raw_obj = raw_obj[key]
                    break
        if not isinstance(raw_obj, list):
            raise ValueError(f"JSON results table must be a list of row objects: {p}")
        headers: list[str] = []
        rows: list[dict[str, str]] = []
        for item in raw_obj:
            if not isinstance(item, dict):
                continue
            row: dict[str, str] = {}
            for k, v in item.items():
                sk = str(k)
                if sk not in headers:
                    headers.append(sk)
                row[sk] = "" if v is None else str(v)
            rows.append(row)
        return LoadedTable(source=str(p), headers=headers, rows=rows)

    delimiter = "\t" if suffix == ".tsv" else ","
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        if not reader.fieldnames:
            return LoadedTable(source=str(p), headers=[], rows=[])
        headers = [h.strip() for h in reader.fieldnames if h is not None]
        rows = []
        for raw_row in reader:
            cleaned = {
                (k.strip() if k is not None else ""): (v.strip() if v is not None else "")
                for k, v in raw_row.items()
            }
            if any(cleaned.values()):
                rows.append(cleaned)
    return LoadedTable(source=str(p), headers=headers, rows=rows)


def load_raw_samples(
    path: str | Path,
    *,
    group_col: str | None = None,
    value_col: str | None = None,
) -> dict[str, list[float]]:
    """Load raw sample arrays from a long-format or wide-format CSV/TSV file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Raw samples file not found: {p}")

    delimiter = "\t" if p.suffix.lower() == ".tsv" else ","
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        if not reader.fieldnames:
            return {}
        fields = [f.strip() for f in reader.fieldnames if f is not None]
        raw_rows = [
            {k.strip(): (v.strip() if v is not None else "") for k, v in r.items() if k is not None}
            for r in reader
        ]

    if not raw_rows:
        return {}

    g_col = group_col or next(
        (c for c in ("group", "row_id", "condition", "fold", "model", "arm", "name") if c in fields),
        None,
    )
    v_col = value_col or next(
        (c for c in ("value", "score", "metric", "y", "obs", "measurement") if c in fields),
        None,
    )

    samples: dict[str, list[float]] = {}
    if g_col and v_col and g_col in fields and v_col in fields:
        for row in raw_rows:
            grp = row.get(g_col, "").strip()
            val_s = row.get(v_col, "").strip()
            if not grp or not val_s or val_s.upper() in ("NA", "NAN", "NULL"):
                continue
            samples.setdefault(grp, []).append(float(val_s))
        return samples

    # Wide format fallback: each numeric column is a group
    for col in fields:
        vals: list[float] = []
        valid_col = True
        for row in raw_rows:
            cell = row.get(col, "").strip()
            if not cell or cell.upper() in ("NA", "NAN", "NULL"):
                continue
            try:
                vals.append(float(cell))
            except ValueError:
                valid_col = False
                break
        if valid_col and vals:
            samples[col] = vals
    return samples


_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_DF_TOK = rf"(?:{_NUM}|NA|na|N/A|\?)"

_T_RE = re.compile(
    rf"\bt\s*\(\s*(?:df\s*=\s*)?(?P<df>{_DF_TOK})?\s*\)\s*=\s*(?P<stat>{_NUM})\s*,\s*p\s*(?P<op><=|>=|=|<|>)\s*(?P<p>{_NUM})",
    re.IGNORECASE,
)
_F_RE = re.compile(
    rf"\bF\s*\(\s*(?P<df1>{_DF_TOK})?\s*(?:,\s*(?P<df2>{_DF_TOK})?\s*)?\)\s*=\s*(?P<stat>{_NUM})\s*,\s*p\s*(?P<op><=|>=|=|<|>)\s*(?P<p>{_NUM})",
)
_CHI2_RE = re.compile(
    rf"(?:\bchi2\b|\bchi\^2\b|χ²|\bX2\b)\s*\(\s*(?:df\s*=\s*)?(?P<df>{_DF_TOK})?(?:\s*,\s*[Nn]\s*=\s*(?P<n>\d+|NA))?\s*\)\s*=\s*(?P<stat>{_NUM})\s*,\s*p\s*(?P<op><=|>=|=|<|>)\s*(?P<p>{_NUM})",
    re.IGNORECASE,
)
_Z_RE = re.compile(
    rf"\b[zZ]\s*(?:\(\s*[Nn]\s*=\s*(?P<n>\d+)\s*\)\s*)?=\s*(?P<stat>{_NUM})\s*,\s*p\s*(?P<op><=|>=|=|<|>)\s*(?P<p>{_NUM})"
)


def _to_float_or_none(tok: str | None) -> float | None:
    if tok is None:
        return None
    s = tok.strip()
    if not s or s.upper() in ("NA", "N/A", "?", "NONE", "NULL"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _detect_inline_tail(context: str) -> str | None:
    low = context.lower()
    if re.search(r"\b(?:one|1)[- ]tailed\b", low):
        return "one"
    if re.search(r"\b(?:two|2)[- ]tailed\b", low):
        return "two"
    return None


def parse_apa_tests(text: str) -> list[ParsedTestClaim]:
    """Extract APA / manuscript statistical test statements from prose or Markdown."""
    claims: list[ParsedTestClaim] = []
    for line_idx, line in enumerate(text.splitlines(), start=1):
        matches: list[tuple[int, str, re.Match[str]]] = []
        for kind, pat in (("t", _T_RE), ("F", _F_RE), ("chi2", _CHI2_RE), ("z", _Z_RE)):
            for m in pat.finditer(line):
                matches.append((m.start(), kind, m))
        matches.sort(key=lambda item: item[0])

        for pos, kind, m in matches:
            window = line[max(0, pos - 24) : min(len(line), m.end() + 36)]
            tail_hint = _detect_inline_tail(window)
            gd = m.groupdict()
            stat = _to_float_or_none(gd.get("stat"))
            rep_p = _to_float_or_none(gd.get("p"))
            op = gd.get("op", "=").strip()

            df1: float | None = None
            df2: float | None = None
            n_val: int | None = None
            note = ""
            if kind == "t":
                df1 = _to_float_or_none(gd.get("df"))
                if df1 is None:
                    note = "Missing degrees of freedom (df) in t-test string."
            elif kind == "F":
                df1 = _to_float_or_none(gd.get("df1"))
                df2 = _to_float_or_none(gd.get("df2"))
                if df1 is None or df2 is None:
                    note = "Missing df1 or df2 in F-test string."
            elif kind == "chi2":
                df1 = _to_float_or_none(gd.get("df"))
                n_raw = gd.get("n")
                if n_raw and n_raw.isdigit():
                    n_val = int(n_raw)
                if df1 is None:
                    note = "Missing degrees of freedom (df) in chi2 string."
            elif kind == "z":
                n_raw = gd.get("n")
                if n_raw and n_raw.isdigit():
                    n_val = int(n_raw)

            claims.append(
                ParsedTestClaim(
                    label=f"L{line_idx}: {m.group(0)}",
                    raw_text=m.group(0),
                    test_type=kind,
                    statistic=stat,
                    df1=df1,
                    df2=df2,
                    n=n_val,
                    reported_p=rep_p,
                    reported_op=op,
                    tails=tail_hint,
                    line_no=line_idx,
                    parse_note=note,
                )
            )
    return claims
