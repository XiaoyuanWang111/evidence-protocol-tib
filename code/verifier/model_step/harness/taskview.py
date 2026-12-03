"""What a prompt may show about a task: its public texts, its files and compact data previews. The model step uses
public_view and load_hint, and this file holds only what they need.

    view = public_view("<public copy of a world>", max_chars=12000)
    view["text"]        the prompt-ready text, at most max_chars characters
    view["inventory"]   [{"path", "bytes", "kind"}] relative to DATA_DIR
    view["previews"]    {path: preview}, view["hints"] {path: one-line loader}, view["preview_errors"] {path: reason}
    load_hint("source_data/x.csv.gz")   'import os, pandas as pd; df = pd.read_csv(os.path.join(...))'

Only ResearchObjective.md, DATA_GUIDE.md, data_manifest.json and data/** of a task are ever opened. Any path whose
text contains specification, evaluator, evaluation, provenance, rubric or card, and the private trees listed in
FORBIDDEN_PREFIXES (env VERIFIER_FORBIDDEN_PREFIXES), are refused with ForbiddenPath (an AssertionError) before
anything is opened. Previews are deterministic (sorted, fixed formatting, no timestamps) and cached under the scratch
dir by path, size and mtime.
Pickled and torch files are described statically (pickletools), never unpickled.
"""

import gzip
import hashlib
import io
import json
import os
import pickletools
import re
import struct
import sys
import threading
import zipfile

if not __package__:  # run as a script: python taskview.py FOLDER prints the public view of FOLDER
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "harness"

from . import config

PREVIEW_VERSION = 4
FORBIDDEN_RE = re.compile(r"specification|evaluator|evaluation|provenance|rubric|card", re.IGNORECASE)
FORBIDDEN_PREFIXES = tuple(p for p in os.environ.get("VERIFIER_FORBIDDEN_PREFIXES", "").split(":") if p)
PUBLIC_FILES = ("ResearchObjective.md", "DATA_GUIDE.md", "data_manifest.json")
FULL_READ_BYTES = 60_000_000
LOW_CARDINALITY = 12
MAX_COLUMNS_LISTED = 40
CELL_CHARS = 40


class ForbiddenPath(AssertionError):
    """A path that may hold hidden answers or private material."""


def _norm(path):
    return os.path.normpath(os.path.abspath(path))


def assert_allowed(path):
    """Raise ForbiddenPath for a path that must never be opened, listed into a prompt or copied."""
    for candidate in {_norm(path), os.path.realpath(path)}:
        if FORBIDDEN_RE.search(candidate):
            raise ForbiddenPath(f"refused: path contains a forbidden word: {candidate}")
        for prefix in FORBIDDEN_PREFIXES:
            prefix = _norm(prefix)
            if candidate == prefix or candidate.startswith(prefix + os.sep):
                raise ForbiddenPath(f"refused: private tree: {candidate}")
    return path


# --- the public copy


def _walk_public(data_dir):
    """Files under data_dir that may be copied: [(relative path, absolute path)], plus the refused count."""
    out, refused = [], 0
    for dirpath, dirnames, filenames in os.walk(data_dir, followlinks=False):
        keep = []
        for d in sorted(dirnames):
            if FORBIDDEN_RE.search(d):
                refused += 1
            else:
                keep.append(d)
        dirnames[:] = keep
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            try:
                assert_allowed(path)
            except ForbiddenPath:
                refused += 1
                continue
            real = os.path.realpath(path)
            if not real.startswith(os.path.realpath(data_dir) + os.sep) or not os.path.isfile(real):
                refused += 1  # a link that leaves data/
                continue
            out.append((os.path.relpath(path, data_dir), path))
    return out, refused


# --- file kinds and loaders


def kind_of(path):
    name = os.path.basename(path).lower()
    for suffix, kind in (
        (".csv.gz", "table"),
        (".tsv.gz", "table"),
        (".txt.gz", "table"),
        (".tar.gz", "archive"),
        (".csv", "table"),
        (".tsv", "table"),
        (".tab", "table"),
        (".xlsx", "excel"),
        (".xlsm", "excel"),
        (".xls", "excel"),
        (".jsonl", "jsonl"),
        (".ndjson", "jsonl"),
        (".jl", "jsonl"),
        (".json", "json"),
        (".npy", "npy"),
        (".npz", "npz"),
        (".mat", "mat"),
        (".h5", "hdf5"),
        (".hdf5", "hdf5"),
        (".hdf", "hdf5"),
        (".he5", "hdf5"),
        (".nc", "hdf5"),
        (".nc4", "hdf5"),
        (".pkl", "pickle"),
        (".pickle", "pickle"),
        (".pt", "torch"),
        (".pth", "torch"),
        (".tif", "image"),
        (".tiff", "image"),
        (".png", "image"),
        (".jpg", "image"),
        (".jpeg", "image"),
        (".zip", "archive"),
        (".tar", "archive"),
        (".tgz", "archive"),
        (".gz", "gzip"),
        (".txt", "text"),
        (".dat", "text"),
        (".xyz", "text"),
        (".net", "text"),
        (".md", "text"),
        (".log", "text"),
        (".fasta", "text"),
        (".fa", "text"),
        (".pdb", "text"),
        (".sdf", "text"),
    ):
        if name.endswith(suffix):
            if kind == "jsonl" and not _looks_jsonl(path):
                return "text"
            if kind == "text" and name.endswith((".txt", ".dat")) and _sniff_table(path)["sep"] is not None:
                return "table"
            return kind
    return "binary"


def _head_lines(path, n=40, limit=200_000):
    opener = gzip.open if path.lower().endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read(limit)
    return raw.decode("utf-8", "replace").splitlines()[:n]


def _looks_jsonl(path):
    try:
        lines = [x for x in _head_lines(path, 5) if x.strip()]
        return bool(lines) and all(isinstance(json.loads(x), (dict, list)) for x in lines)
    except (ValueError, OSError):
        return False


def _encoding(path):
    """utf-8 when the whole file decodes as UTF-8, else latin-1 (which reads any byte sequence)."""
    import codecs

    decoder = codecs.getincrementaldecoder("utf-8")()
    opener = gzip.open if path.lower().endswith(".gz") else open
    try:
        with opener(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                decoder.decode(block)
            decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return "latin-1"
    return "utf-8"


def _sniff_table(path):
    """{"sep", "skiprows"} for a delimited text file; sep None when it does not look tabular."""
    name = path.lower()
    try:
        lines = _head_lines(path)
    except OSError:
        return {"sep": None, "skiprows": 0}
    skip = 0
    while skip < len(lines) and (lines[skip].startswith("#") or not lines[skip].strip()):
        skip += 1
    body = [x for x in lines[skip:] if x.strip()][:20]
    if ".tsv" in name or ".tab" in name:
        return {"sep": "\t", "skiprows": skip}
    if ".csv" in name:
        return {"sep": ",", "skiprows": skip}
    if len(body) < 2:
        return {"sep": None, "skiprows": skip}
    for sep in ("\t", ",", ";", "|"):
        counts = {x.count(sep) for x in body}
        if len(counts) == 1 and counts.pop() > 0:
            return {"sep": sep, "skiprows": skip}
    counts = {len(x.split()) for x in body[1:]}
    if len(counts) == 1 and counts.pop() > 1:
        return {"sep": r"\s+", "skiprows": skip}
    return {"sep": None, "skiprows": skip}


def _is_mat73(path):
    with open(path, "rb") as f:
        head = f.read(128)
    return b"MATLAB 7.3" in head or head[:8] == b"\x89HDF\r\n\x1a\n"


def load_hint(path, data_dir=None):
    """One line of Python that loads the file, for a prompt. `path` is relative to DATA_DIR, or absolute inside
    data_dir (then it is written relative to DATA_DIR)."""
    rel = os.path.relpath(path, data_dir) if data_dir and os.path.isabs(path) else path
    local = os.path.join(data_dir, rel) if data_dir else path
    p = f'os.path.join(os.environ["DATA_DIR"], {json.dumps(rel.replace(os.sep, "/"))})'
    kind = kind_of(local) if os.path.exists(local) else kind_of(rel)
    if kind == "table":
        fmt = _sniff_table(local) if os.path.exists(local) else {"sep": ",", "skiprows": 0}
        sep = fmt["sep"] or ","
        args = "" if sep == "," else (', sep=r"\\s+"' if sep == r"\s+" else f", sep={json.dumps(sep)}")
        args += f", skiprows={fmt['skiprows']}" if fmt["skiprows"] else ""
        if os.path.exists(local) and _encoding(local) != "utf-8":
            args += ', encoding="latin-1"'
        return f"import os, pandas as pd; df = pd.read_csv({p}{args})"
    if kind == "excel":
        return f"import os, pandas as pd; sheets = pd.read_excel({p}, sheet_name=None)  # dict: sheet name -> DataFrame"
    if kind == "json":
        return f"import os, json; obj = json.load(open({p}, encoding='utf-8'))"
    if kind == "jsonl":
        return f"import os, pandas as pd; df = pd.read_json({p}, lines=True)"
    if kind == "npy":
        return f"import os, numpy as np; a = np.load({p}, allow_pickle=False)"
    if kind == "npz":
        return f"import os, numpy as np; z = np.load({p}, allow_pickle=False)  # z.files lists the arrays"
    if kind == "mat":
        if os.path.exists(local) and _is_mat73(local):
            return f'import os, h5py; f = h5py.File({p}, "r")  # MATLAB 7.3 file (HDF5)'
        return f"import os, scipy.io; m = scipy.io.loadmat({p})  # dict: variable name -> array"
    if kind == "hdf5":
        return f'import os, h5py; f = h5py.File({p}, "r")'
    if kind == "pickle":
        return f"import os, pandas as pd; obj = pd.read_pickle({p})"
    if kind == "torch":
        return f"import os, zipfile; z = zipfile.ZipFile({p})  # torch file; torch is not installed in the sandbox"
    if kind == "image":
        return f'import os; raw = open({p}, "rb").read()  # image; no image library is installed in the sandbox'
    if kind == "archive":
        return f"import os, zipfile; z = zipfile.ZipFile({p}); names = z.namelist()"
    if kind == "gzip":
        return f'import os, gzip; text = gzip.open({p}, "rt", encoding="utf-8", errors="replace").read()'
    if kind == "text":
        return f'import os; text = open({p}, encoding="utf-8", errors="replace").read()'
    return f'import os; raw = open({p}, "rb").read()'


# --- previews


def _fmt(value):
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:.6g}"
    try:
        import numpy as np

        if isinstance(value, np.floating):
            return f"{float(value):.6g}"
        if isinstance(value, np.integer):
            return str(int(value))
    except ImportError:
        pass
    text = str(value).replace("\n", " ")
    return text if len(text) <= CELL_CHARS else text[: CELL_CHARS - 3] + "..."


def _frame_summary(df, total_rows=None, note=""):
    import pandas as pd

    rows = total_rows if total_rows is not None else len(df)
    lines = [f"shape: {rows} rows x {df.shape[1]} columns{note}"]
    cols = list(df.columns)
    for col in cols[:MAX_COLUMNS_LISTED]:
        s = df[col]
        nulls = int(s.isna().sum())
        try:
            uniq = s.dropna().unique()
            n_unique = len(uniq)
        except TypeError:
            uniq, n_unique = [], -1
        text = f"- {_fmt(col)}: {s.dtype}"
        text += f", {n_unique} distinct" if n_unique >= 0 else ""
        text += f", {nulls} missing" if nulls else ""
        if 0 < n_unique <= LOW_CARDINALITY:
            counts = s.value_counts(dropna=True)
            order = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
            text += "; values: " + " | ".join(f"{_fmt(k)} ({v})" for k, v in order)
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and n_unique > 0:
            text += f"; range {_fmt(s.min())} .. {_fmt(s.max())}"
        lines.append(text)
    if len(cols) > MAX_COLUMNS_LISTED:
        rest = df[cols[MAX_COLUMNS_LISTED:]].dtypes.astype(str).value_counts()
        lines.append(
            f"- ... {len(cols) - MAX_COLUMNS_LISTED} more columns ("
            + ", ".join(f"{k} x{v}" for k, v in sorted(rest.items()))
            + ")"
        )
    head = df.head(3)
    if len(head):
        lines.append("first rows:")
        shown = cols[:12]
        lines.append("  " + " | ".join(_fmt(c) for c in shown) + (" | ..." if len(cols) > 12 else ""))
        for _, row in head.iterrows():
            lines.append("  " + " | ".join(_fmt(row[c]) for c in shown) + (" | ..." if len(cols) > 12 else ""))
    return "\n".join(lines)


def _count_lines(path):
    opener = gzip.open if path.lower().endswith(".gz") else open
    n = 0
    with opener(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            n += block.count(b"\n")
    return n


def _preview_table(path):
    import pandas as pd

    fmt = _sniff_table(path)
    sep = fmt["sep"] or ","
    kwargs = {"sep": sep, "skiprows": fmt["skiprows"], "low_memory": False, "encoding": _encoding(path)}
    if sep == r"\s+":
        kwargs.pop("low_memory")
    if os.path.getsize(path) <= FULL_READ_BYTES:
        df = pd.read_csv(path, **kwargs)
        return _frame_summary(df)
    df = pd.read_csv(path, nrows=200_000, **kwargs)
    total = max(0, _count_lines(path) - 1 - fmt["skiprows"])
    return _frame_summary(df, total, note=" (column summaries from the first 200000 rows)")


def _preview_excel(path):
    import openpyxl
    import pandas as pd

    lines = []
    if os.path.getsize(path) <= 15_000_000:
        sheets = pd.read_excel(path, sheet_name=None)
        lines.append(f"{len(sheets)} sheet(s)")
        for name in list(sheets)[:8]:
            lines.append(f"## sheet {_fmt(name)}")
            lines.append(_frame_summary(sheets[name]))
        if len(sheets) > 8:
            lines.append(f"... {len(sheets) - 8} more sheets: " + ", ".join(_fmt(n) for n in list(sheets)[8:30]))
        return "\n".join(lines)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        lines.append(f"{len(wb.sheetnames)} sheet(s) (large workbook: dimensions and first rows only)")
        for name in wb.sheetnames[:8]:
            ws = wb[name]
            lines.append(f"## sheet {_fmt(name)}: about {ws.max_row} rows x {ws.max_column} columns")
            for i, row in enumerate(ws.iter_rows(values_only=True)):
                if i >= 4:
                    break
                lines.append("  " + " | ".join(_fmt(v) for v in row[:12]) + (" | ..." if len(row) > 12 else ""))
    finally:
        wb.close()
    return "\n".join(lines)


def _outline(obj, depth=0, max_depth=4):
    pad = "  " * depth
    if isinstance(obj, dict):
        keys = list(obj)
        lines = [f"{pad}object with {len(keys)} keys"]
        if depth >= max_depth:
            return lines
        for k in keys[:20]:
            sub = _outline(obj[k], depth + 1, max_depth)
            lines.append(f"{pad}  {_fmt(k)}: {sub[0].strip()}")
            lines.extend(sub[1:])
        if len(keys) > 20:
            lines.append(f"{pad}  ... {len(keys) - 20} more keys: " + ", ".join(_fmt(k) for k in keys[20:40]))
        return lines
    if isinstance(obj, list):
        lines = [f"{pad}list of {len(obj)}"]
        if obj and depth < max_depth:
            types = sorted({type(x).__name__ for x in obj[:1000]})
            lines[0] += f" ({', '.join(types)})"
            sub = _outline(obj[0], depth + 1, max_depth)
            lines.append(f"{pad}  [0]: {sub[0].strip()}")
            lines.extend(sub[1:])
        return lines
    return [f"{pad}{type(obj).__name__} = {_fmt(obj)}"]


def _preview_json(path):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    lines = _outline(obj)
    return "\n".join(lines[:80]) + (f"\n... ({len(lines) - 80} more outline lines)" if len(lines) > 80 else "")


def _preview_jsonl(path):
    import pandas as pd

    records = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 2000:
                break
            if line.strip():
                records.append(json.loads(line))
    total = _count_lines(path)
    if records and all(isinstance(r, dict) for r in records):
        return _frame_summary(
            pd.json_normalize(records, max_level=1),
            total,
            note=" (column summaries from the first 2000 lines)" if total > 2000 else "",
        )
    return f"{total} lines\n" + "\n".join(_outline(records[0])[:20]) if records else "empty"


def _array_line(name, shape, dtype):
    return f"- {name}: shape {tuple(shape)}, dtype {dtype}"


def _preview_npy(path):
    import numpy as np

    a = np.load(path, mmap_mode="r", allow_pickle=False)
    lines = [_array_line("array", a.shape, a.dtype)]
    if a.dtype.kind in "biuf" and 0 < a.size <= 50_000_000:
        flat = np.asarray(a).ravel()
        finite = flat[np.isfinite(flat)] if a.dtype.kind == "f" else flat
        nan = int(flat.size - finite.size)
        if finite.size:
            lines.append(
                f"  min {_fmt(finite.min())}, max {_fmt(finite.max())}, mean {_fmt(finite.mean())}"
                + (f", {nan} non-finite" if nan else "")
            )
        lines.append("  first values: " + ", ".join(_fmt(v) for v in flat[:6]))
    return "\n".join(lines)


def _preview_npz(path):
    import numpy as np

    lines = []
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".npy"))
        lines.append(f"{len(names)} arrays")
        for name in names[:40]:
            with z.open(name) as f:
                version = np.lib.format.read_magic(f)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(f)
                else:
                    lines.append(f"- {name[:-4]}: .npy format version {version}")
                    continue
            lines.append(_array_line(name[:-4], shape, dtype))
    return "\n".join(lines)


def _preview_hdf5(path):
    import h5py

    lines = []
    with h5py.File(path, "r") as f:

        def visit(name, obj):
            if len(lines) >= 60:
                return
            if isinstance(obj, h5py.Dataset):
                lines.append(_array_line(name, obj.shape, obj.dtype))
            else:
                lines.append(f"- {name}/ (group, {len(obj)} members)")

        f.visititems(visit)
        if f.attrs:
            lines.append("root attributes: " + ", ".join(sorted(str(k) for k in f.attrs)[:20]))
    return "\n".join(lines) or "empty HDF5 file"


def _preview_mat(path):
    if _is_mat73(path):
        return "MATLAB 7.3 (HDF5)\n" + _preview_hdf5(path)
    import scipy.io

    rows = scipy.io.whosmat(path)
    lines = [f"MATLAB 5 file, {len(rows)} variable(s)"]
    for name, shape, cls in rows[:40]:
        lines.append(f"- {name}: shape {tuple(shape)}, class {cls}")
    return "\n".join(lines)


def _pickle_globals(data):
    """Module.name of every class or function a pickle references, read from its opcodes (nothing is executed)."""
    found, strings, memo, last = [], [], {}, None
    for op, arg, _ in pickletools.genops(io.BytesIO(data)):
        name = op.name
        if name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING"):
            last = str(arg)
            strings.append(last)
        elif name == "MEMOIZE":
            memo[len(memo)] = last
        elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[arg] = last
        elif name in ("BINGET", "LONG_BINGET", "GET"):
            last = memo.get(arg)
            if isinstance(last, str):
                strings.append(last)
        elif name == "GLOBAL":
            found.append(str(arg).replace(" ", "."))
            last = None
        elif name == "STACK_GLOBAL":
            if len(strings) >= 2:
                found.append(f"{strings[-2]}.{strings[-1]}")
            last = None
        elif name != "FRAME":
            last = None
    return sorted(set(found))


def _preview_pickle(path):
    with open(path, "rb") as f:
        data = f.read(50_000_000)
    names = _pickle_globals(data)
    return "pickle (described statically, not unpickled); classes and functions it references: " + (
        ", ".join(names[:25]) if names else "none (plain containers)"
    )


def _preview_torch(path):
    lines = ["torch file (zip; torch is not installed in the sandbox)"]
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        lines.append(f"{len(infos)} members")
        for info in infos[:12]:
            lines.append(f"- {info.filename.split('/', 1)[-1]}: {info.file_size} bytes")
        pkl = [i.filename for i in infos if i.filename.endswith("data.pkl")]
        if pkl:
            names = _pickle_globals(z.read(pkl[0]))
            lines.append("references: " + ", ".join(names[:20]))
    return "\n".join(lines)


def _preview_image(path):
    with open(path, "rb") as f:
        head = f.read(64)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h, bits, color = struct.unpack(">IIBB", head[16:26])
            return f"PNG image {w} x {h}, bit depth {bits}, color type {color}"
        if head[:2] in (b"II", b"MM"):
            end = "<" if head[:2] == b"II" else ">"
            magic, offset = struct.unpack(end + "HI", head[2:8])
            if magic != 42:
                return "TIFF-like file (BigTIFF or unknown variant)"
            pages, first = 0, None
            while offset and pages < 10_000:
                f.seek(offset)
                (n,) = struct.unpack(end + "H", f.read(2))
                entries = f.read(12 * n)
                tags = {}
                for i in range(n):
                    tag, typ, _count, value = struct.unpack(end + "HHI4s", entries[12 * i : 12 * i + 12])
                    if typ == 3:
                        tags[tag] = struct.unpack(end + "H", value[:2])[0]
                    elif typ == 4:
                        tags[tag] = struct.unpack(end + "I", value)[0]
                if first is None:
                    first = tags
                pages += 1
                (offset,) = struct.unpack(end + "I", f.read(4))
            fmt = {1: "unsigned int", 2: "signed int", 3: "float"}.get(first.get(339, 1), "unknown")
            return (
                f"TIFF image, {pages} page(s); first page {first.get(256)} x {first.get(257)}, "
                f"{first.get(258)} bits per sample, {first.get(277, 1)} sample(s) per pixel, sample format {fmt}"
            )
    return "image (format not parsed)"


def _preview_archive(path):
    if not zipfile.is_zipfile(path):
        return "archive (not a zip file; not listed)"
    with zipfile.ZipFile(path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        allowed = [i for i in infos if not FORBIDDEN_RE.search(i.filename)]
        lines = [f"zip archive with {len(infos)} files, {sum(i.file_size for i in infos)} bytes uncompressed"]
        if len(allowed) < len(infos):
            lines.append(f"({len(infos) - len(allowed)} member names withheld)")
        exts = {}
        for i in allowed:
            ext = os.path.splitext(i.filename)[1].lower() or "(none)"
            exts[ext] = exts.get(ext, 0) + 1
        lines.append("member types: " + ", ".join(f"{k} x{v}" for k, v in sorted(exts.items())))
        for i in sorted(allowed, key=lambda x: x.filename)[:10]:
            lines.append(f"- {i.filename}: {i.file_size} bytes")
    return "\n".join(lines)


def _preview_text(path):
    lines = _head_lines(path, 6)
    total = _count_lines(path)
    shown = [x if len(x) <= 160 else x[:157] + "..." for x in lines]
    return f"text, {total} lines; first lines:\n" + "\n".join("  " + x for x in shown)


PREVIEWERS = {
    "table": _preview_table,
    "excel": _preview_excel,
    "json": _preview_json,
    "jsonl": _preview_jsonl,
    "npy": _preview_npy,
    "npz": _preview_npz,
    "hdf5": _preview_hdf5,
    "mat": _preview_mat,
    "pickle": _preview_pickle,
    "torch": _preview_torch,
    "image": _preview_image,
    "archive": _preview_archive,
    "gzip": _preview_text,
    "text": _preview_text,
}


def preview_file(path, data_dir, use_cache=True):
    """{"kind", "preview", "error", "hint"} of one data file, cached by path, size and mtime."""
    assert_allowed(path)
    st = os.stat(path)
    key = hashlib.sha256(
        f"{PREVIEW_VERSION}|{os.path.realpath(path)}|{st.st_size}|{st.st_mtime_ns}".encode()
    ).hexdigest()
    cache = os.path.join(config.scratch("preview_cache"), key[:2], key + ".json")
    if use_cache and os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    kind = kind_of(path)
    out = {"kind": kind, "preview": "", "error": None, "hint": load_hint(path, data_dir)}
    fn = PREVIEWERS.get(kind)
    if fn is None:
        out["preview"] = f"binary file, {st.st_size} bytes (no previewer)"
    else:
        try:
            out["preview"] = fn(path)
        except Exception as exc:  # noqa: BLE001 - a preview failure is reported, not raised
            out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            out["preview"] = f"(no preview: {out['error']})"
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = f"{cache}.{os.getpid()}.{threading.get_ident()}.tmp"  # threads preview the same file on a cold cache
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(tmp, cache)
    return out


# --- the view


def _clip(text, limit):
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 40)].rstrip() + f"\n...[{len(text) - limit + 40} characters cut]"


def _compact_manifest(manifest):
    if not isinstance(manifest, dict):
        return ""
    keep = {k: manifest[k] for k in ("domain", "t0", "analysis_unit", "missingness", "warnings") if manifest.get(k)}
    files = manifest.get("files") or []
    if files:
        keep["files"] = [{k: f.get(k) for k in ("path", "role", "bytes") if f.get(k) is not None} for f in files[:60]]
    return json.dumps(keep, ensure_ascii=False, separators=(",", ":"))


def _priority(view, rel):
    """Files the guide or the manifest name come first (in order of mention), then tables, then larger files."""
    text = view["data_guide"] + "\n" + json.dumps(view["manifest"] or {})
    pos = text.find(rel)
    if pos < 0:
        pos = text.find(os.path.basename(rel))
    kind_rank = {"table": 0, "excel": 1, "json": 2, "jsonl": 2, "npy": 3, "npz": 3, "hdf5": 3, "mat": 3}
    entry = next(e for e in view["inventory"] if e["path"] == rel)
    return (0 if pos >= 0 else 1, max(pos, 0), kind_rank.get(entry["kind"], 5), -entry["bytes"], rel)


def public_view(task_dir, max_chars=12000, use_cache=True):
    """The public view of one task, built only from its three texts and data/**. See the module docstring."""
    assert_allowed(task_dir)
    task_dir = _norm(task_dir)
    texts = {}
    for name in PUBLIC_FILES:
        path = assert_allowed(os.path.join(task_dir, name))
        texts[name] = ""
        if os.path.isfile(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                texts[name] = f.read()
    try:
        manifest = json.loads(texts["data_manifest.json"]) if texts["data_manifest.json"] else None
    except ValueError:
        manifest = None
    data_dir = os.path.join(task_dir, "data")
    files, refused = _walk_public(data_dir) if os.path.isdir(data_dir) else ([], 0)
    inventory, previews, hints, errors = [], {}, {}, {}
    for rel, path in files:
        info = preview_file(path, data_dir, use_cache=use_cache)
        rel = rel.replace(os.sep, "/")
        inventory.append({"path": rel, "bytes": os.path.getsize(path), "kind": info["kind"]})
        previews[rel] = info["preview"]
        hints[rel] = info["hint"]
        if info["error"]:
            errors[rel] = info["error"]
    view = {
        "task": os.path.basename(task_dir),
        "task_dir": task_dir,
        "data_dir": data_dir,
        "objective": texts["ResearchObjective.md"],
        "data_guide": texts["DATA_GUIDE.md"],
        "manifest": manifest,
        "inventory": inventory,
        "previews": previews,
        "hints": hints,
        "preview_errors": errors,
        "refused": refused,
    }
    view["text"], view["omitted_previews"] = render(view, max_chars)
    view["chars"] = len(view["text"])
    return view


def render(view, max_chars):
    """Assemble the prompt text within max_chars: objective, data guide, manifest, inventory, then previews in
    priority order. Unused budget of an early section goes to the previews."""
    parts = []
    used = 0

    def add(title, body, cap):
        nonlocal used
        if not body.strip():
            return
        block = f"## {title}\n{_clip(body, max(0, min(cap, max_chars - used - len(title) - 5)))}\n"
        if used + len(block) <= max_chars:
            parts.append(block)
            used += len(block) + 1

    add("Research objective", view["objective"], int(0.2 * max_chars))
    add("Data guide", view["data_guide"], int(0.3 * max_chars))
    add("Data manifest (compact)", _compact_manifest(view["manifest"]), int(0.08 * max_chars))
    inv = [f"{e['path']} | {e['bytes']} bytes | {e['kind']}" for e in view["inventory"]]
    inv_text = "\n".join(inv)
    if len(inv_text) > int(0.12 * max_chars):
        groups = {}
        for e in view["inventory"]:
            key = (os.path.dirname(e["path"]) or ".", e["kind"])
            groups.setdefault(key, []).append(e)
        inv_text = "\n".join(
            f"{d}/ : {len(es)} {k} files, {sum(x['bytes'] for x in es)} bytes, e.g. {es[0]['path']}"
            for (d, k), es in sorted(groups.items())
        )
    add(f"Files under DATA_DIR ({len(inv)} files)", inv_text, int(0.12 * max_chars))
    order = sorted(view["previews"], key=lambda rel: _priority(view, rel))
    omitted = 0
    for i, rel in enumerate(order):
        remaining = max_chars - used
        header = f"### {rel}\nload: {view['hints'][rel]}\n"
        share = max(400, remaining // max(1, len(order) - i))
        body = view["previews"][rel]
        if remaining < len(header) + 120:
            omitted = len(order) - i
            break
        block = header + _clip(body, min(len(body) + 1, share - len(header), remaining - len(header) - 2)) + "\n"
        if i == 0:
            block = "## Data previews\n" + block
        if used + len(block) > max_chars:
            omitted = len(order) - i
            break
        parts.append(block)
        used += len(block) + 1
    text = "\n".join(parts)
    if omitted:
        note = f"\n({omitted} more file previews omitted for length)"
        if len(text) + len(note) <= max_chars:
            text += note
    return text[:max_chars], omitted


if __name__ == "__main__":
    print(public_view(sys.argv[1])["text"])
