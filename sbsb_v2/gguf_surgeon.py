#!/usr/bin/env python3
"""Minimal self-contained GGUF v2/v3 tensor indexer using gguf-py."""
from gguf import GGUFReader, GGMLQuantizationType


def squeeze_dims(dims):
    return [int(d) for d in dims if int(d) > 1] or [1]


def read_gguf_index(path: str) -> dict:
    reader = GGUFReader(path, "r")
    data_offset = int(reader.data_offset)
    tensors = []
    by_name = {}
    for t in reader.tensors:
        ttype = int(t.tensor_type)
        try:
            qname = GGMLQuantizationType(ttype).name
        except ValueError:
            qname = f"UNKNOWN_{ttype}"
        abs_off = int(t.data_offset)
        rel_off = abs_off - data_offset
        entry = {
            "name": str(t.name),
            "dims": [int(d) for d in t.shape],
            "ttype": ttype,
            "qtype_name": qname,
            "offset": rel_off,
            "abs_offset": abs_off,
            "n_bytes": int(t.n_bytes),
        }
        tensors.append(entry)
        by_name[entry["name"]] = entry
    return {
        "path": str(path),
        "data_start": data_offset,
        "tensors": tensors,
        "by_name": by_name,
    }
