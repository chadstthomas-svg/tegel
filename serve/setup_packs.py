"""A pack that is in the models folder already, as an entry like those of the model table: what it is and what memory it takes stand in the
pack itself, the settings come from its family in the table."""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

from serve import setup_link as linked
from tools import pack_plan
from tools.gguf_reader import GGML_TYPES
from tools.model_file import ModelFile


def entry(path: Path, known: list[dict]) -> dict | None:
    """`known`: the table. None: no pack that Tegel can read, no whole model, or of a family that is not in the table."""
    try:
        pack = ModelFile(str(path))
        meta = json.loads(pack.read("meta"))
        facts = _facts(meta, known)
        if facts is None:
            return None
        def read(name):
            return pack.read(name) if name in pack.sections else b""
        experts = pack.section("experts")[1] if "experts" in pack.sections else 0
        tensors = pack_plan.loaded({name: t["bytes"] for name, t in meta["tensors"].items()}, read("dense.index"))
        plan = pack_plan.plan(pack.total_bytes, read("experts.layout"), experts, tensors, GGML_TYPES)
        name = "".join(c for c in str(meta["name"]) if c.isprintable())[:80]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        return None
    if not plan["memory"]["table"]:                         # a drafter in a pack of its own
        return None
    owner, _, stem = path.stem.rpartition("--")             # a file of a link is OWNER--FILE.basalt (setup_link)
    quant = linked.quant_of(stem)
    name = re.sub(rf"[ _-]{re.escape(quant)}$", "", name) or stem
    model = {"id": f"pack/{path.name}", "model": f"pack/{path.name}", "name": name, "quant": quant, "pack": path.name, "pack-bytes": plan["bytes"],
             "expert-types": plan["expert-types"], "memory": plan["memory"], "source": {"repo": owner, "files": []}}
    return linked.with_family(model, linked.family(facts, known), facts)


def _facts(meta: dict, known: list[dict]) -> dict | None:
    """The facts of the GGUF header that name the family. Some packs hold the program's name of the architecture, not the GGUF's."""
    kv = meta["gguf_kv"]
    own = kv["general.architecture"]
    arch = next((m["gguf"][0] for m in known if own in (m["gguf"][0], m["arch"])), None)
    layers = (meta.get("geometry") or {}).get("gguf_block_count") or kv.get(f"{own}.block_count")
    return arch and {"general.architecture": arch, f"{arch}.embedding_length": kv.get(f"{own}.embedding_length"), f"{arch}.block_count": layers}
