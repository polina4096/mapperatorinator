#!/usr/bin/env python3
"""Check whether the model knows a mapper or a beatmap.

usage: known.py ID_OR_URL...            try each id as both a mapper and a beatmap
       known.py --mapper ID...          mapper (user) ids only
       known.py --beatmap ID...         beatmap (difficulty) ids only
       known.py --tags                  list the style tags the model knows

Ids may be given as osu! URLs: osu.ppy.sh/users/123, osu.ppy.sh/beatmapsets/1#taiko/456,
osu.ppy.sh/b/456. Beatmap ids are difficulty ids, not beatmapset ids.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = "OliBomby/Mapperatorinator-v32"


def find_tokenizer(model):
    if os.path.isdir(model):
        hits = [os.path.join(model, "tokenizer.json")]
    else:
        hf = os.environ.get("HF_HOME") or os.path.join(ROOT, "..", ".hf-cache")
        if not os.path.isdir(hf):
            hf = os.path.expanduser("~/.cache/huggingface")
        pattern = os.path.join(hf, "hub", "models--" + model.replace("/", "--"), "snapshots", "*", "tokenizer.json")
        hits = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not hits or not os.path.exists(hits[0]):
        sys.exit(f"tokenizer.json for {model} not found; generate a map once so the model is downloaded")
    return hits[0]


def parse(text):
    """-> (kind or None, id). kind is taken from a URL when it says which one it is."""
    text = text.strip()
    if text.isdigit():
        return None, text
    m = re.search(r"/(?:users|u)/(\d+)", text)
    if m:
        return "mapper", m.group(1)
    m = re.search(r"#\w+/(\d+)|/(?:beatmaps|b)/(\d+)", text)
    if m:
        return "beatmap", m.group(1) or m.group(2)
    if re.search(r"/beatmapsets/\d+|/s/\d+", text):
        sys.exit(f"{text}: this is a beatmapset link; open a difficulty so the URL ends in #mode/<beatmap id>")
    sys.exit(f"{text}: not an id or a recognised osu! URL")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--mapper", action="store_true", help="treat plain numbers as mapper ids")
    ap.add_argument("--beatmap", action="store_true", help="treat plain numbers as beatmap ids")
    ap.add_argument("--tags", action="store_true", help="list known style tags")
    ap.add_argument("--model", default=REPO, help="Hugging Face repo or local checkpoint directory")
    a = ap.parse_args()

    tok = json.load(open(find_tokenizer(a.model)))
    mappers = tok["mapper_idx"]                       # user id -> class
    beatmap_mapper = tok["beatmap_mapper"]            # beatmap id -> user id
    beatmap_tags = tok["beatmap_descriptors"]         # beatmap id -> [tag index]
    tag_name = {v: k for k, v in tok["descriptor_idx"].items()}
    maps_by = Counter(str(v) for v in beatmap_mapper.values())

    if a.tags:
        print("\n".join(sorted(tok["descriptor_idx"])))
    if not a.ids and not a.tags:
        ap.error("give at least one id")

    def mapper_line(uid):
        n = maps_by.get(uid, 0)
        if uid in mappers:
            return True, f"mapper {uid}: known, {n} beatmaps in the training index  ->  mapper_id={uid}"
        if n:
            return False, f"mapper {uid}: not a style the model learned ({n} beatmaps indexed, too few for its own class)"
        return False, f"mapper {uid}: unknown"

    def beatmap_line(bid):
        if bid not in beatmap_mapper and bid not in beatmap_tags:
            return False, f"beatmap {bid}: unknown"
        out = [f"beatmap {bid}: known"]
        over = []
        uid = beatmap_mapper.get(bid)
        if uid is not None:
            uid = str(uid)
            ok, _ = mapper_line(uid)
            out.append(f"  mapper {uid}" + (f" (known, {maps_by[uid]} beatmaps)" if ok else " (no class of its own)"))
            if ok:
                over.append(f"mapper_id={uid}")
        tags = [tag_name[i] for i in beatmap_tags.get(bid, []) if i in tag_name]
        out.append("  tags: " + (", ".join(tags) if tags else "none recorded"))
        if tags:
            over.append('descriptors="[' + ",".join(f"'{t}'" for t in tags) + ']"')
        if over:
            out.append("  ->  " + " ".join(over))
        return True, "\n".join(out)

    missing = 0
    for raw in a.ids:
        kind, ident = parse(raw)
        if kind is None:
            kind = "mapper" if a.mapper and not a.beatmap else "beatmap" if a.beatmap and not a.mapper else None
        results = [f(ident) for k, f in (("mapper", mapper_line), ("beatmap", beatmap_line)) if kind in (None, k)]
        hits = [text for ok, text in results if ok]
        if hits:
            print("\n".join(hits))
        else:
            missing += 1
            print("\n".join(text for _, text in results))
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
