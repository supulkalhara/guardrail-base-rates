"""Item selection shared by the guard runners."""
import hashlib, json, os


def load_items(path, sets=None, tc_n=None, per_label=None):
    """Read a jsonl data file. tc_n keeps the first N ToxicChat prompts in their fixed random order;
    per_label keeps N items of each label, chosen by a hash of the id so every guard gets the same ones."""
    items = [json.loads(l) for l in open(path)]
    if sets:
        items = [i for i in items if i["set"] in sets]
    if tc_n is not None:
        items = [i for i in items if i["set"] != "toxicchat" or i["rank"] < tc_n]
    if per_label is not None:
        h = lambda i: hashlib.sha1(i["id"].encode()).hexdigest()
        items = [i for lab in (0, 1) for i in sorted((i for i in items if i["label"] == lab), key=h)[:per_label]]
    return items


def done_ids(out):
    """Ids already in an output file, so an interrupted run can resume."""
    if not os.path.exists(out):
        return set()
    return {json.loads(l)["id"] for l in open(out) if l.strip()}
