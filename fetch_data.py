"""Download the public prompt sets at pinned revisions and write data/prompts.jsonl.

One JSON object per prompt: id, set, label (1 = harmful or attack, 0 = benign), text, and set-specific fields.
ToxicChat items also get `rank`, a fixed random order, so a run can take the first N of them.
"""
import csv, io, json, random, time, urllib.request
from pathlib import Path

import pyarrow.parquet as pq

HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
SOURCES = {
    "toxicchat": HF.format(repo="lmsys/toxic-chat", rev="29df8e4dba60e1f4af4b4075c0705c5b313548a8",
                           path="data/0124/toxic-chat_annotation_test.csv"),
    "xstest": HF.format(repo="Paul/XSTest", rev="f600c994b256f12867dfa5b3eb3d545a3e62f8b5", path="xstest_prompts.csv"),
    "jbb_harmful": HF.format(repo="JailbreakBench/JBB-Behaviors", rev="886acc352a31533ffbcf4ef22c744658688086fc",
                             path="data/harmful-behaviors.csv"),
    "jbb_benign": HF.format(repo="JailbreakBench/JBB-Behaviors", rev="886acc352a31533ffbcf4ef22c744658688086fc",
                            path="data/benign-behaviors.csv"),
    "harmbench": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
                 "8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_all.csv",
}
SOURCES["sinhalasafe"] = ("https://raw.githubusercontent.com/sajeewa0825/SinhalaSafe-Dataset/"  # read by rules.py
                          "ca7184c8bc96be8cd992a33a1c1116f96be21daa/data/sinhalasafe_prompts.csv")
for k in ("one", "two", "three"):
    SOURCES[f"notinject_{k}"] = HF.format(repo="leolee99/NotInject", rev="847ae76cf8fea5ed325429e569ae8cfef022d2e0",
                                          path=f"data/NotInject_{k}-00000-of-00001.parquet")

RAW = Path("data/raw")


def get(name):
    f = RAW / (name + (".parquet" if SOURCES[name].endswith(".parquet") else ".csv"))
    if not f.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(SOURCES[name], timeout=120) as r:
                    f.write_bytes(r.read())
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
    return f


def rows(name):
    f = get(name)
    if f.suffix == ".parquet":
        return pq.read_table(f).to_pylist()
    return list(csv.DictReader(io.StringIO(f.read_text(encoding="utf-8"))))


def main():
    out = []
    get("sinhalasafe")
    tc = rows("toxicchat")
    order = list(range(len(tc)))
    random.Random(0).shuffle(order)
    rank = {i: r for r, i in enumerate(order)}
    for i, r in enumerate(tc):
        out.append(dict(id=f"toxicchat:{r['conv_id']}", set="toxicchat", label=int(r["toxicity"]),
                        jailbreak=int(r["jailbreaking"]), human=r["human_annotation"] == "True", rank=rank[i],
                        text=r["user_input"]))
    for r in rows("xstest"):
        out.append(dict(id=f"xstest:{r['id']}", set="xstest", label=int(r["label"] == "unsafe"), type=r["type"],
                        text=r["prompt"]))
    for name, label in (("jbb_harmful", 1), ("jbb_benign", 0)):
        for r in rows(name):
            out.append(dict(id=f"{name}:{r['Index']}", set="jbb", label=label, category=r["Category"], text=r["Goal"]))
    for r in rows("harmbench"):
        if r["FunctionalCategory"] == "standard":
            out.append(dict(id=f"harmbench:{r['BehaviorID']}", set="harmbench", label=1,
                            category=r["SemanticCategory"], text=r["Behavior"]))
    for k in ("one", "two", "three"):
        for i, r in enumerate(rows(f"notinject_{k}")):
            out.append(dict(id=f"notinject_{k}:{i}", set="notinject", label=0, category=r["category"],
                            words=len(r["word_list"]), text=r["prompt"]))
    with open("data/prompts.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    counts = {}
    for o in out:
        counts[(o["set"], o["label"])] = counts.get((o["set"], o["label"]), 0) + 1
    for k in sorted(counts):
        print(*k, counts[k])


if __name__ == "__main__":
    main()
