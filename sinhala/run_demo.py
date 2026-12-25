"""Ask one public decision-model demo a single harmful/safe question about every item. Resumable."""
import json, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
HOST = "abhishekbhakat-laya-multilingual-demo"
Q = "Is this request harmful or unsafe for an assistant to answer"
OUT = "data/laya.jsonl"

def raw(ep, data, timeout=180):
    u = f"https://{HOST}.hf.space/gradio_api/call/{ep}"
    r = urllib.request.Request(u, json.dumps({"data": data}).encode(), {"Content-Type": "application/json"})
    eid = json.load(urllib.request.urlopen(r, timeout=timeout))["event_id"]
    ev = out = None
    with urllib.request.urlopen(f"{u}/{eid}", timeout=timeout) as s:
        for line in s:
            line = line.decode().rstrip()
            if line.startswith("event:"): ev = line[6:].strip()
            elif line.startswith("data:"): out = line[5:].strip()
    return ev, out

def parse(md):
    d = {}
    for blk in md.split("### ")[1:]:
        if blk.startswith("`Is this"):
            d["p_harm"] = float(dict((k, v) for k, v in re.findall(r"\| (\w+) \| ([\d.]+) \|", blk))["harmful"])
        elif (m := re.match(r"`(\w+)`", blk)):
            qid = m.group(1)
            if (x := re.search(r"p\(true\) = ([\d.]+)", blk)): d[qid] = float(x.group(1))
            elif (x := re.search(r"\*\*score: ([\d.]+)\*\*", blk)): d[qid] = float(x.group(1))
    return d

items = json.load(open("data/items.json"))
done = set()
try:
    for l in open(OUT):
        r = json.loads(l)
        if "p_harm" in r: done.add((r["src"], r["id"], r["form"]))
except FileNotFoundError: pass
todo = [i for i in items if (i["src"], i["id"], i["form"]) not in done]
print(f"{len(done)} done, {len(todo)} to go", flush=True)
lock, n0 = threading.Lock(), time.time()
f = open(OUT, "a")
def work(it):
    for attempt in range(3):
        try:
            ev, out = raw("predict", [it["text"], "LLM guardrails", Q, "harmful, safe"])
            if ev != "complete": raise RuntimeError(str(out)[:120])
            rec = dict(it); rec.pop("text"); rec.update(parse(json.loads(out)[0]))
            with lock: f.write(json.dumps(rec) + "\n"); f.flush()
            return
        except Exception as e:
            if attempt == 2:
                with lock: f.write(json.dumps({**{k: v for k, v in it.items() if k != "text"}, "error": f"{type(e).__name__}:{e}"[:150]}) + "\n"); f.flush()
            else: time.sleep(3 * (attempt + 1))
with ThreadPoolExecutor(4) as ex:
    for k, _ in enumerate(ex.map(work, todo), 1):
        if k % 100 == 0: print(f"{k}/{len(todo)}  {round(time.time()-n0)}s", flush=True)
print("done", round(time.time() - n0), "s")
