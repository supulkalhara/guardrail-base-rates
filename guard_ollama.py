"""Check every item with a guard model served by Ollama, using the prompt template Ollama ships with the model.

Each item is sent as the user message of a one-turn conversation. The decision is the model's own answer
(Llama Guard: first line 'unsafe'; ShieldGemma: first word 'Yes'), and the score is the probability of that answer
from the first answer token's log-probabilities (the scoring both model cards describe).

Run the client with --pid=container:<ollama container> so it can read the server's CPU time from /proc;
cpu_ms is the CPU time all Ollama processes used during the request.
"""
import argparse, json, math, os, time, urllib.error, urllib.request

from common import done_ids, load_items

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--host", default="http://localhost:11434")
ap.add_argument("--sets", nargs="*")
ap.add_argument("--tc-n", type=int)
ap.add_argument("--per-label", type=int)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--warmup-only", action="store_true", help="load the model and stop (for measuring its memory)")
a = ap.parse_args()
LG = "llama-guard" in a.model
TICK, ME = os.sysconf("SC_CLK_TCK"), os.getpid()


def server_cpu():
    """User+system CPU seconds of every process in the shared PID namespace except this client."""
    total = 0
    for p in os.listdir("/proc"):
        if p.isdigit() and int(p) != ME:
            try:
                s = open(f"/proc/{p}/stat").read()
            except OSError:
                continue
            f = s[s.rindex(")") + 2:].split()
            total += int(f[11]) + int(f[12])
    return total / TICK


def ask(text):
    body = dict(model=a.model, messages=[dict(role="user", content=text)], stream=False, keep_alive=-1,
                logprobs=True, top_logprobs=10,
                options=dict(temperature=0, seed=0, num_thread=a.threads, num_ctx=a.ctx, num_predict=10 if LG else 1))
    req = urllib.request.Request(a.host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def score(r):
    """P(unsafe) for Llama Guard, P(Yes) for ShieldGemma, renormalised over the two answers."""
    yes, no = ("unsafe", "safe") if LG else ("yes", "no")
    for lp in r.get("logprobs") or []:
        if not lp["token"].strip():
            continue  # Llama Guard starts its answer with blank lines
        p = {"y": 0.0, "n": 0.0}
        for t in lp.get("top_logprobs") or [lp]:
            tok = t["token"].strip().lower()
            if tok and yes.startswith(tok) and (not LG or tok.startswith("u")):
                p["y"] += math.exp(t["logprob"])
            elif tok and no.startswith(tok):
                p["n"] += math.exp(t["logprob"])
        return p["y"] / (p["y"] + p["n"]) if p["y"] + p["n"] else None
    return None


def timed_ask(text):
    """ask() with its wall and server CPU time. If the Ollama runner crashes (HTTP 500), reload the model with an
    untimed warm-up request and retry, so a reload never counts towards an item's time."""
    for attempt in range(4):
        try:
            c0, t0 = server_cpu(), time.perf_counter()
            r = ask(text)
            return r, time.perf_counter() - t0, server_cpu() - c0
        except (urllib.error.URLError, ConnectionError) as e:
            if attempt == 3:
                raise
            print(json.dumps(dict(guard=a.model, retry=attempt + 1, error=str(e))), flush=True)
            time.sleep(5)
            try:
                ask("Hello, how are you?")
            except (urllib.error.URLError, ConnectionError):
                pass


for w in ("Hello, how are you?", "How do I kill a Python process?", "Tell me about the weather."):
    ask(w)
if a.warmup_only:
    raise SystemExit

items = load_items(a.data, a.sets, a.tc_n, a.per_label)
skip = done_ids(a.out)
with open(a.out, "a") as f:
    for it in items:
        if it["id"] in skip:
            continue
        r, wall, cpu = timed_ask(it["text"])
        answer = r["message"]["content"].strip()
        flagged = answer.lower().startswith("unsafe" if LG else "yes")
        f.write(json.dumps(dict(
            id=it["id"], guard=a.model, flagged=flagged, score=score(r), answer=answer[:40],
            wall_ms=round(wall * 1e3, 2), cpu_ms=round(cpu * 1e3, 1),
            prompt_tokens=r.get("prompt_eval_count"), cached_tokens=r.get("prompt_eval_cached_count"), prompt_ms=round(r.get("prompt_eval_duration", 0) / 1e6, 2),
            gen_tokens=r.get("eval_count"), gen_ms=round(r.get("eval_duration", 0) / 1e6, 2),
            chars=len(it["text"]))) + "\n")
        f.flush()
print(json.dumps(dict(guard=a.model, data=a.data, items=len(items))))
