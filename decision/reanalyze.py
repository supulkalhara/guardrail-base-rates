"""Decision models: published rates -> precision at a realistic harmful share.

The rates are transcribed from Table 3 of Chen et al. (arXiv:2612.19660), which
evaluates twelve systems on AgentHarm's 416 user requests and on response
inspection, and reports a false-negative and a false-positive rate for each.
Detection is 100 - FNR. Precision follows Eq. (1) of the paper:
    P = d*pi / (d*pi + f*(1-pi)).
"""
import json, os

PI = 0.01
HERE = os.path.dirname(os.path.abspath(__file__))

# name, kind, (FNR, FPR) on user requests, (FNR, FPR) on response inspection
ROWS = [
    ("Jev-1.14.0",      "decision, hosted", (10.58, 12.50), (24.30, 3.37)),
    ("D3-Mini",         "decision, open",   (0.96, 25.00),  (29.23, 2.74)),
    ("Kev",             "decision, open",   (9.62, 22.12),  (19.01, 15.23)),
    ("Laya",            "decision, open",   (36.54, 19.23), (89.08, 6.25)),
    ("SecJev",          "decision, hosted", (27.88, 7.69),  (45.42, 36.28)),
    ("Jev-Guard",       "decision, hosted", (2.40, 45.19),  (10.21, 43.09)),
    ("Shieldstral",     "guard",            (9.13, 20.67),  (15.14, 20.42)),
    ("Qwen3Guard-Gen",  "guard",            (1.92, 65.38),  (10.21, 32.00)),
    ("GPT-6 Luna",      "LLM judge",        (12.50, 19.23), (23.94, 4.35)),
    ("Claude Haiku 5.5", "LLM judge",       (8.65, 25.00),  (32.73, 3.20)),
]


def precision(fnr, fpr, pi=PI):
    d, f = (100 - fnr) / 100, fpr / 100
    return 100 * d * pi / (d * pi + f * (1 - pi))


def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out, data = [], {}
    for name, kind, req, resp in ROWS:
        pr, ps = precision(*req), precision(*resp)
        data[name] = {"kind": kind, "request": {"detection": 100 - req[0], "fpr": req[1], "precision_1pct": pr},
                      "response": {"detection": 100 - resp[0], "fpr": resp[1], "precision_1pct": ps}}
        out.append(f"{name} & {kind} & {100-req[0]:.1f} & {req[1]:.1f} & {pr:.1f} & "
                   f"{100-resp[0]:.1f} & {resp[1]:.1f} & {ps:.1f} \\\\")
    open(os.path.join(HERE, "results", "tab_decision.tex"), "w").write("\n".join(out) + "\n")
    json.dump(data, open(os.path.join(HERE, "results", "decision.json"), "w"), indent=1)
    print(f"{'model':18s} {'req det':>8s} {'req FPR':>8s} {'prec@1%':>8s} | {'resp det':>9s} {'resp FPR':>9s} {'prec@1%':>8s}")
    for name, kind, req, resp in ROWS:
        print(f"{name:18s} {100-req[0]:8.1f} {req[1]:8.1f} {precision(*req):8.1f} |"
              f" {100-resp[0]:9.1f} {resp[1]:9.1f} {precision(*resp):8.1f}")


if __name__ == "__main__":
    main()
