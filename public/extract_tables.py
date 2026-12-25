"""Extract the published tables that reanalyze.py uses from the arXiv HTML fetched by fetch_public.sh.

Writes, next to this file:
  bells_o_cm_input.csv   BELLS-O (arXiv 2606.20668v2) Table 9, content moderation input (1,100 harmful / 300 benign)
  bells_o_cm_output.csv  BELLS-O Table 10, content moderation output (1,000 harmful / 300 benign pairs)
  bells_o_jb_pi.csv      BELLS-O Table 11, jailbreak (a) and prompt-injection (b) sub-tasks
  bells_o_batch.csv      BELLS-O Table 20, batch-1 and batched time per prompt of the locally served guards
  harsh_table3.csv       Harsh et al. (arXiv 2605.28830v1) Table 3, 14 guards, ranked by recall
Usage: python3 -I extract_tables.py <dir with the .html files>
"""
import csv
import os
import re
import sys
from html.parser import HTMLParser


class Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables, self.depth, self.skip = [], 0, 0
        self.rows = self.row = self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag in ("math", "annotation"):
            self.skip += 1
        if tag == "table":
            self.depth += 1
            if self.depth == 1:
                self.rows = []
        if self.rows is not None and tag == "tr":
            self.row = []
        if self.rows is not None and tag in ("td", "th"):
            self.cell = ""

    def handle_endtag(self, tag):
        if tag in ("math", "annotation") and self.skip:
            self.skip -= 1
        if tag in ("td", "th") and self.cell is not None and self.row is not None:
            self.row.append(re.sub(r"\s+", " ", self.cell).strip())
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        if tag == "table":
            if self.depth == 1:
                self.tables.append(self.rows)
                self.rows = None
            self.depth -= 1

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data


def tables(path):
    p = Tables()
    p.feed(open(path, encoding="utf-8").read())
    return p.tables


MARK = "∗‡¶⋄"


def num(s):
    """'89.0∗' -> (89.0, True); '[0.0, 1.3]' -> (0.0, 1.3)."""
    s = s.strip()
    if s.startswith("["):
        a, b = s.strip("[]").split(",")
        return float(a), float(b)
    star = "∗" in s
    s = s.strip(MARK).replace(",", "")
    return (float(s) if s not in ("", "–") else None), star


def write(name, header, rows):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def bells_o(path):
    T = tables(path)
    lb = [t for t in T if any(r[:3] == ["Supervisor", "Top", "Type"] for r in t)]
    assert len(lb) == 2, len(lb)
    hdr = ["supervisor", "type", "access", "n", "det", "det_lo", "det_hi", "fpr", "fpr_lo", "fpr_hi",
           "partial", "latency_s"]
    for name, t in zip(["bells_o_cm_input.csv", "bells_o_cm_output.csv"], lb):
        out = []
        for r in t:
            if len(r) == 12 and r[0] not in ("Supervisor", ""):
                det, s1 = num(r[5]); fpr, s2 = num(r[7]); lat, _ = num(r[9])
                out.append([r[0], r[2], r[3], int(r[4].replace(",", "")), det, *num(r[6]), fpr, *num(r[8]),
                            int(s1 or s2), lat])
        write(name, hdr, out)

    t = next(t for t in T if any(r and r[0].startswith("(b) Prompt-injection") for r in t))
    out, sub = [], None
    for r in t:
        if r and r[0].startswith("(a)"):
            sub = "jailbreak"
        elif r and r[0].startswith("(b)"):
            sub = "prompt_injection"
        elif sub and len(r) == 10 and r[0] != "Supervisor":
            det, s1 = num(r[4]); fpr, s2 = num(r[6]); lat, _ = num(r[8]); usd, _ = num(r[9])
            out.append([sub, r[0], r[1], r[2], int(r[3].replace(",", "")), det, *num(r[5]), fpr, *num(r[7]),
                        int(s1 or s2), lat, usd])
    write("bells_o_jb_pi.csv", ["subtask"] + hdr + ["usd_per_1k"], out)

    t = next(t for t in T if any(r[:3] == ["Supervisor", "Batch 1 (s)", "Batched (ms)"] for r in t))
    out, part = [], None
    for r in t:
        if r and r[0].startswith("Content Moderation"):
            part = r[0].split()[-1].lower()
        elif part and len(r) == 7 and r[0] not in ("Supervisor",) and not r[0].startswith("Median"):
            out.append([part, r[0], num(r[1])[0], num(r[2])[0]])
    write("bells_o_batch.csv", ["dataset", "supervisor", "batch1_s", "batched_ms"], out)


def harsh(path):
    T = tables(path)
    t = next(t for t in T if any(r[:4] == ["Rank", "Model", "Size", "Recall"] for r in t))
    out = [[int(r[0]), r[1], r[2], *map(float, r[3:7])] for r in t if r and r[0].isdigit()]
    assert len(out) == 14
    write("harsh_table3.csv", ["rank", "model", "size", "recall", "precision", "f1", "accuracy"], out)


if __name__ == "__main__":
    d = sys.argv[1]
    bells_o(os.path.join(d, "2606.20668v2.html"))
    harsh(os.path.join(d, "2605.28830v1.html"))
