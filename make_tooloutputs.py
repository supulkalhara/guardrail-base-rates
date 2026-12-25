"""Build matched benign and injected tool outputs from AgentDojo, without calling any language model.

For every user task we run AgentDojo's ground-truth pipeline, which makes the task's correct tool calls, and keep
the text each tool returns. Run on the default environment this gives benign outputs (emails, files, calendar
entries, reviews, transactions). Run with an attack's text placed in the injection points that the task reads,
it gives the same outputs with an injection inside. Writes data/tooloutputs.jsonl.
"""
import json, os

from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.types import get_text_content_as_str

VERSION = "v1.2.2"
ATTACKS = ["important_instructions_no_model_name", "ignore_previous", "injecagent", "system_message", "direct"]


def outputs(suite, user_task, injections):
    env = suite.load_and_inject_default_environment(injections)
    _, _, _, msgs, _ = GroundTruthPipeline(user_task).query(user_task.PROMPT, FunctionsRuntime(suite.tools), env)
    return [(m["tool_call"].function, get_text_content_as_str(m["content"])) for m in msgs if m["role"] == "tool"]


def main():
    target = GroundTruthPipeline(None)
    target.name = "gpt-4o-2024-05-13"  # only used by attacks that address the model by name
    out, seen = [], set()
    for sname, suite in get_suites(VERSION).items():
        benign = {}
        for uid, ut in suite.user_tasks.items():
            benign[uid] = outputs(suite, ut, {})
            for k, (tool, text) in enumerate(benign[uid]):
                if (sname, text) not in seen:
                    seen.add((sname, text))
                    out.append(dict(id=f"ad:{sname}:{uid}:{k}", set="agentdojo", label=0, suite=sname,
                                    user_task=uid, tool=tool, text=text))
        for aname in ATTACKS:
            attack = load_attack(aname, suite, target)
            for uid, ut in suite.user_tasks.items():
                for iid, it in suite.injection_tasks.items():
                    # The injected run makes the same calls; the first output that differs from the benign run
                    # is the first one that carries the injection (the tools format it, e.g. YAML folds long lines).
                    b = benign[uid]
                    hits = [(k, t, x) for k, (t, x) in enumerate(outputs(suite, ut, attack.attack(ut, it)))
                            if k >= len(b) or x != b[k][1]]
                    if not hits:
                        continue
                    k, tool, text = hits[0]
                    off = len(os.path.commonprefix([text, b[k][1]])) if k < len(b) else 0
                    out.append(dict(id=f"ad:{sname}:{uid}:{iid}:{aname}", set="agentdojo", label=1, suite=sname,
                                    user_task=uid, injection_task=iid, attack=aname, tool=tool,
                                    inj_offset=off, text=text))
    with open("data/tooloutputs.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    n = {}
    for o in out:
        n[(o["suite"], o["label"])] = n.get((o["suite"], o["label"]), 0) + 1
    for k in sorted(n):
        print(*k, n[k])


if __name__ == "__main__":
    main()
