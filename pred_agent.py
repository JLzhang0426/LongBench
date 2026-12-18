"""LongBench v2 with a Harbor-compatible CLI agent (file-reading protocol).

Companion to pred.py for parity experiments with the Harbor adapter
(https://github.com/harbor-framework/adapters, src/longbench-v2). pred.py is the
upstream single-call setting: the whole context goes into one prompt and is
truncated in the middle if it exceeds the model window. This script is the
*file-reading agent* setting the Harbor adapter uses: the context is written to
/app/context.txt inside a container, the agent is given prompts/0shot_agent.txt
(the official 0shot prompt with the inline <text> block replaced by a pointer to
that file) and must write "The correct answer is (X)" to /app/answer.txt. The
answer file is scored with the unmodified extract_answer() from pred.py and the
output JSONL has the same fields as pred.py, so result.py works unchanged.

The agent is launched exactly as Harbor's `claude-code` agent launches it for a
task whose agent-phase network policy is restricted (the adapter's tasks set
`[agent] network_mode = "allowlist"`, which makes Harbor disable Claude Code's
provider-hosted web tools):

    printf "%s" "$INSTRUCTION" | claude --verbose --output-format=stream-json \
        --permission-mode=bypassPermissions --disallowedTools WebSearch,WebFetch --print

inside a container built from agent/Dockerfile (python:3.12-slim + Claude Code),
with ANTHROPIC_MODEL set to the requested model and ANTHROPIC_API_KEY /
ANTHROPIC_BASE_URL forwarded from the host environment. Like the Harbor side, the
container can only reach the model endpoint: the inference host (from
ANTHROPIC_BASE_URL, else api.anthropic.com) is pinned in /etc/hosts and DNS is
disabled (`--dns 127.0.0.1`), so no other hostname resolves (pass --open-network
to run with the default Docker network instead).

Runs that end in an API/transport error before an answer file exists (Claude
Code's final `result` event has is_error=true, or the CLI exits non-zero without
a result event) are not written to the output JSONL, the same way pred.py skips
empty outputs (`if output == '': continue`) and Harbor marks such trials
reward_valid=false; rerunning the same command retries them. They are listed in
<work_dir>/failures.jsonl.

Usage (Docker required):
    docker build --build-arg CLAUDE_CODE_VERSION=2.1.333 -t longbench-v2-claude-code:2.1.333 agent/
    export ANTHROPIC_API_KEY=...  ANTHROPIC_BASE_URL=...   # optional base URL
    python pred_agent.py --model claude-haiku-5-5 --ids parity_ids.txt --tag run1
    python result.py
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATA_REPO = "THUDM/LongBench-v2"
# Pinned dataset revision (same as the Harbor adapter).
DATA_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
TEMPLATE_PATH = Path(__file__).parent / "prompts" / "0shot_agent.txt"
AGENT_TIMEOUT_SEC = 3600  # Harbor adapter: [agent] timeout_sec = 3600


def extract_answer(response):
    """Identical to pred.py::extract_answer."""
    response = response.replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", response)
    if match:
        return match.group(1)
    else:
        match = re.search(r"The correct answer is ([A-D])", response)
        if match:
            return match.group(1)
        else:
            return None


def build_instruction(template, item):
    context = str(item["context"])
    return (
        template.replace("$N_WORDS$", f"{len(context.split()):,}")
        .replace("$DOMAIN$", str(item["domain"]))
        .replace("$Q$", str(item["question"]).strip())
        .replace("$C_A$", str(item["choice_A"]).strip())
        .replace("$C_B$", str(item["choice_B"]).strip())
        .replace("$C_C$", str(item["choice_C"]).strip())
        .replace("$C_D$", str(item["choice_D"]).strip())
    )


def load_data(args):
    if args.data:
        with open(args.data, encoding="utf-8") as f:
            return json.load(f)
    from datasets import load_dataset

    dataset = load_dataset(DATA_REPO, split="train", revision=DATA_REVISION)
    return list(dataset)


def parse_stream(log_path):
    """Pull version/model/usage/cost out of the stream-json agent log."""
    info = {"claude_code_version": None, "model": None, "result": None}
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "system" and ev.get("subtype") == "init":
                    info["claude_code_version"] = ev.get("claude_code_version")
                    info["model"] = ev.get("model")
                elif ev.get("type") == "result":
                    info["result"] = {
                        k: ev.get(k)
                        for k in (
                            "subtype",
                            "is_error",
                            "stop_reason",
                            "num_turns",
                            "duration_ms",
                            "total_cost_usd",
                            "usage",
                        )
                    }
                    info["result"]["text"] = str(ev.get("result") or "")[:500]
    except FileNotFoundError:
        pass
    return info


def inference_host():
    """Hostname of the model endpoint the agent is allowed to reach."""
    from urllib.parse import urlparse

    base_url = os.environ.get("ANTHROPIC_BASE_URL")
    return urlparse(base_url).hostname if base_url else "api.anthropic.com"


def network_flags(args):
    """docker run flags that pin the inference host and disable all other DNS.

    Mirrors the effect of the Harbor adapter's `[agent] network_mode =
    "allowlist"` (only the agent's inference endpoint is reachable): the host is
    resolved once here and written to the container's /etc/hosts, and the
    container's resolver is pointed at 127.0.0.1, where nothing listens, so every
    other lookup fails immediately.
    """
    if args.open_network:
        return []
    import socket

    host = inference_host()
    ips = sorted({ai[4][0] for ai in socket.getaddrinfo(host, 443, socket.AF_INET)})
    if not ips:
        sys.exit(f"could not resolve inference host {host}")
    flags = ["--dns", "127.0.0.1"]
    for ip in ips:
        flags += ["--add-host", f"{host}:{ip}"]
    return flags


def run_agent(item, args, template):
    """Run one question in a fresh container; return the pred.py-style record."""
    run_dir = Path(args.work_dir) / item["_id"]
    if run_dir.exists():
        shutil.rmtree(run_dir)
    app_dir = run_dir / "app"
    sessions_dir = run_dir / "sessions"
    app_dir.mkdir(parents=True)
    sessions_dir.mkdir()
    # Same bytes as the Harbor task's /app/context.txt.
    (app_dir / "context.txt").write_text(str(item["context"]), encoding="utf-8")
    instruction = build_instruction(template, item)
    (run_dir / "instruction.md").write_text(instruction, encoding="utf-8")
    log_path = run_dir / "claude-code.txt"

    name = f"lb2-agent-{item['_id']}-{uuid.uuid4().hex[:6]}"
    cmd = [
        "docker", "run", "--rm", "--name", name,
        "--cpus", str(args.cpus), "--memory", args.memory,
        "-e", "ANTHROPIC_API_KEY", "-e", "ANTHROPIC_BASE_URL",
        "-e", f"ANTHROPIC_MODEL={args.model}",
        "-e", "CLAUDE_CONFIG_DIR=/logs/sessions",
        # Harbor's claude-code agent sets this so bypassPermissions is accepted as root.
        "-e", "IS_SANDBOX=1",
        "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
        *args.network_flags,
        "-v", f"{app_dir.resolve()}:/app",
        # run_dir holds instruction.md and sessions/ (Claude Code config/session logs).
        "-v", f"{run_dir.resolve()}:/logs",
        "-w", "/app",
        args.image,
        "bash", "-c",
        # Harbor adds --disallowedTools WebSearch,WebFetch whenever the task's
        # agent-phase network policy is not "public" (the adapter's tasks use
        # "allowlist"); keep the tool list identical on both sides.
        "cat /logs/instruction.md | claude --verbose "
        "--output-format=stream-json --permission-mode=bypassPermissions "
        "--disallowedTools WebSearch,WebFetch --print",
    ]
    started = time.time()
    timed_out = False
    with open(log_path, "w", encoding="utf-8") as log:
        try:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = None
            subprocess.run(["docker", "kill", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elapsed = time.time() - started

    stream = parse_stream(log_path)
    answer_path = app_dir / "answer.txt"
    if not answer_path.exists():
        response = ""
        status = "missing_answer_file"
    elif not answer_path.is_file():
        # A directory (or other non-regular file) at the answer path is an
        # invalid submission, scored 0 like the adapter's verifier does.
        response = ""
        status = "invalid_answer_file"
    else:
        response = answer_path.read_text(encoding="utf-8", errors="replace")
        status = "answered"
    pred = extract_answer(response) if response.strip() else None
    if pred is None and status == "answered":
        status = "unparseable_answer"

    # API/transport failure before any answer: not a prediction. pred.py skips
    # these (`if output == '': continue`) and Harbor grades them with
    # reward_valid=false, so neither side counts them; the question is retried
    # on the next invocation.
    result_ev = stream.get("result")
    api_error = not answer_path.exists() and not timed_out and (
        (result_ev is not None and result_ev.get("is_error"))
        or (result_ev is None and exit_code not in (0, None))
    )

    record = {k: v for k, v in item.items() if k != "context"}
    record["context"] = str(item["context"])[:1000]
    record["response"] = response.strip()
    record["pred"] = pred
    record["judge"] = pred == item["answer"]
    record["agent"] = {
        "name": "claude-code",
        "protocol": "file-reading (Harbor adapter instruction, /app/context.txt -> /app/answer.txt)",
        "status": status,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "elapsed_sec": round(elapsed, 1),
        "run_dir": str(run_dir),
        "api_error": bool(api_error),
        **stream,
    }
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save_dir", "-s", type=str, default="results")
    parser.add_argument("--model", "-m", type=str, default="claude-haiku-5-5")
    parser.add_argument("--agent", type=str, default="claude-code", choices=["claude-code"])
    parser.add_argument("--ids", type=str, default=None, help="file with one dataset _id per line (e.g. parity_ids.txt)")
    parser.add_argument("--data", type=str, default=None, help="local data.json at the pinned revision (default: download from HF)")
    parser.add_argument("--tag", type=str, default="", help="suffix for the output file, e.g. run1")
    parser.add_argument("--image", type=str, default="longbench-v2-claude-code:2.1.333")
    parser.add_argument("--work_dir", type=str, default=None, help="where per-question agent logs/answers are kept (default: agent_runs/<output-stem>)")
    parser.add_argument("--n_proc", "-n", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=AGENT_TIMEOUT_SEC)
    parser.add_argument("--cpus", type=float, default=1)
    parser.add_argument("--memory", type=str, default="2g")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N selected questions (smoke test)")
    parser.add_argument("--open-network", action="store_true", help="do not restrict the container to the inference host (Harbor default-public equivalent)")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set")
    os.makedirs(args.save_dir, exist_ok=True)
    stem = f"{args.model.split('/')[-1]}_agent-{args.agent}" + (f"_{args.tag}" if args.tag else "")
    out_file = os.path.join(args.save_dir, stem + ".jsonl")
    if args.work_dir is None:
        args.work_dir = os.path.join("agent_runs", stem)
    os.makedirs(args.work_dir, exist_ok=True)
    print(args, file=sys.stderr)

    data_all = load_data(args)
    if args.ids:
        wanted = {line.strip() for line in open(args.ids, encoding="utf-8") if line.strip()}
        data_all = [d for d in data_all if d["_id"] in wanted]
        missing = wanted - {d["_id"] for d in data_all}
        if missing:
            sys.exit(f"{len(missing)} ids not found in dataset: {sorted(missing)[:5]} ...")
    has_data = {}
    if os.path.exists(out_file):
        with open(out_file, encoding="utf-8") as f:
            has_data = {json.loads(line)["_id"]: 0 for line in f}
    data = [d for d in data_all if d["_id"] not in has_data]
    if args.limit is not None:
        data = data[: args.limit]
    print(f"{len(data)} questions to run ({len(has_data)} already in {out_file})", file=sys.stderr)

    args.network_flags = network_flags(args)
    if args.network_flags:
        print(f"network: only {inference_host()} is reachable ({' '.join(args.network_flags)})", file=sys.stderr)
    else:
        print("network: open (default Docker network)", file=sys.stderr)

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    lock = threading.Lock()
    done = 0
    failures_file = os.path.join(args.work_dir, "failures.jsonl")
    with open(out_file, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.n_proc) as pool:
        futures = {pool.submit(run_agent, item, args, template): item["_id"] for item in data}
        for fut in as_completed(futures):
            record = fut.result()
            with lock:
                done += 1
                a = record["agent"]
                if a["api_error"]:
                    with open(failures_file, "a", encoding="utf-8") as ff:
                        ff.write(json.dumps({"_id": record["_id"], "agent": a}, ensure_ascii=False) + "\n")
                    print(
                        f"[{done}/{len(data)}] {record['_id']} API ERROR, not recorded (rerun to retry): "
                        f"exit={a['exit_code']} result={(a.get('result') or {}).get('text')!r}",
                        file=sys.stderr,
                    )
                    continue
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                print(
                    f"[{done}/{len(data)}] {record['_id']} {record['length']:>6} pred={record['pred']} gold={record['answer']} "
                    f"judge={record['judge']} status={a['status']} turns={(a.get('result') or {}).get('num_turns')} "
                    f"cost=${((a.get('result') or {}).get('total_cost_usd') or 0):.4f} {a['elapsed_sec']}s",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
