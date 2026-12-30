"""Local BEQAS circuit studio. Start from the repository root."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import yaml

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent / "web"
address = "127.0.0.1:8765"
busy = threading.Lock()


def task_title(task):
    names = {"maxcut": "最大割", "cover": "最小顶点覆盖", "mis": "最大独立集",
             "binary": "对角 Ising", "state": "目标态", "distribution": "目标分布",
             "hamiltonian": "Hamiltonian"}
    kind = task.get("decoder", {}).get("type") or task.get("objective", {}).get("type")
    return f"{names.get(kind, '量子任务')} · {task.get('n_qubits')} 比特"


def history():
    """Summary rows for the workbench history; demo tasks come first."""
    rows = []
    folders = [(p.parent, True) for p in sorted((ROOT / "examples").glob("*/design.json"))]
    folders += [(p.parent, False) for p in sorted((ROOT / "results/tasks").glob("*/design.json"), reverse=True)]
    for folder, demo in folders:
        try:
            d = json.loads((folder / "design.json").read_bytes())
        except (OSError, ValueError):
            continue
        c = d.get("config", {})
        t = c.get("task", {})
        kind = t.get("decoder", {}).get("type") or t.get("objective", {}).get("type")
        rows.append(dict(id="demo-" + folder.name if demo else folder.name,
                         title=task_title(t), kind=kind, n=t.get("n_qubits"),
                         engine=d.get("engine", "旧版搜索"), spent=d.get("spent"),
                         budget=c.get("budget"), confirmed=d.get("confirmed"),
                         seconds=d.get("seconds"), demo=demo,
                         initial=c.get("initial")))
    return rows


def runs():
    paths = sorted((ROOT / "results").glob("studio_*/metrics.json"), reverse=True)
    paths += sorted((ROOT / "results/formal").glob("*/metrics.json"))
    return {p.parent.name: p.parent for p in paths if json.loads(p.read_bytes())["offline_status"] == "complete"}


def result(folder):
    data = {key: json.loads((folder / (key + ".json")).read_bytes())
            for key in ("metrics", "config", "best_circuit")}
    data["qasm"] = (folder / "best_circuit.qasm").read_text()
    data["trace"], data["signals"] = [], []
    for line in (folder / "events.jsonl").read_bytes().splitlines():
        e = json.loads(line)
        if e["type"] == "selection_decision":
            data["trace"].append([e["spent"], e["incumbent_energy"], e["incumbent_genome"]["gates"]])
        if e["type"] == "spsa_signal":
            data["signals"].append([e["difference"], e["se"]])
    return data


def design(values):
    def number(k, low, high, cast=int):
        x = cast(values[k])
        if not low <= x <= high:
            raise ValueError(k)
        return x

    n = number("n", 2, 8)
    seed = number("seed", 0, 999999)
    kind = values.get("target", "ising")
    topology = values.get("topology", "line")
    if topology not in ("line", "ring", "all", "none"):
        raise ValueError()
    edges = [(a, b) for a in range(n) for b in range(n) if a != b and
             (topology == "all" or (topology != "none" and abs(a - b) == 1)
              or (topology == "ring" and abs(a - b) == n - 1))]
    method = values["method"]
    if method not in ("B1", "B2", "M1", "M2", "A1"):
        raise ValueError("method")
    cfg = yaml.safe_load((ROOT / "configs/ising4.yaml").read_text())
    task = cfg["task"] = dict(type=kind, n_qubits=n)
    if kind == "ising":
        task["field"] = number("field", 0, 5, float)
    elif kind == "pauli":
        task["pauli"] = str(values["pauli"])
    from beqas.quantum.hamiltonian import from_task, group_qwc
    groups = len(group_qwc(from_task(task)))
    cx = number("cx", 0, 16) if edges else 0
    if kind == "ghz" and cx < n - 1:
        raise ValueError("GHZ 至少需要 n−1 个 CNOT")
    cfg["search"]["space"] = dict(topology=topology, edges=edges if cx else [],
                                  rz=values.get("rotation") != "ry")
    cfg["search"].update(method=method, budget=number("budget", 1000, 50000),
                         max_depth=number("depth", 1, 16), max_cnot=cx,
                         spsa_steps=number("steps", 1, 3), max_iterations=5000)
    if groups * 32 * (9 + 2 * cfg["search"]["spsa_steps"]) > cfg["search"]["budget"] * 0.9:
        raise ValueError("预算不足以初始化并完成一轮搜索，请增加 shots")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "design.yaml"
        path.write_text(json.dumps(cfg))
        name = datetime.now().strftime("studio_%Y%m%d_%H%M%S") + f"_n{n}_{method}_{seed}"
        subprocess.run([sys.executable, "-m", "experiments.run", "--config", str(path),
                        "--seed", str(seed), "--output", str(ROOT / "results" / name)], check=True)
        return name


class Handler(BaseHTTPRequestHandler):
    wbufsize = 131072

    def finish(self):
        # Give local clients time to consume the length-delimited response
        # before closing, including when rejecting a POST with an unread body.
        try:
            self.wfile.flush()
            self.connection.settimeout(3)
            self.rfile.read(65537)
        except OSError:
            pass
        finally:
            super().finish()

    def authority(self):
        host, port = self.server.server_address[:2]
        return f"{host}:{port}" if port != 80 else host

    def reply(self, obj, status=200):
        html = isinstance(obj, bytes)
        body = obj if html else json.dumps(obj).encode()
        self.reply_bytes(body, "text/html" if html else "application/json", status)

    def reply_bytes(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if self.headers.get("Host") != self.authority():
            return self.send_error(403)
        assets = {
            "/assets/styles.css": ("text/css", WEB / "styles.css"),
            "/assets/app.js": ("text/javascript", WEB / "app.js"),
            "/assets/favicon.svg": ("image/svg+xml", WEB / "favicon.svg"),
        }
        if path in assets:
            content_type, file = assets[path]
            if file.exists():
                return self.reply_bytes(file.read_bytes(), content_type)
            return self.send_error(404)
        if path == "/favicon.ico":
            return self.send_error(204)
        if path == "/legacy":
            return self.reply(Path(__file__).with_suffix(".html").read_bytes())
        if path in ("/", "/tasks", "/graph", "/states"):
            return self.reply((WEB / "index.html").read_bytes())
        if path == "/archive":
            return self.reply(Path(__file__).with_name("graph.html").read_bytes())
        if path == "/legacy-states":
            return self.reply(Path(__file__).with_name("states.html").read_bytes())
        if path == "/api/history":
            return self.reply(history())
        if path.startswith(("/states/", "/graph/", "/tasks/")):
            category = path.split("/")[1]
            files = {p.parent.name: p for p in (ROOT / "results" / category).glob("*/design.json")}
            if category == "tasks":
                files = {k: p for k, p in files.items() if not k.startswith(("v2-", "unified-"))}
                files.update({"demo-" + p.parent.name: p
                              for p in (ROOT / "examples").glob("*/design.json")})
            if path.endswith("/") and path.count("/") == 2:
                return self.reply(sorted(files, reverse=True))
            if path.split("/")[-1] in files:
                return self.reply(json.loads(files[path.split("/")[-1]].read_bytes()))
            return self.send_error(404)
        if path == "/runs":
            return self.reply(list(runs()))
        folder = runs().get(path[1:])
        if folder:
            return self.reply(result(folder))
        self.send_error(404)

    def do_POST(self):
        path = urlsplit(self.path).path
        if (path not in ("/design", "/states", "/analyze", "/graph", "/graph-analyze",
                         "/tasks", "/model", "/validate", "/preview", "/compile")
                or self.headers.get("Origin") != "http://" + self.authority()
                or self.headers.get("Host") != self.authority()
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        if not busy.acquire(False):
            return self.reply("已有搜索正在运行", 409)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if path in ("/tasks", "/validate", "/preview", "/compile"):
                from experiments.tasks import configuration
                from experiments.objectives import SampledObjective
                if not 0 < size <= 65536:
                    return self.reply("请求大小异常", 400)
                try:
                    body = json.loads(self.rfile.read(size))
                    obj = SampledObjective(body["task"])
                    if path == "/compile":
                        from experiments.hybrid import compile_design
                        return self.reply(compile_design(obj, body))
                    if path == "/preview":
                        from experiments.preview import evaluate
                        return self.reply(evaluate(obj, body))
                    if path == "/validate":
                        return self.reply("模型校验通过")
                    cfg = configuration(body["task"], body["resources"])
                    obj.space(cfg)
                    batch = 64 if cfg.get("method")=="V5" else 32
                    if cfg["budget"] - cfg["budget"] // 10 < batch * len(obj.groups) * (1 + 2 * cfg.get("steps", 1)):
                        return self.reply("预算不足以完成一轮 SPSA，请提高预算或减少步数", 400)
                except (TypeError, KeyError, IndexError, ValueError, OverflowError) as exc:
                    return self.reply(str(exc)[:160], 400)
                name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                env = {k: v for k, v in os.environ.items() if k.upper() in
                       ("SYSTEMROOT", "PATH", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA",
                        "APPDATA", "WINDIR", "PROGRAMDATA")}
                try:
                    job = subprocess.run(
                        [sys.executable, "-m", "experiments.solve_task", str(ROOT / "results/tasks" / name)],
                        input=json.dumps(dict(task=body["task"], resources=body["resources"])).encode(),
                        env=env, capture_output=True, cwd=ROOT, timeout=300)
                except subprocess.TimeoutExpired:
                    return self.reply("搜索超时，请降低预算或比特数", 504)
                if job.returncode:
                    print(job.stderr.decode(errors="replace"), flush=True)
                    return self.reply("求解失败，请检查门集、连接图与预算", 400)
                return self.reply(name)
            if path in ("/analyze", "/graph-analyze", "/model"):
                from experiments.problem_agent import analyze
                if not 0 < size <= 32768:
                    return self.reply("题目过长", 400)
                try:
                    payload = json.loads(self.rfile.read(size))
                    if not isinstance(payload, dict) or not all(isinstance(v, str) for v in payload.values()):
                        return self.reply("请求格式错误", 400)
                    response = analyze(*(payload.get(k, "codex" if k == "provider" else "")
                                         for k in ("problem", "provider", "base", "key", "model")),
                                       graph=path == "/graph-analyze", task=path == "/model")
                    if path == "/model":
                        from experiments.tasks import pack
                        response = dict(task=pack(response), explanation=response["explanation"])
                except (ValueError, TypeError, KeyError, OverflowError) as exc:
                    return self.reply(str(exc), 400)
                except (OSError, subprocess.TimeoutExpired):
                    return self.reply("Codex 未响应，请重试或手动设置条件", 503)
                return self.reply(response)
            if path in ("/states", "/graph") and 0 < size <= 65536:
                module = "experiments.graph" if path == "/graph" else "experiments.synthesis"
                name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                run = subprocess.run(
                    [sys.executable, "-m", module, str(ROOT / "results" / path[1:] / name)],
                    input=self.rfile.read(size), stderr=subprocess.PIPE, cwd=ROOT)
                if run.returncode:
                    print(run.stderr.decode(errors="replace"), flush=True)
                    if path == "/graph":
                        return self.reply("请核对图、门和资源限制" if run.returncode == 2 else "模拟失败", 400)
                    return self.reply("请检查态向量、门集和连边" if run.returncode == 2 else "模拟失败，请检查服务终端", 400)
                return self.reply(name)
            if not 0 < size < 2048:
                raise ValueError()
            self.reply(design(json.loads(self.rfile.read(size))))
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.reply(str(exc) if str(exc).startswith(("GHZ", "预算")) else
                       "检查输入范围和 Pauli 项，每行填系数和等长的 IXYZ 字符串", 400)
        except subprocess.CalledProcessError:
            self.reply("搜索失败，请查看服务终端", 500)
        finally:
            busy.release()


if __name__ == "__main__":
    print(f"BEQAS workbench: http://{address}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
