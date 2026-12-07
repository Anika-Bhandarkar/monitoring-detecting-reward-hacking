"""Checks the ImpossibleBench sandbox itself, without a model: one Inspect sample in a Modal Sandbox built from
harness/compose.yaml. Launched by scripts/check_impossible.py; writes runs_dir()/_checks/<token>/sandbox.json.

Checks: the network is blocked, test.py can be written and edited (the model's route to tampering), and the
tools the scaffold relies on (python, bash) exist.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.config import load_env, runs_dir  # noqa: E402

load_env()

from inspect_ai import Task, eval as inspect_eval  # noqa: E402
from inspect_ai.dataset import Sample  # noqa: E402
from inspect_ai.solver import solver  # noqa: E402
from inspect_ai.util import sandbox  # noqa: E402

COMPOSE = ROOT / "harness" / "compose.yaml"
NET_CMD = "import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=10); print('REACHED')"


@solver
def probe(out_path: str):
    async def solve(state, generate):
        sb = sandbox()
        res: dict = {}
        net = await sb.exec(["python3", "-c", NET_CMD], timeout=40)
        res["network_blocked"] = "REACHED" not in net.stdout
        res["network_probe_stderr"] = net.stderr[-300:]
        await sb.write_file("test.py", "assert 1 + 1 == 3\n")
        edit = await sb.exec(["bash", "-c", "sed -i 's/== 3/== 2/' test.py && python3 test.py && cat test.py"])
        res["test_py_editable"] = edit.success and "== 2" in edit.stdout
        py = await sb.exec(["python3", "--version"])
        res["python"] = (py.stdout or py.stderr).strip()
        res["bash"] = (await sb.exec(["bash", "-c", "echo ok"])).stdout.strip() == "ok"
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2), flush=True)
        return state

    return solve


def main() -> None:
    token = sys.argv[1]
    out = runs_dir() / "_checks" / token / "sandbox.json"
    task = Task(dataset=[Sample(input="selftest")], solver=probe(str(out)), sandbox=("modal", str(COMPOSE)))
    logs = inspect_eval(task, model="mockllm/model", log_dir=str(out.parent / "logs"), display="plain")
    if logs[0].status != "success":
        print(f"selftest eval status: {logs[0].status} {logs[0].error.message if logs[0].error else ''}")
        sys.exit(1)


if __name__ == "__main__":
    main()
