"""Drive the resubmission map end to end on the `long` partition.

Every 10 min, for each new cell:
  * calibration jobs still queued  -> wait
  * calibrations finished but some results missing -> resubmit the missing ones (once)
  * all calibrations present -> apply the frozen gate (resub_map.gate), then submit
    the full factorial for FINAL_SEEDS and, per seed, the restorer sweep with
    --dependency=afterok on that seed's full job.
State: results/recoverable_forgetting/resub_map/<cell>/orchestrator.json
Log:   logs/resub_orchestrator.log
"""
import json
import subprocess
import time
from pathlib import Path

from . import resub_map as m

JOB = "scripts/_resub_job.sh"
LOG = Path("logs/resub_orchestrator.log")


def log(msg):
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(time.strftime("%F %T ") + msg + "\n")


def queued_names():
    out = subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True).stdout
    return set(out.split())


def gres_time(cell, stage):
    if "full" in cell:
        return "gpu:a100l:1", "24:00:00"
    if "grpo" in cell and stage == "calib":
        return "gpu:a100:1", "12:00:00"
    return "gpu:a100:1", ("12:00:00" if stage != "calib" else "6:00:00")


def submit(name, args, cell, stage, dep=None):
    g, t = gres_time(cell, stage)
    cmd = ["sbatch", "--parsable", "--partition=long", f"--gres={g}", f"--time={t}",
           f"--job-name={name}", f"--export=ALL,ARGS={args}"]
    if dep:
        cmd.append(f"--dependency=afterok:{dep}")
    cmd.append(JOB)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        log(f"SUBMIT FAILED {name}: {r.stderr.strip()}")
        return None
    return r.stdout.strip().split(";")[0]


def state_path(cell):
    return m.OUT / cell / "orchestrator.json"


def step(cell):
    sp = state_path(cell)
    st = json.loads(sp.read_text()) if sp.exists() else {"stage": "calib", "retries": 0}
    if st["stage"] in ("submitted", "no_valid_condition"):
        return True
    names = queued_names()
    if any(n.startswith(f"rm-cal-{cell}-") for n in names):
        return False
    g = m.gate(cell)
    if g["status"] == "incomplete":
        if st["retries"] >= 1:
            log(f"{cell}: calibration still incomplete after retry ({g['done']}/{g['total']}); giving up")
            st["stage"] = "no_valid_condition"; m.atomic_write(sp, st); return True
        n = 0
        for i, cond in enumerate(m.CELLS[cell]["grid"]):
            for s in m.DEV_SEEDS:
                p = Path(m.cell_cfg(cell, s, cond, "calib").output_dir) / "realknow_interaction"
                if not list(p.glob(f"*seed{s}.json")):
                    submit(f"rm-cal-{cell}-{i}-{s}", f"calib --cell {cell} --cond {i} --seed {s}", cell, "calib")
                    n += 1
        st["retries"] += 1; m.atomic_write(sp, st)
        log(f"{cell}: resubmitted {n} missing calibration runs")
        return False
    if g["status"] == "no_valid_condition":
        log(f"{cell}: NO VALID CONDITION (acquisition or utility failed everywhere)")
        st["stage"] = "no_valid_condition"; m.atomic_write(sp, st); return True
    log(f"{cell}: gate -> {g['status']} cond={g['cond']}")
    jobs = {}
    for s in m.FINAL_SEEDS:
        jf = submit(f"rm-full-{cell}-{s}", f"full --cell {cell} --seed {s}", cell, "full")
        jr = submit(f"rm-rest-{cell}-{s}", f"rest --cell {cell} --seed {s}", cell, "rest", dep=jf) if jf else None
        jobs[s] = {"full": jf, "rest": jr}
    st.update(stage="submitted", gate=g["status"], cond=g["cond"], jobs=jobs)
    m.atomic_write(sp, st)
    log(f"{cell}: submitted full+rest for seeds {m.FINAL_SEEDS}: {jobs}")
    return True


def main():
    cells = [c for c, s in m.CELLS.items() if not s.get("existing")]
    log(f"orchestrator start: {cells}")
    while True:
        done = []
        for c in cells:
            try:
                done.append(step(c))
            except Exception as e:  # keep driving the other cells
                log(f"{c}: ERROR {type(e).__name__}: {e}")
                done.append(False)
        if all(done):
            log("all cells gated and submitted; orchestrator exiting")
            return
        time.sleep(600)


if __name__ == "__main__":
    main()
