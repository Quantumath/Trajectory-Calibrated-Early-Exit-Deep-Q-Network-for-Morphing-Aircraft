"""Serial, fail-closed production campaign runner (Python host port).

Counterpart of decision_sim/formal_campaign_runner.py. Not part of the
19-file scientific source manifest. Every stage runs run_campaign_stable.py
as a fresh subprocess with WB_* selectors; a nonzero exit, missing
completion marker, or stage timeout is retried only as a whole stage.
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRACE = ROOT / "traceability"
ENTRY = ROOT / "run_campaign_stable.py"
STATUS = TRACE / "formal_campaign_status.json"

STAGES = [
    ("regression", {}, 1800),
    ("baselines", {}, 2400),
    *[(f"gating_member:{s}", {"WB_CAMPAIGN_STAGE": "gating_member", "WB_SENSITIVITY_NAME": s}, 1200)
      for s in ["G0_noADP", "G1_ADPnoQP", "G2_QPnoGate", "G3_softGate", "G4_hardFreeze"]],
    ("gating_merge", {"WB_CAMPAIGN_STAGE": "gating_merge"}, 300),
    ("battery", {"WB_CAMPAIGN_STAGE": "battery"}, 1800),
    *[(f"sensitivity:{s}", {"WB_CAMPAIGN_STAGE": "sensitivity_member", "WB_SENSITIVITY_NAME": s}, 1800)
      for s in ["u_max", "d1", "burst_dur", "burst_t0", "obs_bias", "tau_m"]],
    ("sensitivity_merge", {"WB_CAMPAIGN_STAGE": "sensitivity_merge"}, 300),
    *[(f"scheduler:{a}", {"WB_CAMPAIGN_STAGE": "scheduler", "WB_SCHEDULER_AMPLITUDE": a}, 1800)
      for a in ["0.5", "0.8", "1.0", "1.11"]],
    ("scheduler_merge", {"WB_CAMPAIGN_STAGE": "scheduler_merge"}, 300),
    ("timeout", {"WB_CAMPAIGN_STAGE": "timeout"}, 1200),
    ("actuator", {"WB_CAMPAIGN_STAGE": "actuator"}, 1800),
    ("export", {"WB_CAMPAIGN_STAGE": "export"}, 600),
    *[(f"mc:{a:03d}-{a+19:03d}", {"WB_CAMPAIGN_STAGE": "mc_chunk", "WB_MC_FIRST": str(a), "WB_MC_LAST": str(a+19)}, 2400)
      for a in range(1, 201, 20)],
    ("inspect_chunks", {"WB_CAMPAIGN_STAGE": "inspect_chunks"}, 300),
    ("mc_merge", {"WB_CAMPAIGN_STAGE": "mc_merge"}, 600),
    ("audit", {"WB_CAMPAIGN_STAGE": "audit"}, 1800),
    ("paper_report", {"WB_CAMPAIGN_STAGE": "paper_report"}, 600),
]

REQUIRED = {
    "regression": ["TEST_R2_NUMERICS_PASS"],
    "mc_merge": ["MONTECARLO_CHUNKS_MERGE_PASS"],
    "audit": ["CAMPAIGN_EVIDENCE_AUDIT_PASS"],
    "paper_report": ["RAW_SUMMARY_CSV_CROSSCHECK_PASS", "PAPER_AUDIT_JSON_SAVED"],
}


def write_status(state):
    payload = {
        "state": state,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
    }
    TRACE.mkdir(parents=True, exist_ok=True)
    tmp = STATUS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(STATUS)


def main():
    only = sys.argv[1:]  # optional: run a subset of stage names
    write_status("running")
    results = []
    stages = [s for s in STAGES if not only or s[0] in only]
    for index, (name, selectors, timeout) in enumerate(stages, 1):
        env = os.environ.copy()
        env.update(selectors)
        env.setdefault("WB_CAMPAIGN_STAGE", name.split(":")[0])
        env["PYTHONIOENCODING"] = "utf-8"
        log = TRACE / f"formal_{name.replace(':', '_')}.log"
        passed = False
        attempts = []
        for attempt in range(1, 4):
            started = time.monotonic()
            record = {"attempt": attempt, "log": str(log)}
            try:
                with log.open("wb") as stream:
                    proc = subprocess.Popen(
                        [sys.executable, "-u", str(ENTRY)], cwd=str(ROOT),
                        env=env, stdout=stream, stderr=subprocess.STDOUT)
                    try:
                        code = proc.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            pass
                        record.update(exit_code="timeout",
                                      elapsed_s=time.monotonic() - started)
                        attempts.append(record)
                        print(f"FORMAL_STAGE_TIMEOUT {name} attempt={attempt}", flush=True)
                        continue
                record.update(exit_code=code, elapsed_s=time.monotonic() - started)
                text = log.read_bytes().decode("utf-8", errors="replace")
                markers = ["STABLE_STAGE_SOURCE_RECHECK_PASS"] + REQUIRED.get(name, [])
                missing = [m for m in markers if m not in text]
                if code == 0 and not missing:
                    passed = True
                    record["passed"] = True
                    attempts.append(record)
                    print(f"FORMAL_STAGE_PASS {name} attempt={attempt} exit={code}", flush=True)
                    break
                record["missing_markers"] = missing
                record["passed"] = False
                attempts.append(record)
                print(f"FORMAL_STAGE_FAIL {name} attempt={attempt} exit={code} missing={missing}", flush=True)
            except Exception as exc:
                record.update(error=repr(exc), elapsed_s=time.monotonic() - started)
                attempts.append(record)
                print(f"FORMAL_STAGE_EXCEPTION {name} attempt={attempt} {exc!r}", flush=True)
        results.append({"stage": name, "passed": passed, "attempts": attempts})
        (TRACE / "formal_campaign_results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        if not passed:
            write_status("failed")
            print(f"FORMAL_CAMPAIGN_FAILED {name}", flush=True)
            return 1
        print(f"FORMAL_PROGRESS {index}/{len(stages)} {name}", flush=True)
    write_status("completed")
    print("ALL_FORMAL_STAGES_EXIT_0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())