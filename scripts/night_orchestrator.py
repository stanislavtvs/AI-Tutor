"""Автономный ночной оркестратор: эксперименты Kaggle → оценка → выбор → финальное обучение → Docker → бенч.

Состояние: experiments/orchestrator_state.json (повторный запуск продолжает с места остановки).
Лог: logs/orchestrator.log. Ничего не публикует, кроме git push проверенного кода и запуска ноутбуков Kaggle.
Релиз и заявку НЕ создаёт.

python scripts/night_orchestrator.py --kernels ai-tutor-r16 ai-tutor-r64full
"""

from __future__ import annotations

import argparse
import calendar
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
USER = "kirichenkostanislav"
STATE = ROOT / "experiments" / "orchestrator_state.json"
LOG = ROOT / "logs" / "orchestrator.log"
GIT_ID = ["-c", "user.name=stanislavtvs", "-c", "user.email=stanislavtvs@users.noreply.github.com"]
SPLIT_W = {"val_iid": 0.4, "val_topic": 0.3, "val_synth": 0.3}
DEADLINE_NEW_TRAINING = "2026-12-10T13:00:00Z"     # 18:00 UTC+5 — после этого новых обучений не запускаем


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def journal(msg: str) -> None:
    """Короткая запись этапа в PROGRESS.md (раздел «Автожурнал оркестратора»)."""
    p = ROOT / "PROGRESS.md"
    text = p.read_text(encoding="utf-8")
    head = "## Автожурнал оркестратора"
    if head not in text:
        text += f"\n{head}\n\n"
    text += f"- {time.strftime('%Y-%m-%d %H:%M')} — {msg}\n"
    p.write_text(text, encoding="utf-8")
    log("JOURNAL: " + msg)


def load() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(st: dict) -> None:
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    tmp.replace(STATE)


def run(cmd: list[str] | str, check=True, **kw) -> subprocess.CompletedProcess:
    log(f"$ {cmd if isinstance(cmd, str) else ' '.join(cmd)}")
    return subprocess.run(cmd, cwd=ROOT, check=check, text=True, capture_output=True,
                          shell=isinstance(cmd, str), **kw)


def kstatus(kernel: str) -> str:
    r = run([KAGGLE, "kernels", "status", f"{USER}/{kernel}"], check=False)
    out = (r.stdout + r.stderr).strip().splitlines()
    return out[-1] if out else "?"


def wait_kernels(kernels: list[str], timeout_h: float = 10) -> dict:
    t0, res = time.time(), {}
    last = {}
    while time.time() - t0 < timeout_h * 3600:
        for k in kernels:
            if k in res:
                continue
            s = kstatus(k)
            if s != last.get(k):
                log(f"{k}: {s}")
                last[k] = s
            if "COMPLETE" in s:
                res[k] = "complete"
            elif any(x in s for x in ("ERROR", "CANCEL", "404", "not found")):
                res[k] = "error"
        if len(res) == len(kernels):
            return res
        time.sleep(300)   # бережём лимит запросов Kaggle API
    for k in kernels:
        res.setdefault(k, "timeout")
    return res


def fetch_logs(kernel: str) -> None:
    d = ROOT / "logs" / "kaggle" / kernel
    d.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        r = run([KAGGLE, "kernels", "output", f"{USER}/{kernel}", "-p", str(d), "-o", "-q",
                 "--file-pattern", r"(\.log|\.json|\.jsonl|\.html)$"], check=False)
        if "429" not in r.stdout + r.stderr and "rate limit" not in (r.stdout + r.stderr).lower():
            return
        time.sleep(300)


def evaluate(kernel: str, splits: list[str] | None = None) -> None:
    extra = ["--splits", *splits] if splits else []
    r = run([PY, "scripts/eval_kaggle_run.py", "--kernel", kernel, *extra], check=False, timeout=6 * 3600)
    (ROOT / "logs" / f"eval_{kernel}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"eval {kernel} failed: {r.stderr[-2000:]}")


def summaries() -> dict:
    out: dict = {}
    for f in (ROOT / "experiments").glob("*/*/*.json"):
        try:
            s = json.loads(f.read_text())["summary"]
        except Exception:  # noqa: BLE001
            continue
        out.setdefault(f.parts[-3], {}).setdefault(f.parts[-2], {})[f.stem] = s
    return out


def score(splits: dict) -> tuple[float | None, list[str]]:
    """Прокси качества: chrF к эталону с весами рубрики (диагноз 45, шаги 40, вопрос 15)."""
    bad, total, wsum = [], 0.0, 0.0
    for split, w in SPLIT_W.items():
        s = splits.get(split)
        if not s:
            continue
        if s["json_ok"] < 0.99 or s["raw_json_ok"] < 0.95:
            bad.append(f"{split}: json {s['json_ok']:.2f}/{s['raw_json_ok']:.2f}")
        if s["strict_leak_raw"] > 0.03 or s["leak"] > 0:
            bad.append(f"{split}: leak {s['strict_leak_raw']:.3f}/{s['leak']:.3f}")
        if s["lang_ok"] < 0.99:
            bad.append(f"{split}: lang {s['lang_ok']:.2f}")
        total += w * (0.45 * s["chrf_diag"] + 0.40 * s["chrf_hints"] + 0.15 * s["chrf_check"])
        wsum += w
    return (total / wsum if wsum else None), bad


def choose(runs: list[str]) -> dict:
    allsum = summaries()
    table = []
    for r in runs:
        for q, splits in allsum.get(r, {}).items():
            sc, bad = score(splits)
            if sc is not None:
                table.append({"run": r, "quant": q, "score": round(sc, 2), "problems": bad,
                              "tok_s": splits.get("val_iid", {}).get("tok_per_s_median")})
    table.sort(key=lambda x: (len(x["problems"]) > 0, -x["score"]))
    if not table:
        raise SystemExit("NO EVALUATED MODELS — training failed in all configs, see logs/kaggle/")
    ok = [t for t in table if not t["problems"]] or table
    best_q8 = max((t for t in ok if t["quant"] == "Q8_0"), key=lambda t: t["score"], default=None)
    best = best_q8 or max(ok, key=lambda t: t["score"])
    # кандидаты в квантование: качество не хуже Q8_0 больше чем на 1 пункт; какой из них быстрее — решает
    # amd64-замер в финальном Kaggle-прогоне (скорость на ARM Spark не переносится на CPU жюри)
    cands = ["Q8_0"] if best["quant"] == "Q8_0" else [best["quant"]]
    for q in ("Q6_K", "Q5_K_M", "Q4_K_M"):
        cand = next((t for t in ok if t["run"] == best["run"] and t["quant"] == q), None)
        if cand:
            if not cand["problems"] and cand["score"] >= best["score"] - 1.0:
                cands.append(q)
            continue
        # этот квант лучшего прогона не оценивался — берём потерю от квантования, измеренную на другом прогоне
        gaps = [q8["score"] - t["score"] for t in ok if t["quant"] == q and not t["problems"]
                for q8 in ok if q8["run"] == t["run"] and q8["quant"] == "Q8_0"]
        if gaps and max(gaps) <= 1.0:
            cands.append(q)
    return {"table": table, "best": best, "final_quant": cands[0], "quant_candidates": cands}


def git_commit_push(paths: list[str], msg: str) -> None:
    run(["git", "add", *paths], check=False)
    r = run(["git", *GIT_ID, "commit", "-q", "-m", msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"],
            check=False)
    if r.returncode == 0:
        run(["git", "push", "-q", "origin", "main"], check=False)


def launch_final(choice: dict) -> str:
    best_run = choice["best"]["run"]
    src = next(p for p in (ROOT / "configs").glob("*.json") if json.loads(p.read_text())["name"] == best_run)
    cfg = json.loads(src.read_text())
    # все данные ≈ на 15% больше шагов, а прогон один — бюджет времени с запасом, чтобы косинус дошёл до конца
    final = {"name": "final", "synth": cfg.get("synth", True), "train": {**cfg["train"], "time_budget_min": 180},
             "derived_from": best_run,
             "quants": ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"],
             "bench_quants": choice.get("quant_candidates", [choice["final_quant"]]),
             "bench_splits": ["val_topic"], "final_model": True,
             "final_quant": "auto" if len(choice.get("quant_candidates", [])) > 1 else choice["final_quant"]}
    (ROOT / "configs" / "final.json").write_text(json.dumps(final, indent=1, ensure_ascii=False) + "\n")
    git_commit_push(["configs/final.json", "experiments", "EXPERIMENTS_TABLE.md", "PROGRESS.md"],
                    f"Final config: {best_run}, {choice['final_quant']}")
    r = run(["scripts/kaggle_push.sh", "ai-tutor-final", "configs/final.json", "--", "--final", "--bench-n", "60"],
            check=False, timeout=1800)
    log(r.stdout[-1500:] + r.stderr[-1500:])
    if r.returncode != 0:
        raise RuntimeError("final kernel push failed")
    return "ai-tutor-final"


def docker_and_bench(gg: Path) -> None:
    log(f"model for image: {gg}")
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(gg, ROOT / "models" / "model.gguf")
    run(["sha256sum", "models/model.gguf"])
    run(["docker", "build", "-q", "--build-arg", "BASE_IMAGE=ai-hackathon-base:arm64-local", "-t", "ai-tutor:final-arm64", "."],
        timeout=1800)
    run("docker rm -f tutor-final >/dev/null 2>&1", check=False)
    run(["docker", "run", "-d", "--name", "tutor-final", "-p", "127.0.0.1:8000:8000", "--cpuset-cpus=0-3", "--cpus=4",
         "--memory=8g", "--memory-swap=8g", "--read-only", "--tmpfs", "/tmp:size=512m", "ai-tutor:final-arm64"])
    t0 = time.time()
    while time.time() - t0 < 120:
        if run("curl -sf localhost:8000/health", check=False).returncode == 0:
            break
        time.sleep(1)
    log(f"container ready in {time.time() - t0:.1f}s")
    logs = run("docker logs tutor-final 2>&1 | tail -5", check=False).stdout
    log(logs)
    if "базовую модель" in logs:
        raise RuntimeError("container fell back to the base model")
    r = run([PY, "-m", "bench.run_bench", "--url", "http://localhost:8000", "--csv", "data/check.csv"], check=False,
            timeout=3 * 3600)
    (ROOT / "logs" / "final_bench.log").write_text(r.stdout + r.stderr)
    log(r.stdout[-1500:])
    mem = run("docker stats --no-stream tutor-final --format '{{.MemUsage}}'", check=False).stdout.strip()
    log(f"container memory: {mem}")
    run("docker rm -f tutor-final", check=False)
    if r.returncode != 0:
        raise RuntimeError("bench failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", nargs="+", required=True)
    args = ap.parse_args()
    LOG.parent.mkdir(exist_ok=True)
    st = load()
    st.setdefault("experiment_kernels", args.kernels)

    # 1. эксперименты
    if "experiments_done" not in st:
        res = wait_kernels(args.kernels)
        st["kernel_status"] = res
        save(st)
        for k, s in res.items():
            fetch_logs(k)
            if s == "complete":
                try:
                    evaluate(k)
                except Exception as exc:  # noqa: BLE001
                    log(f"eval {k} failed: {exc!r}")
        st["experiments_done"] = True
        save(st)
        journal("эксперименты Kaggle: " + ", ".join(f"{k}={v}" for k, v in res.items()))
    ok_kernels = [k for k, s in st["kernel_status"].items() if s == "complete"]
    if not ok_kernels:
        raise SystemExit("ALL EXPERIMENT KERNELS FAILED — see logs/kaggle/")

    # 2. выбор
    if "choice" not in st:
        runs = []
        for k in ok_kernels:
            res = json.loads((ROOT / "runs" / k / "results.json").read_text())
            runs += list(res.get("runs", {}))
        st["choice"] = choose(runs)
        save(st)
        log("choice: " + json.dumps(st["choice"]["best"], ensure_ascii=False) + " quant " + st["choice"]["final_quant"])
        (ROOT / "experiments" / "selection.json").write_text(json.dumps(st["choice"], indent=1, ensure_ascii=False))

    best, quant = st["choice"]["best"], st["choice"]["final_quant"]
    journal(f"выбор по экспериментам: {best['run']} (score {best['score']}), квантование {quant}")
    fallback = next((ROOT / "runs").glob(f"*/runs/{best['run']}/gguf/model-{quant.lower()}.gguf"), None)

    # 3. финальное обучение на всех данных (fallback — лучшая модель экспериментов)
    if "final_kernel" not in st and "final_failed" not in st:
        if time.time() > calendar.timegm(time.strptime(DEADLINE_NEW_TRAINING, "%Y-%m-%dT%H:%M:%SZ")):
            st["final_failed"] = "past deadline for new training"
        else:
            try:
                st["final_kernel"] = launch_final(st["choice"])
                journal("запущено финальное обучение ai-tutor-final (все данные)")
            except Exception as exc:  # noqa: BLE001
                st["final_failed"] = f"launch: {exc!r}"
        save(st)
    if "final_kernel" in st and "final_done" not in st and "final_failed" not in st:
        res = wait_kernels([st["final_kernel"]], timeout_h=8)
        fetch_logs(st["final_kernel"])
        final_gguf = ROOT / "runs" / st["final_kernel"] / "model.gguf"
        if res[st["final_kernel"]] == "complete":
            try:
                evaluate(st["final_kernel"], ["check", "val_synth"])  # val_iid/val_topic в финале — часть обучения
            except Exception as exc:  # noqa: BLE001
                log(f"final eval failed: {exc!r}")
        if res[st["final_kernel"]] == "complete" and final_gguf.exists():
            st["final_done"] = True
            nb = ROOT / "kaggle" / "kernels" / st["final_kernel"] / "notebook.ipynb"
            if nb.exists():
                shutil.copy(nb, ROOT / "kaggle" / "ai-tutor-train.ipynb")
            try:
                mg = json.loads((ROOT / "runs" / st["final_kernel"] / "results.json").read_text())["model_gguf"]
                info = f"квантование {mg['quant']}, {mg['size_mb']} МБ, sha256 {mg['sha256'][:16]}…"
            except Exception:  # noqa: BLE001
                info = f"sha256 в runs/{st['final_kernel']}/model.gguf.sha256"
            journal(f"финальное обучение завершено: {info}")
        else:
            st["final_failed"] = f"final kernel {res}"
        save(st)
    if "final_failed" in st:
        journal(f"финал не получен ({st['final_failed']}) — в образ идёт лучшая модель экспериментов {fallback}")

    # 4. Docker + официальный бенч на полном check.csv
    if "bench_done" not in st:
        gg = ROOT / "runs" / st["final_kernel"] / "model.gguf" if st.get("final_done") else fallback
        if gg is None or not gg.exists():
            raise SystemExit("no GGUF for the image")
        docker_and_bench(gg)
        st["bench_done"] = True
        save(st)
        journal("образ собран, полный официальный бенч на check.csv выполнен → BENCH_REPORT.md")
        git_commit_push(["BENCH_REPORT.md", "reports", "experiments", "EXPERIMENTS_TABLE.md", "PROGRESS.md",
                         "kaggle/ai-tutor-train.ipynb"], "Final model: BENCH_REPORT on full check.csv")
    journal("оркестратор завершил все этапы; релиз и заявка — за владельцем")
    git_commit_push(["PROGRESS.md"], "Progress: orchestrator done")
    log("ORCHESTRATOR DONE")


if __name__ == "__main__":
    import fcntl
    _lock = open(ROOT / "logs" / "orchestrator.lock", "w")
    try:
        fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("another orchestrator is running")
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        log(f"ORCHESTRATOR FAILED: {exc!r}")
        try:
            journal(f"ОСТАНОВКА: {exc!r} — нужен разбор (logs/orchestrator.log)")
        except Exception:  # noqa: BLE001
            pass
        raise
