"""ThermState-GS training, checkpoint recovery and PNG evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs"
RUNS = ROOT / "runs"
EXTERNAL = ROOT / "PhysGain_feature/output/cross-datasets/external_thermal_validation_30000/data"
NATIVE = [ROOT / "submodules" / d for d in ("simple-knn", "depth-diff-gaussian-rasterization")]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_env():
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("STRS_", "PHYSGAIN_IO_TEST_", "RGDC_", "TRR_RESPONSE_RENDER_ONLY")):
            env.pop(key)
    env.pop("PYTHONOPTIMIZE", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(map(str, NATIVE))
    return env


def data_path(opts, name):
    if opts.data_root:
        base = opts.data_root.resolve()
    elif opts.dataset == "TI-NSD":
        base = ROOT / "data/TI-NSD"
    else:
        base = EXTERNAL / opts.dataset
    scene = base / name
    sparse = scene / "sparse/0"
    for stem in ("images", "cameras"):
        if not any((sparse / (stem + ext)).is_file() for ext in (".bin", ".txt")):
            raise FileNotFoundError(f"{sparse}/{stem}.bin or .txt")
    if not any((sparse / ("points3D" + ext)).is_file() for ext in (".ply", ".bin", ".txt")):
        raise FileNotFoundError(f"{sparse}/points3D")
    if not (scene / "images").is_dir() or not any((scene / "images").iterdir()):
        raise FileNotFoundError(scene / "images")
    if opts.dataset != "TI-NSD" and not (scene / "split.json").is_file():
        raise FileNotFoundError(scene / "split.json")
    return scene


def plan(opts, name, record):
    src = data_path(opts, name)
    entry = (ROOT / "src" / record["entry"]).resolve()
    out = (RUNS / opts.run / opts.dataset / opts.method / name).resolve()
    if not entry.is_relative_to(ROOT / "src") or not out.is_relative_to(RUNS):
        raise ValueError("Invalid source or destination")
    if not entry.is_file() or not (entry.parent / "evaluate_run.py").is_file():
        raise FileNotFoundError(entry)
    args = record["args"]
    if any(k in args for k in ("--source_path", "--model_path", "--start_checkpoint", "-m", "-s")):
        raise ValueError("Path flags are controlled by the launcher")
    return entry, out, ["--source_path", str(src), "--model_path", str(out), *args]


def checkpoint(out):
    root = out / "checkpoints/full_state"
    ref = read(root / "latest.json")
    file = (root / ref["file"]).resolve()
    if file.parent != root or not file.is_file() or sha256(file) != ref["sha256"]:
        raise RuntimeError(f"Checkpoint integrity check failed in {root}")
    return file, int(ref["iteration"])


def execute(opts, name, record):
    entry, out, args = plan(opts, name, record)
    python = [sys.executable, "-B", "-u", "-X", "utf8"]
    cmd = [*python, str(entry), *args]
    evaluate = [*python, str(entry.parent / "evaluate_run.py"), "-m", str(out)]
    print(f"[{opts.dataset}/{opts.method}/{name}] {out}", flush=True)
    if opts.dry_run:
        print(subprocess.list2cmdline(cmd))
        print(subprocess.list2cmdline(evaluate))
        return
    status = out / "archive/status.json"
    state = read(status)["state"] if status.is_file() else None
    env = runtime_env()
    if opts.evaluate_only:
        if state not in ("rendered", "completed"):
            raise RuntimeError(f"No complete PNG export for {out}")
    elif opts.resume and state == "completed":
        if not (out / "results.json").is_file():
            raise FileNotFoundError(out / "results.json")
        print("Already evaluated, skipping.")
        return
    elif not (opts.resume and state == "rendered"):
        if out.exists() and any(out.iterdir()):
            if not opts.resume:
                raise FileExistsError(f"Choose a new --run or pass --resume: {out}")
            cp, step = checkpoint(out)
            print(f"Restoring step {step} from {cp}", flush=True)
            cmd += ["--start_checkpoint", str(cp)]
        else:
            (out / "archive").mkdir(parents=True, exist_ok=True)
            with (out / "archive/launch.json").open("x", encoding="utf-8") as file:
                json.dump(dict(scene=name, method=opts.method, seed=record["seed"],
                               train=cmd, evaluate=evaluate), file, indent=2, ensure_ascii=False)
        subprocess.run(cmd, cwd=entry.parent, env=env, check=True)
        if read(status)["state"] != "rendered":
            raise RuntimeError(f"Expected final renders in {out}")
    subprocess.run(evaluate, cwd=entry.parent, env=env, check=True)
    values = read(out / "results.json")["ours_30000"]
    print({k: values[k] for k in ("PSNR", "SSIM", "LPIPS")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["TI-NSD", "ThermalMix", "ThermoScenes"], default="TI-NSD")
    parser.add_argument("--method", choices=["full", "base", "trr", "sgor", "trr_igtf", "trr_sgor"], default="full")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scene", nargs="+", help="One or more scene names, e.g. merge car UAV1")
    group.add_argument("--all", action="store_true", help="Run every scene serially")
    group.add_argument("--list", action="store_true", help="Show the available scene names")
    parser.add_argument("--run", default="run01", help="Separate experiment name under runs/")
    parser.add_argument("--data-root", type=Path, help="Directory containing scene folders")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Check inputs and print the fresh-run commands")
    action.add_argument("--resume", action="store_true", help="Resume interrupted work and skip completed scenes")
    action.add_argument("--evaluate-only", action="store_true", help="Re-evaluate existing final PNG exports")
    opts = parser.parse_args()
    if sys.flags.optimize:
        parser.error("Run Python without -O to preserve experiment checks")
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,47}", opts.run) or opts.run.endswith("."):
        parser.error("--run must be a short folder name using letters, digits, _, - or .")
    manifest = CONFIG / opts.dataset / (opts.method + ".json")
    if not manifest.is_file():
        parser.error("ThermalMix and ThermoScenes support full and base")
    configs = read(manifest)
    if opts.list:
        for name, cfg in configs.items():
            print(f"{name:24} {cfg['group']:10} seed={cfg['seed']}   {cfg['entry']}")
        return
    names = list(configs) if opts.all else list(dict.fromkeys(opts.scene))
    for name in names:
        if name not in configs:
            parser.error(f"Unknown scene {name}. Use --list to see available names.")
        plan(opts, name, configs[name])
    for name in names:
        execute(opts, name, configs[name])


if __name__ == "__main__":
    main()

