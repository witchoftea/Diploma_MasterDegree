from pathlib import Path
import subprocess
import sys
import traceback

PROJECT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = PROJECT_DIR / "training"

SCRIPTS = [
    "PersistenceModel.py",
    "SarimaxModel.py",
    "XGBoostModel.py",
]

def execute_script(script_name: str) -> None:
    script_path = TRAINING_DIR / script_name

    if not script_path.is_file():
        raise FileNotFoundError(f"Python script not found: {script_path}")

    print("\\n" + "=" * 72)
    print(f"EXECUTING: {script_name}")
    print("=" * 72, flush=True)

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=TRAINING_DIR,
        stdout=subprocess.DEVNULL,
        check=True,
    )

    print(f"Completed: {script_name}", flush=True)

def main() -> int:
    if not TRAINING_DIR.is_dir():
        print(
            f"Training directory not found: {TRAINING_DIR}",
            file=sys.stderr,
        )
        return 1

    for script_name in SCRIPTS:
        try:
            execute_script(script_name)
        except subprocess.CalledProcessError as error:
            print(
                f"\\nFAILED while executing {script_name} "
                f"(exit code: {error.returncode})",
                file=sys.stderr,
            )
            traceback.print_exc()
            print(
                "\\nStopping: later scripts were not executed because "
                "this script failed.",
                file=sys.stderr,
            )
            return error.returncode or 1
        except Exception:
            print(
                f"\\nFAILED while executing {script_name}",
                file=sys.stderr,
            )
            traceback.print_exc()
            print(
                "\\nStopping: later scripts were not executed because "
                "this script failed.",
                file=sys.stderr,
            )
            return 1

    print("\\nAll three model-training scripts completed successfully.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())