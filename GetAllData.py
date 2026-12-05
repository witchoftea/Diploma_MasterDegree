
import subprocess
import sys
from pathlib import Path

# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "getting_data"

SCRIPTS = [
    "Getting_data_from_OpenAQ.py",
    "Getting_data_from_Meteostat.py",
    "Merge_airquality_and_weather_data.py"
]


# ==================================================
# EXECUTION
# ==================================================

def run_script(script_name):

    script_path = DATA_DIR / script_name

    if not script_path.exists():
        raise FileNotFoundError(
            f"Script not found: {script_path}"
        )

    print("\n" + "=" * 60)
    print(f"EXECUTING: {script_name}")
    print("=" * 60)

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_DIR,
        check=True
    )

    print(f"Completed: {script_name}")


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 60)
    print("AIR QUALITY DATA PIPELINE")
    print("=" * 60)

    try:

        for script in SCRIPTS:
            run_script(script)

        print("\n" + "=" * 60)
        print("ALL TASKS COMPLETED SUCCESSFULLY")
        print("=" * 60)

    except subprocess.CalledProcessError as e:

        print(f"\nPIPELINE FAILED!")
        print(f"Exit code: {e.returncode}")
        sys.exit(e.returncode)

    except Exception as e:

        print(f"\nERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
