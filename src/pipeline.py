# src/pipeline.py
import subprocess
from pathlib import Path

# ==============================
# BASE PATH
# ==============================
BASE_PATH = Path(__file__).resolve().parent  # src/

# ==============================
# SCRIPTS TO RUN
# ==============================
scripts = [
    BASE_PATH / "ingestion.py",
    BASE_PATH / "preprocessing.py",
    BASE_PATH / "train_model.py",
    BASE_PATH / "evaluate_model.py"
]

print("\n🎬 Starting Movie Recommendation Pipeline...\n")

for script in scripts:
    print(f"➡ Running {script.name}...")
    try:
        result = subprocess.run(
            ["python", str(script)],
            check=True,
            capture_output=True,
            text=True
        )
        print(result.stdout)
        if result.stderr:
            print("⚠️ Warnings/Errors:", result.stderr)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running {script.name}:\n{e.stderr}")
        break

print("\n✅ Pipeline completed successfully!")
print("All outputs (models, matrices, evaluation results) are ready in the 'models' folder and evaluation_results.csv.")