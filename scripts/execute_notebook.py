"""
Execute notebooks/01_dataset_exploration.ipynb and populate cell outputs.
"""

import sys
import io
import json
import base64
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

if len(sys.argv) > 1:
    nb_path = Path(sys.argv[1])
    if not nb_path.is_absolute():
        nb_path = ROOT_DIR / nb_path
else:
    nb_path = ROOT_DIR / "notebooks" / "01_dataset_exploration.ipynb"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Global execution scope
exec_scope = {"ROOT_DIR": ROOT_DIR, "__name__": "__main__"}

print("Executing notebook cells...")
for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue

    source_code = "".join(cell["source"])
    cell["outputs"] = []
    cell["execution_count"] = idx

    # Redirect stdout to capture text output
    old_stdout = sys.stdout
    captured_stdout = io.StringIO()
    sys.stdout = captured_stdout

    # Clear any previous matplotlib figures
    plt.close("all")

    try:
        exec(source_code, exec_scope)
        output_text = captured_stdout.getvalue()
        if output_text:
            cell["outputs"].append({
                "output_type": "stream",
                "name": "stdout",
                "text": output_text.splitlines(keepends=True)
            })

        # Check if matplotlib generated any figures
        fig_nums = plt.get_fignums()
        for fnum in fig_nums:
            fig = plt.figure(fnum)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
            buf.seek(0)
            b64_data = base64.b64encode(buf.read()).decode("utf-8")
            cell["outputs"].append({
                "output_type": "display_data",
                "data": {
                    "image/png": b64_data,
                    "text/plain": ["<Figure size ... with ... Axes>"]
                },
                "metadata": {}
            })
            plt.close(fig)

        print(f"  Cell {idx} executed successfully.")
    except Exception as e:
        output_text = captured_stdout.getvalue()
        print(f"  Cell {idx} failed: {e}")
        cell["outputs"].append({
            "output_type": "error",
            "ename": type(e).__name__,
            "evalue": str(e),
            "traceback": [f"{type(e).__name__}: {str(e)}"]
        })
    finally:
        sys.stdout = old_stdout

# Save executed notebook
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Notebook execution complete. Saved outputs to {nb_path}.")
