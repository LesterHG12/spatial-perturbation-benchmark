"""Build a self-contained Colab runner for the frozen Mouse 2 reference model."""
import base64
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "src/ref_spatial_vae.py",
    "src/train_ref_spatial_vae.py",
    "src/score_ref_spatial_vae_t10.py",
    "src/phase2_runtime.py",
    "src/t05_train_observational_models.py",
    "src/t06_predict_counterfactuals.py",
    "src/t10_cis_pilot.py",
)


def code(source):
    compile(source, "<Colab cell>", "exec")
    return {"cell_type": "code", "metadata": {}, "source": source.splitlines(keepends=True),
            "outputs": [], "execution_count": None}


previous = json.loads((ROOT / "spatial_phase4_t10_colab_score.ipynb").read_text(encoding="utf-8"))
setup = next("".join(cell["source"]) for cell in previous["cells"] if cell["cell_type"] == "code")
package = io.BytesIO()
with ZipFile(package, "w", ZIP_DEFLATED) as bundle:
    for relative in FILES:
        source = (ROOT / relative).read_bytes()
        compile(source, relative, "exec")
        bundle.writestr(relative, source)

install = """from base64 import b64decode
from io import BytesIO
from zipfile import ZipFile

with ZipFile(BytesIO(b64decode(PACKAGE))) as bundle:
    assert set(bundle.namelist()) == set(FILES)
    for name in FILES:
        (work / name).write_bytes(bundle.read(name))

run_dir = fit_folder / 'refspatialvae_mouse2'
run_dir.mkdir(exist_ok=True)

def run_logged(log_name, *args):
    with (run_dir / log_name).open('a', encoding='utf-8') as log:
        with subprocess.Popen([str(python), '-u', *args], cwd=work, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace') as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise RuntimeError(f'Run failed. See {run_dir / log_name}')

print('Reference VAE code installed. Run directory:', run_dir)
"""
install = "\n".join([
    "PACKAGE = " + repr(base64.b64encode(package.getvalue()).decode("ascii")),
    "FILES = " + repr(FILES), install,
])

train = """run_logged('training.log', '-m', 'src.train_ref_spatial_vae',
           '--run-dir', str(run_dir), '--epochs', '100', '--batch-size', '256')
"""
evaluate = """run_logged('prediction.log', '-m', 'src.t06_predict_counterfactuals',
           '--heldout', 'GSM9659883', '--model', 'refspatialvae',
           '--batch-size', '96', '--tcis-pilot-dir', str(fit_folder),
           '--ref-run-dir', str(run_dir))
run_logged('scoring.log', '-m', 'src.score_ref_spatial_vae_t10',
           '--run-dir', str(run_dir))
"""
export = """from google.colab import files

result_archive = run_dir / 'refspatialvae_t10_results.zip'
export_names = (
    'refspatialvae_GSM9659883.pt', 'training_audit.json', 'training_history.json',
    'prediction_audit.json', 't10_reference_result.json',
    'refspatialvae_hard_zero_scores.csv', 'refspatialvae_t10_scores.csv',
    'training.log', 'prediction.log', 'scoring.log',
)
with ZipFile(result_archive, 'w') as bundle:
    for name in export_names:
        bundle.write(run_dir / name, arcname=name)
print('Saved to:', result_archive)
files.download(str(result_archive))
"""

notebook = {
    "nbformat": 4, "nbformat_minor": 0, "metadata": previous["metadata"],
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Train RefSpatialVAE and complete its T10 comparison\n",
            "Use a GPU runtime and run the cells in order. On a fresh runtime, setup restores phase3_payload.tar.gz and installs the environment. The notebook uses the saved T10 fit in Drive.\n",
            "The reference model uses the frozen graph in phase2_input.h5. It derives the training and validation roots from the sealed split and does not require the earlier training graph archives.\n",
            "Training resumes from the last saved epoch when you rerun this notebook. The scoring cell runs after the validation reconstruction gate passes.\n",
            "The output archive contains the checkpoint, training and inference audits, and score tables. Full receiver predictions remain in Drive.",
        ]},
        code(setup), code(install), code(train), code(evaluate), code(export),
    ],
}
destination = ROOT / "spatial_phase4_refspatialvae_t10.ipynb"
destination.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
print(destination)
