"""Build the standalone T11 notebook using the existing Colab Drive layout."""
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "t11_mouse2_inputs.npz"
SOURCES = (
    "prepare_t11_inputs.py", "t11_models.py", "train_t11.py", "evaluate_t11.py",
    "summarize_t11.py", "t11_preflight.py", "phase2_runtime.py", "ref_spatial_vae.py",
    "train_ref_spatial_vae.py", "t05_train_observational_models.py", "t10_cis_pilot.py",
)
reference = json.loads((ROOT / "spatial_phase4_t10_colab_score.ipynb").read_text(encoding="utf-8"))
setup = next("".join(cell["source"]) for cell in reference["cells"] if cell["cell_type"] == "code")


def cell(source):
    compile(source, "<T11 Colab cell>", "exec")
    return {"cell_type": "code", "metadata": {}, "source": source.splitlines(keepends=True),
            "outputs": [], "execution_count": None}


package = io.BytesIO()
with ZipFile(package, "w", compression=ZIP_DEFLATED) as bundle:
    for name in SOURCES:
        source = ROOT / "src" / name
        compile(source.read_bytes(), str(source), "exec")
        bundle.write(source, arcname="src/" + name)

install = """from base64 import b64decode
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
from google.colab import files

with ZipFile(BytesIO(b64decode(PACKAGE))) as bundle:
    assert set(bundle.namelist()) == {'src/' + name for name in SOURCES}
    for name in SOURCES:
        (work / 'src' / name).write_bytes(bundle.read('src/' + name))

reference_dir = fit_folder / 'refspatialvae_mouse2'
assert (reference_dir / 'refspatialvae_GSM9659883.pt').is_file(), 'The completed T10 reference checkpoint is missing.'
assert (reference_dir / 'training_audit.json').is_file(), 'The T10 reference training audit is missing.'
run_dir = fit_folder / 't11_mouse2'
run_dir.mkdir(exist_ok=True)
input_file = run_dir / 't11_mouse2_inputs.npz'
if not input_file.is_file():
    print('Select t11_mouse2_inputs.npz from your computer.', flush=True)
    uploaded = files.upload()
    packet = uploaded.get(input_file.name)
    if packet is None or hashlib.sha256(packet).hexdigest() != INPUT_SHA256:
        raise ValueError('The uploaded T11 input file is missing or does not match the expected checksum.')
    temporary = input_file.with_suffix('.tmp')
    temporary.write_bytes(packet)
    temporary.replace(input_file)
assert hashlib.sha256(input_file.read_bytes()).hexdigest() == INPUT_SHA256

def run_logged(filename, *args):
    with (run_dir / filename).open('a', encoding='utf-8') as log:
        with subprocess.Popen([str(python), '-u', *args], cwd=work, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace') as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise RuntimeError(f'Run failed. See {run_dir / filename}')

run_logged('preflight.log', '-m', 'src.t11_preflight', '--reference-dir', str(reference_dir),
           '--fit-dir', str(fit_folder))
"""
install = "\n".join([
    "PACKAGE = " + repr(base64.b64encode(package.getvalue()).decode("ascii")),
    "SOURCES = " + repr(SOURCES),
    "INPUT_SHA256 = " + repr(hashlib.sha256(INPUT.read_bytes()).hexdigest()),
    install,
])

train = """# Completed trials are reused. An interrupted trial resumes from its last epoch.
model_name = MODEL
batch_size = '96' if model_name == 'cellina_gat' else '256'
for penalty in ('0.1', '1.0', '5.0'):
    print(f'{model_name}, lambda_orth={penalty}', flush=True)
    run_logged(f'train_{model_name}_{penalty}.log', '-m', 'src.train_t11',
               '--model', model_name, '--penalty', penalty, '--inputs', str(input_file),
               '--reference-dir', str(reference_dir), '--run-dir', str(run_dir),
               '--batch-size', batch_size)
run_logged(f'eval_{model_name}.log', '-m', 'src.evaluate_t11',
           '--model', model_name, '--inputs', str(input_file),
           '--reference-dir', str(reference_dir), '--fit-dir', str(fit_folder),
           '--run-dir', str(run_dir), '--batch-size', '96')
"""

export = """run_logged('summary.log', '-m', 'src.summarize_t11', '--run-dir', str(run_dir))
import json

archive = run_dir / 't11_results.zip'
names = [run_dir / name for name in (
    'ablation_step2_deconfound.parquet', 'paired_comparisons.csv', 't11_gate.json',
)]
for model_name in ('cellina_mlp', 'cellina_gat', 'refspatialvae'):
    folder = run_dir / model_name
    audit = json.loads((folder / 'evaluation_audit.json').read_text())
    names.extend(folder / name for name in ('scores.csv', 'spectral.csv', 'evaluation_audit.json'))
    names.append(folder / audit['selected_trial'] / 'best.pt')
    for trial in ('lambda_0.1', 'lambda_1', 'lambda_5'):
        names.extend(folder / trial / name for name in ('audit.json', 'history.json'))
names.extend(run_dir.glob('*.log'))
with ZipFile(archive, 'w', ZIP_DEFLATED) as bundle:
    for path in names:
        bundle.write(path, arcname=str(path.relative_to(run_dir)))
print('Saved:', archive)
files.download(str(archive))
"""

notebook = {
    "nbformat": 4, "nbformat_minor": 0, "metadata": reference["metadata"],
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# T11 macro-anatomical deconfounding\n",
            "Use a GPU runtime. Run setup and upload the input packet when prompted. ",
            "Run the three model cells in order. Training resumes per epoch from Drive.\n",
            "The notebook reuses the Phase 3 payload, the T10 pilot fit, and the T10 reference checkpoint. ",
            "The three orthogonality weights are selected on clean validation reconstruction.\n",
            "T11 exports the measured ablation and its pass/fail result. Keep T12 pending if the drift gate fails.",
        ]},
        cell(setup), cell(install),
        *[cell('MODEL = ' + repr(model) + "\n" + train)
          for model in ("cellina_mlp", "cellina_gat", "refspatialvae")],
        cell(export),
    ],
}
path = ROOT / "spatial_phase4_t11_colab.ipynb"
path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
print(path)
