"""Prepare isolated exploratory prediction and scoring scripts for Colab."""
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
prediction = (root / "src/t06_predict_counterfactuals.py").read_text(encoding="utf-8")
prediction = prediction.replace(
    "from src.t10_cis_pilot import pilot_sender_states",
    "from src.scprior_cis import sender_states as pilot_sender_states",
)
prediction = prediction.replace("outputs/t10_pilot_receiver_deltas", "outputs/scprior_receiver_deltas")
prediction = prediction.replace("T10_pilot_prediction", "scprior_exploratory_prediction")
prediction = prediction.replace(
    '"all_17_targeting_loci_predicted":not bool(args.tcis_pilot_dir)',
    '"all_17_targeting_loci_predicted":len(set(labels[selected_cases]) - {"safe_harbour_ntc"}) == 17',
)

scoring = (root / "src/t10_score_cis_pilot.py").read_text(encoding="utf-8")
scoring = scoring.replace(
    "from src.t10_cis_pilot import COVERED_LOCI, METHOD",
    'from src.scprior_cis import METHOD\nCOVERED_LOCI = set(json.loads((ROOT / "outputs/primary_evaluation_loci.json").read_text())["all_loci"])',
)
scoring = scoring.replace("outputs/t10_pilot_receiver_deltas", "outputs/scprior_receiver_deltas")
scoring = scoring.replace('"t10_pilot_receiver_deltas"', '"scprior_receiver_deltas"')
scoring = scoring.replace("assert len(table) == 2 * len(MODEL_VARIANTS[args.model])", "assert len(table) == len(COVERED_LOCI) * len(MODEL_VARIANTS[args.model])")
scoring = scoring.replace("t10_pilot_{args.model}_spatial_scores.csv", "scprior_{args.model}_spatial_scores.csv")

for source in (prediction, scoring):
    compile(source, "<generated>", "exec")
bundle = root / "scprior_colab_scripts.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.write(root / "src/scprior_cis.py", "src/scprior_cis.py")
    archive.writestr("src/scprior_predict.py", prediction)
    archive.writestr("src/scprior_score.py", scoring)
print(bundle)

masked_prediction = prediction.replace(
    "from src.scprior_cis import sender_states as pilot_sender_states",
    "from src.scprior_collectri import sender_states as pilot_sender_states",
).replace("scprior_receiver_deltas", "scprior_collectri_receiver_deltas")
masked_scoring = (root / "src/t10_score_cis_pilot.py").read_text(encoding="utf-8")
masked_scoring = masked_scoring.replace(
    "from src.t10_cis_pilot import COVERED_LOCI, METHOD",
    'from src.scprior_collectri import METHOD\nCOVERED_LOCI = {"Olig2", "Srf"}',
).replace("t10_pilot_receiver_deltas", "scprior_collectri_receiver_deltas")
masked_scoring = masked_scoring.replace(
    "t10_pilot_{args.model}_spatial_scores.csv",
    "scprior_collectri_{args.model}_spatial_scores.csv",
)
for source in (masked_prediction, masked_scoring):
    compile(source, "<generated>", "exec")
bundle = root / "scprior_collectri_colab_scripts.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.write(root / "src/scprior_cis.py", "src/scprior_cis.py")
    archive.write(root / "src/scprior_collectri.py", "src/scprior_collectri.py")
    archive.writestr("src/scprior_collectri_predict.py", masked_prediction)
    archive.writestr("src/scprior_collectri_score.py", masked_scoring)
print(bundle)
