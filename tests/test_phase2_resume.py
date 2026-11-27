"""Cross-interpreter and change-detection checks for retained model provenance."""
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from src.phase2_resume import method_hash


ROOT=Path(__file__).resolve().parents[1]


class CheckpointFingerprint(unittest.TestCase):
    def setUp(self):
        self.source=(ROOT/"src/phase2_models.py").read_text(encoding="utf-8")

    def test_both_python_versions_agree_on_all_model_fingerprints(self):
        if not shutil.which("py"):self.skipTest("Windows Python launcher unavailable")
        code="from pathlib import Path; from src.phase2_resume import method_hash; s=Path('src/phase2_models.py').read_text(encoding='utf-8'); print(';'.join(method_hash(s,k) for k in ['cellina_mlp','cellina_gat','spatialprop']))"
        expected=";".join(method_hash(self.source,kind) for kind in ["cellina_mlp","cellina_gat","spatialprop"])
        for version in ["-3.12","-3.13"]:
            result=subprocess.run(["py",version,"-c",code],cwd=ROOT,capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(result.stdout.strip(),expected)

    def test_line_endings_are_normalized(self):
        self.assertEqual(method_hash(self.source,"cellina_mlp"),method_hash(self.source.replace("\n","\r\n"),"cellina_mlp"))

    def test_retained_cellina_computation_changes_are_rejected(self):
        changed=self.source.replace('n_latent=32','n_latent=31')
        self.assertNotEqual(method_hash(self.source,"cellina_mlp"),method_hash(changed,"cellina_mlp"))

    def test_spatialprop_only_change_does_not_invalidate_cellina(self):
        changed=self.source.replace('return self.module(lognorm.float(),adjacency,batch,center_cell_idx=center)',
                                    'return self.module(lognorm.float()+1,adjacency,batch,center_cell_idx=center)')
        self.assertNotEqual(method_hash(self.source,"spatialprop"),method_hash(changed,"spatialprop"))
        self.assertEqual(method_hash(self.source,"cellina_gat"),method_hash(changed,"cellina_gat"))


if __name__=="__main__":unittest.main()
