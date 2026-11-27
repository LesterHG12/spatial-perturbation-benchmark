import json
from pathlib import Path

path = Path('spatial_phase4_scprior_input_audit.ipynb')
notebook = json.loads(path.read_text(encoding='utf-8'))
for cell in notebook['cells']:
    source = ''.join(cell.get('source', []))
    if "row[2].lower() == 'gene expression'" not in source:
        continue
    lines = source.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if 'if re.search(' in line and 'joined' in line:
            lines[i] = "                if re.search(r'guide|sgRNA|gRNA|mSafe|unassigned', joined, re.I):\n"
        if "row[2].lower() == 'gene expression'" in line:
            lines[i] = ''
            assert lines[i + 1].strip() == 'continue'
            lines[i + 1] = ''
    source = ''.join(lines).replace('gse274058_feature_audit.json', 'gse274058_feature_audit_v2.json').replace('gse274058_feature_summary.csv', 'gse274058_feature_summary_v2.csv')
    compile(source, 'audit', 'exec')
    cell['source'] = source.splitlines(keepends=True)
    break
else:
    raise ValueError('Original audit condition not found')
path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print('Corrected audit notebook; syntax verified')
