"""Download the pinned original ModelScope checkpoint used by TI2V-Zero."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

root=Path(__file__).resolve().parents[1]
repo='damo-vilab/modelscope-damo-text-to-video-synthesis'
revision='be1226886fc784c82239d75da687258d78cfd3bd'
folder=root/'weights/modelscope'
snapshot_download(repo,revision=revision,local_dir=folder,
                  allow_patterns=['configuration.json','*.pth','*.bin'],max_workers=3)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
(folder/'provenance.json').write_text(json.dumps(dict(repository=repo,revision=revision,
    files={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='provenance.json'}),indent=2)+'\n')
print(folder,flush=True)
