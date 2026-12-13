"""Export the 1,608 PolypGen validation frames as full-resolution PNG image/mask pairs.

Input: the split tar parts of the processed PolypGen mirror (EmpyreanCz/PolypGen2021-processed,
revision 50abe2e422) that `src/external_fetch.py` downloads into `<run>/data/pg_parts/`. The parts
are named by byte offset (0, 16000000, 32000000, ...).

Output: `<out>/images/<id>.png` (RGB, unchanged reference frame) and `<out>/masks/<id>.png`
(0/255, the green channel of the target thresholded at 128, as in `src/external_data.py`).
These folders are what `upgrade/scores.py` and `upgrade/run_all_gpu.py` read as `data/PolypGen`.

    python upgrade/export_polypgen.py --parts runs/review/data/pg_parts --out data/PolypGen
"""
import argparse, io, json, tarfile
from pathlib import Path
import numpy as np
from PIL import Image

STEP = 16000000


class Parts:
    """Read consecutive tar parts as one stream."""
    def __init__(self, root):
        self.root, self.offset, self.f = Path(root), 0, None

    def read(self, n):
        out = b''
        while len(out) < n:
            if self.f is None:
                part = self.root / str(self.offset)
                if not part.is_file():
                    break
                self.f, self.offset = part.open('rb'), self.offset + STEP
            buf = self.f.read(n - len(out))
            if not buf:
                self.f.close()
                self.f = None
                continue
            out += buf
        return out


def pairs(root):
    expected, targets = set(), {}
    with tarfile.open(fileobj=Parts(root), mode='r|') as a:
        for m in a:
            path = Path(m.name)
            if path.name == 'split.json':
                expected = {k for k, v in json.load(a.extractfile(m)).items() if v == 'validation'}
            if '/validation/' not in m.name or not m.isfile() or path.suffix != '.png':
                continue
            if path.parent.name == 'targets':
                targets[path.stem] = a.extractfile(m).read()
            elif path.parent.name == 'references':
                yield path.stem, a.extractfile(m).read(), targets.pop(path.stem)
                expected.discard(path.stem)
                if not expected:
                    break
    if expected or targets:
        raise SystemExit(f'Incomplete archive: {len(expected)} frames and {len(targets)} masks unmatched')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--parts', required=True, help='folder holding the tar parts 0, 16000000, ...')
    p.add_argument('--out', default='data/PolypGen')
    a = p.parse_args()
    out = Path(a.out)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'masks').mkdir(parents=True, exist_ok=True)
    n = pos = 0
    for key, x, y in pairs(a.parts):
        image = Image.open(io.BytesIO(x)).convert('RGB')
        mask = Image.open(io.BytesIO(y)).convert('RGB').getchannel('G')
        if image.size != mask.size:
            raise SystemExit(f'size mismatch for {key}: {image.size} vs {mask.size}')
        m = (np.asarray(mask) >= 128).astype(np.uint8) * 255
        image.save(out / 'images' / f'{key}.png')
        Image.fromarray(m).save(out / 'masks' / f'{key}.png')
        n += 1
        pos += int(m.any())
    print(f'wrote {n} pairs to {out} ({pos} with a non-empty mask)')


if __name__ == '__main__':
    main()
