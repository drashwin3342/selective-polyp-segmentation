"""Unpack the official PraNet TrainDataset.zip and TestDataset.zip into data/ in the layout run_all_gpu.py expects.

  python upgrade/prepare_pranet_data.py --train %USERPROFILE%/Downloads/TrainDataset.zip \
      --test %USERPROFILE%/Downloads/TestDataset.zip --data data

Result:
  data/TrainDataset/{images,masks}                       1,450 pairs (900 Kvasir-SEG + 550 CVC-ClinicDB)
  data/TestDataset/<set>/{images,masks}                  Kvasir 100, CVC-ClinicDB 62, CVC-ColonDB 380,
                                                         ETIS-LaribPolypDB 196, CVC-300 60
Folders named image/mask are renamed to images/masks. Existing files are left in place.
"""
import argparse
import zipfile
from pathlib import Path, PurePosixPath

EXPECTED = {'TrainDataset': 1450, 'Kvasir': 100, 'CVC-ClinicDB': 62, 'CVC-ColonDB': 380,
            'ETIS-LaribPolypDB': 196, 'CVC-300': 60}
EXT = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')


def unpack(zpath, data, top):
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            parts = [p for p in PurePosixPath(info.filename).parts if p not in ('', '.', '..')]
            if info.is_dir() or not parts or '__MACOSX' in parts or not parts[-1].lower().endswith(EXT):
                continue
            if top not in parts:
                continue
            parts = parts[parts.index(top):]
            parts = ['images' if p == 'image' else 'masks' if p == 'mask' else p for p in parts]
            dest = data.joinpath(*parts)
            if not dest.resolve().is_relative_to(data.resolve()):
                raise ValueError(f'unsafe path in archive: {info.filename}')
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(info))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--test', type=Path, required=True)
    p.add_argument('--data', type=Path, default=Path('data'))
    a = p.parse_args()
    a.data.mkdir(parents=True, exist_ok=True)
    unpack(a.train, a.data, 'TrainDataset')
    unpack(a.test, a.data, 'TestDataset')
    ok = True
    for name, n in EXPECTED.items():
        d = a.data / 'TrainDataset' if name == 'TrainDataset' else a.data / 'TestDataset' / name
        ni = len([f for f in (d / 'images').glob('*') if f.suffix.lower() in EXT]) if (d / 'images').exists() else 0
        nm = len([f for f in (d / 'masks').glob('*') if f.suffix.lower() in EXT]) if (d / 'masks').exists() else 0
        flag = 'ok' if ni == nm == n else 'CHECK'
        ok &= flag == 'ok'
        print(f'{name:20s} images {ni:5d} masks {nm:5d} expected {n:5d}  {flag}')
    print('all sets complete' if ok else 'some sets differ from the expected counts')


if __name__ == '__main__':
    main()
