"""Zip a fixture folder into an EPUB (the repo ignores *.epub, so fixtures are kept unzipped)."""
import sys
import zipfile
from pathlib import Path


def build(src_dir, out_path):
    src_dir, out_path = Path(src_dir), Path(out_path)
    with zipfile.ZipFile(out_path, 'w') as z:
        z.write(src_dir / 'mimetype', 'mimetype', compress_type=zipfile.ZIP_STORED)
        for f in sorted(src_dir.rglob('*')):
            if f.is_file() and f.name != 'mimetype':
                z.write(f, f.relative_to(src_dir).as_posix(), compress_type=zipfile.ZIP_DEFLATED)
    return out_path


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2])
