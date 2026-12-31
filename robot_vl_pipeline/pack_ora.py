"""Build and verify before publishing a portable archive. No training."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,json,zipfile
from .ora_documents import export,require
from .verify_ora_documents import verify

def package(src,review,dest):
    require(not dest.exists(),'use a fresh archive name')
    with TemporaryDirectory() as tmp:
        work=Path(tmp)/'ora_documents'
        export(src,work,json.loads(review.read_text()))
        verify(work,src/'proprio_stats.h5')
        (work/'README.txt').write_text(
            'ORA repro documents.jsonl — AgiBotWorld Alpha\n'
            'Use the extracted folder as the media and observation root.\n'
            'Native flange pose (metres, rot6d). Gripper measurement in mm; command 0 open, 1 closed.\n'
            'No YAM calibration or training performed. Inspect review.json for language coverage.\n'
            'Do not split this episode across training and evaluation.\n')
        partial=dest.with_suffix('.zip.partial')
        with zipfile.ZipFile(partial,'x') as z:
            for path in sorted(work.rglob('*')):
                if path.is_file(): z.write(path,path.relative_to(work.parent))
        with zipfile.ZipFile(partial) as z:
            require(z.testzip() is None,'archive CRC failed')
        partial.rename(dest)
        print(dest,dest.stat().st_size)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','review','dest'):p.add_argument(k,type=Path)
    a=p.parse_args()
    package(a.source.resolve(),a.review.resolve(),a.dest.resolve())
