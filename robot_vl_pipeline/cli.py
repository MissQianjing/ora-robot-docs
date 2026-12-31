import argparse,json
from pathlib import Path
from .runner import run
from .demo import create

def main():
    cli=argparse.ArgumentParser(description="Robot episodes to VL documents")
    sub=cli.add_subparsers(dest="command",required=True)
    demo=sub.add_parser("demo");demo.add_argument("--directory",type=Path,required=True)
    pipe=sub.add_parser("run")
    pipe.add_argument("--episode",type=Path,required=True);pipe.add_argument("--output",type=Path,required=True)
    pipe.add_argument("--reference");pipe.add_argument("--keyframes",type=int,default=4)
    pipe.add_argument("--tolerance-ms",type=float,default=50)
    a=cli.parse_args()
    if a.command=="demo":
        manifest=create(a.directory)
        report=run(manifest,a.directory/"output")
    else:report=run(a.episode,a.output,a.reference,a.keyframes,a.tolerance_ms/1000)
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
