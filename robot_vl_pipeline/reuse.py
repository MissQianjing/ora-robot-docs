"""Entrypoints for existing ORA and Flora implementations."""
import argparse,json,subprocess,sys,os
from .integrations.existing import align,import_flora,flora_command,ORA,FLORA
def main():
    if sys.argv[1:2]==["flora"]:
        env=os.environ.copy()
        env.setdefault("FLORA_MODEL_CACHE",str(FLORA.parent.parent.parent/"model_cache"))
        subprocess.run(flora_command(sys.argv[2:]),env=env,check=True)
        return
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("ora-align");a.add_argument("source");a.add_argument("output");a.add_argument("--python")
    f=sub.add_parser("import-flora");f.add_argument("--episode",required=True);f.add_argument("--annotation",required=True);f.add_argument("--output",required=True);f.add_argument("--offset-s",type=float,required=True)
    sub.add_parser("flora",help="Run NVIDIA Flora infer.py with original arguments")
    sub.add_parser("paths")
    args=p.parse_args()
    if args.mode=="paths":print(json.dumps(dict(ora=str(ORA),flora=str(FLORA)),indent=2))
    elif args.mode=="ora-align":
        opts={"python":args.python} if args.python else {}
        align(args.source,args.output,**opts)
    else:
        row=import_flora(args.episode,args.annotation,args.output,args.offset_s);print("Imported segments",len(row["segments"]))
if __name__=="__main__":main()
