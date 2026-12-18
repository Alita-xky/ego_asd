import os,re,json,subprocess
R="/home/ma-user/modelarts/user-job-dir/ego_asd"; os.chdir(R)
FINAL=[]
for r,_,fs in os.walk("code"):
    if "kernel_meta" in r or "__pycache__" in r: continue
    FINAL+=[os.path.join(r,f) for f in fs if f.endswith((".py",".sh"))]
FINAL+=["percep/seed_chain.sh","percep/after_P7.sh","zhao_env.sh","verify_1216/evalchk.sh","ego4d/env.sh","avsl_runs/ft_joint.sh"]
for d in ("ident/v1206","ident/v1206_ego4d","ident/v1208_det","ident/diag_1210","audio_only","avtracker"):
    FINAL+=[os.path.join(d,f) for f in os.listdir(d) if f.endswith((".py",".sh")) and os.path.isfile(os.path.join(d,f))]
txt={f:open(f,errors="ignore").read() for f in FINAL}
args=""
for d in ("ident/tracks","ident/v1206","ident/v1206_ego4d","ident/v1208_det","ident/seeds_1208/P7s2","ident/seeds_1208/P7s3"):
    for f in os.listdir(d):
        p=os.path.join(d,f)
        if p.endswith(".json") and os.path.getsize(p)<20000: args+=open(p).read()
txt["<saved run args>"]=args
links=subprocess.run("find . -path ./venv -prune -o -type l -printf '%l\\n'",shell=True,capture_output=True,text=True).stdout
txt["<symlinks>"]=links
alltxt=""
for top in ("ident","ec","ego4d","percep","avtracker","audio_only"):
    print("#####",top)
    for x in sorted(os.listdir(top)):
        p=os.path.join(top,x); isd=os.path.isdir(p)
        pat=re.compile(r"(?:%s|\$E|\$\{E\}|\$A)/%s(?![\w.])"%(re.escape(top),re.escape(x))) if top in("ego4d","audio_only") else re.compile(r"%s/%s(?![\w.])"%(re.escape(top),re.escape(x)))
        hit=[k.replace("code/avsl/","") for k,t in txt.items() if pat.search(t) and not k==p]
        sz=subprocess.run(["du","-sh",p],capture_output=True,text=True).stdout.split()[0]
        print(("D " if isd else "f "),x,sz,"<-"," ".join(hit)[:200])
