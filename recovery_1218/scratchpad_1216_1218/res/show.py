import json,sys
def sh(o,ind=0,maxd=4,maxn=14):
    p=' '*ind
    if isinstance(o,dict):
        fl={k:v for k,v in o.items() if not isinstance(v,(dict,list))}
        if fl: print(p+' '.join(f'{k}={v:.4g}' if isinstance(v,float) else f'{k}={str(v)[:60]}' for k,v in list(fl.items())[:40]))
        n=0
        for k,v in o.items():
            if isinstance(v,(dict,list)):
                n+=1
                if n>maxn: print(p+'...'); break
                if isinstance(v,list) and (not v or not isinstance(v[0],(dict,list))): print(p+f'{k}: {str(v[:10])[:140]}')
                elif maxd>0: print(p+f'[{k}]'); sh(v,ind+1,maxd-1,maxn)
                else: print(p+f'[{k}] ...')
    elif isinstance(o,list):
        for x in o[:maxn]: sh(x,ind,maxd-1,maxn)
    else: print(p+str(o)[:100])
for f in sys.argv[1:]:
    print('###',f); sh(json.load(open(f)))
