import json,sys,glob
def g(d):
    # find dict with HOTA keys
    if isinstance(d,dict):
        if 'HOTA' in d: return d
        for k in ('20','metrics','result','all'):
            if k in d:
                r=g(d[k]); 
                if r: return r
        for v in d.values():
            r=g(v)
            if r: return r
    return None
for f in sys.argv[1:]:
    d=json.load(open(f))
    out={}
    def walk(o,p):
        if isinstance(o,dict):
            for k,v in o.items(): walk(v,p+[k])
        elif isinstance(o,(int,float)) and p and p[-1] in ('HOTA','DER','IDF1') and (len(p)<2 or p[-2] in ('all','visible','offscreen','on_and_off','multi','reentry') or p[-1]=='DER' or p[-1]=='IDF1'):
            out['.'.join(str(x) for x in p)]=round(o,2)
    walk(d,[])
    print(f.split('/')[-1][:48].ljust(50), {k:v for k,v in out.items() if k.startswith('20.') or k.startswith('DER') or k.startswith('IDF1') or k.startswith('metrics') or not any(k.startswith(x+'.') for x in ('10','30'))} )
