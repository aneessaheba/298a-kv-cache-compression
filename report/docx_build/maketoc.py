import re,sys,subprocess,json
md=open(sys.argv[1]).read().split("\n"); pdf=sys.argv[2]; check=len(sys.argv)>3
heads=[]
for l in md:
    m=re.match(r"^(#{1,3}) (.+)$",l)
    if not m: continue
    lvl=len(m.group(1)); t=m.group(2).strip()
    if lvl==3 and not re.match(r"\d",t): continue
    heads.append((lvl,t))
pages={}
if pdf!="none":
    n=int(re.search(r"Pages:\s+(\d+)",subprocess.run(["pdfinfo",pdf],capture_output=True,text=True).stdout).group(1))
    txt=[re.sub(r"\s+"," ",subprocess.run(["pdftotext","-f",str(p),"-l",str(p),"-layout",pdf,"-"],capture_output=True,text=True).stdout) for p in range(1,n+1)]
    raw=[subprocess.run(["pdftotext","-f",str(p),"-l",str(p),pdf,"-"],capture_output=True,text=True).stdout.split("\n") for p in range(1,n+1)]
    start=next(p for p in range(n) if any(x.strip()=="References" for x in raw[p]))+1
    for lvl,t in heads:
        key=re.sub(r"\s+"," ",t)
        for p in range(start,n):
            # heading must be a line of its own, and not on the contents page
            if any(re.sub(r"\s+"," ",x).strip()==key for x in raw[p]) or key in re.sub(r"\s+"," "," ".join(raw[p])):
                pages[t]=p+1; start=p; break
if check:
    old=json.load(open("pages.json")); print("stable" if old==pages else "CHANGED", len(pages),"of",len(heads)); sys.exit(0)
json.dump(pages,open("pages.json","w"))
PB='```{=openxml}\n<w:p><w:pPr><w:pageBreakBefore/><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/></w:pPr></w:p>\n```'
rows=[PB,"","# Contents","","| Section | Page |","|:---|---:|"]
for lvl,t in heads:
    lab=("**"+t+"**") if lvl==1 else (" "*(lvl-1)+t)
    rows.append(f"| {lab} | {pages.get(t,'00')} |")
rows+=["",PB,"",""]
i=md.index("# Abstract")
open("with_toc.md","w").write("\n".join(md[:i]+rows+md[i:]))
