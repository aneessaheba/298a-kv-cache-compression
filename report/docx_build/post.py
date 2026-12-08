import zipfile,re,sys,shutil,os
f=sys.argv[1]; tmp=f+".tmp"
zi=zipfile.ZipFile(f); zo=zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED)
for it in zi.infolist():
    if it.filename.endswith("/"): continue
    d=zi.read(it.filename)
    if it.filename=="word/document.xml":
        s=d.decode()
        def tbl(m):
            t=m.group(0)
            t=t.replace('<w:pStyle w:val="Compact" />','<w:pStyle w:val="TableText" />').replace('<w:pStyle w:val="Compact"/>','<w:pStyle w:val="TableText"/>')
            t=re.sub(r'<w:tr>(?!<w:trPr>)','<w:tr><w:trPr><w:cantSplit/></w:trPr>',t)
            t=re.sub(r'<w:tr><w:trPr>(?!<w:cantSplit/>)','<w:tr><w:trPr><w:cantSplit/>',t)
            return t
        s,n=re.subn(r'<w:tbl>.*?</w:tbl>',tbl,s,flags=re.S)
        def para(m):
            p=m.group(0)
            if '<w:drawing>' not in p or '<w:tbl>' in p: return p
            if '<w:pPr>' in p: return p.replace('<w:pPr>','<w:pPr><w:keepNext/><w:jc w:val="center"/>',1) if '<w:jc ' not in p else p
            return re.sub(r'(<w:p(?: [^>]*)?>)',r'\1<w:pPr><w:keepNext/><w:jc w:val="center"/></w:pPr>',p,count=1)
        s=re.sub(r'<w:p(?: [^>]*)?>(?:(?!</w:p>).)*</w:p>',para,s,flags=re.S)
        print("tables",n, "TableText",s.count('"TableText"'))
        d=s.encode()
    zo.writestr(it.filename,d)
zo.close(); os.replace(tmp,f)
