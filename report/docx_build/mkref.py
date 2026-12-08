import zipfile,re,sys
src,dst=sys.argv[1],sys.argv[2]
zi=zipfile.ZipFile(src); zo=zipfile.ZipFile(dst,"w",zipfile.ZIP_DEFLATED)
TNR='w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"'
def style(s,sid,fn):
    m=re.search(r'<w:style [^>]*w:styleId="%s".*?</w:style>'%sid,s,re.S); assert m,sid
    return s[:m.start()]+fn(m.group(0))+s[m.end():]
def setsz(n,bold=None,italic=None):
    def f(b):
        b=re.sub(r'<w:color [^>]*/>','<w:color w:val="000000"/>',b,flags=re.S)
        b=re.sub(r'<w:sz w:val="\d+"\s*/>',f'<w:sz w:val="{n}"/>',b); b=re.sub(r'<w:szCs w:val="\d+"\s*/>',f'<w:szCs w:val="{n}"/>',b)
        if '<w:sz ' not in b: b=b.replace('</w:rPr>',f'<w:sz w:val="{n}"/><w:szCs w:val="{n}"/></w:rPr>') if '</w:rPr>' in b else b.replace('</w:style>',f'<w:rPr><w:sz w:val="{n}"/><w:szCs w:val="{n}"/></w:rPr></w:style>')
        b=re.sub(r'<w:(b|bCs|i|iCs)\s*(w:val="[^"]*")?\s*/>','',b)
        extra=('<w:b/><w:bCs/>' if bold else '')+('<w:i/><w:iCs/>' if italic else '')
        b=b.replace('</w:rPr>',extra+'</w:rPr>',1) if extra else b
        return b
    return f
for it in zi.infolist():
    d=zi.read(it.filename)
    if it.filename=="word/styles.xml":
        s=d.decode()
        s=re.sub(r'<w:rFonts[^>]*/>',f'<w:rFonts {TNR}/>',s,flags=re.S)
        s=s.replace('<w:sz w:val="24" />\n        <w:szCs w:val="24" />','<w:sz w:val="20" />\n        <w:szCs w:val="20" />',1)
        s=s.replace('<w:spacing w:after="200" />','<w:spacing w:after="120" />',1)
        s=style(s,"BodyText",lambda b:b.replace('<w:spacing w:before="180" w:after="180" />','<w:spacing w:before="0" w:after="120" /><w:jc w:val="both"/>'))
        s=style(s,"Title",setsz(40,bold=True))
        s=style(s,"Heading1",setsz(28,bold=True)); s=style(s,"Heading2",setsz(24,bold=True))
        s=style(s,"Heading3",setsz(22,bold=True,italic=True)); s=style(s,"Heading4",setsz(20,italic=True)); s=style(s,"Heading5",setsz(20,italic=True))
        cap=lambda sid,name,kn,before,after:(f'<w:style w:type="paragraph" w:customStyle="1" w:styleId="{sid}"><w:name w:val="{name}"/><w:basedOn w:val="Normal"/><w:pPr>{"<w:keepNext/>" if kn else ""}<w:spacing w:before="{before}" w:after="{after}"/><w:jc w:val="center"/></w:pPr><w:rPr><w:i w:val="0"/><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr></w:style>')
        s=style(s,"TableCaption",lambda b:cap("TableCaption","Table Caption",True,200,60))
        s=s.replace('</w:styles>',cap("FigureCaption","Figure Caption",False,60,200)+'<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableText"><w:name w:val="Table Text"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:before="20" w:after="20"/></w:pPr><w:rPr><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr></w:style></w:styles>')
        d=s.encode()
    zo.writestr(it.filename,d)
zo.close()
