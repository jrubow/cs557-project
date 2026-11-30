"""Build a one-page, exact A1 portrait PDF with embedded fonts and vector plots.

Requires reportlab and pypdf. Run analyze_poster.py first using the training Python.
"""
import argparse
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.graphics import renderPDF

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "reports/poster-20261129"
W,H=594/25.4*72,841/25.4*72
M=65
GAP=60
CW=(W-2*M-GAP)/2
RIGHT=M+CW+GAP
INK="#20333D"; MUTED="#52636C"; GREEN="#326D44"; BLUE="#166D86"; LINE="#D8E1E4"
FONT_ROOT=Path("C:/Windows/Fonts")
for name,file in [("Arial","arial.ttf"),("Arial-Bold","arialbd.ttf"),("Arial-Italic","ariali.ttf")]:
    pdfmetrics.registerFont(TTFont(name,str(FONT_ROOT/file)))
pdfmetrics.registerFontFamily("Arial",normal="Arial",bold="Arial-Bold",italic="Arial-Italic",boldItalic="Arial-Bold")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft",action="store_true",help="Layout preview before transfer experiment completes")
    args=parser.parse_args()
    data=json.loads((OUT / "analysis-summary.json").read_text())
    if not args.draft and not data["equipment"]:
        parser.error("Final poster requires the completed equipment experiment")
    buffer=io.BytesIO()
    c=canvas.Canvas(buffer,pagesize=(W,H))
    c.setTitle("Learning to Survive: Reinforcement Learning for Minecraft Combat")
    c.setAuthor("Yuyang Chen; Josh Rubow; Saket Iyengar; Michael Crothers")
    c.setSubject("CS557 research poster | A1 portrait | November 2026")
    boxes=[]; figures=[]
    def rect(x,top,width,height,color):
        c.setFillColor(HexColor(color)); c.rect(x,H-top-height,width,height,stroke=0,fill=1)
    def line(x,top,width,color=LINE):
        c.setStrokeColor(HexColor(color));c.setLineWidth(1);c.line(x,H-top,x+width,H-top)
    def text(value,x,top,size=23,bold=False,color=INK):
        c.setFillColor(HexColor(color));c.setFont("Arial-Bold" if bold else "Arial",size)
        c.drawString(x,H-top-size*.82,value)
    def para(value,x,top,width=CW,size=23,leading=30,max_h=None,color=INK):
        p=Paragraph(value,ParagraphStyle("body",fontName="Arial",fontSize=size,leading=leading,textColor=HexColor(color)))
        _,height=p.wrap(width,H)
        if max_h is not None and height>max_h+.1:
            raise ValueError(f"Text overflow ({height}>{max_h}): {value[:75]}")
        if top+height>H-M: raise ValueError("Text below printable margin")
        p.drawOn(c,x,H-top-height)
        boxes.append(dict(text=value,x=x,top=top,width=width,height=height,size=size))
        return height
    def section(k,title,x,top):
        text(k,x,top,18,True,GREEN)
        text(title,x,top+28,32,True)
        line(x,top+72,CW)
    def chart(name,x,top,height):
        path=OUT / "figures" / f"{name}.pdf"
        if path.exists(): figures.append((path,x,top,CW,height))
        elif not args.draft: raise FileNotFoundError(path)
        else:
            rect(x,top,CW,height,"#F1F4F4")
            para("Equipment evaluation in progress.<br/>Final values will be inserted after validation.",x+30,top+90,CW-60,size=24)

    rect(0,0,W,18,GREEN)
    text("CS557  /  REINFORCEMENT LEARNING  /  NOVEMBER 2026",M,55,19,True,GREEN)
    text("Learning to Survive",M,102,76,True)
    text("Reinforcement Learning for Minecraft Combat",M,190,51,True)
    text("Yuyang Chen   |   Josh Rubow   |   Saket Iyengar   |   Michael Crothers",M,267,28)
    text("Controlled combat. Three training seeds. Fresh tests. Observable behavior.",M,315,25,color=MUTED)
    rect(M,374,W-2*M,133,"#EAF2EB")
    text("THE MAIN RESULT",M+24,393,18,True,GREEN)
    text("16% five-wave completion",M+24,427,40,True,GREEN)
    para("24 / 150 reserved-test episodes across three seeds.<br/><b>3.89 / 5 waves</b> on average, versus <b>2.79</b> for the 2M parents.",
         M+650,405,W-2*M-680,size=25,leading=34,max_h=95)

    section("01 / TASK","Can a small policy learn combat?",M,550)
    para("A PPO agent [1, 2] fights real Minecraft zombies through CraftGround [3]. Five waves contain 1, 2, 3, 4 and 5 enemies: <b>15 kills to win</b>. Health carries between waves; the agent starts each episode at 20 HP.",M,642,max_h=150)
    c.drawImage(str(OUT/"arena-frame.jpg"),M,H-803-240,width=320,height=240)
    para("<b>Observe</b><br/>Health, position, orientation, five enemy slots; four-step history.<br/><br/><b>Act every 4 ticks</b><br/>Move, strafe, aim, jump, sprint, attack.<br/><br/><b>Learn</b><br/>PPO; 2 x 128 units; 156 input values.",M+345,803,CW-345,size=22,leading=26,max_h=260)
    para("Selected development frame: wave 4. The policy receives structured values, not this image. Iron sword and armor; no natural regeneration; normal difficulty.",M,1070,size=20,leading=26,max_h=80,color=MUTED)

    section("02 / DESIGN","Separate reward from information",M,1165)
    para("<b>A:</b> outcome reward, full enemy information.<br/><b>B:</b> shaped reward, full information.<br/><b>C:</b> shaped reward, enemies within a 100-degree field of view. This is a visibility mask, not a visual policy.",M,1250,max_h=145)
    para("All use the same curriculum and approximately 1M decisions per training seed. A rewards kills/waves and penalizes death/time; B/C also reward damage dealt and penalize damage taken. Tune on validation; freeze before test.",M,1400,max_h=150)
    chart("learning-curves",M,1565,330)
    para("Training curves: mean +/- SD across 3 seeds; nonoverlapping 50k-decision bins. Dotted lines mark increases to 3 and 5 waves. Task difficulty changes during training; these are not held-out curves.",M,1905,size=20,leading=26,max_h=90,color=MUTED)

    section("03 / ORIGINAL TEST","Shaping helps; B and C are similar",RIGHT,550)
    chart("abc-test",RIGHT,639,365)
    para("50 shared fresh scenarios per trained model; bars show mean +/- SD across 3 seeds. <b>B and C are similar;</b> A varies widely. Each condition has 0/150 complete wins. Random policies score 0 waves; the scripted full-information controller averages 2.54.",RIGHT,1017,size=22,leading=29,max_h=150)

    section("04 / RESERVED TEST","More training reaches five-wave wins",RIGHT,1190)
    chart("reserved-test",RIGHT,1278,335)
    para("A preselected survival recipe adds training and jointly changes damage penalty, learning rate and discount. All three lineages improve on 50 new shared scenarios. <b>This is not a reward-only ablation.</b> Seed 0 wins 14/50; its wins average 63.7 game seconds.",RIGHT,1625,size=22,leading=29,max_h=150)

    section("05 / EQUIPMENT TRANSFER","Equipment strongly affects success",RIGHT,1790)
    chart("equipment-transfer",RIGHT,1875,280)
    if data["equipment"]:
        r={v["profile"]:v for v in data["equipment"]}
        transfer_caption=("Frozen 4M policies, 20 new shared scenarios per seed and condition (300 episodes). Dots: seed means; labels: wins / 60. Only the named equipment component changes; no retraining or reselection.")
    else: transfer_caption="Predeclared: 3 frozen models x 5 equipment profiles x 20 fresh scenarios. Human play remains pending; no human scores are included."
    para(transfer_caption,RIGHT,2167,size=19,leading=25,max_h=80,color=MUTED)

    # Behavior summary is intentionally separate from multi-seed performance evidence.
    line(M,2020,CW)
    text("BEHAVIOR: EVIDENCE, NOT A PERFECT FIGHTER",M,2040,21,True,GREEN)
    para("One checkpoint lineage, 10 matched scenarios: aim alignment rises from 13% at 102k to 49% at 4M. Critical-hit cues and damage-free retreat attacks appear. <b>Focus fire is not established:</b> 57% of eligible target transitions switch away before the prior target dies; wall trapping persists.",M,2080,size=21,leading=27,max_h=135)

    # Compact references, explicit remaining work, and one QR destination.
    line(M,2260,W-2*M,GREEN)
    # A1 footer requires smaller type but remains readable at print scale.
    # Keep footer above the physical lower edge rather than the body margin.
    footer_y=2280
    text("Human benchmark: session prepared; data pending. RGB and mixed enemies: optional future work.",M,footer_y,17,False,MUTED)
    # Final references are placed on the bottommost line, with clickable links.
    refs=[("[1] Schulman et al., PPO (2017)","https://arxiv.org/abs/1707.06347"),
          ("[2] Raffin et al., SB3 (2021)","https://jmlr.org/papers/v22/20-1364.html"),
          ("[3] CraftGround","https://github.com/yhs0602/CraftGround")]
    xx=M
    for label,url in refs:
        text(label,xx,2310,16,False,MUTED)
        tw=pdfmetrics.stringWidth(label,"Arial",16)
        c.linkURL(url,(xx,H-2328,xx+tw,H-2308),relative=0)
        xx+=tw+28
    # Repository URL is explicit, so a QR is not needed to access the evidence.
    destination="https://github.com/jrubow/cs557-project/tree/codex/windows-validation/reports/poster-20261129"
    text("Code, data & videos: github.com/jrubow/cs557-project  |  branch: codex/windows-validation",M,2340,16,True,GREEN)
    c.linkURL(destination,(M,H-2360,W-M-110,H-2338),relative=0)
    qr=QrCodeWidget(destination)
    bounds=qr.getBounds(); size=96
    drawing=Drawing(size,size,transform=[size/(bounds[2]-bounds[0]),0,0,size/(bounds[3]-bounds[1]),0,0]);drawing.add(qr)
    renderPDF.draw(drawing,c,W-M-size,H-2360)
    c.save(); buffer.seek(0)
    reader=PdfReader(buffer); page=reader.pages[0]
    for path,x,top,width,height in figures:
        fig=PdfReader(path).pages[0]
        transform=Transformation().scale(width/float(fig.mediabox.width),height/float(fig.mediabox.height)).translate(x,H-top-height)
        page.merge_transformed_page(fig,transform,over=True)
    writer=PdfWriter();writer.add_page(page)
    writer.add_metadata({"/Title":"Learning to Survive: Reinforcement Learning for Minecraft Combat", "/Author":"Yuyang Chen, Josh Rubow, Saket Iyengar, Michael Crothers", "/Subject":"A1 portrait research poster; 594 x 841 mm"})
    name="poster-draft.pdf" if args.draft else "CS557_A1_Research_Poster.pdf"
    with (OUT/name).open("wb") as stream: writer.write(stream)
    (OUT/"layout-check.json").write_text(json.dumps(dict(page_mm=[594,841],page_points=[W,H],text_boxes=boxes,vector_figures=[p.name for p,*_ in figures]),indent=2)+"\n")
    print(OUT/name)


if __name__=="__main__": main()
