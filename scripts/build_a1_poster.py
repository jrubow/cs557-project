"""Build a one-page, exact A1 portrait PDF with embedded fonts and vector plots.

Requires reportlab and pypdf. Run analyze_poster.py first using the training Python.
"""
import argparse
import csv
import io
import json
from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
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
    parser.add_argument("--layout-report",type=Path,help="Optional diagnostic output, omitted from the submission by default")
    args=parser.parse_args()
    data=json.loads((OUT / "analysis-summary.json").read_text())
    if not args.draft and not data["equipment"]:
        parser.error("Final poster requires the completed equipment experiment")
    reward=json.loads((ROOT/"configs/comparison.json").read_text())["reward"]
    batch=json.loads((ROOT/"reports/final-study-20261122/batch-evidence.json").read_text())
    confirmation=next(sample for sample in batch["samples"] if sample["label"]=="Confirmation")
    showcase=json.loads((ROOT/"reports/meeting-20261125/media/batch-42-kills.episode.json").read_text())["metrics"]
    comparison=OUT/"human-comparison"
    protocol=json.loads((comparison/"agent-protocol.json").read_text())
    with (comparison/"agent-episodes.csv").open(newline="") as stream:
        agent_rows=list(csv.DictReader(stream))
    if [int(row["scenario_seed"]) for row in agent_rows] != protocol["scored_seeds"]:
        raise ValueError("Agent comparison must contain every predeclared scenario in order")
    agent_count=len(agent_rows)
    agent_values=(f"{sum(int(row['waves_completed']) for row in agent_rows)/agent_count:.1f}",
                  f"{sum(int(row['kills']) for row in agent_rows)/agent_count:.1f}",
                  f"{sum(row['success']=='True' for row in agent_rows)}/{agent_count}")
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
        font="Arial-Bold" if bold else "Arial"
        if pdfmetrics.stringWidth(value,font,size)>W-M-x+.1:
            raise ValueError(f"Text beyond right margin: {value}")
        c.setFillColor(HexColor(color));c.setFont("Arial-Bold" if bold else "Arial",size)
        c.drawString(x,H-top-size*.82,value)
    def centered(value,x,top,width,size=21,bold=False,color=INK):
        font="Arial-Bold" if bold else "Arial"
        actual=pdfmetrics.stringWidth(value,font,size)
        if actual>width: raise ValueError(f"Table cell overflow: {value}")
        text(value,x+(width-actual)/2,top,size,bold,color)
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
    rect(M,330,W-2*M,125,"#EAF2EB")
    text("ALL FIVE WAVES CLEARED",M+24,349,18,True,GREEN)
    text("16% test win rate",M+24,382,43,True,GREEN)
    para("<b>24 wins in 150 test attempts</b> across 3 trained agents.<br/>Average waves cleared rose from <b>2.79 to 3.89</b> after more training and changes to the training settings.",
         M+560,351,W-2*M-590,size=24,leading=31,max_h=95)

    section("01 / TASK","Learning to fight zombies",M,490)
    para("The agent fights five waves of 1-5 zombies in real Minecraft. Each attempt starts at 20 health points; health carries between waves. We train a small neural network with PPO [1, 2] through CraftGround [3].",M,580,max_h=120)
    para("<b>Inputs:</b> numbers describing the player and nearby zombies, with four recent states of history.<br/><b>Actions:</b> move, aim, jump, sprint and attack every 0.2 game seconds. Standard task: iron sword and armor, with no healing.",M,715,size=22,leading=29,max_h=116)

    section("02 / TRAINING","What rewards does the agent get?",M,855)
    para("<b>A:</b> rewards for kills and cleared waves; sees all zombies.<br/><b>B:</b> adds damage feedback; sees all zombies.<br/><b>C:</b> same rewards as B, but sees zombies only within a 100-degree forward view.",M,940,size=22,leading=29,max_h=116)
    para(f"<b>All three:</b> +{reward['kill']:g} per kill, +{reward['wave']:g} per cleared wave; {reward['death']:g} for death and {reward['time']*20:g} per game second.<br/><b>B/C also:</b> +{reward['damage_dealt']/20:g} per health point dealt and -{reward['damage_taken']/20:g} per health point lost. This gives feedback before an enemy dies.",M,1072,size=22,leading=29,max_h=145)
    para("Each setting uses 3 independent runs of 1 million decisions, with the same increase in difficulty. Settings are chosen before testing on new scenarios.",M,1228,size=21,leading=28,max_h=84)
    chart("learning-curves",M,1328,285)
    para("Training scores: average of 3 runs; shading shows one standard deviation. Each point covers 50,000 decisions. Dotted lines mark harder waves.",M,1624,size=19,leading=25,max_h=75,color=MUTED)

    line(M,1722,CW)
    text("WHAT DID IT LEARN?",M,1740,22,True,GREEN)
    para("Aiming improves, and the agent sometimes attacks while backing away. Critical-hit cues appear. Focusing on one zombie and escaping walls remain weak. These observations follow one training run across 10 matched scenarios per checkpoint.",M,1780,size=21,leading=27,max_h=108)

    section("03 / FIRST TEST","Damage feedback helps learning",RIGHT,490)
    chart("abc-test",RIGHT,580,330)
    para("50 new scenarios per agent; error bars show one standard deviation across 3 training runs. <b>B and C perform similarly.</b> None clears all five waves (0/150 per group). Random controls clear 0 waves; scripted controls average 2.54 with full information.",RIGHT,924,size=22,leading=29,max_h=145)

    section("04 / FINAL TEST","More training leads to full clears",RIGHT,1098)
    chart("reserved-test",RIGHT,1185,300)
    para("We continued C to 4 million decisions and changed the damage penalty, learning rate and discount. All 3 runs improve on 50 new scenarios each. These changes were combined, so we cannot tell which one helped most.",RIGHT,1500,size=22,leading=29,max_h=116)

    section("05 / EQUIPMENT","How much does equipment matter?",RIGHT,1650)
    if data["equipment"]:
        r={v["profile"]:v for v in data["equipment"]}
        profiles=[("iron_reference","Iron","reference"),("wooden_sword","Wooden","sword"),
                  ("diamond_sword","Diamond","sword"),("leather_armor","Leather","armor"),
                  ("diamond_armor","Diamond","armor")]
        rect(RIGHT,1740,CW,126,"#F0F4F4")
        for index,(key,first,second) in enumerate(profiles):
            left=RIGHT+index*CW/5
            centered(first,left,1754,CW/5,size=20)
            centered(second,left,1780,CW/5,size=20)
            centered(f"{r[key]['wins']}/60",left,1820,CW/5,size=29,bold=True,color=GREEN)
    para("Five-wave wins with the same trained agents. Change one item at a time; everything else stays iron. Each condition uses 20 new scenarios for each of 3 agents. No extra training.",RIGHT,1880,size=20,leading=26,max_h=78,color=MUTED)

    section("06 / ENDLESS RUN","How long can it keep fighting?",M,1915)
    para("Spawn 3 zombies, then another batch when all 3 are defeated. No healing between batches. There is no final wave; each attempt stops at death or 300 game seconds.",M,2000,size=21,leading=27,max_h=81)
    image_top=2095; image_width=210; image_height=image_width*506/640
    c.drawImage(str(ROOT/"reports/meeting-20261125/media/batch-42-kills.jpg"),M,H-image_top-image_height,width=image_width,height=image_height)
    video_url="https://github.com/jrubow/cs557-project/blob/submission-ready/reports/meeting-20261125/media/batch-42-kills.mp4?raw=true"
    c.linkURL(video_url,(M,H-image_top-image_height,M+image_width,H-image_top),relative=0)
    text(f"{showcase['kills']} kills in one run",M+235,2095,30,True,GREEN)
    para(f"{showcase['batches_completed']} batches in {showcase['elapsed_seconds']:.2f} seconds, ending in death. Best of 3 fixed recordings: 12, 24 and 42 kills.",M+235,2138,CW-235,size=20,leading=25,max_h=75)
    para(f"<b>Fresh check, 20 attempts:</b> {confirmation['selected']['mean_kills']:.1f} average kills versus {confirmation['parent']['mean_kills']:.1f} before batch training. The gain missed our 2-kill target.",M+235,2213,CW-235,size=20,leading=25,max_h=75)

    section("07 / HUMAN COMPARISON","Human vs. agent",RIGHT,1998)
    para("Agent: final policy on 5 fixed scenarios. Human session pending: 2 practice attempts, then the same 5 scored scenarios using the diagram and same controls.",RIGHT,2084,size=21,leading=27,max_h=81)
    text("5-SCENARIO CHECK",RIGHT,2178,18,True,GREEN)
    col_x=RIGHT+CW*.48; col_width=CW*.26
    centered("Human",col_x,2178,col_width,size=19,bold=True)
    centered("Agent",col_x+col_width,2178,col_width,size=19,bold=True)
    for index,label in enumerate(("Average waves", "Average kills", "Five-wave wins")):
        yy=2210+index*26
        line(RIGHT,yy-5,CW)
        text(label,RIGHT,yy,20)
        centered("Pending",col_x,yy,col_width,size=19,color=MUTED)
        centered(agent_values[index],col_x+col_width,yy,col_width,size=20,bold=True,color=GREEN)

    # Sources remain small; the reserved human section contains no invented data.
    line(M,2300,W-2*M,GREEN)
    # A1 footer requires smaller type but remains readable at print scale.
    # Keep footer above the physical lower edge rather than the body margin.
    # Final references are placed on the bottommost line, with clickable links.
    refs=[("[1] Schulman et al., PPO (2017)","https://arxiv.org/abs/1707.06347"),
          ("[2] Raffin et al., SB3 (2021)","https://jmlr.org/papers/v22/20-1364.html"),
          ("[3] CraftGround","https://github.com/yhs0602/CraftGround")]
    xx=M
    for label,url in refs:
        text(label,xx,2318,16,False,MUTED)
        tw=pdfmetrics.stringWidth(label,"Arial",16)
        c.linkURL(url,(xx,H-2336,xx+tw,H-2316),relative=0)
        xx+=tw+28
    # Repository URL is explicit, so a QR is not needed to access the evidence.
    destination="https://github.com/jrubow/cs557-project/tree/submission-ready/reports/poster-20261129"
    text("Code, data & videos: github.com/jrubow/cs557-project  |  branch: submission-ready",M,2345,16,True,GREEN)
    c.linkURL(destination,(M,H-2360,W-M-110,H-2338),relative=0)
    qr=QrCodeWidget("https://github.com/jrubow/cs557-project/tree/submission-ready")
    bounds=qr.getBounds(); size=65
    rect(W-M-size-4,2360-size-4,size+8,size+8,"#FFFFFF")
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
    if args.layout_report:
        args.layout_report.parent.mkdir(parents=True,exist_ok=True)
        args.layout_report.write_text(json.dumps(dict(page_mm=[594,841],page_points=[W,H],text_boxes=boxes,vector_figures=[p.name for p,*_ in figures]),indent=2)+"\n")
    print(OUT/name)


if __name__=="__main__": main()
