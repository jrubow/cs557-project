"""Build a one-page, exact A1 portrait PDF with embedded fonts and vector plots.

Requires reportlab and pypdf. Run analyze_poster.py first using the training Python.
"""
import argparse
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
    hardware=json.loads((OUT/"hardware-summary.json").read_text())
    inventory=hardware["inventory"]
    if not args.draft and not data["equipment"]:
        parser.error("Final poster requires the completed equipment experiment")
    reward=json.loads((ROOT/"configs/comparison.json").read_text())["reward"]
    batch=json.loads((ROOT/"reports/final-study-20261122/batch-evidence.json").read_text())
    confirmation=next(sample for sample in batch["samples"] if sample["label"]=="Confirmation")
    showcase_record=json.loads((ROOT/"reports/meeting-20261125/media/batch-42-kills.episode.json").read_text())
    showcase=showcase_record["metrics"]
    comparison=OUT/"human-comparison"
    human=json.loads((comparison/"human-result.json").read_text())
    human_protocol=json.loads((comparison/"human-protocol.json").read_text())
    if (human_protocol["qa"] or human_protocol["attempts"]!=1 or human["attempt"]!=1
        or human["scenario_seed"]!=human_protocol["scenario_seed"]
        or human["scenario_seed"]!=showcase_record["scenario_seed"]
        or human_protocol["agent_demo_model_sha256"]!=showcase_record["model_sha256"]):
        raise ValueError("Human comparison must use the recorded one-shot protocol and selected batch agent")
    buffer=io.BytesIO()
    c=canvas.Canvas(buffer,pagesize=(W,H))
    c.setTitle("Learning to Survive: Teaching an Agent to Fight Zombies in Minecraft")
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

    text("CS557  /  REINFORCEMENT LEARNING  /  NOVEMBER 2026",M,55,19,True,GREEN)
    text("Learning to Survive",M,90,70,True)
    text("Teaching an agent to fight zombies in Minecraft",M,170,47,True)
    text("Yuyang Chen   |   Josh Rubow   |   Saket Iyengar   |   Michael Crothers",M,235,26)
    rect(M,280,W-2*M,110,"#EAF2EB")
    text("THE AGENT CAN CLEAR ALL FIVE WAVES",M+24,298,18,True,GREEN)
    text("16% test win rate",M+24,330,40,True,GREEN)
    para("Across 3 trained agents, <b>24 of 150 test runs ended in a win</b>.<br/>With more training and new settings, the average went from <b>2.79 to 3.89 waves cleared</b>.",
         M+560,300,W-2*M-590,size=22,leading=28,max_h=84)

    section("01 / TASK","What we asked it to do",M,425)
    para("The task is to clear five waves, from one zombie in the first to five in the last. The agent starts with 20 health points and can't heal. PPO [1, 2] trains a small neural network using rewards. CraftGround [3] connects it to Minecraft.",M,515,size=22,leading=28,max_h=112)
    para("The agent gets numbers about the player and nearby zombies, not images. It uses four recent states and can move, aim, jump, sprint and attack every 0.2 game seconds. All standard runs use an iron sword and iron armor.",M,640,size=21,leading=27,max_h=108)

    section("02 / TRAINING","How we taught it to fight",M,755)
    para("<b>A:</b> rewards for kills and cleared waves; knows where all zombies are.<br/><b>B:</b> same as A, but also gets feedback from damage.<br/><b>C:</b> same rewards as B, but only gets zombie data in a 100-degree view ahead.",M,840,size=21,leading=27,max_h=108)
    para(f"<b>All three:</b> +{reward['kill']:g} for a kill, +{reward['wave']:g} for clearing a wave, {reward['death']:g} for dying and {reward['time']*20:g} per game second.<br/><b>B and C:</b> also +{reward['damage_dealt']/20:g} per health point of damage dealt and -{reward['damage_taken']/20:g} per health point lost. This gives them feedback before a zombie dies.",M,955,size=21,leading=27,max_h=135)
    para("We train each version 3 times from different random starts, with 1 million actions per run. We pick settings before testing on new scenarios.",M,1098,size=20,leading=26,max_h=52)
    para("<b>Curriculum learning:</b> we start with one wave so the agent can learn basic combat first. At 100k actions, we allow waves 1-3; at 300k, all 5. Dotted lines mark these changes. We test these agents on all 5 waves.",M,1163,size=20,leading=26,max_h=78)
    chart("learning-curves",M,1255,330)

    section("03 / FIRST TEST","Learning from damage helps",RIGHT,425)
    chart("abc-test",RIGHT,510,310)
    para("We tested each agent on 50 new scenarios. <b>B and C scored similarly</b>; none of A/B/C beat all five waves. Random actions cleared none. Error bars show the spread across 3 training runs.<br/><b>Hand-coded agent:</b> fixed rules, no learning. It uses full zombie data to aim at the nearest zombie, move in or back away, and swing every 0.8 game seconds when close and aligned.",RIGHT,830,size=20,leading=25,max_h=150)

    section("04 / FINAL TEST","More training got us through all five",RIGHT,1000)
    chart("reserved-test",RIGHT,1085,320)
    para("Next, we trained C for 4 million actions in total. We also tuned how it penalizes damage, how quickly it learns, and how much it values future rewards. All 3 agents improved. We made these changes together, so we can't tell which helped most.",RIGHT,1415,size=20,leading=26,max_h=78)

    section("05 / EQUIPMENT","Does better gear help?",RIGHT,1505)
    if data["equipment"]:
        r={v["profile"]:v for v in data["equipment"]}
        profiles=[("iron_reference","Iron","reference"),("wooden_sword","Wooden","sword"),
                  ("diamond_sword","Diamond","sword"),("leather_armor","Leather","armor"),
                  ("diamond_armor","Diamond","armor")]
        rect(RIGHT,1590,CW,104,"#F0F4F4")
        for index,(key,first,second) in enumerate(profiles):
            left=RIGHT+index*CW/5
            centered(first,left,1603,CW/5,size=20)
            centered(second,left,1628,CW/5,size=20)
            centered(f"{r[key]['wins']}/60",left,1660,CW/5,size=29,bold=True,color=GREEN)
    para("We ablate the equipment by swapping one item and keeping the rest iron. The agents get no extra training. Numbers are wins out of 60 tests: 20 new scenarios for each of 3 agents.",RIGHT,1707,size=19,leading=24,max_h=72,color=MUTED)

    section("06 / ENDLESS RUN","What if the zombies keep coming?",M,1630)
    para("Here, we keep sending in groups of 3 zombies. A new group only spawns when all 3 are dead. There is no healing and no last wave. The run ends when the agent dies or reaches 300 game seconds.",M,1715,size=20,leading=26,max_h=78)
    image_top=1815; image_width=280; image_height=image_width*506/640
    c.drawImage(str(ROOT/"reports/meeting-20261125/media/batch-42-kills.jpg"),M,H-image_top-image_height,width=image_width,height=image_height)
    video_url="https://github.com/jrubow/cs557-project/blob/submission-ready/reports/meeting-20261125/media/batch-42-kills.mp4?raw=true"
    c.linkURL(video_url,(M,H-image_top-image_height,M+image_width,H-image_top),relative=0)
    text(f"{showcase['kills']} kills in one run",M+305,1815,30,True,GREEN)
    para(f"It cleared {showcase['batches_completed']} groups in {showcase['elapsed_seconds']:.2f} game seconds before dying. This was the best of 3 recorded runs, which scored 12, 24 and 42 kills.",M+305,1860,CW-305,size=20,leading=26,max_h=104)
    para(f"<b>In 20 new tests,</b> batch training raised average kills from {confirmation['parent']['mean_kills']:.1f} to {confirmation['selected']['mean_kills']:.1f}. That was an improvement, but less than the 2 extra kills we were looking for.",M+305,1980,CW-305,size=20,leading=26,max_h=130)

    section("07 / HUMAN COMPARISON","How did it compare with a person?",RIGHT,1800)
    para("One experienced player tried the same endless mode once, using normal controls.",RIGHT,1885,size=20,leading=25,max_h=25)
    text("ENDLESS MODE",RIGHT,1925,18,True,GREEN)
    col_x=RIGHT+CW*.48; col_width=CW*.26
    centered("Human",col_x,1925,col_width,size=19,bold=True)
    centered("Agent",col_x+col_width,1925,col_width,size=19,bold=True)
    c.linkURL("https://github.com/jrubow/cs557-project/blob/submission-ready/reports/poster-20261129/human-comparison/human-42-kills.mp4?raw=true",
              (col_x,H-1945,col_x+col_width,H-1923),relative=0)
    c.linkURL(video_url,(col_x+col_width,H-1945,col_x+2*col_width,H-1923),relative=0)
    human_values=(str(human["kills"]),str(human["batches_completed"]),f"{human['elapsed_game_seconds']:.2f} s")
    showcase_values=(str(showcase["kills"]),str(showcase["batches_completed"]),f"{showcase['elapsed_seconds']:.2f} s")
    for index,label in enumerate(("Kills", "Groups cleared", "Time survived")):
        yy=1953+index*26
        line(RIGHT,yy-5,CW)
        text(label,RIGHT,yy,20)
        centered(human_values[index],col_x,yy,col_width,size=20,bold=True,color=GREEN)
        centered(showcase_values[index],col_x+col_width,yy,col_width,size=20,bold=True,color=GREEN)
    para("Human: one try, no practice in endless mode. Agent: best of 3 recordings.",RIGHT,2035,size=18,leading=22,max_h=22,color=MUTED)
    para(f"The agent matched an experienced player's score in this run: both killed {human['kills']} zombies.",RIGHT,2067,size=20,leading=26,max_h=26)

    section("08 / HARDWARE","What we could train on one PC",M,2110)
    para(f"We used a <b>{inventory['cpu']['display_name']}</b> ({inventory['cpu']['physical_cores']} cores), <b>{inventory['gpu']['display_name']}</b> ({inventory['gpu']['vram_gib']} GB VRAM) and <b>{inventory['memory']['installed_gib']} GB RAM</b>. PPO trained on the CPU with one Minecraft instance. We kept the network small: two hidden layers of 128 units. The original 1M-action runs took about <b>{hardware['min_wall_hours']:.1f}-{hardware['max_wall_hours']:.1f} hours</b>. This limited how much training and tuning we could fit into the project.",M,2194,size=19,leading=24,max_h=120)

    section("09 / FUTURE WORK","What we'd try next",RIGHT,2110)
    para("We could use a CNN, a neural network for images, to read the game view and predict the numbers C expects. Training them together could let C play from images alone. We'd also like to add shields for blocking, food that slows movement while eating but restores hunger for healing, and other more complex items. We didn't have the training time or resources to try these.",RIGHT,2194,size=19,leading=24,max_h=120)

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
    c.save(); buffer.seek(0)
    reader=PdfReader(buffer); page=reader.pages[0]
    figure_boxes=[]
    for path,x,top,width,height in figures:
        fig=PdfReader(path).pages[0]
        source_width,source_height=float(fig.mediabox.width),float(fig.mediabox.height)
        scale=min(width/source_width,height/source_height)
        draw_width,draw_height=source_width*scale,source_height*scale
        left,draw_top=x+(width-draw_width)/2,top+(height-draw_height)/2
        transform=Transformation().scale(scale).translate(left,H-draw_top-draw_height)
        page.merge_transformed_page(fig,transform,over=True)
        figure_boxes.append(dict(name=path.name,x=left,top=draw_top,width=draw_width,height=draw_height,
                                 source_width=source_width,source_height=source_height,uniform_scale=scale))
    writer=PdfWriter();writer.add_page(page)
    writer.add_metadata({"/Title":"Learning to Survive: Teaching an Agent to Fight Zombies in Minecraft", "/Author":"Yuyang Chen, Josh Rubow, Saket Iyengar, Michael Crothers", "/Subject":"A1 portrait research poster; 594 x 841 mm"})
    name="poster-draft.pdf" if args.draft else "CS557_A1_Research_Poster.pdf"
    with (OUT/name).open("wb") as stream: writer.write(stream)
    if args.layout_report:
        args.layout_report.parent.mkdir(parents=True,exist_ok=True)
        args.layout_report.write_text(json.dumps(dict(page_mm=[594,841],page_points=[W,H],text_boxes=boxes,
                                                      vector_figures=[p.name for p,*_ in figures],figure_boxes=figure_boxes),indent=2)+"\n")
    print(OUT/name)


if __name__=="__main__": main()
