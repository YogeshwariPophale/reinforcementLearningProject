from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.text import WD_BREAK
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
out=Path('docs/IEEE_Project_Report.docx'); d=Document('tmp/template_transitional.docx'); body=d._element.body
# Preserve the supplied IEEE template's live styles and package structure while replacing its example content.
for child in list(body):
 if child.tag != qn('w:sectPr'): body.remove(child)
normal=d.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(10);normal.paragraph_format.space_after=Pt(0);normal.paragraph_format.line_spacing=1.0
for n in ['Heading 1','Heading 2']:
 d.styles[n].font.name='Times New Roman';d.styles[n].font.color.rgb=RGBColor(0,0,0);d.styles[n].paragraph_format.keep_with_next=True
d.styles['Heading 1'].font.size=Pt(10);d.styles['Heading 1'].font.bold=True;d.styles['Heading 2'].font.size=Pt(10);d.styles['Heading 2'].font.bold=True
d.styles['paper title'].font.name='Times New Roman';d.styles['paper title'].font.size=Pt(24);d.styles['paper title'].font.color.rgb=RGBColor(0,0,0);d.styles['paper title'].font.bold=False
cap=d.styles['figure caption'];cap.font.name='Times New Roman';cap.font.size=Pt(8);cap.font.color.rgb=RGBColor(0,0,0);cap.font.bold=False
p=d.add_paragraph(style='paper title');p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run('DQN Exploration Methods for Fixed Maze Navigation')
p=d.add_paragraph(style='Author');p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run('Yogeshwari Pophale')
p=d.add_paragraph(style='Abstract');p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY;p.add_run('Abstract—').bold=True;r=p.add_run('This paper compares DQN, DQN with Hindsight Experience Replay (HER), and DQN with Random Network Distillation (RND) on the fixed-obstacle maze specified by the project proposal. Three random seeds were trained for 3,000 episodes and evaluated on 30 held-out start/goal configurations on the same maze. Mean success was 68.9% for DQN, 87.8% for HER, and 52.2% for RND. HER reached the selected 80% threshold on all three seeds. Results are limited to one maze and three seeds.');r.bold=False;r.italic=False
p=d.add_paragraph(style='Keywords');p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY;p.add_run('Index Terms—deep reinforcement learning, DQN, hindsight experience replay, random network distillation, maze navigation.')
# Keep title/abstract full width; continue the template's two-column paper body.
first=d.sections[0];cols=first._sectPr.xpath('./w:cols')[0];cols.set(qn('w:num'),'1')
sec=d.add_section(WD_SECTION.CONTINUOUS);cols=sec._sectPr.xpath('./w:cols')[0];cols.set(qn('w:num'),'2');cols.set(qn('w:space'),'260')
first.page_width=Inches(8.5);first.page_height=Inches(11);first.top_margin=Inches(.75);first.bottom_margin=Inches(1);first.left_margin=Inches(.62);first.right_margin=Inches(.62)
sec.page_width=Inches(8.5);sec.page_height=Inches(11);sec.top_margin=Inches(.75);sec.bottom_margin=Inches(1);sec.left_margin=Inches(.62);sec.right_margin=Inches(.62)
def h(s,level=1):
 p=d.add_paragraph(style={1:'Heading 1',2:'Heading 2',5:'Heading 5'}[level]);p.add_run(s);return p
def para(s):
 p=d.add_paragraph(s,style='Body Text');p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY;return p
h('INTRODUCTION')
para('Sparse-reward navigation is challenging because an agent receives little feedback until it reaches a destination. The proposal studies whether two techniques address this difficulty: HER, which learns from achieved future states, and RND, which rewards novelty through prediction error. This report compares both extensions against standard DQN under one fixed maze, a shared training budget, multiple seeds, and held-out start/goal tests.')
h('METHODOLOGY')
h('Environment',2)
para('The environment is a deterministic 9 × 9 grid with 15 fixed obstacles and 66 free cells. At each episode reset, the agent start and goal are distinct free cells; the obstacle map stays fixed. The four actions move up, right, down, or left, and blocked moves leave the agent in place. The 100-step episode limit applies. The observation concatenates normalized agent coordinates and normalized goal coordinates. A transition earns +10 on reaching the goal and −1 otherwise. Episodes end on success or truncate at the step limit. Evaluation uses a fixed set of 30 held-out start/goal pairs shared across methods.')
p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True;p.add_run().add_picture('docs/fig_fixed_maze.png',width=Inches(2.2))
p=d.add_paragraph('Fixed maze used for training and held-out start/goal evaluation. Dark cells are obstacles.',style='figure caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
h('Algorithms',2)
para('DQN uses an online action-value network, replay memory, a target network, and epsilon-greedy exploration [1]. HER uses the same DQN and relabels transitions with future achieved positions as alternate goals; k = 4 is the default [2]. RND uses a fixed random target network and trainable predictor, adding normalized prediction error as intrinsic reward [3]. Network architecture and principal DQN settings are held constant across methods.')
h('Training and Metrics',2)
para('Each method was trained for 3,000 episodes with seeds 0, 1, and 2. At evaluation, the greedy policy was tested on the same fixed set of 30 start/goal configurations. Metrics are success rate, mean path length among successful episodes, and interactions needed to achieve the selected 80% success threshold. The threshold statistic counts interactions over the fixed evaluation batch; it is not an exact training-step crossing time.')
h('RESULTS')
para('Table I lists held-out success for each seed, the across-seed mean, and sample standard deviation in percentage points. HER achieved the highest mean success (87.8%) and reached the 80% threshold in all three seeds. DQN and RND each reached that threshold in one seed.')
p=d.add_paragraph('Held-out success rate (mean plus/minus sample SD)',style='table head');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
t=d.add_table(rows=1,cols=2);t.autofit=False;t.columns[0].width=Inches(1.2);t.columns[1].width=Inches(2.0)
tblPr=t._tbl.tblPr;borders=OxmlElement('w:tblBorders')
for edge in ('top','left','bottom','right','insideH','insideV'):
 el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'888888');borders.append(el)
tblPr.append(borders)
for c,v in zip(t.rows[0].cells,['Method','Seeds 0, 1, 2; mean plus/minus SD']):c.text=v
for row in t.rows:
 row.cells[0].width=Inches(1.2);row.cells[1].width=Inches(2.0)
for row in [('DQN','80.0%, 73.3%, 53.3%; 68.9 plus/minus 13.9 pp'),('DQN + HER (k=4)','86.7%, 90.0%, 86.7%; 87.8 plus/minus 1.9 pp'),('DQN + RND (0.1)','86.7%, 33.3%, 36.7%; 52.2 plus/minus 29.9 pp')]:
 cells=t.add_row().cells
 cells[0].width=Inches(1.2);cells[1].width=Inches(2.0)
 for c,v in zip(cells,row):c.text=v
para('HER reached 80% in 421, 325, and 411 evaluation interactions for seeds 0, 1, and 2. DQN reached it only for seed 0 (509 interactions); RND reached it only for seed 0 (431 interactions). Mean successful path lengths were 5.34 steps for DQN, 5.69 for HER, and 5.79 for RND. Path length is conditional on success and should be read with success rate.')
p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture('docs/fig_fixed_maze_results.png',width=Inches(2.8))
p=d.add_paragraph('Held-out start/goal success by seed. Diamonds show the mean; bars show sample standard deviation.',style='figure caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture('docs/fig_learning_curves.png',width=Inches(2.8))
p=d.add_paragraph('Held-out evaluation success versus training episodes. Lines are means over three seeds; shaded regions show one sample standard deviation above and below the mean. Values are read from the saved evaluation records.',style='figure caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
p=d.add_paragraph();p.paragraph_format.keep_with_next=True
h('CODE STATUS & RESOURCES USED')
para('The implementation includes the fixed maze environment, shared DQN network and update loop, HER future-goal replay relabeling, RND target and predictor networks, seeded training, evaluation, JSONL metrics, model checkpoints, and learning-curve aggregation. Smoke runs completed for all methods; the primary three-seed runs also completed. The current code can train and analyze the proposal comparison.')
para('Resources used were Python, PyTorch, NumPy, and Matplotlib. Experiments ran on CPU. Known limitations are three seeds, one maze, and a 3,000-episode budget. The RND result is highly variable across seeds. The threshold-interaction measure is an evaluation-batch estimate rather than the exact first training timestep above threshold. Alternate layouts, wall-map observations, curricula, sensitivity sweeps, and the fully informed BFS planner are extra exploratory work; they are excluded from the primary claims and may be omitted from a proposal-focused submission.')
h('CONCLUSION AND FUTURE DIRECTIONS')
para('On the proposal-aligned fixed-maze experiment, HER had the highest and most consistent success rate. This supports HER as the strongest tested method for this implementation, not as a universal winner. Future work should increase the number of seeds, use a larger budget, and report confidence intervals. If efficiency is central, evaluate success on a rolling training window and record the first environment step that meets the threshold.')
p=d.add_paragraph();p.add_run().add_break(WD_BREAK.COLUMN)
h('REFERENCES',5)
for ref in ['[1] V. Mnih et al., “Human-level control through deep reinforcement learning,” Nature, vol. 518, pp. 529–533, 2015.','[2] M. Andrychowicz et al., “Hindsight Experience Replay,” in Advances in Neural Information Processing Systems, vol. 30, 2017.','[3] Y. Burda et al., “Exploration by Random Network Distillation,” arXiv:1810.12894, 2018.']:
 p=d.add_paragraph(ref);p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
out.parent.mkdir(exist_ok=True);d.save(out);print(out.resolve())
