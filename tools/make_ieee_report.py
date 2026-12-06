from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
out=Path('docs/IEEE_Project_Report.docx'); out.parent.mkdir(exist_ok=True)
d=Document(); sec=d.sections[0]; sec.top_margin=Inches(.7); sec.bottom_margin=Inches(.7); sec.left_margin=Inches(.72); sec.right_margin=Inches(.72)
style=d.styles['Normal']; style.font.name='Times New Roman'; style.font.size=Pt(10); style.paragraph_format.space_after=Pt(4)
for sn in ['Heading 1','Heading 2']:
 d.styles[sn].font.name='Times New Roman'; d.styles[sn].font.color.rgb=__import__('docx').shared.RGBColor(0,0,0)
d.styles['Heading 1'].font.size=Pt(12); d.styles['Heading 1'].font.bold=True
d.styles['Heading 2'].font.size=Pt(10); d.styles['Heading 2'].font.bold=True
p=d.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run('Comparing Exploration Strategies for Deep Q-Learning in Maze Navigation'); r.bold=True; r.font.name='Times New Roman'; r.font.size=Pt(16)
p=d.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run('Yogeshwari Pophale\nFinal Project Report Draft for Revision').font.size=Pt(10)
p=d.add_paragraph(); p.add_run('Abstract—').bold=True; p.add_run('This project compares standard Deep Q-Networks (DQN), DQN with Hindsight Experience Replay (HER), and DQN with Random Network Distillation (RND) on a sparse-reward goal-conditioned maze. The primary experiment follows the proposal: one fixed-obstacle maze, held-out start/goal configurations, matched training budgets, and multiple random seeds. Across three seeds, mean success was 68.9% for DQN, 87.8% for HER, and 52.2% for RND. HER reached the selected 80% success threshold on all three seeds. Results support HER as the strongest method in this implementation, while the limited seed count and single maze constrain conclusions.')
p=d.add_paragraph(); p.add_run('Index Terms—').bold=True; p.add_run('deep reinforcement learning, DQN, hindsight experience replay, intrinsic motivation, maze navigation.')
def heading(s): d.add_heading(s,level=1)
def para(s): d.add_paragraph(s)
heading('I. INTRODUCTION')
para('Sparse-reward navigation requires an agent to discover a sequence of actions that reaches a goal while receiving little feedback along the way. This project compares three value-based methods under the same fixed maze and training budget. The proposal asks whether HER or RND improves learning efficiency and successful navigation relative to standard DQN.')
para('The primary report is restricted to that promised comparison. Separate experiments varied maze layouts, added a wall-map observation, used a curriculum, and evaluated a breadth-first planner. These changed the task or method and are not included as primary evidence; they are summarized as exploratory work in Section VI.')
heading('II. METHODS')
d.add_heading('A. Environment',level=2)
para('The environment is a deterministic 9 × 9 grid with a fixed set of obstacles, four cardinal actions, and a 100-step episode limit. The observation concatenates normalized agent coordinates and normalized desired-goal coordinates. Reward is +10 on reaching the goal and −1 on each other transition. Success or the step limit ends an episode. Evaluation uses a fixed held-out set of 30 start/goal pairs on the same map.')
d.add_heading('B. Algorithms',level=2)
para('DQN uses an online action-value network, experience replay, a target network, and epsilon-greedy exploration [1]. HER uses the same DQN and relabels transitions with future achieved positions as goals; the default is k = 4 relabeled goals per transition [2]. RND uses the same DQN with a fixed random target network and a trainable predictor; normalized prediction error supplies an intrinsic reward [3].')
d.add_heading('C. Training and Metrics',level=2)
para('Each method was trained for 3,000 episodes with seeds 0, 1, and 2. The network and main DQN hyperparameters were matched. The selected success threshold was 80%. We report final evaluation success, mean successful path length, and interactions to the threshold. Runs that did not reach the threshold are marked not reached.')
heading('III. RESULTS')
t=d.add_table(rows=1,cols=4); t.style='Table Grid'
for c,v in zip(t.rows[0].cells,['Method','Success by seed','Mean (SD)','80% threshold']): c.text=v
for row in [('DQN','80.0%, 73.3%, 53.3%','68.9% (13.9 pp)','1/3 seeds'),('DQN + HER, k=4','86.7%, 90.0%, 86.7%','87.8% (1.9 pp)','3/3 seeds'),('DQN + RND, scale=0.1','86.7%, 33.3%, 36.7%','52.2% (29.9 pp)','1/3 seeds')]:
 cells=t.add_row().cells
 for c,v in zip(cells,row): c.text=v
para('HER reached the threshold in 421, 325, and 411 evaluation interactions for seeds 0, 1, and 2. DQN reached it only for seed 0 (509 interactions); RND reached it only for seed 0 (431 interactions). Mean successful path lengths at final evaluation were 5.34 steps for DQN, 5.69 for HER, and 5.79 for RND. Path length is conditional on success and should be read alongside success rate.')
heading('IV. DISCUSSION')
para('HER produced the highest mean success and the smallest seed-to-seed standard deviation in this experiment. This is consistent with its intended benefit: failed episodes can still provide successful learning examples for goals the agent actually reached. RND performed inconsistently across seeds. With only three seeds, these findings are descriptive and do not establish broad statistical superiority.')
para('The reported threshold-interaction metric is computed on a fixed evaluation batch. It is a batch interaction count, not a precise estimate of the earliest training step at which a moving-window success rate crossed 80%; this should be interpreted accordingly in any submission.')
heading('V. LIMITATIONS')
para('The primary experiment uses a single maze, three seeds, and a compact development-scale training budget. The held-out pairs differ in start and goal, but share the training layout. The findings therefore address generalization across configurations on one maze, not across arbitrary maps. RND reward scaling and HER k were not subjected to a matched multi-seed final sweep. The implementation and results should be reviewed against course requirements before submission.')
heading('VI. EXPLORATORY WORK OUTSIDE THE PROPOSAL')
para('A separate held-out-layout study added four walls and tested five connected layouts. Fixed-layout-trained policies transferred poorly. A wall-map observation and randomized-layout curriculum were also attempted; three HER seeds at 5,000 episodes averaged about 37% on held-out layouts and 48.9% on fixed-map pairs. These runs altered the observation and training distribution, so they are not part of the primary comparison. A fully informed breadth-first planner achieved 100% on 100 held-out pairs; it is a planning reference, not a learned RL result. These additions can be omitted from a proposal-focused submission or retained as a clearly labeled extension.')
heading('VII. CONCLUSION')
para('Under the proposal-aligned fixed-maze experiment, HER achieved the strongest and most consistent success rate among the three tested methods. DQN and RND showed greater seed variability and reached the 80% threshold in only one seed each. The results support HER as the most promising method for this specific environment, subject to the limited seeds and single-layout scope.')
heading('REFERENCES')
for s in ['[1] V. Mnih et al., “Human-level control through deep reinforcement learning,” Nature, vol. 518, pp. 529–533, 2015.','[2] M. Andrychowicz et al., “Hindsight Experience Replay,” in Advances in Neural Information Processing Systems, vol. 30, 2017.','[3] Y. Burda et al., “Exploration by Random Network Distillation,” arXiv:1810.12894, 2018.']:
 d.add_paragraph(s)
d.save(out); print(out.resolve())
