from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path
p=Path('docs/IEEE_Project_Report.docx'); d=Document()
s=d.sections[0]; s.page_width=Inches(8.5);s.page_height=Inches(11);s.top_margin=Inches(.7);s.bottom_margin=Inches(.7);s.left_margin=Inches(.7);s.right_margin=Inches(.7)
normal=d.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(10);normal.paragraph_format.space_after=Pt(4)
for nm in ['Heading 1','Heading 2']:
 d.styles[nm].font.name='Times New Roman';d.styles[nm].font.color.rgb=RGBColor(0,0,0)
d.styles['Heading 1'].font.size=Pt(11);d.styles['Heading 1'].font.bold=True
q=d.add_paragraph();q.alignment=WD_ALIGN_PARAGRAPH.CENTER;r=q.add_run('Comparing Exploration Strategies for Deep Q-Learning in Maze Navigation');r.bold=True;r.font.name='Times New Roman';r.font.size=Pt(15)
q=d.add_paragraph();q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.add_run('Yogeshwari Pophale\nEditable Project Report Draft').font.size=Pt(10)
q=d.add_paragraph();q.add_run('Abstract—').bold=True;q.add_run('This report compares DQN, DQN with Hindsight Experience Replay (HER), and DQN with Random Network Distillation (RND) in a fixed-obstacle goal maze. Following the project proposal, the primary experiment uses held-out start/goal pairs on the same maze, three random seeds, matched training budgets, and success, efficiency, and path-length metrics. Mean success was 68.9% for DQN, 87.8% for HER, and 52.2% for RND. HER reached the selected 80% success threshold on all three seeds. Results are descriptive because only three seeds and one maze were evaluated.')
q=d.add_paragraph();q.add_run('Index Terms—').bold=True;q.add_run('deep reinforcement learning, DQN, HER, RND, maze navigation.')
def h(t): d.add_heading(t,level=1)
def ptext(t): d.add_paragraph(t)
h('I. INTRODUCTION')
ptext('Sparse-reward navigation is difficult because an agent receives little useful feedback until it reaches its goal. This project asks whether Hindsight Experience Replay or Random Network Distillation can improve learning efficiency and success over standard DQN. The work compares these methods in the same goal-conditioned maze under controlled training budgets.')
h('II. METHODOLOGY')
d.add_heading('A. Environment',level=2);ptext('The primary task is a deterministic 9 × 9 grid with fixed obstacles, four cardinal actions, and a 100-step limit. The observation contains normalized agent and desired-goal coordinates. The reward is +10 on reaching the goal and −1 on each other step. Reaching the goal or exhausting the step limit ends an episode. Training and evaluation use the same maze; evaluation uses 30 held-out start/goal configurations.')
d.add_heading('B. Compared Algorithms',level=2);ptext('DQN uses an online Q-network, replay buffer, target network, and epsilon-greedy action selection [1]. HER uses the same DQN and relabels transitions with future states as alternate goals; k=4 is the default [2]. RND uses a fixed random target network and a trainable predictor, with normalized prediction error added as an intrinsic reward [3]. All three share the DQN backbone and main training settings.')
d.add_heading('C. Training and Evaluation',level=2);ptext('Each method was trained for 3,000 episodes on seeds 0, 1, and 2. Evaluation reports success rate and mean steps among successful episodes. The project selected an 80% success-rate threshold. Interactions-to-threshold is estimated over the fixed evaluation batch; it is not the exact training timestep at which learning crossed the threshold.')
h('III. RESULTS')
t=d.add_table(rows=1,cols=4);t.style='Table Grid'
for c,x in zip(t.rows[0].cells,['Method','Per-seed success','Mean (sample SD)','Reached 80%']):c.text=x
for row in [('DQN','80.0%, 73.3%, 53.3%','68.9% (13.9 pp)','1/3'),('DQN + HER (k=4)','86.7%, 90.0%, 86.7%','87.8% (1.9 pp)','3/3'),('DQN + RND (0.1)','86.7%, 33.3%, 36.7%','52.2% (29.9 pp)','1/3')]:
 cells=t.add_row().cells
 for c,x in zip(cells,row):c.text=x
ptext('HER reached the threshold in 421, 325, and 411 evaluation interactions for seeds 0, 1, and 2. DQN reached it only for seed 0 (509 interactions); RND reached it only for seed 0 (431 interactions). Mean successful path lengths were 5.34, 5.69, and 5.79 steps for DQN, HER, and RND, respectively. These path lengths are conditional on success.')
h('IV. CODE STATUS & RESOURCES USED')
ptext('The working code includes a fixed-maze environment, shared DQN implementation, HER future-goal replay relabeling, RND predictor and target networks, seeded training, evaluation, per-episode metrics, checkpoints, and learning-curve aggregation. Smoke training completed for all three methods. Longer primary runs completed for three seeds per method. Python, PyTorch, NumPy, and Matplotlib were used; the runs used CPU execution.')
ptext('Known limitations include a single maze, three seeds, and a modest training budget. RND results vary substantially by seed. The threshold-interaction estimate is a fixed-batch evaluation statistic rather than the exact training crossing point. Alternate-layout training, wall-map observations, curriculum runs, and the breadth-first planner are exploratory additions beyond the proposal; they performed differently and are excluded from the primary comparison. They may be omitted from the primary submission or retained as separately labeled extensions.')
h('V. CONCLUSION AND FUTURE DIRECTIONS')
ptext('On the proposal-aligned fixed-maze task, HER achieved the highest and most consistent mean success rate. This supports HER as the strongest of the tested methods for this implementation, but the small number of seeds and single maze limit generalization. Future work should increase seeds, use a larger training budget, report confidence intervals, and improve the interaction-to-threshold estimator before making broader claims.')
h('REFERENCES')
for x in ['[1] V. Mnih et al., “Human-level control through deep reinforcement learning,” Nature, vol. 518, pp. 529–533, 2015.','[2] M. Andrychowicz et al., “Hindsight Experience Replay,” in Advances in Neural Information Processing Systems, vol. 30, 2017.','[3] Y. Burda et al., “Exploration by Random Network Distillation,” arXiv:1810.12894, 2018.']:d.add_paragraph(x)
d.save(p);print(p.resolve())
