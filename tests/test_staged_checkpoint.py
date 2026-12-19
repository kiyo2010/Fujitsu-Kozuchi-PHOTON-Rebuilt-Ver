import ast, json
from pathlib import Path
from types import SimpleNamespace as NS
class P(int):
    def detach(self): return self
    cpu=clone=detach
    def to(self,device):return self
class Encoder:
    state=P(0)
    def state_dict(self):return {'weight': self.state}
    def load_state_dict(self,state):self.state=state['weight']
class Loss:
    total=NS(backward=lambda:None)
    def as_floats(self):return {}
def run(path, score_matrix, steps):
    main=next(n for n in ast.walk(ast.parse(open(path).read())) if isinstance(n,ast.FunctionDef) and n.name=='main')
    start=next(i for i,n in enumerate(main.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='history')
    end=next(i for i,n in enumerate(main.body) if ast.unparse(n).startswith('args.output.parent.mkdir'))
    enc=Encoder()
    def opt(params,lr):
        return NS(zero_grad=lambda:None,step=lambda:setattr(enc,'state', P(enc.state+1)))
    stages=[NS(name=i,steps=s,lr=1) for i,s in enumerate(steps)]
    counters=dict.fromkeys(range(len(steps)),0)
    def ev(s):
        n=counters[s.name];counters[s.name]+=1
        return {'total':score_matrix[s.name][n]}
    env=dict(encoder=enc,device='cpu',curriculum=NS(stages=stages),
      torch=NS(optim=NS(AdamW=opt),isfinite=lambda _:True,nn=NS(utils=NS(clip_grad_norm_=lambda *_:None))),
      params=[],eval_stage=ev,print=lambda *a,**k:None,json=json,args=NS(log_every=1),training=[{}],stage_loss=lambda *a,**k:Loss())
    exec(compile(ast.Module(body=main.body[start:end],type_ignores=[]),path,'exec'),env)
    return enc.state,len(env['history'])
cases=[
  ([(.2,.1,.1),(5,4,4),(7,6,6)],[1,1,1],(1,3),(3,3)),
  ([(.2,.1,.1),(),(7,8,7)],[1,0,1],(1,2),(1,2)),
  ([(),(),()],[0,0,0],(0,0),(0,0)),
]
def test_checkpoint_scores_are_local_to_the_stage():
    source = Path(__file__).resolve().parents[1] / 'photon_adapter' / 'train_staged.py'
    for scores, steps, _, expected in cases:
        assert run(source, scores, steps) == expected
