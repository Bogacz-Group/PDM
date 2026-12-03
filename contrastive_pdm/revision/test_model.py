"""Small meaningful equivalence/invariant checks; no training experiment."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ContrastivePredictiveErrorPropagationWeakClamp as weak_module
import ContrastivePredictiveErrorPropagationFullClamp as full_module
from model import RevisionPDM, connection_count, matched_width
# Test CPU equations without triggering optional hardware discovery.
weak_module.mark_step_if_xla=lambda:None
full_module.mark_step_if_xla=lambda:None

def run():
    torch.set_num_threads(1)
    checks=[]
    for clamp, module in [('weak',weak_module),('full',full_module)]:
        for arch in [[4,3,2],[4,3,3,2]]:
            torch.manual_seed(23)
            cls=getattr(module,'ContrastivePredictiveErrorPropagation'+clamp.title()+'Clamp')
            kwargs={'lambda_':1.0} if clamp=='full' else {}
            old=cls(arch,gamma_forward=.5,gamma_backward=.5,activation=torch.relu,device=torch.device('cpu'),**kwargs)
            new=RevisionPDM(arch,seed=23,clamp=clamp)
            for a,b in zip(old.Wff,new.ff): torch.testing.assert_close(a['weight'],b)
            x=torch.randn(4,3); y=torch.eye(2)[:,[0,1,0]]
            depth=len(arch)-1
            rates={'ff':[.006]*(depth-1)+[.003],'fb':[0]+[.003]*(depth-1)}
            rule='divide_by_slow_loop_index' if clamp=='weak' else 'constant'
            for _ in range(3):
                old_states=old.batch_step_hopfield(x,y,rates,0.6,.02,neural_lr_rule=rule,
                    neural_lr_decay_multiplier=.01,neural_dynamic_iterations_free=4,
                    neural_dynamic_iterations_nudged=3,beta=.0025)
                _,new_states=new.train_batch(x,y,ff_lr=rates['ff'],fb_lr=rates['fb'],neural_lr=.6,free_steps=4,nudged_steps=3)
                for a,b in zip(old_states,new_states): torch.testing.assert_close(a,b,atol=1e-6,rtol=2e-5)
                for a,b in zip(old.Wff,new.ff): torch.testing.assert_close(a['weight'],b,atol=2e-6,rtol=3e-5)
                for a,b in zip(old.Wfb[1:],new.fb[1:]): torch.testing.assert_close(a['weight'],b,atol=2e-6,rtol=3e-5)
            checks.append(f'{clamp} {arch}: legacy dynamics + three updates equivalent')
    all_model=RevisionPDM([4,5,3,2],seed=3,mask_seed=7,density=.5)
    frozen=RevisionPDM([4,5,3,2],seed=3,mask_seed=7,density=.5,learning='output_only')
    for a,b in zip(all_model.ff,frozen.ff): assert torch.equal(a,b)
    before=[x.clone() for x in frozen.ff[:-1]]+[x.clone() for x in frozen.fb[1:]]
    x=torch.randn(4,4);y=torch.eye(2)[:,[0,1,1,0]]
    for _ in range(3):
        all_model.train_batch(x,y,free_steps=3,nudged_steps=2)
        frozen.train_batch(x,y,free_steps=3,nudged_steps=2)
    after=frozen.ff[:-1]+frozen.fb[1:]
    assert all(torch.equal(a,b) for a,b in zip(before,after))
    for m in [all_model,frozen]:
        for weights,masks in [(m.ff,m.ff_masks),(m.fb[1:],m.fb_masks[1:])]:
            assert all(torch.count_nonzero(w[~mask]).item()==0 for w,mask in zip(weights,masks))
    checks.append('output-only hidden/feed-back freeze and structural masks remain exact')
    state=all_model.state_dict();restored=RevisionPDM([4,5,3,2])
    restored.load_state_dict(state)
    assert all(torch.equal(a,b) for a,b in zip(all_model.ff,restored.ff))
    checks.append('checkpoint tensors round trip')
    for c in checks: print('PASS',c)
    return checks


def check_masked_equivalence(device='cpu'):
    """Compare to zero-filled legacy dense matrices with manual mask projection."""
    torch.set_num_threads(1)
    for clamp,module in [('weak',weak_module),('full',full_module)]:
        arch=[4,5,3,2]
        new=RevisionPDM(arch,seed=7,mask_seed=8,density=.5,clamp=clamp,device=device)
        cls=getattr(module,'ContrastivePredictiveErrorPropagation'+clamp.title()+'Clamp')
        extra={'lambda_':1.} if clamp=='full' else {}
        old=cls(arch,gamma_forward=.5,gamma_backward=.5,activation=torch.relu,device=torch.device(device),**extra)
        # Copy tensors explicitly: legacy CUDA initialization consumes different
        # random streams than the portable CPU initialization used in revision.
        for a,b in zip(old.Wff,new.ff):a['weight']=b.clone()
        for a,b in zip(old.Wfb[1:],new.fb[1:]):a['weight']=b.clone()
        x=torch.randn(4,3,device=device);y=torch.eye(2,device=device)[:,[0,1,0]]
        rates={'ff':[.006,.006,.003],'fb':[0.,.003,.003]}
        for _ in range(2):
            a=old.batch_step_hopfield(x,y,rates,.6,.02,neural_lr_rule='divide_by_slow_loop_index' if clamp=='weak' else 'constant',
                neural_lr_decay_multiplier=.01,neural_dynamic_iterations_free=4,neural_dynamic_iterations_nudged=3,beta=.0025)
            _,b=new.train_batch(x,y,ff_lr=rates['ff'],fb_lr=rates['fb'],neural_lr=.6,free_steps=4,nudged_steps=3)
            for w,m in zip(old.Wff,new.ff_masks):w['weight'].mul_(m)
            for w,m in zip(old.Wfb[1:],new.fb_masks[1:]):w['weight'].mul_(m)
            for a0,b0 in zip(a,b):torch.testing.assert_close(a0,b0,atol=2e-6,rtol=3e-5)
            for a0,b0 in zip(old.Wff,new.ff):torch.testing.assert_close(a0['weight'],b0,atol=3e-6,rtol=4e-5)
            for a0,b0 in zip(old.Wfb[1:],new.fb[1:]):torch.testing.assert_close(a0['weight'],b0,atol=3e-6,rtol=4e-5)
        print('PASS masked legacy dense equivalence',clamp,device)



def check_sequential_oracle():
    m=RevisionPDM([1,1,1,1],clamp='full')
    for w,v in zip(m.ff,[.2,.3,.4]):w.fill_(v)
    for w,v in zip(m.fb[1:],[.6,.8]):w.fill_(v)
    result=m.relax(torch.tensor([[2.]]),[torch.tensor([[x]]) for x in [3.,5.,7.]],steps=1,neural_lr=.6)
    # Hand-computed upward sweep: h1=2.22, then h2=3.8798 uses new h1,
    # then output=5.365576 uses new h2. A synchronous sweep gives h2=3.95,
    # output=5.5; distinct nonzero initial states make the schedules separable.
    expected=[2.22,3.8798,5.365576]
    for a,b in zip(result,expected):torch.testing.assert_close(a,torch.tensor([[b]]),atol=1e-6,rtol=1e-6)
    print('PASS hand-calculated sequential one-sweep oracle (distinct from synchronous)')

if __name__=='__main__':
    run()
    check_masked_equivalence()
    if torch.cuda.is_available():
        check_masked_equivalence('cuda')
    check_sequential_oracle()
