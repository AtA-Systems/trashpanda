import pytest
import torch
from scripts.s18b_dev import canonical, panel, predict, System, SEEDS, Tokenizer
from scripts.s18b_prepare import prepare, training_batch

pytestmark = pytest.mark.acceptance


def test_restricted_is_unordered_and_no_confirmation(tmp_path):
    with pytest.raises(ValueError):
        panel(tmp_path,None,'confirm')
    pack = prepare(4)
    tok = Tokenizer.from_str(pack['tokenizer'])
    mapping = canonical(pack,tok)
    b = training_batch(pack,0)
    model = System('bag',SEEDS[0],pack['manifest'],pack['vectors']).eval()
    p = b['passage_en'][:1]
    q = b['question_en'][:1]
    out,extra = predict(model,torch.cat([p,p.flip(1)]),q.repeat(2,1),'en',tok,mapping)
    assert not extra and all(a==b for a,b in out.values())


def test_reader_diagnostic_captures_one_shared_pass():
    pack = prepare(4)
    tok = Tokenizer.from_str(pack['tokenizer'])
    model = System('hybrid',SEEDS[0],pack['manifest'],pack['vectors']).eval()
    b = training_batch(pack,0)
    p,q = b['passage_es'][:2],b['question_es'][:2]
    out, extra = predict(model,p,q,'es',tok,{})
    assert set(out)=={'en','es'} and set(extra)=={'core','rule'}
    assert not model.parts['core']._forward_hooks
    assert extra['rule']==[' '.join(x) for x in model.diagnose(p,q,'es')['rule']]
