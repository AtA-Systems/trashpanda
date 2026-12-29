import subprocess
import sys

import pytest


@pytest.mark.parametrize("preload", [True, False])
def test_fresh_import(preload):
    code = """
import json
from unittest.mock import patch
from scripts import ms8_revision as m
f = m.feedback
class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert len(messages)==1
        return messages[0]['content']
    def __call__(self,text,**kwargs):
        return {'input_ids':list(text.encode())}
tok=Tokenizer()
baseline=m.loader.prompt_fingerprint(tok)
assert m.loader.messages is f.gen.repair.messages
for arm in f.PINS:
    parent=f.parent(arm)
    answers=[]
    for row in parent['records']:
        if row['first']['public']!='pass':
            answers.append(row['key'])
            row['first']['sha256']=f.gen.repair.digest(row['key'])
    for mode in f.MODES:
        with patch.object(f,'parent',return_value=parent),f.revision(arm,mode,answers):
            assert m.loader.prompt_fingerprint(tok)==baseline
            assert m.loader.messages is not f.gen.repair.messages
            for c,s in f.gen.panel():
                turns=f.gen.repair.messages(c,s)
                assert len(turns)==3 and turns[1]['content']==c.key
                assert (c.public.strip() in turns[2]['content'])==(mode=='informed')
        assert m.loader.messages is f.gen.repair.messages
"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            ("import scripts.ms8_large\n" if preload else "") + code,
        ],
        check=True,
    )
