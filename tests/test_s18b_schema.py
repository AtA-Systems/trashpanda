import pytest
import torch
from scripts.s18b_schema import BOUND, Codec, check_capacity, records, training_codebook

pytestmark = pytest.mark.unit


def test_masks_and_terminator_cannot_convey_hidden_content():
    codec = Codec(12)
    fields = torch.zeros((1, 8, 8), dtype=torch.long)
    fields[0, 0, :3] = torch.tensor([4, 1, 5])
    fields[0, 1, 3] = 6
    x = codec.events(fields).checked(32, 256)
    assert x.valid.sum() == 4
    assert not x.values[:, 4:].any()
    assert codec.unpack_events(x)[0, 0].tolist() == [4,0,5,0,0,0,0,0]
    answers = torch.tensor([[4, 1, 7, 8, 9], [1, 3, 0, 0, 0], [4,5,6,7,8], [3,0,1,0,0], [4,5,6,7,1]])
    wire = codec.answers(answers)
    assert wire.valid.sum(1).tolist() == [1,0,0,0,4]
    assert not wire.values[:, :, 128:].any()
    assert not wire.values[~wire.valid].any()
    assert codec.unpack_answers(wire).tolist() == [[4,1,0,0,0], *[[0]*5]*3, [4,5,6,7,1]]


def test_seven_event_schedule_and_query_capacity():
    # Represent two linked events from one sentence plus five single events.
    # Grammar and arithmetic are not being tested; this is a schema fixture.
    facts = [
        ('close','library','normally','','','', '+','18:00'),
        ('earlier','library','Friday','','','', '+','2h'),
        ('cause','library','Friday','','','', '+','repairs'),
        ('reference','it','library','','','', '+',''),
        ('opens','library','Monday','','','', '+','09:00'),
        ('at','','book','red','','the study','+',''),
        ('at','','book','red','','the garage','-',''),
    ]
    q = ('when','library','Friday','','','','','')
    graph = records(facts, q)
    words = ['', '<end>', *sorted({w for row in graph for w in row if w})]
    fields = torch.tensor([[[words.index(w) for w in row] for row in graph]])
    labels = torch.tensor([[2,3,4,5,1]])
    for table in (None, training_codebook(fields, labels, len(words))):
        codec = Codec(len(words), table)
        check_capacity(codec)
        recovered = codec.unpack_events(codec.events(fields))[0]
        assert tuple(tuple(words[i] for i in row) for row in recovered) == graph
    with pytest.raises(ValueError):
        records(facts + [facts[0]], q)
    with pytest.raises(ValueError):
        Codec(BOUND+1)
    with pytest.raises(ValueError, match='support'):
        training_codebook(fields, labels, len(words)+1)
