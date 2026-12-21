"""18B arm construction, isolated training objectives and text-only composition."""
import torch
from torch import nn
from torch.nn import functional as F

from .s18b_control import Shortcut, make_control
from .s18b_model import Encoder, Core, Decoder
from .s18b_noise import corrupt
from .s18b_prepare import BOS, EOS, LANGS
from .s18b_schema import Codec, SEEDS

MODULAR = ('categorical', 'hybrid', 'equality', 'no_sense')
SHORTCUTS = ('question', 'bag', 'position')
ARMS = (*MODULAR, 'text', *SHORTCUTS)


def count(model):
    return sum(p.numel() for p in model.parameters())


def components(vocab, concepts, equality=False):
    models = nn.ModuleDict()
    for lang in LANGS:
        models['enc_'+lang] = Encoder(vocab, concepts)
        models['dec_'+lang] = Decoder(vocab)
    models['core'] = Core(concepts, equality=equality)
    return models


def predict_fields(encoder, passage, question):
    return torch.cat((encoder(passage, False), encoder(question, True)), dim=1)


def field_loss(logits, fields, omit_sense=None):
    # Predict PAD on absent records' predicate only. The rest is discarded by
    # the codec. For real records the absence of a role is itself informative.
    target = fields.clone()
    target[:, :, 1:].masked_fill_(fields[:, :, :1].eq(0), -1)
    if omit_sense is not None:
        target[:, :, 7].masked_fill_(fields[:, :, 0].eq(omit_sense), -1)
    return F.cross_entropy(logits.flatten(0, 2), target.flatten(), ignore_index=-1)


def sequence_loss(logits, target):
    return F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=0)


def calibrated_events(fields, calibration, seed):
    """One quarter affected, equal EN/ES per batch. Never corrupt decoder inputs."""
    if fields.device.type != 'cpu' or len(fields) % 16 or 'answers' in calibration:
        raise ValueError('expected bilingual event channels and full CPU batches')
    result = fields.clone()
    order = torch.rand((len(fields)//16, 16), generator=torch.Generator().manual_seed(seed)).argsort(1)
    order += 16 * torch.arange(len(order))[:, None]
    for i, lang in enumerate(LANGS):
        rows = order[:, 2*i:2*i+2].flatten()
        result[rows] = corrupt(fields[rows], calibration[lang], seed+1+i)
    return result


def argmax(logits):
    if not torch.isfinite(logits).all():
        raise FloatingPointError('nonfinite reader output')
    return logits.argmax(dim=-1)


class System(nn.Module):
    def __init__(self, arm, seed, manifest, vectors):
        super().__init__()
        if arm not in ARMS or seed not in SEEDS:
            raise ValueError('invalid arm or start')
        self.arm = arm
        self.labels = manifest['labels']
        vocab, concepts = manifest['vocab'], len(self.labels)
        self.omit = self.labels.index('sense') if arm == 'no_sense' else None
        self.codec = Codec(concepts, vectors if arm == 'hybrid' else None)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if arm in MODULAR:
                self.parts = components(vocab, concepts)
                if arm == 'equality':
                    extra = Core(concepts, equality=True)
                    missing, unexpected = extra.load_state_dict(self.parts['core'].state_dict(), strict=False)
                    if missing != ['match.weight'] or unexpected:
                        raise ValueError('unmatched core initialization')
                    self.parts['core'] = extra
            elif arm == 'text':
                with torch.device('meta'):
                    size = count(components(vocab, concepts))
                self.parts = nn.ModuleDict({'control': make_control(vocab, concepts, size)})
            else:
                self.parts = nn.ModuleDict({'restricted': Shortcut(vocab, concepts, arm)})

    def losses(self, batch, step, *, events=None):
        """One exposure step. Separate graphs, no learned module feeds another.

        Default is the explicit clean sensitivity control. Calibrated execution
        uses precomputed bilingual event draws; decoders always verbalize clean units.
        """
        fields, codes = batch['fields'], batch['codes']
        if events is not None and (self.arm not in MODULAR or events.shape != fields.shape):
            raise ValueError('invalid calibration request')
        if self.arm in SHORTCUTS:
            return {'restricted': sum(sequence_loss(self.parts['restricted'](
                batch['passage_'+l], batch['question_'+l]), codes) for l in LANGS) / 2}
        if self.arm == 'text':
            # Two source readings per world, one target of each language.
            # Permute routes independently of family and alternating task schedules.
            order = torch.randperm(len(fields), generator=torch.Generator().manual_seed(18042+step))
            swap = (order % 2).to(fields.device)
            texts = [batch['text_'+l] for l in LANGS]
            width = max(t.size(1) for t in texts)
            answers = torch.stack([F.pad(t, (0, width-t.size(1))) for t in texts], dim=1)
            loss = 0
            for i, lang in enumerate(LANGS):
                dst = swap ^ i
                text = answers[torch.arange(len(fields), device=fields.device), dst]
                logits, aux = self.parts['control'](batch['passage_'+lang], batch['question_'+lang],
                                                    text[:, :-1], dst)
                loss = loss + sequence_loss(logits, text[:, 1:]) + field_loss(aux, fields)
            return {'control': loss / 2}
        if events is None:
            events = fields
        losses = {'core': sequence_loss(self.parts['core'](self.codec.events(events)), codes)}
        wire = self.codec.answers(codes)
        for lang in LANGS:
            enc, dec = 'enc_'+lang, 'dec_'+lang
            logits = predict_fields(self.parts[enc], batch['passage_'+lang], batch['question_'+lang])
            losses[enc] = field_loss(logits, fields, self.omit)
            target = batch['text_'+lang]
            losses[dec] = sequence_loss(self.parts[dec](wire, target[:, :-1]), target[:, 1:])
        return losses

    @torch.inference_mode()
    def read(self, passage, question, language):
        """Only text tokens enter this path. A single core call feeds both decoders."""
        if language not in LANGS or self.arm not in MODULAR:
            raise ValueError('expected a modular input route')
        fields = argmax(predict_fields(self.parts['enc_'+language], passage, question))
        answer = self.codec.answers(argmax(self.parts['core'](self.codec.events(fields))))
        # An invalid code sequence cannot be rescued by decoder priors.
        bad = ~answer.valid.any(dim=1, keepdim=True)
        return {dst:self.parts['dec_'+dst].decode(answer, BOS, EOS).masked_fill(bad, 0)
                for dst in LANGS}

    @torch.inference_mode()
    def diagnose(self, passage, question, language, *, swap=False):
        """Predicted-slot rule diagnostic; never used by read() or the losses.

        With swap=True intervene on the giver/recipient roles of transfer facts
        only. Keep the untouched predicted query. Return core IDs and rule concept strings.
        """
        from .s18b_data import resolve

        if language not in LANGS or self.arm not in MODULAR:
            raise ValueError('expected a modular input route')
        labels = self.labels
        fields = argmax(predict_fields(self.parts['enc_'+language], passage, question))
        if swap:
            fields = swap_bindings(fields, labels.index('give'))
        wire = self.codec.events(fields)
        predicted = self.codec.unpack_events(wire)
        codes = self.codec.unpack_answers(self.codec.answers(argmax(self.parts['core'](wire))))
        rules = []
        for row in predicted.tolist():
            events = [tuple(labels[i] for i in x) for x in row]
            rules.append(resolve(events[:-1], events[-1]))
        return dict(fields=predicted, codes=codes, rule=rules)


def swap_bindings(fields, transfer):
    result = fields.clone()
    facts = result[:, :7]
    selected = facts[:, :, 0] == transfer
    facts[:, :, 1] = torch.where(selected, fields[:, :7, 4], fields[:, :7, 1])
    facts[:, :, 4] = torch.where(selected, fields[:, :7, 1], fields[:, :7, 4])
    return result
