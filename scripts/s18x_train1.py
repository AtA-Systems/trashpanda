"""Synthetic training frames: two narrow variants, then five diverse variants."""

_X = "the [c:{c}] [t:{t}]"
_Y = "la [t:{t}] [c:{c}]"
_A = "[a:{a}]"
_R = "[r:{r}]"
_L = "[l:{l}]"


def _pair(fact, question, negation):
    """Expand the polarity slot without binding the two independent places."""
    positive = fact.replace("~", "")
    negative = fact.replace("~", f"[n:{negation}] ")
    return positive, negative, question


def _en(fact, question):
    return _pair(fact, question, "not")


def _es(fact, question):
    return _pair(fact, question, "no")


def _gift(fact, question):
    return fact, "", question


FRAMES = {
    ("at", "en"): [
        _en(f"{_X} [p:is] ~in {_L}.", f"[p:where] is {_X}?"),
        _en(f"{_X} [p:is] ~in {_L} now.", f"[p:where] is {_X} now?"),
        _en(f"in {_L}, {_X} is ~[p:present].", f"[p:which place] has {_X}?"),
        _en(f"{_X} is ~[p:found] in {_L}.", f"[p:where] can we find {_X}?"),
        _en(f"{_L} [p:is] ~where {_X} is.", f"in [p:which place] is {_X}?"),
        _en(f"as for {_X}, it [p:is] ~in {_L}.", f"{_X} is [p:where]?"),
        _en(f"it [p:is] ~in {_L} that we find {_X}.", f"[p:where] do we find {_X}?"),
    ],
    ("at", "es"): [
        _es(f"{_Y} ~[p:está] en {_L}.", f"¿[p:dónde] está {_Y}?"),
        _es(f"{_Y} ~[p:está] en {_L} ahora.", f"¿[p:dónde] está {_Y} ahora?"),
        _es(f"en {_L} ~[p:está] {_Y}.", f"¿en [p:qué lugar] está {_Y}?"),
        _es(f"{_Y} ~[p:se encuentra] en {_L}.", f"¿[p:dónde] se encuentra {_Y}?"),
        _es(f"{_L} ~[p:es] donde está {_Y}.", f"¿[p:cuál] es el lugar donde está {_Y}?"),
        _es(f"en cuanto a {_Y}, ~[p:está] en {_L}.", f"¿{_Y} está [p:dónde]?"),
        _es(f"~[p:es] en {_L} donde está {_Y}.", f"¿[p:dónde] es que está {_Y}?"),
    ],
    ("give", "en"): [
        _gift(f"{_A} [p:gave] {_X} to {_R}.", f"[p:who] received {_X}?"),
        _gift(f"{_A} [p:handed] {_X} to {_R}.", f"[p:who] got {_X}?"),
        _gift(f"{_A} [p:gave] {_R} {_X}.", f"[p:who] was given {_X}?"),
        _gift(f"{_R} [p:received] {_X} from {_A}.", f"{_X} went to [p:whom]?"),
        _gift(f"{_X} was [p:given] to {_R} by {_A}.", f"to [p:whom] was {_X} given?"),
        _gift(f"it was {_R} who [p:got] {_X} from {_A}.", f"[p:who] was the one who got {_X}?"),
        _gift(f"{_R} was [p:handed] {_X} by {_A}.", f"[p:who] did {_X} go to?"),
    ],
    ("give", "es"): [
        _gift(f"{_A} le [p:dio] {_Y} a {_R}.", f"¿[p:quién] recibió {_Y}?"),
        _gift(f"{_A} le [p:entregó] {_Y} a {_R}.", f"¿[p:quién] obtuvo {_Y}?"),
        _gift(f"a {_R} le [p:dio] {_A} {_Y}.", f"¿a [p:quién] le dieron {_Y}?"),
        _gift(f"{_R} [p:recibió] {_Y} de {_A}.", f"¿{_Y} fue para [p:quién]?"),
        _gift(f"{_Y} fue [p:entregada] a {_R} por {_A}.", f"¿a [p:quién] se le entregó {_Y}?"),
        _gift(f"fue {_R} quien [p:recibió] {_Y} de {_A}.", f"¿[p:quién] fue quien recibió {_Y}?"),
        _gift(f"{_Y} se la [p:dio] {_A} a {_R}.", f"¿para [p:quién] fue {_Y}?"),
    ],
    ("study", "en"): [
        _en(f"{_A} will ~[p:study] in {_L}.", f"[p:where] will {_A} study?"),
        _en(f"{_A} will ~[p:study] in {_L} today.", f"[p:where] will {_A} study today?"),
        _en(f"{_A} is ~going to [p:study] in {_L}.", f"[p:where] is {_A} going to study?"),
        _en(f"in {_L}, {_A} will ~[p:study].", f"in [p:which place] will {_A} study?"),
        _en(f"{_L} is ~where {_A} will [p:study].", f"[p:which place] will {_A} study in?"),
        _en(f"as for {_A}, they will ~[p:study] in {_L}.", f"{_A} will study [p:where]?"),
        _en(f"it is ~in {_L} that {_A} will [p:study].", f"[p:where] is it that {_A} will study?"),
    ],
    ("cook", "es"): [
        _es(f"{_A} ~[p:cocina] en {_L}.", f"¿[p:dónde] cocina {_A}?"),
        _es(f"{_A} ~[p:cocina] en {_L} hoy.", f"¿[p:dónde] cocina {_A} hoy?"),
        _es(f"en {_L} ~[p:cocina] {_A}.", f"¿en [p:qué lugar] cocina {_A}?"),
        _es(f"~[p:cocina] {_A} en {_L}.", f"¿{_A} cocina [p:dónde]?"),
        _es(f"{_L} ~es donde [p:cocina] {_A}.", f"¿[p:cuál] es el lugar donde cocina {_A}?"),
        _es(f"en cuanto a {_A}, ~[p:cocina] en {_L}.", f"¿{_A} en [p:qué lugar] cocina?"),
        _es(f"~es en {_L} donde {_A} [p:cocina].", f"¿[p:dónde] es que cocina {_A}?"),
    ],
}
