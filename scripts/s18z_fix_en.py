"""Apply the English 18Z frame review without modifying the source banks."""

_A = "[a:{a}]"
_X = "the [c:{c}] [t:{t}]"
_L = "[l:{l}]"


def _pair(statement, question):
    """Mark the negation site with | so both alternatives share all qualifiers."""
    before, after = statement.split("|")
    return before + after, before + "[n:not] " + after, question


def _question(rows, index, question):
    rows[index] = (*rows[index][:2], question)


def _first(rows, index, statement):
    rows[index] = (statement, *rows[index][1:])


def correct(banks):
    """Mutate only English triples, retaining their original split and index."""
    rate, monitor, locked = banks["rate"], banks["monitor"], banks["locked"]
    a, x, loc = _A, _X, _L

    # Physical presence, not possession, normal storage, posture or prior motion.
    at = rate["at", "en"]
    at[1] = (f"in {loc} [p:is] {x}.", f"{x} [p:is] [n:not] in {loc}.",
             f"[p:where] is {x}, please?")
    at[2] = _pair(f"{x} [p:is] |in {loc} now.", f"[p:where] is {x} now?")
    at[4] = _pair(f"{x} is |[p:located] in {loc}.",
                  f"can you tell me [p:where] {x} is located?")
    _question(at, 5, f"which place is {x} [p:inside]?")
    at[7] = _pair(f"{x} is |physically [p:inside] {loc}.",
                  f"[p:where] is {x} physically located?")

    at = monitor["at", "en"]
    _question(at, 0, f"according to our confirmation, [p:where] is {x}?")
    at[1] = _pair(f"{x} [p:is] |presently in {loc}.", f"[p:where] is {x} presently?")
    at[2] = _pair(f"at present, {x} is |[p:inside] {loc}.",
                  f"at present, [p:where] is {x}?")
    at[3] = _pair(f"right now, {x} [p:is] |in {loc}.", f"[p:where] is {x} right now?")
    at[4] = _pair(f"{x} is |currently [p:inside] {loc}.",
                  f"which place is {x} currently [p:inside]?")

    at = locked["at", "en"]
    at[1] = _pair(f"{x} is |[p:located] inside {loc}.", f"[p:where] is {x} located?")
    at[2] = _pair(f"{x} is |among the items [p:inside] {loc}.",
                  f"which place is {x} [p:inside]?")
    at[3] = _pair(f"{x} is |[p:present] in {loc}.", f"[p:where] is {x} present?")
    at[4] = _pair(f"{x} is |currently [p:located] in {loc}.",
                  f"[p:where] is {x} currently located?")
    at[6] = _pair(f"{x} is |[p:situated] in {loc}.", f"[p:where] is {x} situated?")
    at[7] = _pair(f"{x} is |[p:inside] {loc} at the moment.",
                  f"[p:where] is {x} at the moment?")
    at[8] = _pair(f"{loc} is |the current [p:location] of {x}.",
                  f"what is the current [p:location] of {x}?")
    at[10] = _pair(f"the present [p:location] of {x} is |{loc}.",
                   f"what is the present [p:location] of {x}?")
    at[11] = (f"{loc} [p:contains] {x} at present.",
              f"{loc} does [n:not] [p:contain] {x} at present.",
              f"which place [p:contains] {x} at present?")
    at[12] = _pair(f"{x} [p:is] |in {loc} at this moment.",
                   f"[p:where] is {x} at this moment?")
    at[13] = (at[13][0], f"the contents of {loc} do [n:not] [p:include] {x}.", at[13][2])
    at[14] = _pair(f"{x} is |[p:located] in {loc} right now.",
                   f"[p:where] is {x} located right now?")
    at[15] = (f"inside {loc} [p:is] {x}.", f"{x} is [n:not] [p:inside] {loc}.",
              f"which place is {x} [p:inside]?")

    _question(monitor["give", "en"], 4, f"[p:who] took delivery of {x}?")
    give = locked["give", "en"]
    _question(give, 0, f"[p:who] was awarded {x}?")
    give[8] = (f"[r:{{r}}] [p:got] {x} from {a}.", "", f"[p:who] received {x}?")
    _question(give, 13, f"[p:who] received {x} at noon?")

    _question(rate["book", "en"], 4, f"[p:What] does 'book' mean in the sentence about {a}?")
    _question(rate["book", "en"], 7, f"[p:Which meaning] does 'book' have in the example about {a}?")
    _question(locked["book", "en"], 3,
              f"[p:What] does 'book' mean in the breakfast example about {a}?")
    _first(monitor["study-noun", "en"], 4,
           f"{a} found damp carpet under the desk in the [pv:study].")
    noun = locked["study-noun", "en"]
    _first(noun, 7, f"{a} drew a floor plan for the [pv:study] beside the garden.")
    _first(noun, 9, f"The architect showed {a} the furnished [pv:study] beside the kitchen.")
    _question(noun, 15, f"[p:Which sense] of 'study' applies in the sentence about {a}?")

    # Negate studying itself, not starting, traveling or studying in a particular way.
    study = rate["study", "en"]
    _question(study, 2, f"[p:where] will {a} be studying at six?")
    study[5] = tuple(line.replace("friday", "Friday") for line in study[5])
    study = monitor["study", "en"]
    study[3] = _pair(f"{a} will |be [p:studying] in {loc} at nine.",
                     f"[p:where] will {a} be studying at nine?")
    study[7] = _pair(f"{a} will |[p:study] in {loc} after lunch.",
                     f"after lunch, [p:where] will {a} study?")
    study = locked["study", "en"]
    study[2] = _pair(f"{a} will |[p:study] in {loc} during the break.",
                     f"[p:where] will {a} study during the break?")
    study[3] = _pair(f"at six {a} will |[p:study] in {loc}.", f"[p:where] will {a} study at six?")
    _first(study, 5, f"{a} will [p:study] for finals in {loc}.")
    study[9] = _pair(f"{a} will |[p:study] in {loc} during the session.",
                     f"[p:where] will {a} study during the session?")
    study[10] = _pair(f"{a} will |be [p:studying] in {loc} at dawn.",
                      f"at dawn, [p:where] will {a} be studying?")
    study[12] = _pair(f"{a} will |[p:study] in {loc} later today.",
                      f"[p:where] will {a} study later today?")
    study[13] = _pair(f"this afternoon {a} will |[p:study] in {loc}.",
                      f"[p:where] will {a} study this afternoon?")
    study[14] = _pair(f"{a} will |be [p:studying] in {loc} this evening.",
                      f"this evening, [p:where] will {a} be studying?")
