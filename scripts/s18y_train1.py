"""Additional snapshot training frames for location, transfer, study and cooking.

Each row is an assertion and a question. ``~`` marks the insertion point for
negation; `` / `` separates explicit forms when English needs do-support.
The renderer supplies the four facts in a passage. Transfers have no negative.
"""

from string import Template


_SLOTS = {
    "x": "the [c:{c}] [t:{t}]",
    "y": "la [t:{t}] [c:{c}]",
    "a": "[a:{a}]",
    "r": "[r:{r}]",
    "l": "[l:{l}]",
}


def _frames(rows, negation=None):
    frames = []
    for row in rows.strip().splitlines():
        fact, question = map(str.strip, Template(row).substitute(_SLOTS).split("|"))
        if " / " in fact:
            positive, negative = fact.split(" / ")
            negative = negative.replace("~", f"[n:{negation}] ")
        else:
            positive = fact.replace("~", "")
            negative = fact.replace("~", f"[n:{negation}] ") if negation else ""
        frames.append((positive, negative, question))
    return frames


FRAMES = {
    ("at", "en"): _frames("""
        right now, $x [p:is] ~in $l. | [p:where] exactly is $x?
        $x [p:is] ~currently in $l. | in [p:which room] is $x?
        $x [p:is] ~in $l at present. | [p:where] is $x at present?
        currently, $x [p:is] ~inside $l. | [p:which room] is $x inside?
        $x [p:is] ~inside $l right now. | [p:where] is $x right now?
        at present, $x [p:is] ~in $l. | [p:where] is $x currently?
        $x [p:is] ~inside $l currently. | [p:where] is $x at the moment?
        $x [p:is] ~in $l right now. | right now, [p:where] is $x?
        $l [p:contains] $x. / $l does ~[p:contain] $x. | [p:which room] contains $x?
        $l currently [p:holds] $x. / $l does ~currently [p:hold] $x. | [p:what room] contains $x?
        in $l, $x is ~[p:present] now. | [p:where] is $x located?
        $x is ~[p:present] inside $l. | inside [p:which room] is $x?
        $x is ~[p:present] in $l. | [p:which room] is $x in?
        $x is ~[p:located] in $l now. | [p:where] exactly is $x located?
        $x is ~[p:located] inside $l. | in [p:what room] is $x located?
        currently, $x is ~[p:located] in $l. | [p:which room] currently holds $x?
        $x is ~[p:located] within $l. | within [p:which room] is $x located?
        $x [p:is] ~within $l. | [p:which room] is $x located in?
        $x [p:sits] in $l. / $x does ~[p:sit] in $l. | [p:which room] does $x sit in?
        $x [p:rests] in $l. / $x does ~[p:rest] in $l. | in [p:which room] does $x rest?
        $x [p:lies] inside $l. / $x does ~[p:lie] inside $l. | inside [p:which room] does $x lie?
        $l is ~the room [p:containing] $x. | [p:what room] is $x in?
        $l is ~the room [p:holding] $x. | [p:which room] holds $x right now?
        $l currently [p:contains] $x. / $l does ~currently [p:contain] $x. | [p:which room] contains $x right now?
        $l [p:is] ~where $x is now. | [p:what room] is $x in right now?
        the room with $x [p:is] ~$l. | in [p:which room] is $x located?
        where $x rests [p:is] ~in $l. | inside [p:what room] is $x?
        $l [p:is] ~the location of $x. | [p:what] is the location of $x?
    """, "not"),
    ("at", "es"): _frames("""
        ahora mismo, $y ~[p:está] en $l. | ¿[p:dónde] está $y ahora mismo?
        $y ~[p:está] ahora mismo en $l. | ¿en [p:qué habitación] está $y ahora?
        $y ~[p:está] en $l ahora mismo. | ¿ahora mismo, [p:dónde] está $y?
        $y ~[p:está] actualmente en $l. | ¿en [p:qué cuarto] está $y?
        ahora, $y ~[p:está] en $l. | ¿[p:dónde] está ahora $y?
        $y ~[p:está] en $l actualmente. | ¿[p:dónde] está $y actualmente?
        por ahora, $y ~[p:está] en $l. | ¿en [p:qué habitación] está $y por ahora?
        actualmente, $y ~[p:está] en $l. | ¿actualmente [p:dónde] está $y?
        en $l ~[p:está] ahora mismo $y. | ¿en [p:qué cuarto] está ahora $y?
        $y ~[p:está] en $l de momento. | ¿[p:dónde] está $y en este instante?
        $y ~[p:está] ubicada en $l. | ¿[p:dónde] está ubicada $y?
        $y ~[p:está] situada en $l. | ¿en [p:qué habitación] está situada $y?
        $y ~[p:está] presente en $l. | ¿en [p:qué habitación] está presente $y?
        $y ~[p:se encuentra] actualmente en $l. | ¿[p:dónde] se encuentra actualmente $y?
        ahora, $y ~[p:se encuentra] en $l. | ¿en [p:qué habitación] se encuentra $y?
        $y ~[p:se encuentra] en $l ahora. | ¿en [p:qué cuarto] se encuentra $y?
        $y ahora ~[p:se halla] en $l. | ¿[p:dónde] se encuentra $y ahora mismo?
        en $l ~[p:se encuentra] $y. | ¿en [p:qué lugar] se encuentra $y?
        $y ~[p:se halla] actualmente en $l. | ¿[p:dónde] se halla $y?
        en $l ~[p:se halla] $y. | ¿en [p:qué cuarto] se halla $y?
        $y ~[p:reposa] en $l. | ¿[p:dónde] reposa $y?
        en $l ~[p:descansa] $y. | ¿en [p:qué habitación] descansa $y?
        $l ~[p:contiene] $y. | ¿[p:qué habitación] contiene $y?
        ahora mismo, $l ~[p:contiene] $y. | ¿[p:qué cuarto] contiene $y ahora mismo?
        $l ~[p:es] donde se encuentra $y. | ¿[p:cuál] es el lugar donde se encuentra $y?
        $l ~[p:es] donde está ahora $y. | ¿[p:dónde] exactamente está $y?
        $l ~[p:es] donde $y está situada. | ¿[p:cuál] es la habitación donde está $y?
        $l ~[p:es] la ubicación de $y. | ¿[p:cuál] es la ubicación de $y?
    """, "no"),
    ("give", "en"): _frames("""
        $a [p:passed] $x to $r. | [p:which person] did $x go to?
        $a [p:passed] $r $x. | [p:which person] was passed $x?
        $a [p:handed] $r $x. | [p:which person] received $x?
        $a [p:handed over] $x to $r. | [p:who] was handed $x?
        $a [p:handed] $x over to $r. | [p:who] was $x handed over to?
        $a has [p:given] $x to $r. | to [p:whom] has $x been given?
        $a has [p:given] $r $x. | [p:who] has been given $x?
        $a has [p:handed] $x to $r. | [p:who] has received $x?
        $a has [p:handed] $r $x. | [p:who] has been handed $x?
        $a has [p:passed] $x to $r. | [p:who] is the recipient of $x?
        $x was [p:handed] to $r by $a. | to [p:whom] was $x handed?
        $x was [p:passed] to $r by $a. | [p:who] was $x passed to?
        $x has been [p:given] to $r by $a. | [p:who] has $x been given to?
        $x has been [p:handed] to $r by $a. | [p:who] has $x been handed to?
        $x was [p:handed over] to $r by $a. | [p:who] received $x in the handoff?
        $x was [p:received] by $r from $a. | [p:who] was $x received by?
        $r [p:got] $x from $a. | [p:which person] got $x?
        $r has [p:received] $x from $a. | [p:which person] has received $x?
        $r was [p:given] $x by $a. | [p:who] did $x get given to?
        $r was [p:passed] $x by $a. | to [p:whom] was $x passed?
        $r has been [p:given] $x by $a. | [p:which person] was given $x?
        $r has been [p:handed] $x by $a. | [p:which person] has been handed $x?
        from $a, $r [p:received] $x. | [p:who] was the recipient of $x?
        it was to $r that $a [p:gave] $x. | [p:who] was it that received $x?
        it was $r who [p:received] $x from $a. | [p:who] was the one given $x?
        $x is what $a [p:gave] $r. | [p:who] got given $x?
        $r is the person $a [p:gave] $x to. | [p:who] was $x given to?
        $r is the one $a [p:handed] $x to. | [p:who] was $x handed to?
    """),
    ("give", "es"): _frames("""
        $a le [p:pasó] $y a $r. | ¿a [p:quién] le pasaron $y?
        $a le ha [p:dado] $y a $r. | ¿[p:quién] ha recibido $y?
        $a le ha [p:entregado] $y a $r. | ¿a [p:quién] se le ha entregado $y?
        $a le ha [p:pasado] $y a $r. | ¿a [p:quién] le han pasado $y?
        $a [p:entregó] a $r $y. | ¿a [p:quién] le entregaron $y?
        $a [p:dio] a $r $y. | ¿[p:quién] fue la persona que recibió $y?
        $a [p:pasó] a $r $y. | ¿a [p:qué persona] le pasaron $y?
        a $r le [p:entregó] $a $y. | ¿[p:cuál] fue la persona que recibió $y?
        a $r le [p:pasó] $a $y. | ¿[p:quién] recibió $y en la entrega?
        a $r le ha [p:dado] $a $y. | ¿a [p:quién] le han dado $y?
        $r [p:obtuvo] $y de $a. | ¿[p:quién] obtuvo $y tras la entrega?
        $r ha [p:recibido] $y de $a. | ¿[p:quién] es la persona que ha recibido $y?
        de $a, $r [p:recibió] $y. | ¿[p:quién] es la persona que recibió $y?
        $r [p:recibió] de $a $y. | ¿[p:quién] ha sido la persona que recibió $y?
        $y fue [p:dada] a $r por $a. | ¿a [p:quién] se le dio $y?
        $y ha sido [p:dada] a $r por $a. | ¿a [p:quién] se le ha dado $y?
        $y ha sido [p:entregada] a $r por $a. | ¿a [p:quién] se ha entregado $y?
        $y fue [p:recibida] por $r de manos de $a. | ¿por [p:quién] fue recibida $y?
        $y se la [p:entregó] $a a $r. | ¿a [p:quién] fue entregada $y?
        $y se la [p:pasó] $a a $r. | ¿a [p:quién] le fue pasada $y?
        $y se la ha [p:dado] $a a $r. | ¿a [p:qué persona] le dieron $y?
        $y se la ha [p:entregado] $a a $r. | ¿a manos de [p:quién] llegó $y?
        fue a $r a quien $a le [p:dio] $y. | ¿a [p:quién] fue a quien le dieron $y?
        fue a $r a quien $a le [p:entregó] $y. | ¿a [p:quién] le hicieron entrega de $y?
        $r es quien [p:recibió] $y de $a. | ¿[p:quién] es quien recibió $y?
        $r es quien ha [p:recibido] $y de $a. | ¿[p:quién] es quien ha recibido $y?
        $y es lo que $a le [p:dio] a $r. | ¿a [p:quién] le fue dada $y?
        $y es lo que $a le [p:entregó] a $r. | ¿en manos de [p:quién] quedó $y tras la entrega?
    """),
    ("study", "en"): _frames("""
        $a is ~[p:studying] in $l. | [p:where] is $a studying?
        right now, $a is ~[p:studying] in $l. | right now, [p:where] is $a studying?
        $a is ~[p:studying] in $l right now. | [p:where] is $a studying right now?
        $a is ~currently [p:studying] in $l. | [p:where] is $a currently studying?
        currently, $a is ~[p:studying] in $l. | [p:where] is $a studying currently?
        $a is ~[p:studying] in $l at present. | at present, [p:where] is $a studying?
        at present, $a is ~[p:studying] in $l. | [p:where] is $a studying at present?
        $a is ~[p:studying] in $l at the moment. | [p:where] is $a studying at the moment?
        at the moment, $a is ~[p:studying] in $l. | at the moment, [p:where] is $a studying?
        $a is ~[p:studying] inside $l. | inside [p:which room] is $a studying?
        $a is ~[p:studying] inside $l now. | [p:which room] is $a studying inside now?
        $a is ~now [p:studying] in $l. | in [p:which room] is $a now studying?
        in $l, $a is ~[p:studying]. | [p:which room] is $a studying in?
        inside $l, $a is ~[p:studying]. | [p:which room] is $a studying inside?
        in $l, $a is ~[p:studying] right now. | in [p:which room] is $a studying right now?
        $a is ~in $l [p:studying]. | in [p:which room] is $a studying?
        $a is ~currently in $l [p:studying]. | [p:which room] is $a currently studying in?
        $a is ~inside $l [p:studying]. | [p:what room] is $a studying in?
        $a is ~[p:doing some studying] in $l. | [p:where] is $a doing some studying?
        $a is ~[p:doing some studying] inside $l. | in [p:which room] is $a doing some studying?
        in $l, $a is ~[p:doing some studying]. | [p:what room] is $a doing some studying in?
        $a is ~[p:doing some studying] in $l now. | [p:where] is $a doing some studying now?
        $l is ~where $a is [p:studying]. | [p:which room] is the one where $a is studying?
        $l is ~the room where $a is [p:studying]. | [p:what room] is $a studying in at present?
        $l is ~where $a is [p:studying] now. | [p:which room] is $a studying in now?
        it is ~in $l that $a is [p:studying]. | in [p:what room] is $a studying?
        where $a is [p:studying] is ~in $l. | right now, in [p:which room] is $a studying?
        as for $a, they are ~[p:studying] in $l. | in [p:which room] is $a studying at present?
    """, "not"),
    ("cook", "es"): _frames("""
        $a ~está [p:cocinando] en $l. | ¿[p:dónde] está cocinando $a?
        $a ~está [p:cocinando] en $l ahora. | ¿[p:dónde] está cocinando $a ahora?
        $a ~está [p:cocinando] en $l ahora mismo. | ¿[p:dónde] está cocinando $a ahora mismo?
        ahora, $a ~está [p:cocinando] en $l. | ¿ahora [p:dónde] está cocinando $a?
        ahora mismo, $a ~está [p:cocinando] en $l. | ¿ahora mismo, [p:dónde] está cocinando $a?
        $a ~está [p:cocinando] actualmente en $l. | ¿[p:dónde] está cocinando $a actualmente?
        actualmente, $a ~está [p:cocinando] en $l. | ¿en [p:qué habitación] está cocinando $a actualmente?
        $a ~está [p:cocinando] en $l en este instante. | ¿[p:dónde] está cocinando $a en este instante?
        en $l, $a ~está [p:cocinando]. | ¿en [p:qué habitación] está cocinando $a?
        en $l ~está [p:cocinando] $a. | ¿en [p:qué cuarto] está cocinando $a?
        en $l ~está [p:cocinando] ahora $a. | ¿en [p:qué cuarto] está cocinando ahora $a?
        en $l, $a ~está [p:cocinando] ahora. | ¿en [p:qué habitación] está cocinando $a ahora?
        $a ~está en $l [p:cocinando]. | ¿en [p:qué lugar] está cocinando $a?
        $a ~está en $l [p:cocinando] ahora. | ¿en [p:qué habitación] está $a cocinando ahora?
        ahora, $a ~está en $l [p:cocinando]. | ¿en [p:qué cuarto] está $a cocinando ahora?
        $a ~está ahora mismo en $l [p:cocinando]. | ¿[p:dónde] exactamente está cocinando $a?
        $a ~está [p:cocinando] en $l en este momento. | ¿[p:dónde] está cocinando $a en este momento?
        en este momento, $a ~está [p:cocinando] en $l. | ¿en este momento, [p:dónde] está cocinando $a?
        $a ~está en $l [p:cocinando] ahora mismo. | ¿en [p:qué habitación] está $a cocinando ahora mismo?
        donde $a está [p:cocinando] ~es en $l. | ¿en este instante, [p:dónde] está cocinando $a?
        donde está [p:cocinando] $a ahora ~es en $l. | ¿en [p:qué lugar] está cocinando $a ahora?
        en $l, $a ~está [p:cocinando] ahora mismo. | ¿en [p:qué cuarto] está cocinando $a ahora mismo?
        $l ~es donde $a está [p:cocinando]. | ¿[p:cuál] es el lugar donde está cocinando $a?
        $l ~es donde está [p:cocinando] $a ahora. | ¿[p:dónde] exactamente está cocinando $a ahora?
        $l ~es la habitación donde $a está [p:cocinando]. | ¿[p:cuál] es la habitación donde $a está cocinando?
        $l ~es el cuarto donde está [p:cocinando] $a. | ¿[p:cuál] es el cuarto donde está cocinando $a?
        ~es en $l donde $a está [p:cocinando]. | ¿en [p:qué lugar] está $a cocinando?
        ~es en $l donde está [p:cocinando] $a. | ¿[p:dónde] está $a cocinando en este instante?
    """, "no"),
}
