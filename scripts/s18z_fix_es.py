"""Spanish review corrections, indexed within each original 18Z frame bank."""


def _pair(assertion, question):
    """Mark the negation site with | so both assertions have identical scope."""
    before, after = assertion.split("|")
    return before + after, before + "[n:no] " + after, question


def correct(banks):
    """Apply the Spanish review in place, retaining the original frame order."""
    rate, monitor, locked = (banks[key] for key in ("rate", "monitor", "locked"))

    rate["at", "es"][1] = _pair(
        "ahora |[p:está] la [t:{t}] [c:{c}] en [l:{l}].",
        "¿me recuerdas [p:dónde] está ahora la [t:{t}] [c:{c}]?",
    )
    rate["at", "es"][5] = _pair(
        "por ahora la [t:{t}] [c:{c}] |[p:está] en [l:{l}].",
        "por ahora, ¿en qué sitio [p:está] la [t:{t}] [c:{c}]?",
    )
    monitor["at", "es"][0] = _pair(
        "confirmamos que la [t:{t}] [c:{c}] |[p:está] en [l:{l}].",
        "¿[p:dónde] está la [t:{t}] [c:{c}] según nuestra confirmación?",
    )
    monitor["at", "es"][1] = _pair(
        "en [l:{l}] |[p:está] la [t:{t}] [c:{c}] ahora.",
        "¿en qué sitio [p:está] ahora la [t:{t}] [c:{c}]?",
    )
    monitor["at", "es"][2] = _pair(
        "la [t:{t}] [c:{c}] |se [p:halla] en [l:{l}].",
        "¿[p:dónde] se halla la [t:{t}] [c:{c}]?",
    )
    monitor["at", "es"][7] = _pair(
        "durante la descarga la [t:{t}] [c:{c}] |[p:está] en [l:{l}].",
        "durante la descarga, ¿en qué lugar [p:está] la [t:{t}] [c:{c}]?",
    )
    locked["at", "es"][1] = _pair(
        "en [l:{l}] |se [p:halla] la [t:{t}] [c:{c}].",
        "¿[p:dónde] se halla la [t:{t}] [c:{c}]?",
    )
    locked["at", "es"][12] = _pair(
        "la [t:{t}] [c:{c}] |se [p:sitúa] en [l:{l}].",
        "¿en qué lugar se [p:sitúa] la [t:{t}] [c:{c}]?",
    )

    rate["give", "es"][7] = (
        "a la salida, [a:{a}] [p:entregó] la [t:{t}] [c:{c}] a [r:{r}].",
        "",
        "a la salida, ¿[p:quién] recibió la [t:{t}] [c:{c}]?",
    )
    give = locked["give", "es"]
    give[3] = ("[r:{r}] [p:obtuvo] la [t:{t}] [c:{c}] de [a:{a}].", "", give[3][2])

    for bank, index, place in ((rate, 5, "lugar"), (monitor, 3, "sitio")):
        bank["cook", "es"][index] = _pair(
            "[a:{a}] |va a [p:cocinar] el arroz en [l:{l}] hoy.",
            "¿en qué " + place + " va a [p:cocinar] [a:{a}] el arroz hoy?",
        )
    monitor["cook", "es"][1] = _pair(
        "[a:{a}] |[p:cocinará] en [l:{l}] al amanecer.",
        "al amanecer, ¿en qué lugar [p:cocinará] [a:{a}]?",
    )
    monitor["cook", "es"][6] = _pair(
        "[a:{a}] |[p:cocinará] en [l:{l}] el lunes.",
        "el lunes, ¿[p:dónde] cocinará [a:{a}]?",
    )
    monitor["cook", "es"][7] = _pair(
        "tras el descanso [a:{a}] |[p:cocinará] pescado en [l:{l}].",
        "tras el descanso, ¿en qué sitio [p:cocinará] [a:{a}] pescado?",
    )
    locked["cook", "es"][7] = _pair(
        "[a:{a}] |[p:cocinará] en [l:{l}] próximamente.",
        "¿en qué lugar [p:cocinará] [a:{a}] próximamente?",
    )

    # Only replace the ambiguous sense; keep its counterpart and question intact.
    for bank, index, room in (
        (rate, 3, "Por la noche [a:{a}] cierra la puerta que comunica la [pv:cocina] con el pasillo."),
        (monitor, 2, "[a:{a}] mide la puerta que comunica la [pv:cocina] con el comedor."),
    ):
        rows = bank["cocina", "es"]
        verb, _, question = rows[index]
        rows[index] = (verb, room, question)

    for bank, task, index, first in (
        (monitor, "banco", 4, "Por la tarde [a:{a}] lijó el respaldo del [pv:banco] de madera."),
        (locked, "banco", 0, "[a:{a}] reparó una pata del [pv:banco] donde se sentaba a leer."),
        (locked, "banco", 5, "En ese [pv:banco] del parque [a:{a}] se sentaba a leer."),
        (locked, "cocina", 3, "[a:{a}] [pv:cocina] un estofado de ternera con leña."),
        (locked, "cocina", 14, "Ese plato lo [pv:cocina] [a:{a}] en cazuela de barro."),
    ):
        rows = bank[task, "es"]
        rows[index] = (first, *rows[index][1:])
