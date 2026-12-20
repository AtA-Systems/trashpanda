"""Controlled English/Spanish passages for the exploratory 17VC pilot.

Indices are shared across languages. Frames cross two statement forms with
two question forms; only the pairings, not the words, are new in frames 2–3.
"""

# Alternate masculine and feminine so both inventory sizes are balanced.
OBJECTS = (
    # Compact inventory, 0–63
    ('glass', 'vaso', 'm'), ('cup', 'taza', 'f'),
    ('plate', 'plato', 'm'), ('spoon', 'cuchara', 'f'),
    ('fork', 'tenedor', 'm'), ('bottle', 'botella', 'f'),
    ('knife', 'cuchillo', 'm'), ('pitcher', 'jarra', 'f'),
    ('bowl', 'cuenco', 'm'), ('tray', 'bandeja', 'f'),
    ('ladle', 'cucharón', 'm'), ('spatula', 'espátula', 'f'),
    ('strainer', 'colador', 'm'), ('frying pan', 'sartén', 'f'),
    ('funnel', 'embudo', 'm'), ('pot', 'olla', 'f'),
    ('book', 'libro', 'm'), ('magazine', 'revista', 'f'),
    ('notebook', 'cuaderno', 'm'), ('folder', 'carpeta', 'f'),
    ('pencil', 'lápiz', 'm'), ('ruler', 'regla', 'f'),
    ('pen', 'bolígrafo', 'm'), ('calculator', 'calculadora', 'f'),
    ('envelope', 'sobre', 'm'), ('card', 'tarjeta', 'f'),
    ('phone', 'teléfono', 'm'), ('camera', 'cámara', 'f'),
    ('mirror', 'espejo', 'm'), ('lamp', 'lámpara', 'f'),
    ('clock', 'reloj', 'm'), ('candle', 'vela', 'f'),
    ('cushion', 'cojín', 'm'), ('blanket', 'manta', 'f'),
    ('mat', 'tapete', 'm'), ('pillow', 'almohada', 'f'),
    ('stool', 'taburete', 'm'), ('chair', 'silla', 'f'),
    ('bucket', 'cubo', 'm'), ('broom', 'escoba', 'f'),
    ('brush', 'cepillo', 'm'), ('sponge', 'esponja', 'f'),
    ('comb', 'peine', 'm'), ('towel', 'toalla', 'f'),
    ('hammer', 'martillo', 'm'), ('flashlight', 'linterna', 'f'),
    ('umbrella', 'paraguas', 'm'), ('suitcase', 'maleta', 'f'),
    ('hat', 'sombrero', 'm'), ('scarf', 'bufanda', 'f'),
    ('coat', 'abrigo', 'm'), ('shirt', 'camisa', 'f'),
    ('belt', 'cinturón', 'm'), ('skirt', 'falda', 'f'),
    ('shoe', 'zapato', 'm'), ('boot', 'bota', 'f'),
    ('sock', 'calcetín', 'm'), ('backpack', 'mochila', 'f'),
    ('balloon', 'globo', 'm'), ('ball', 'pelota', 'f'),
    ('drum', 'tambor', 'm'), ('doll', 'muñeca', 'f'),
    ('vase', 'jarrón', 'm'), ('box', 'caja', 'f'),
    # Expansion, 64–127
    ('grater', 'rallador', 'm'), ('teapot', 'tetera', 'f'),
    ('salt shaker', 'salero', 'm'), ('toaster', 'tostadora', 'f'),
    ('rolling pin', 'rodillo', 'm'), ('napkin', 'servilleta', 'f'),
    ('apron', 'delantal', 'm'), ('lid', 'tapa', 'f'),
    ('corkscrew', 'sacacorchos', 'm'), ('can', 'lata', 'f'),
    ('thermos', 'termo', 'm'), ('coffee maker', 'cafetera', 'f'),
    ('tablecloth', 'mantel', 'm'), ('basket', 'cesta', 'f'),
    ('jar', 'tarro', 'm'), ('bag', 'bolsa', 'f'),
    ('fan', 'ventilador', 'm'), ('iron', 'plancha', 'f'),
    ('hair dryer', 'secador', 'm'), ('vacuum cleaner', 'aspiradora', 'f'),
    ('dustpan', 'recogedor', 'm'), ('mop', 'fregona', 'f'),
    ('rag', 'trapo', 'm'), ('sheet', 'sábana', 'f'),
    ('soap dispenser', 'dispensador de jabón', 'm'), ('curtain', 'cortina', 'f'),
    ('screwdriver', 'destornillador', 'm'), ('saw', 'sierra', 'f'),
    ('padlock', 'candado', 'm'), ('key', 'llave', 'f'),
    ('flowerpot', 'macetero', 'm'), ('watering can', 'regadera', 'f'),
    ('wallet', 'billetero', 'm'), ('sandal', 'sandalia', 'f'),
    ('dress', 'vestido', 'm'), ('jacket', 'chaqueta', 'f'),
    ('sweater', 'suéter', 'm'), ('tie', 'corbata', 'f'),
    ('glove', 'guante', 'm'), ('cap', 'gorra', 'f'),
    ('ring', 'anillo', 'm'), ('bracelet', 'pulsera', 'f'),
    ('necklace', 'collar', 'm'), ('ribbon', 'cinta', 'f'),
    ('button', 'botón', 'm'), ('needle', 'aguja', 'f'),
    ('thimble', 'dedal', 'm'), ('zipper', 'cremallera', 'f'),
    ('whistle', 'silbato', 'm'), ('flute', 'flauta', 'f'),
    ('violin', 'violín', 'm'), ('guitar', 'guitarra', 'f'),
    ('die', 'dado', 'm'), ('kite', 'cometa', 'f'),
    ('skateboard', 'monopatín', 'm'), ('racket', 'raqueta', 'f'),
    ('helmet', 'casco', 'm'), ('bicycle', 'bicicleta', 'f'),
    ('poster', 'póster', 'm'), ('photograph', 'fotografía', 'f'),
    ('calendar', 'calendario', 'm'), ('label', 'etiqueta', 'f'),
    ('marker', 'rotulador', 'm'), ('stapler', 'grapadora', 'f'),
)

COLORS = (
    ('red', 'rojo', 'roja'), ('blue', 'azul', 'azul'),
    ('green', 'verde', 'verde'), ('yellow', 'amarillo', 'amarilla'),
    ('black', 'negro', 'negra'), ('white', 'blanco', 'blanca'),
    ('purple', 'morado', 'morada'), ('gray', 'gris', 'gris'),
)

ROOMS = (
    ('the kitchen', 'la cocina'), ('the bedroom', 'el dormitorio'),
    ('the bathroom', 'el baño'), ('the living room', 'la sala de estar'),
    ('the dining room', 'el comedor'), ('the study', 'el estudio'),
    ('the garage', 'el garaje'), ('the basement', 'el sótano'),
)


def _language(lang: str) -> int:
    return ('en', 'es').index(lang)


def _subject(obj: int, color: int, lang: str) -> str:
    en, es, gender = OBJECTS[obj]
    english, masculine, feminine = COLORS[color]
    if lang == 'en':
        return f'the {english} {en}'
    if gender == 'm':
        return f'el {es} {masculine}'
    return f'la {es} {feminine}'


def render(facts, query, lang: str, frame: int = 0) -> str:
    """Preserve fact order and render the query independently, without lookup."""
    column = _language(lang)
    if frame not in (0, 1, 2, 3):
        raise ValueError('Unknown passage frame')
    alternate_statement = frame in (1, 3)
    alternate_question = frame in (1, 2)
    target = _subject(*query, lang)
    if lang == 'en':
        verb = 'is located in' if alternate_statement else 'is in'
        question = (f'Which room is {target} in ?' if alternate_question
                    else f'Where is {target} ?')
    else:
        verb = 'se encuentra en' if alternate_statement else 'está en'
        question = (f'¿ En qué habitación está {target} ?' if alternate_question
                    else f'¿ Dónde está {target} ?')
    statements = [
        f'{_subject(obj, color, lang).capitalize()} {verb} {ROOMS[room][column]} .'
        for obj, color, room in facts
    ]
    return ' '.join([*statements, question])


def answer(room_idx: int, lang: str) -> str:
    return ROOMS[room_idx][_language(lang)].capitalize() + '.'


def vocab(lang: str) -> list[str]:
    """Fixed per-language union for both arms, using only training frames."""
    words = {word for room in range(len(ROOMS)) for word in answer(room, lang).split()}
    for obj in range(len(OBJECTS)):
        # Cycle separately by gender so every adjective form occurs.
        color = (obj // 2) % len(COLORS)
        room = obj % len(ROOMS)
        for frame in (0, 1):
            words.update(render(((obj, color, room),) * 3, (obj, color), lang, frame).split())
    return ['<pad>', '<bos>', '<eos>', '<unk>', *sorted(words)]
