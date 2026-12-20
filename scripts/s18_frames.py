"""Reviewed Luna 6 frame bank. Columns per sequence: sanity, development, confirmation.

Each noun phrase carries its article. All movable items are feminine in Spanish.
The generator, never an LLM, binds the participants and determines the labels.
"""
NAMES = ('Alba Belén Camila Diana Elena Fátima Gloria Irene Julia Karla Laura Marta '
         'Nora Olga Paula Raquel Sara Valeria Zoe Adela Blanca Clara Elisa Flora '
         'Gema Inés Jimena Lola Mónica Pilar Rocío Sonia Vera Yolanda').split()
OBJECTS = (
    ('cup', 'taza'), ('box', 'caja'), ('bag', 'bolsa'), ('bottle', 'botella'),
    ('key', 'llave'), ('doll', 'muñeca'), ('ball', 'pelota'), ('scarf', 'bufanda'),
    ('folder', 'carpeta'), ('pencil case', 'cartuchera'), ('wallet', 'cartera'),
    ('camera', 'cámara'), ('backpack', 'mochila'), ('ribbon', 'cinta'),
    ('spoon', 'cuchara'), ('pen', 'pluma'), ('card', 'tarjeta'), ('cap', 'gorra'),
    ('notebook', 'libreta'), ('magazine', 'revista'), ('stapler', 'grapadora'),
    ('calculator', 'calculadora'), ('flashlight', 'linterna'), ('blanket', 'manta'),
    ('towel', 'toalla'), ('shirt', 'camisa'),
)
COLORS = (('red', 'roja'), ('blue', 'azul'), ('green', 'verde'), ('white', 'blanca'),
          ('black', 'negra'), ('yellow', 'amarilla'), ('purple', 'morada'), ('gray', 'gris'))
ROOMS = (
    ('the study', 'el despacho'), ('the garage', 'el garaje'), ('the kitchen', 'la cocina'),
    ('the dining room', 'el comedor'), ('the living room', 'la sala de estar'),
    ('the bedroom', 'el dormitorio'), ('the basement', 'el sótano'), ('the attic', 'el ático'),
)
STATUS = {'missing': ('not specified', 'no se especifica'),
          'conflict': ('conflicting information', 'información contradictoria')}

# For each row: the first and second participant's meanings, English and Spanish.
SENSES = {
    'book': (('reserve', 'reservar'), ('a publication', 'una publicación')),
    'watch': (('observe', 'observar'), ('a timepiece', 'un reloj')),
    'bank': (('the edge of a waterway', 'la orilla'), ('a financial institution', 'una entidad financiera')),
    'study': (('a private office', 'un despacho'), ('research', 'una investigación')),
    'cocina': (('prepares food', 'prepara comida'), ('a kitchen', 'una habitación para cocinar')),
    'vino': (('came', 'llegó'), ('wine', 'una bebida')),
    'banco': (('a bench', 'un asiento'), ('a financial institution', 'una entidad financiera')),
    'vela': (('a candle', 'una candela'), ('a sail', 'una pieza de tela que impulsa el barco')),
}

# Positive, negative, and two location questions.
LOCATION = {
    'en': (
        ('{x} is in {p}.', '{x} is not in {p}.', 'Where is {x}?', 'In what location is {x}?'),
        ('Right now, {x} is in {p}.', 'Right now, {x} is not in {p}.',
         'Where is {x} located?', 'In which room can you find {x}?'),
        ('{x} can be found in {p}.', '{x} cannot be found in {p}.',
         'Which room holds {x}?', 'Where exactly is {x} now?'),
    ),
    'es': (
        ('{x} está en {p}.', '{x} no está en {p}.', '¿Dónde está {x}?', '¿En qué lugar está {x}?'),
        ('Ahora mismo, {x} está en {p}.', 'Ahora mismo, {x} no está en {p}.',
         '¿Dónde se encuentra {x}?', '¿En qué lugar está ahora {x}?'),
        ('En {p} se encuentra {x}.', 'En {p} no se encuentra {x}.',
         '¿En qué habitación se encuentra {x}?', '¿Dónde está exactamente {x}?'),
    ),
}
# Different mention orders, same transfer from a to b. Ask for b in both forms.
TRANSFER = {
    'en': (
        ('{a} gave {x} to {b}.', '{b} received {x} from {a}.',
         'Who received {x}?', 'Who was given {x}?'),
        ('{a} handed {x} to {b}.', '{x} was handed to {b} by {a}.',
         'To whom was {x} handed?', 'Who got {x}?'),
        ('During the rehearsal, {a} handed {b} {x}.', 'During the rehearsal, {b} got {x} from {a}.',
         'Who ended up with {x} in the exchange?', 'Who was the recipient of {x}?'),
    ),
    'es': (
        ('{a} le entregó {x} a {b}.', '{b} recibió {x} de {a}.',
         '¿Quién recibió {x}?', '¿A quién le entregaron {x}?'),
        ('{a} le dio {x} a {b}.', '{x} fue entregada a {b} por {a}.',
         '¿A quién le dieron {x}?', '¿Quién recibió {x} en el intercambio?'),
        ('Durante el ensayo, {a} le entregó {x} a {b}.', 'Durante el ensayo, {b} recibió {x} de manos de {a}.',
         '¿Quién se quedó con {x} tras el intercambio?', '¿Quién fue la destinataria de {x}?'),
    ),
}
LEXICAL = {
    'book': (
        ('{a} will book a train ticket.', '{b} will read a printed book.'),
        ('After lunch, {a} will book a flight.', 'At home, {b} will open a book.'),
        ('Before noon, {a} plans to book a sleeper berth online.', '{b} is reading a poetry book beside the stove.'),
    ),
    'watch': (
        ('{a} will watch a race.', '{b} checks the time on a watch.'),
        ('Tonight, {a} will watch a match.', 'This morning, {b} bought a new watch.'),
        ('From the balcony, {a} plans to watch the fencing final.', 'While waiting for the bus, {b} checks a watch.'),
    ),
    'bank': (
        ('{a} rests on the grassy bank of a river.', '{b} visits a bank to deposit money.'),
        ('Beside the stream, {a} sits on the bank.', 'After work, {b} withdraws cash at the bank.'),
        ('For lunch, {a} plans a picnic on the bank of a canal.', '{b} plans to consult a bank about a mortgage next week.'),
    ),
    'study': (
        ('{a} sits in a private study furnished with a desk.', '{b} reads a scientific study.'),
        ('At home, {a} paints the walls of the study.', 'At the university, {b} publishes a study on sleep.'),
        ('During the reception, {a} sits in a book-lined study.', 'During the debate, {b} cites a medical study.'),
    ),
    'cocina': (
        ('{a} cocina arroz.', '{b} limpia el suelo de la cocina.'),
        ('Cada domingo, {a} cocina para su familia.', 'Por la tarde, {b} pinta las paredes de la cocina.'),
        ('En una olla de barro, {a} cocina un guiso.', 'Después del almuerzo, {b} barre la cocina.'),
    ),
    'vino': (
        ('{a} vino a la fiesta.', '{b} sirvió vino.'),
        ('El viernes, {a} vino a cenar.', 'En la tienda, {b} compró vino.'),
        ('En un carruaje antiguo, {a} vino al festival.', 'Durante la cena, {b} sirvió vino especiado.'),
    ),
    'banco': (
        ('{a} se sentó en un banco del parque.', '{b} depositó dinero en un banco.'),
        ('En la plaza, {a} descansó en un banco.', 'El lunes, {b} abrió una cuenta en el banco.'),
        ('Junto al estanque, {a} se sentó en un banco de piedra.', 'Antes del cierre, {b} ingresó sus ahorros en un banco local.'),
    ),
    'vela': (
        ('{a} encendió una vela de cera.', '{b} izó una vela en un barco.'),
        ('Al anochecer, {a} apagó la vela de la mesa.', 'En cubierta, {b} ajustó la vela del barco.'),
        ('Para iluminar el pasillo, {a} encendió una vela aromática.', 'Al salir de la bahía, {b} izó una vela triangular en el velero.'),
    ),
}
MEANING = {
    'en': (
        ('What does “{word}” mean in the part about {t}?', 'In the part about {t}, what does “{word}” mean?'),
        ('Which sense of “{word}” applies to {t}?', 'How is “{word}” used in the sentence about {t}?'),
        ('In the account of {t}, how should “{word}” be understood?', 'What is meant by “{word}” in the description of {t}?'),
    ),
    'es': (
        ('¿Qué significa «{word}» en la parte sobre {t}?', 'En la parte sobre {t}, ¿qué quiere decir «{word}»?'),
        ('En la frase sobre {t}, ¿qué significa «{word}»?', '¿Con qué sentido se usa «{word}» al hablar de {t}?'),
        ('¿Qué quiere decir «{word}» en el caso de {t}?', '¿Cómo se interpreta «{word}» en el contexto de {t}?'),
    ),
}
# Both orders of the positive and excluded place must be usable for either person.
ACTIVITY = {
    'en': (
        ('{t} will study in {p}, not in {n}.', '{t} will not study in {n} but in {p}.',
         'Where will {t} study?', 'In what location will {t} study?'),
        ('{t} will study only in {p}, not in {n}.', '{t} will not study in {n} and will study in {p}.',
         'In which room will {t} study?', 'Where does {t} plan to study?'),
        ('Before the exam, {t} will study in {p} rather than in {n}.',
         'Before the exam, {t} will study not in {n} but in {p}.',
         'Where will {t} study before the exam?', 'Which place will {t} study in before the exam?'),
    ),
    'es': (
        ('{t} cocina en {p}, no en {n}.', '{t} no cocina en {n}, sino en {p}.',
         '¿Dónde cocina {t}?', '¿En qué lugar cocina {t}?'),
        ('{t} solo cocina en {p}, no en {n}.', '{t} no cocina en {n}; cocina en {p}.',
         '¿En qué habitación cocina {t}?', '¿Dónde se dedica {t} a cocinar?'),
        ('Por la mañana, {t} cocina en {p} en vez de en {n}.', 'Por la mañana, {t} no cocina en {n}, sino en {p}.',
         '¿En qué lugar cocina {t} por la mañana?', 'Por la mañana, ¿dónde cocina {t}?'),
    ),
}
