"""Synthetic sense-disambiguation training frames: two narrow, then five diverse."""

FRAMES = {
    ("book", "en"): [
        (
            "[a:{a}] will [pv:book] a flight.",
            "[a:{a}] will read a [pv:book].",
            "[p:What] does book mean for [a:{a}]?",
        ),
        (
            "[a:{a}] will [pv:book] a room.",
            "[a:{a}] will open a [pv:book].",
            "[p:What] does book mean for [a:{a}] here?",
        ),
        (
            "Before the trip, [a:{a}] needs to [pv:book] a seat.",
            "Before the trip, [a:{a}] needs to pack a [pv:book].",
            "In the sentence about [a:{a}], [p:what] does book mean?",
        ),
        (
            "The room [a:{a}] wants to [pv:book] is small.",
            "The [pv:book] [a:{a}] wants to read is short.",
            "[p:Which meaning] of book fits the line about [a:{a}]?",
        ),
        (
            "Only [a:{a}] can [pv:book] a table for two.",
            "Only [a:{a}] can borrow a [pv:book] for a week.",
            "For [a:{a}], [p:how] is book used?",
        ),
        (
            "It is time for [a:{a}] to [pv:book] the return flight.",
            "It is time for [a:{a}] to return the [pv:book].",
            "[p:What meaning] does book have in the part about [a:{a}]?",
        ),
        (
            "If a seat is free, [a:{a}] can [pv:book] it online.",
            "If the [pv:book] is on the shelf, [a:{a}] can borrow it.",
            "When the text mentions [a:{a}], [p:what] does book mean?",
        ),
    ],
    ("study-noun", "en"): [
        (
            "[a:{a}] works in her [pv:study].",
            "[a:{a}] works on a [pv:study] of sleep.",
            "[p:What] does study mean for [a:{a}]?",
        ),
        (
            "[a:{a}] works in her quiet [pv:study].",
            "[a:{a}] works on a [pv:study] of birds.",
            "[p:What] does study mean for [a:{a}] here?",
        ),
        (
            "The door to the [pv:study] was open when [a:{a}] got home.",
            "The results of the [pv:study] were ready when [a:{a}] got home.",
            "In the line about [a:{a}], [p:which sense] of study fits?",
        ),
        (
            "At home, [a:{a}] uses the back room as a [pv:study].",
            "At work, [a:{a}] uses the data for a [pv:study] of sleep.",
            "[p:How] is study used in the sentence about [a:{a}]?",
        ),
        (
            "A desk and two chairs fill the [pv:study] where [a:{a}] writes.",
            "A hundred children took part in the [pv:study] that [a:{a}] led.",
            "For [a:{a}], [p:what] is the meaning of study?",
        ),
        (
            "[a:{a}] had a new desk put in her [pv:study].",
            "[a:{a}] had her [pv:study] of birds published in a journal.",
            "[p:Which meaning] of study goes with [a:{a}]?",
        ),
        (
            "To get some quiet, [a:{a}] went into her [pv:study] and shut the door.",
            "To learn more about sleep, [a:{a}] ran a [pv:study] for a year.",
            "When the text mentions [a:{a}], [p:what] does study mean?",
        ),
    ],
    ("cocina", "es"): [
        (
            "[a:{a}] [pv:cocina] arroz.",
            "[a:{a}] limpia la [pv:cocina].",
            "¿[p:Qué] significa cocina para [a:{a}]?",
        ),
        (
            "[a:{a}] [pv:cocina] pescado.",
            "[a:{a}] barre la [pv:cocina].",
            "¿[p:Qué] significa cocina para [a:{a}] aquí?",
        ),
        (
            "Por la noche, [a:{a}] [pv:cocina] para toda la familia.",
            "Por la noche, toda la familia se reúne con [a:{a}] en la [pv:cocina].",
            "En la frase sobre [a:{a}], ¿[p:qué sentido] tiene cocina?",
        ),
        (
            "El arroz que [a:{a}] [pv:cocina] lleva verduras.",
            "La [pv:cocina] que [a:{a}] acaba de pintar tiene dos ventanas.",
            "¿[p:Cómo] se usa cocina cuando se habla de [a:{a}]?",
        ),
        (
            "Es [a:{a}] quien [pv:cocina] el pescado los viernes.",
            "Es [a:{a}] quien lava el suelo de la [pv:cocina] los viernes.",
            "¿[p:Cuál] es el significado de cocina en la parte sobre [a:{a}]?",
        ),
        (
            "Mientras [a:{a}] [pv:cocina] la sopa, su hermana pone la mesa.",
            "Mientras [a:{a}] pone la mesa, su hermana entra en la [pv:cocina].",
            "Al mencionar a [a:{a}], ¿[p:qué] quiere decir cocina?",
        ),
        (
            "En casa de [a:{a}] siempre se come bien porque ella [pv:cocina] muy bien.",
            "En casa de [a:{a}] hay una mesa grande junto a la puerta de la [pv:cocina].",
            "Para [a:{a}], ¿[p:qué significado] tiene la palabra cocina?",
        ),
    ],
    ("banco", "es"): [
        (
            "[a:{a}] se sienta en un [pv:banco] del parque.",
            "[a:{a}] guarda dinero en el [pv:banco].",
            "¿[p:Qué] significa banco para [a:{a}]?",
        ),
        (
            "[a:{a}] se sienta en un [pv:banco] de la plaza.",
            "[a:{a}] guarda sus ahorros en el [pv:banco].",
            "¿[p:Qué] significa banco para [a:{a}] aquí?",
        ),
        (
            "Para descansar, [a:{a}] busca un [pv:banco] donde sentarse.",
            "Para ahorrar, [a:{a}] abre una cuenta en el [pv:banco].",
            "En la frase sobre [a:{a}], ¿[p:qué] quiere decir banco?",
        ),
        (
            "El [pv:banco] donde se sentó [a:{a}] era de madera.",
            "El [pv:banco] donde [a:{a}] tiene su cuenta abre a las nueve.",
            "¿[p:Qué sentido] tiene banco cuando se habla de [a:{a}]?",
        ),
        (
            "A [a:{a}] le gusta leer sentada en el [pv:banco] del jardín.",
            "A [a:{a}] le gusta llevar sus ahorros al [pv:banco].",
            "¿[p:Cómo] se usa la palabra banco en la parte sobre [a:{a}]?",
        ),
        (
            "Cuando se cansó de caminar, [a:{a}] se tumbó en un [pv:banco] bajo un árbol.",
            "Cuando quiso comprar una casa, [a:{a}] pidió un préstamo al [pv:banco].",
            "Para [a:{a}], ¿[p:cuál] es el significado de banco?",
        ),
        (
            "Quedaba sitio para [a:{a}] en el [pv:banco] de madera junto al lago.",
            "Quedaba poco dinero en la cuenta que [a:{a}] tenía en el [pv:banco].",
            "¿[p:Qué significado] tiene banco en la oración sobre [a:{a}]?",
        ),
    ],
}
