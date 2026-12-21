"""Independent synthetic 18B2x frames. Each list has four dev then four locked items."""

FRAMES = {
    ("book", "en"): [
        (
            "Before lunch, [a:{a}] needs to [pv:book] a room for the night.",
            "Before lunch, [a:{a}] needs to return a [pv:book] to the library.",
            "[p:What] does 'book' mean in the sentence about [a:{a}]?",
        ),
        (
            "[a:{a}] can [pv:book] a seat by the window.",
            "[a:{a}] can read a [pv:book] by the window.",
            "For [a:{a}], [p:which meaning] of 'book' fits?",
        ),
        (
            "To [pv:book] a table for two, [a:{a}] called the cafe.",
            "To find a [pv:book] of songs, [a:{a}] searched the shelves.",
            "[p:How] is 'book' used here with [a:{a}]?",
        ),
        (
            "The first thing [a:{a}] did was [pv:book] a flight home.",
            "The first thing [a:{a}] did was open a [pv:book] of maps.",
            "In the line about [a:{a}], [p:what] does 'book' stand for?",
        ),
        (
            "[a:{a}] asked if she could [pv:book] the hall for a party.",
            "[a:{a}] asked if she could borrow a [pv:book] of poems.",
            "[p:Which sense] of 'book' goes with [a:{a}]?",
        ),
        (
            "With one call, [a:{a}] was able to [pv:book] a taxi for six.",
            "With one hand, [a:{a}] held the [pv:book] open at page six.",
            "When we read about [a:{a}], [p:how] should we understand 'book'?",
        ),
        (
            "[a:{a}] would rather [pv:book] the tickets now than wait until May.",
            "[a:{a}] would rather read the [pv:book] than see the film.",
            "'book' has [p:what meaning] in the example about [a:{a}]?",
        ),
        (
            "It took [a:{a}] an hour to [pv:book] a tour of the city.",
            "It took [a:{a}] an hour to finish the last chapter of the [pv:book].",
            "[p:What] is meant by 'book' in the case of [a:{a}]?",
        ),
    ],
    ("study-noun", "en"): [
        (
            "[a:{a}] put a desk in her [pv:study] at home.",
            "[a:{a}] put the results of her [pv:study] in a chart.",
            "In this example about [a:{a}], [p:what] is a 'study'?",
        ),
        (
            "The [pv:study] where [a:{a}] works has a door to the garden.",
            "The [pv:study] that [a:{a}] led tested two ways to grow beans.",
            "[p:Which meaning] of 'study' fits the line about [a:{a}]?",
        ),
        (
            "After dinner, [a:{a}] went upstairs to her [pv:study] to write.",
            "After dinner, [a:{a}] read a [pv:study] on the effects of sleep.",
            "For [a:{a}], [p:what] does 'study' refer to?",
        ),
        (
            "[a:{a}] had the walls of her [pv:study] painted white.",
            "[a:{a}] had the findings of her [pv:study] checked by a second team.",
            "[p:How] should 'study' be read in the sentence about [a:{a}]?",
        ),
        (
            "At the end of the hall is the [pv:study] [a:{a}] uses for quiet work.",
            "At the end of the report is a [pv:study] [a:{a}] did on air quality.",
            "[p:What kind of thing] is the 'study' mentioned with [a:{a}]?",
        ),
        (
            "[a:{a}] turned the spare bedroom into a [pv:study] of her own.",
            "[a:{a}] gathered data for a [pv:study] of her own on bird calls.",
            "The word 'study' means [p:what] here for [a:{a}]?",
        ),
        (
            "While [a:{a}] was out, the cat slipped into her [pv:study] and hid under the desk.",
            "While [a:{a}] was away, her team published a [pv:study] on heart health.",
            "In the story about [a:{a}], [p:which sense] of 'study' is used?",
        ),
        (
            "From the window of her [pv:study], [a:{a}] could see the school.",
            "From a [pv:study] of test scores, [a:{a}] learned that smaller classes helped.",
            "[p:What] do we mean by 'study' when talking about [a:{a}]?",
        ),
    ],
    ("cocina", "es"): [
        (
            "Los domingos, [a:{a}] [pv:cocina] arroz para toda la familia.",
            "Los domingos, [a:{a}] limpia el suelo de la [pv:cocina].",
            "¿[p:Qué] significa 'cocina' en la frase sobre [a:{a}]?",
        ),
        (
            "[a:{a}] [pv:cocina] el pescado con limón y sal.",
            "[a:{a}] deja el pescado en la mesa de la [pv:cocina].",
            "En el caso de [a:{a}], ¿[p:qué sentido] tiene 'cocina'?",
        ),
        (
            "Mientras [a:{a}] [pv:cocina] la sopa, su hija pone la mesa.",
            "Mientras [a:{a}] está en la [pv:cocina], su hija juega en el patio.",
            "¿[p:Cómo] se usa 'cocina' al hablar de [a:{a}]?",
        ),
        (
            "Es [a:{a}] quien [pv:cocina] las verduras al vapor.",
            "Es [a:{a}] quien abre la ventana de la [pv:cocina].",
            "¿[p:Cuál] es el significado de 'cocina' en el ejemplo de [a:{a}]?",
        ),
        (
            "El pollo que [a:{a}] [pv:cocina] a fuego lento queda muy tierno.",
            "La casa que [a:{a}] acaba de comprar tiene una [pv:cocina] muy amplia.",
            "Aquí, al mencionar a [a:{a}], ¿[p:qué] quiere decir 'cocina'?",
        ),
        (
            "Para ahorrar tiempo, [a:{a}] [pv:cocina] las lentejas por la noche.",
            "Para tener más luz, [a:{a}] pinta de blanco las paredes de la [pv:cocina].",
            "¿[p:Qué significado] encaja con 'cocina' en la oración sobre [a:{a}]?",
        ),
        (
            "Si hay visitas, [a:{a}] [pv:cocina] pasta para todos.",
            "Si hay visitas, [a:{a}] lleva más sillas a la [pv:cocina].",
            "¿En [p:qué sentido] se emplea 'cocina' en la historia de [a:{a}]?",
        ),
        (
            "En casa [a:{a}] [pv:cocina] la carne y su hermana prepara la ensalada.",
            "En casa [a:{a}] barre la [pv:cocina] y su hermana limpia el baño.",
            "Al leer sobre [a:{a}], ¿[p:cómo] debemos entender 'cocina'?",
        ),
    ],
    ("banco", "es"): [
        (
            "[a:{a}] se sentó en un [pv:banco] a la sombra de un árbol.",
            "[a:{a}] abrió una cuenta en un [pv:banco] cerca de casa.",
            "¿A [p:qué] se refiere 'banco' en la frase sobre [a:{a}]?",
        ),
        (
            "Al salir del parque, [a:{a}] vio un [pv:banco] de madera con el respaldo roto.",
            "Al salir del trabajo, [a:{a}] pasó por el [pv:banco] para sacar dinero.",
            "Para [a:{a}], ¿[p:qué] significa aquí 'banco'?",
        ),
        (
            "El [pv:banco] donde [a:{a}] se sentaba tenía sitio para tres personas.",
            "El [pv:banco] donde [a:{a}] guardaba sus ahorros cobraba pocas comisiones.",
            "¿[p:Qué clase] de 'banco' aparece en el ejemplo de [a:{a}]?",
        ),
        (
            "Como estaba cansada, [a:{a}] se tumbó en un [pv:banco] del jardín.",
            "Como necesitaba dinero, [a:{a}] pidió un préstamo al [pv:banco].",
            "En la oración sobre [a:{a}], ¿[p:cuál] es el sentido de 'banco'?",
        ),
        (
            "A [a:{a}] le gusta sentarse a leer en el [pv:banco] de la plaza.",
            "A [a:{a}] le gusta pagar las facturas desde la aplicación del [pv:banco].",
            "¿[p:Cómo] se entiende 'banco' cuando hablamos de [a:{a}]?",
        ),
        (
            "Antes de sentarse, [a:{a}] quitó las hojas del [pv:banco] del parque.",
            "Antes de viajar, [a:{a}] cambió euros por dólares en el [pv:banco].",
            "Al leer la frase de [a:{a}], ¿[p:qué significado] tiene 'banco'?",
        ),
        (
            "[a:{a}] encontró un [pv:banco] libre y se sentó a esperar el autobús.",
            "[a:{a}] llamó al [pv:banco] y pidió una tarjeta de crédito.",
            "¿[p:Qué sentido] de 'banco' encaja en el caso de [a:{a}]?",
        ),
        (
            "Para descansar un rato, [a:{a}] buscó un [pv:banco] con respaldo.",
            "Para comprar un piso, [a:{a}] buscó un [pv:banco] que ofreciera préstamos baratos.",
            "En la historia de [a:{a}], ¿[p:qué] quiere decir la palabra 'banco'?",
        ),
    ],
}
