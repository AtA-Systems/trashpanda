# Did Rocky follow the directions?

Imagine Rocky carrying two bowls of ramen across town. At the last intersection he can take the red road or the blue road. You tell him to take red. Both roads end at the library.

**Rocky arrives at the library. Did he listen?**

There's no way to tell. Now send the blue road to the post office. Keep this map fixed and ask twice, once for each color. To get both answers right Rocky must distinguish the two requests.

## What happened in the experiment

We gave the prototype structured graphs and queries, not an English story. With both roads leading to the same place, accuracy was **96.88%**. With different destinations it was **46.53%**. On the same fork with two requests, the structured system answered both correctly in **20 of 576** paired comparisons. Those are repeats of 96 graphs across three checkpoints and two wordings, not 576 independent maps.

This matters for modular cognition. We suspected the part that reads English might be losing important details. Bypassing it didn't solve the problem. The result is consistent with taking a shortcut, but it doesn't tell us exactly which rule the model learned. Even picking the last label correctly wouldn't prove it followed a whole route.

[Read study 12B](record/COG-EXP-012B.md) · [Check the measurements](reproduce.md) · [Why we changed the test](record/COG-J-011.md) · [What we tried next](record/COG-EXP-013A.md)

## Where the ramen comes in

Try changing the noodles without touching the broth. Then change the broth. Each part can be prepared separately, but you still have to taste the assembled bowl. In our case the parts learn how to communicate. Unlike noodles, two components with exactly the same dimensions can disagree about what a message means. [Look inside the interface](architecture.md).
