# Did Rocky follow the directions?

Imagine Rocky carrying two bowls of ramen across town. At the last intersection he can take the red road or the blue road. You tell him to take red. If both roads end at the library, arriving there does not show that he followed the instruction.

This is a useful architecture test: a module can emit the expected answer while dropping the distinction the next module needed. A modular system therefore needs counterfactual inputs, paired requests and failure accounting, not only an aggregate endpoint score.

## What happened in the experiment

We gave the prototype structured graphs and queries, not an English story. With both roads leading to the same place, accuracy was **96.88%**. With different destinations it was **46.53%**. On the same fork with two requests, the structured system answered both correctly in **20 of 576** paired comparisons. Those are repeats of 96 graphs across three checkpoints and two wordings, not 576 independent maps.

The observation is consistent with a shortcut, but it does not identify the learned rule; even choosing the final label correctly would not prove that the whole route was followed. The result is a limit on what the interface and score establish.

[Read the study record](record/COG-EXP-012B.md) · [Check the stored measurements](reproduce.md) · [See the protocol change](record/COG-J-011.md) · [Review limits and negative results](findings.md)

## Where the ramen comes in

Change the noodles without touching the broth, then change the broth. Each part can be prepared separately, but the assembled bowl still needs a taste test. Here, the parts must agree on the meaning of a message: equal tensor dimensions are not enough. [Look inside the interface](architecture.md); a planned study would then set the complete system beside matched alternatives under the same task and resource accounting.
