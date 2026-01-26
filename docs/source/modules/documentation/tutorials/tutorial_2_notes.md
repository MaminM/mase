# MaseGraph with Custom Arguments

HuggingFace models are meant to be flexible, allot of their layers are optional. This isn't a problem, except, there is a lot of conditional logic based on these optional layers.

For example, if this layer is not None, then calculate loss. This computation must be recorded in the MaseGraph.

To resolve this, the mase graph constructor must be passed in `hf_input_names` in this case, which lists all the optional layers that we choose, and therefore conditional logic can be evaluated correctly.

e.g.

````python 
mg = MaseGraph(
    model,
    hf_input_names=[
        "input_ids",
        "attention_mask",
        "labels",
    ],
)
````

**TODO:** Analyse the two images

This is the graph with all three optional layers.
![imgs](imgs/mase_graph_full.svg)

This is the graph with *just* the `input_ids` optional layer
![imgs](imgs/mase_graph_just_input_ids.svg)