# Post-Training Quantisation

This is just a transformation pass. The config requried includes
- integer and fractional width
- `linear`? what does that mean? it's the name of the layer

This is what the call stack looks like:

`passes.quantize_transform_pass` -> `graph_iterator_quantize_by_name` -> conditional that looks like this:

```python
def graph_iterator_quantize_by_name(graph, config: dict):
    for node in graph.fx_graph.nodes:
        if get_mase_op(node) not in QUANTIZEABLE_OP:
            continue
        ...
```

`QUANTIZEABLE_OP` is a list of names (string) for each layer, `linear` is one of them.


Inside the config is there is a field called `"by"`, that's how we decide which iterator to use
- `graph_iterator_quantize_by_type`
- `graph_iterator_quantize_by_name`
- `graph_iterator_quantize_by_regex_name`

```python
quantization_config = {
    "by": "type",
    "default": {
        "config": {
            "name": None,
        ...
        }
    }
}
```
## Comparing Evaluation of original and PTQ models

Inference Time and Accuracy were basically the same. Slight drop in accuracy, i think i was supposed to expect a much bigger drop... Ignoring this


# Quantization-Aware Training (QAT)

Instead of doing training -> quantisation pass. we can do, quantisation pass -> training.

Simply done by running `trainer.train()`.

# Tasks

1. Explore a range of fixed point width from 4 to 32. 
    * plot a figure with x-axis is fixed point width and y-axis is the highest achieved accuracy on the IMDb dataset
    * Plot separate curves for PTQ and QAT at each precision

