# Importing models and generating FX graphs

copmute graph is a data structure that represents the mathematical operations of a neural network and the flow of data (tensors) between them. they are built on
- nodes: represents operations (matmult, ReLU, convolution)
- edges: represents the data dependecies (input/output)

**why does mase use torch fx?** unlike other formats (e.g. ONNX) FX is *python-native*. Which means that **every** node can be mapped to a python function, method, or module. 

this improves readability, debug, and modify using standard python code.


````python
from transformers import AutoModelForSequenceClassification
model = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny")

````


`model` is a `torch.nn.Module`.

`torch.nn.Module` consists of two foundational methods
- `.__init__()` defines the layers and parameters of the model.
- `.forward()` describes the ORDER of the forward pass 

The following is a code snippet of a very simple init and forward, for a three layer MLP with ReLU activations
```python
import torch
import torch.nn as nn

class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # Define the layers (structure)
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Define the flow of data
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x
```

# Torch FX - Functional Transformation

`nn.Module` is just standard dynamic python code. It's hard for compilers like mase to optimise because they dont' know what the code will do until it runs.

Torch FX bridges this gap. It takes `nn.Module` and traces it to produce a static graph. This is like a symbolic analysis.

## The six types of nodes

- `placeholder`: the inputs to the model (e.g. the `x` in `forward(self, x)`)
- `get_attr`: getting a parameter or buffer. remember, stuff like accessing memory is IMPORTANT for a compiler like mase that seeks to optimise how models run.
- `call_function`: calling a standalone python function (e.g. `torch.add`).
- `call_module`: calling a sub-module (e.g. `self.fc1(x)`).
- `call_method`: calling a method on a tensor (e.g. `x.relu()`).
- `output`: the return statement. (e.g. `return x` in `forward(self, x)` which is usually the **ONLY** output node)

# Mase IR - Intermediate Representation

Torch FX can capture structure of python code (function calls, method calls), it doesn't understand the workload of (the mathematical/hardware implications of an operation).

Mase IR its on top of FX to bridge this for BOTH hwardware and software.
It ANNOTATES the FX graph, classifying operations into 3 categories:
- `module_related_func`: operations that exist as both a function and a module (e.g. `ReLU`)
- `builtin_func`: raw PyTorch functions (e.g. `torch.cat`)
- `module`: these are for modules that don't have a pure functional counterpart, in other words, they have side-effects.

`torch.add(x,y)` is a pure function
`BatchNorm2d` is stateful, during training, it updates it's internal `running_mean` and `running_var` buffers

These stateful functions are wrapped in their own `module` node to preserve that behaviour.


# The Pass System

So far to get a masegraph we
- generate an FX graph from a `torch.nn.Module`
- convert to a basic Mase Graph using some new nodes for if function is pure, stateful, or inbuilt into torch. the other types of nodes stay the same from FX
- then we do some passes over that

Why? The passes add metadata about the graph, useful for doing optimisations.

This analysis step, turning FX -> MaseGraph is actually an analysis pass:
`mg = MaseGraph(model)`

This is how an analysis/transform pass would look like high level
```python

def dummy_pass(mg, pass_args={}):
    
    # ... do some setup 
    pass_outputs = {}

    for node in mg.fx_graph.nodes:
        # ... do stuff

    return mg, pass_outputs

```

## Analysis Passes

They come in three categories
- common
- hardware
- software

Hardware metadata is used for generating FPGA accelerators (specifically for the toolflow that emits verilog)

Software metadata is used by passes such as autosharding, which try to find parallelism in a GPU cluster.

Common is generally required by all workflows.

To structure the analysis passes we use `init_metadata_analysis_pass`

### Where is the metadata stored?

It is not on the `mg` object directly. It is nested inside the nodes. You have to iterate through the graph to get a `node`.

1.  **`mg`**: The `MaseGraph` wrapper (what you defined).
2.  **`mg.fx_graph`**: The underlying Torch FX graph object inside `mg`.
3.  **`mg.fx_graph.nodes`**: A list (iterable) of all nodes in the graph.
4.  **`node`**: A single element from that list.
5.  **`node.meta`**: A dictionary attached to that specific node.

**Code Example:**
```python
# You have mg
mg = MaseGraph(model)

# You have to loop to get a node
for node in mg.fx_graph.nodes:
    # Now you have 'node'
    print(node.meta["mase"]) 
    # specifically printing the lists
    print(node.meta["mase"]["common"]["results"])
    print(node.meta["mase"]["common"]["args"])    
```
This will print all the relevant metadata for that node.

### Common Pass

`node.op` is the mechanism of the call
- `call_function`: used a standalone tool from a library
- `call_method`: asked for data to do something to itself
- `call_module`: saved a layer from the network

`node.target` is the specific callable. e.g. if `node.op` is "Fruit", then a `node.target` would be an "apple".

torch FX is limited to the `node.op` and the `node.target`

MaseGraph uses `MaseOp` object to combine both of these. e.g. `MasOp.ReLU`.
This is nice because you can write a single pass for `ReLU` instead of separate logic for `function` `module` and `method`.

This is what is done in the first stage of the common pass.

**Operator Inference**: Looks through messy FX data, and then tags with clean `MaseOp` object.

**Shape Propagation**: Do a forward pass with a dummy input, and TRACK the shape of the outputs of the layers. then tag this data inside `node.meta["mase"]["common"]["args"]` and `node.meta["mase"]["common"]["results"]`.


This is how we setup the common pass, with the dummy input

````python
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

dummy_input = tokenizer(
    [
        "AI may take over the world one day",
        "This is why you should learn ADLS",
    ],
    return_tensors="pt",
)

mg, _ = passes.init_metadata_analysis_pass(mg)
mg, _ = passes.add_common_metadata_analysis_pass(
    mg,
    pass_args={
        "dummy_in": dummy_input,
        "add_value": False,
    },
)
````

Below is a printout of the annotations of one of the first node

```py
node.meta["mase"]["common"]["results"] =
OrderedDict([('data_out_0', {'type': 'float', 'precision': [32], 'shape': [2, 10], 'torch_dtype': torch.int64})])
node.meta["mase"]["common"]["args"] = 
{}
```

`data_out_0` is the first (and only) tensor coming out of this module. The type, precision and shape is given.

There are two fields for types
`type: float` and `torch_dtype: torch.int64`. this is contradictory.

to clarify, `torch_dtype` is how the torch network stores the data, **however**, `type: float` is the mase compiler starting with the hardware plan, alongside `precision: [32]`.


## Transform Pass

Transform passes modify the graph. The critical issue is **maintaining graph validity**.

If we have `Layer A` -> `Dropout` -> `Layer B` and we want to remove `Dropout`. Then we must rewire `Layer A` to directly attach to `Layer B`.

This rewiring is done primarily with `node.replace_all_uses_with(new_node)`.

`mg.fx-graph.erase_node(node)` safely deletes the node once it's been rewired out of usage.

# Exporting the MaseGraph

this is very simple, done with the method `mg.export(path)`


