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

Things to note 
- There is a difference at the top of the graph. For `mase_graph_full.svg`, there are three placeholder/inputs for `input_ids` and `attention_mask` and `labels` (the final one is towards the bottom of the graph)

So how does this change when only `input_ids` is a valid input.

What to look at? Starting with `attention_mask: its placeholder has 4 users
- `size_2` : call_method
- `getitem_9` : call_function
- `size_3` : call_method
- `dim` : call_method

These four users act as a "metadata extraction layer" that **dyanmic** frameworks like PyTorch need.

*Why is there two `size` method calls?*

This implies that in the python code, there were two function calls, e.g.
The tracer will record separate function calls
```python
batch_size = attention_mask.size(0)  # Extracts the first number (e.g., 32)
seq_len    = attention_mask.size(1)  # Extracts the second number (e.g., 128)
```

*What is the difference between `size` and `dim`?*

`dim` returns the dimension of the data. If it's a 2D matrix then `2`, if it's a batch of RGB images `(Batch, Channel, Height, Width)` then the dimension would be `4`.
`size` contains the length of each axis, e.g. `(32, 3, 244, 244)`


There is another difference: when `attention_mask` isn't an input, there's an additional function call, `getattr` with arg `(device,)`.

![alt text](image.png)



**Why?** When `attention_mask` is missing, the model must generate a default mask (usually all ones). To create this new tensor, PyTorch needs to know which hardware device (CPU/GPU) to place it on. It solves this by querying the device of the existing `input_ids` tensor using `getattr(input_ids, 'device')`, ensuring the generated mask is compatible with the rest of the computation.

The act of initialising `attention_mask` as an input attaches the metadata of which device it's stored on.

*So what happens when an optional input isn't used?*

Simply, a default value is initialised. 

![alt text](image-1.png)

We can trace back the inputs to the `torch.ones()` call.
- input_ids.get_attr(device)
- input_ids.size().getitem(1) with an _operator.add() call
- input_ids.size().getitem(0)

High level, this is just trying to find the dimensions of the `input_ids` and constructing the default tensor based on that.

The `_operator_add` function call is a hugging face quirk used to handle caching, e.g. `past_key_values`

**Thus we have traced the conditional logic for when** `attention_mask is None`

# Full Supervised Finetuning (SFT)

## Inspecting number of trainable params

In Keras, there is `model.summary()`. This isn't as easy in PyTorch. However, Mase makes it easy with a module-level pass.

```python 
from chop.passes.module import report_trainable_parameters_analysis_pass

_, _ = report_trainable_parameters_analysis_pass(mg.model)
```
From the tutorial most of the trainable params are in `bert.embeddings`, we will freeze this.

We can train the model using the `Trainer` class from the transformers library. Mase has an interface for passing `MaseGraph`s as inputs. It's called `get_trainer` imported from `chop.tools`

### Under the hood of `get_trainer`

**`chop.tools.get_trainer`** is essentially a wrapper that initializes a Hugging Face `transformers.Trainer` with Mase-compatible configurations.

the `Trainer` class from HuggingFace handles the following for you.
- looping through epochs and batches
- moving data from GPU/CPU automatically
- setting up the optimiser (e.g. AdamW) and learning rate schedulers
- logging & checkpointing
- randomness seeding

# Parameter Efficient Finetuning (PEFT) with LoRA

consider, the standard linear layer equation: 
$$
y = XW +b
$$
We employ sparsity methods
$$
y = X(W + AB) + b
$$

where $AB$ has a specific rank $r$, and we freeze $W$.

## Hyperparameters
alpha
-   The actual update rule is $W + \frac{\alpha}{r}AB$.
-   It controls the magnitude of the LoRA update relative to the pretrained weights.
-   It allows you to change the rank $r$ without needing to drastically retune the optimizer's learning rate.
dropout
- It randomly zeroes out inputs with probability $p$ (e.g., 0.5) to prevent overfitting during finetuning.

## Trainable Params

After running the LoRA adapter transform pass, the trainable param analysis pass shows roughly $\times4.5$ reduction in trainable params.


## Basic Inference optimisation

It would be smart, once we've trained the product $AB$, that we compute the new weight $W_{new} = W + AB$, and replace the `LoRALinear` instance with a standard `nn.Linear` module. This would reduce inference runtime as we wouldn't have to constantly compute the weight tensor.
In technical terms, we reduce the number of *Kernel Invocations (KIs)*
- Kernel 1: compute $Wx$
- Kernel 2: compute $Ax$
- Kernel 3: compute $B(Ax)$
- Kernel 4: Add the results together.

