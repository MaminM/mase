checkpoint = "prajjwal1/bert-tiny"
tokenizer_checkpoint = "bert-base-uncased"
dataset_name = "imdb"

from pathlib import Path
from chop import MaseGraph
from chop.tools import get_tokenized_dataset, get_trainer
import chop.passes as passes
import json

# setting data_in_width
widths = [4, 8, 16, 32] # already did 4

# dictionary for storing eval results 
eval_dict = {}

"""Loop starts"""
for width in widths:
    # width = 4

    # Load starting model
    mg = MaseGraph.from_checkpoint(f"{Path.home()}/tutorial_2_lora")

    # Load dataset, tokenizer
    dataset, tokenizer = get_tokenized_dataset(
        dataset=dataset_name,
        checkpoint=tokenizer_checkpoint,
        return_tokenizer=True,
    )


    # PTQ
    quantization_config = {
        "by": "type",
        "default": {
            "config": {
                "name": None,
            }
        },
        "linear": {
            "config": {
                "name": "integer",
                # data
                "data_in_width": 8,
                "data_in_frac_width": 4,
                # weight
                "weight_width": 8,
                "weight_frac_width": 4,
                # bias
                "bias_width": 8,
                "bias_frac_width": 4,
            }
        },
    }
    # Overwrite these with numbers from 4 to 32
    quantization_config["linear"]["config"]["data_in_width"] =  width
    quantization_config["linear"]["config"]["weight_width"] =   width
    quantization_config["linear"]["config"]["bias_width"] =     width

    mg, _ = passes.quantize_transform_pass(
        mg,
        pass_args=quantization_config,
    )

    ## Evaluate PTQ
    trainer = get_trainer(
        model=mg.model,
        tokenized_dataset=dataset,
        tokenizer=tokenizer,
        evaluate_metric="accuracy",
    )
    eval_results = trainer.evaluate()
    print(f"PTQ: Evaluation accuracy for width {width}: {eval_results['eval_accuracy']}")
    mg.export(f"{Path.home()}/tutorial_3_ptq_width_{width}")

    # QAT
    trainer.train()
    eval_results = trainer.evaluate()
    print(f"QAT: Evaluation accuracy for width {width}: {eval_results['eval_accuracy']}")
    mg.export(f"{Path.home()}/tutorial_4_qat_width_{width}")

    
    # Save eval results
    eval_dict[width] = eval_results['eval_accuracy']
    """Loop ends"""
    
    
json.dump(eval_dict, open("eval_dict.json", "w"))
