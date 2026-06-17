from .instruction_following_eval import instructions_registry
import json
import re
import nltk
import os
if os.getenv("NLTK_DATA"):
    nltk.data.path.append(os.environ["NLTK_DATA"])

def compute_score(response, ground_truth, extra_info):
    # breakpoint()
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)

    instruction_id_list = json.loads(extra_info["answer"])["instruction_id_list"]
    kwargs = json.loads(extra_info["answer"])["kwargs"]
    kwargs = json.loads(kwargs) if isinstance(kwargs, str) else kwargs
    prompt = extra_info["question"]
    instruction_instance_list = []
    for index, instruction_id in enumerate(instruction_id_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)
        instruction.build_description(**kwargs[index])
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=prompt)
        instruction_instance_list.append(instruction)

    score = 1.0
    for instruction in instruction_instance_list:
        if not (response.strip() and instruction.check_following(response)):
            score = 0.0
            break
    return score

if __name__ == "__main__":
    # Example usage
    response = "This is a sample response."
    ground_truth = "This is the expected response."
    extra_info = {
        "answer": json.dumps({
            "instruction_id_list": ["instruction_1", "instruction_2"],
            "kwargs": [{"arg1": "value1"}, {"arg2": "value2"}]
        }),
        "question": "What is the response?"
    }
    print(compute_score(response, ground_truth, extra_info))  # Output: 1.0 or 0.0 based on the logic
