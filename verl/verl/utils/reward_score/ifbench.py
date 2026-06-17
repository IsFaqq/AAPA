import json
import re
import ast
import nltk
import os
if os.getenv("NLTK_DATA"):
    nltk.data.path.append(os.environ["NLTK_DATA"])
from verl.utils.reward_score.IFEvalG import INSTRUCTION_DICT

def compute_score(response, ground_truth, extra_info):
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)

    extra_info_answer = ast.literal_eval(extra_info["answer"])
    extra_info_answer = extra_info_answer[0]
    if isinstance(extra_info_answer, str):
        extra_info_answer = json.loads(extra_info_answer)
    instruction_id = extra_info_answer["instruction_id"]
    kwargs = extra_info_answer["kwargs"]
    rewards = []
    for instruction_key, args in zip(instruction_id, kwargs):
        try:
            if args is None:
                args = {}
            args = {k: v for k, v in args.items() if v is not None}
            instruction_cls = INSTRUCTION_DICT[instruction_key]
            instruction_instance = instruction_cls(instruction_key)
            instruction_instance.build_description(**args)
            if response.strip() and instruction_instance.check_following(response):
                rewards.append(1.0)
            else:
                rewards.append(0.0)
        except:
            rewards.append(0.0)
    # score = sum(rewards) / len(rewards)
    score = float(all(rewards))
    return score
