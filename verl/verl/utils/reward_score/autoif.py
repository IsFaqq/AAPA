import json
import signal
from typing import List, Optional, Union
import numpy as np
import sys
import nltk
import os
import re
import math, random, collections, itertools,functools

if os.getenv("NLTK_DATA"):
    nltk.data.path.append(os.environ["NLTK_DATA"])

def timeout_handler(signum, frame):
    raise TimeoutError("Function execution timed out")

def compute_score(response, ground_truth, extra_info):
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)

    eval_funcs_list = json.loads(extra_info["answer"])["eval_funcs"]
    eval_funcs = []
    for func in eval_funcs_list:
        local_vars = {}
        try:
            exec(func, globals(), local_vars)
        except Exception:
            continue
        eval_funcs.append(local_vars['evaluate'])

    acc = []
    for eval_func in eval_funcs:
        try:
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(3)
            res = eval_func(response)
        except Exception as e:
            print(e)
            res = None
        finally:
            signal.alarm(0)
        
        if res is not None:
            try:
                acc.append(int(res))
            except:
                continue
    score = np.mean(acc) if acc else 0
    score= 1 if score > 0.5 else 0

    return score
