# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# from . import gsm8k, math, prime_math, prime_code

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verl.utils.import_utils import deprecated

_REWARD_SCORE_DIR = Path(__file__).resolve().parent
if str(_REWARD_SCORE_DIR) not in sys.path:
    sys.path.insert(0, str(_REWARD_SCORE_DIR))


def _local_import(name):
    try:
        return importlib.import_module(f"verl.utils.reward_score.{name}")
    except ModuleNotFoundError:
        return importlib.import_module(name)


def batch_default_compute_score(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    """Compute rule-based rewards for a batch.

    Returns a pair ``(scores, dis_coef)`` so AAPA-style reward functions can share
    the same interface with vanilla rule-based rewards.
    """
    import time

    extra_infos = extra_infos or [None] * len(solution_strs)
    start_time = time.time()
    data_zip = zip(data_sources, solution_strs, ground_truths, extra_infos, strict=True)
    scores = [default_compute_score(*item, **kwargs) for item in data_zip]
    print(f"Sample:{len(solution_strs)}, Reward batch compute time: {time.time() - start_time} seconds")
    return scores, [0.0 for _ in scores]


def reward_model_compute_score(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    """Compute rewards with a remote reward model endpoint."""
    import time

    model_name = kwargs.get("model_name", "Qwen3-8B")
    ip = kwargs["ip"]
    port = kwargs.get("port", 8000)
    start_time = time.time()
    reward_api = _local_import("reward_api")

    if model_name in reward_api.Reward_model_mapping:
        model_rewards = reward_api.batch_call_reward_model(model_name, solution_strs, ip, port, extra_infos)
    elif model_name in reward_api.other_model_map:
        model_rewards = reward_api.batch_prompt_reward_model_compute_score(solution_strs, extra_infos, model_name, ip, port)
    else:
        raise NotImplementedError(f"Reward model {model_name} not implemented")
    print(f"Sample:{len(solution_strs)}, Reward batch compute time: {time.time() - start_time} seconds")
    return model_rewards, [0.0 for _ in model_rewards]


def aligning_batch_adv_compute_score(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    """Return task rewards and AAPA discriminator coefficients for a batch."""
    import time

    adv_model_name = kwargs.get("adv_model_name", "None")
    adv_ip = kwargs.get("adv_ip", [])
    adv_port = kwargs.get("adv_port", 30000)
    use_ref = kwargs.get("use_ref", False)
    reward_model_name = kwargs.get("model_name", "None")
    reward_ip = kwargs.get("ip", [])
    reward_port = kwargs.get("port", 8000)
    sim_cal_method = kwargs.get("sim_cal_method", "polar_sigmoid")
    adverse = kwargs.get("adverse", False)

    extra_infos = extra_infos or [None] * len(solution_strs)
    start_time = time.time()
    ori_data_zip = list(zip(data_sources, solution_strs, ground_truths, extra_infos, strict=True))
    adv_data_zip = list(zip(solution_strs, ground_truths, extra_infos, strict=True))

    if reward_model_name != "None":
        reward_api = _local_import("reward_api")

        ori_reward = reward_api.batch_call_reward_model(
            reward_model_name, solution_strs, ip=reward_ip, reward_port=reward_port, extra_infos=extra_infos
        )
    else:
        ori_reward = [default_compute_score(*item) for item in ori_data_zip]

    adv_cal = _local_import("adv_cal")

    dis_coef = adv_cal.compute(
        adv_data_zip,
        use_ref=use_ref,
        adv_model_name=adv_model_name,
        adv_ip=adv_ip,
        adv_port=adv_port,
        cal_method=sim_cal_method,
        adverse=adverse,
    )
    print(f"Sample:{len(solution_strs)}, Reward batch compute time: {time.time() - start_time} seconds")
    return ori_reward, dis_coef


def aligning_batch_adv_mp_compute_score(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    """Compute task rewards and discriminator coefficients in parallel."""
    import time

    adv_model_name = kwargs.get("adv_model_name", "None")
    adv_ip = kwargs.get("adv_ip", [])
    adv_port = kwargs.get("adv_port", 30000)
    use_ref = kwargs.get("use_ref", False)
    reward_model_name = kwargs.get("model_name", "None")
    reward_ip = kwargs.get("ip", [])
    reward_port = kwargs.get("port", 8000)
    sim_cal_method = kwargs.get("sim_cal_method", "polar_sigmoid")
    adverse = kwargs.get("adverse", False)

    extra_infos = extra_infos or [None] * len(solution_strs)
    start_time = time.time()
    ori_data_zip = list(zip(data_sources, solution_strs, ground_truths, extra_infos, strict=True))
    adv_data_zip = list(zip(solution_strs, ground_truths, extra_infos, strict=True))

    def compute_ori_reward():
        if reward_model_name != "None":
            reward_api = _local_import("reward_api")

            return reward_api.batch_call_reward_model(
                reward_model_name, solution_strs, ip=reward_ip, reward_port=reward_port, extra_infos=extra_infos
            )
        return [default_compute_score(*item) for item in ori_data_zip]

    def compute_adv_reward():
        adv_cal = _local_import("adv_cal")

        return adv_cal.compute(
            adv_data_zip,
            use_ref=use_ref,
            adv_model_name=adv_model_name,
            adv_ip=adv_ip,
            adv_port=adv_port,
            cal_method=sim_cal_method,
            adverse=adverse,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        f_ori = executor.submit(compute_ori_reward)
        f_adv = executor.submit(compute_adv_reward)
        ori_reward = f_ori.result()
        dis_coef = f_adv.result()

    print(f"Sample:{len(solution_strs)}, Reward batch compute time: {time.time() - start_time} seconds")
    return ori_reward, dis_coef


def default_compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    sandbox_fusion_url=None,
    concurrent_semaphore=None,
    memory_limit_mb=None,
    **kwargs,
):
    """Compute the score for a given solution based on the data source.

    Args:
        data_source (str): The source dataset identifier which determines the scoring method.
        solution_str (str): The solution string to be evaluated.
        ground_truth (str): The ground truth answer for comparison.
        extra_info (dict, optional): Additional information that might be needed for scoring. Defaults to None.

    Returns:
        float: The computed score as a floating point number. If the result is a dictionary,
               it returns the dictionary instead.

    Raises:
        NotImplementedError: If the reward function is not implemented for the given data source.
    """
    if data_source == "openai/gsm8k":
        gsm8k = _local_import("gsm8k")

        res = gsm8k.compute_score(solution_str, ground_truth)
    elif data_source in ["lighteval/MATH", "DigitalLearningGmbH/MATH-lighteval", "HuggingFaceH4/MATH-500"]:
        math_reward = _local_import("math_reward")

        res = math_reward.compute_score(solution_str, ground_truth)
        # [Optional] Math-Verify Integration
        # For enhanced accuracy, consider utilizing Math-Verify (https://github.com/huggingface/Math-Verify).
        # Note: Math-Verify needs to be manually installed via pip: `pip install math-verify`.
        # To use it, override the `compute_score` function with the following implementation:

        # from . import math_verify
        # res = math_verify.compute_score(solution_str, ground_truth)
    elif data_source in ["math_dapo", "math", "math_dapo_reasoning"] or data_source.startswith("aime"):
        math_dapo = _local_import("math_dapo")

        res = math_dapo.compute_score(solution_str, ground_truth)
    elif data_source in [
        "numina_aops_forum",
        "numina_synthetic_math",
        "numina_amc_aime",
        "numina_synthetic_amc",
        "numina_cn_k12",
        "numina_olympiads",
    ]:
        prime_math = _local_import("prime_math")

        res = prime_math.compute_score(solution_str, ground_truth)
    elif data_source in ["ifeval_like", "ifevallike"]:
        ifeval_like = _local_import("ifeval_like")

        res = ifeval_like.compute_score(solution_str, ground_truth, extra_info)
    elif data_source == "autoif":
        autoif = _local_import("autoif")

        res = autoif.compute_score(solution_str, ground_truth, extra_info)
    elif data_source == "ifbench":
        ifbench = _local_import("ifbench")

        res = ifbench.compute_score(solution_str, ground_truth, extra_info)
    elif data_source in ["codecontests", "apps", "codeforces", "taco"]:
        # Use the passed sandbox_fusion_url if available
        if sandbox_fusion_url:
            sandbox_fusion = _local_import("sandbox_fusion")

            # Pass the URL directly, ground_truth likely contains test cases here
            res = sandbox_fusion.compute_score(
                sandbox_fusion_url, concurrent_semaphore, memory_limit_mb, solution_str, ground_truth, continuous=True
            )
        else:
            # If no sandbox URL is provided, fall back to prime_code or raise error
            prime_code = _local_import("prime_code")

            # Assuming prime_code doesn't need the URL
            res = prime_code.compute_score(solution_str, ground_truth, continuous=True)
    elif data_source in ["hiyouga/geometry3k"]:
        geo3k = _local_import("geo3k")

        res = geo3k.compute_score(solution_str, ground_truth)
    elif data_source in [
        "searchR1_nq",
        "searchR1_triviaqa",
        "searchR1_popqa",
        "searchR1_hotpotqa",
        "searchR1_2wikimultihopqa",
        "searchR1_musique",
        "searchR1_bamboogle",
    ]:
        search_r1_like_qa_em = _local_import("search_r1_like_qa_em")

        res = search_r1_like_qa_em.compute_score(solution_str, ground_truth)

    else:
        raise NotImplementedError(f"Reward function is not implemented for {data_source=}")

    if isinstance(res, dict):
        return res
    elif isinstance(res, int | float | bool):
        return float(res)
    else:
        return float(res[0])


@deprecated("verl.utils.reward_score.default_compute_score")
def _default_compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    sandbox_fusion_url=None,
    concurrent_semaphore=None,
    memory_limit_mb=None,
):
    """
    Legacy function API to be deprecated. Please use `default_compute_score` instead.
    """
    return default_compute_score(
        data_source, solution_str, ground_truth, extra_info, sandbox_fusion_url, concurrent_semaphore, memory_limit_mb
    )


def get_default_compute_score(reward_name: str | None):
    """Get the default compute_score function based on the reward manager type."""
    return default_compute_score


__all__ = ["default_compute_score"]
