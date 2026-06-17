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

import inspect

from verl import DataProto
from verl.experimental.reward_loop.reward_manager import register
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
from verl.utils.reward_score import batch_default_compute_score


@register("batch")
class BatchRewardManager(RewardManagerBase):
    """Batch-style reward manager for functions returning ``(scores, dis_coef)``."""

    def __init__(self, config, tokenizer, compute_score, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)
        self.compute_score = compute_score or batch_default_compute_score
        self.is_async_reward_score = inspect.iscoroutinefunction(self.compute_score)
        self.reward_router_address = reward_router_address
        self.reward_model_tokenizer = reward_model_tokenizer

    async def run_single(self, data: DataProto) -> dict:
        data = data[-1:]
        data_item = data[0]
        response_ids = data_item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = data_item.batch["attention_mask"][-response_length:].sum()
        valid_response_ids = response_ids[:valid_response_length]

        response_str = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
        )

        data_source = data_item.non_tensor_batch["data_source"]
        ground_truth = data_item.non_tensor_batch["reward_model"].get("ground_truth", None)
        extra_info = data_item.non_tensor_batch.get("extra_info", {})
        rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
        extra_info["rollout_reward_scores"] = rollout_reward_scores

        extra_reward_kwargs = (
            {
                "reward_router_address": self.reward_router_address,
                "reward_model_tokenizer": self.reward_model_tokenizer,
            }
            if self.reward_router_address is not None
            else {}
        )
        kwargs = {
            "data_sources": [data_source],
            "solution_strs": [response_str],
            "ground_truths": [ground_truth],
            "extra_infos": [extra_info],
            **extra_reward_kwargs,
        }

        if self.is_async_reward_score:
            result = await self.compute_score(**kwargs)
        else:
            result = await self.loop.run_in_executor(None, lambda: self.compute_score(**kwargs))

        reward_extra_info = {}
        if isinstance(result, tuple):
            scores, dis_coef = result
            score = scores[0]
            reward_extra_info["dis_coef"] = dis_coef[0]
        elif isinstance(result, dict):
            score = result["score"]
            reward_extra_info.update(result)
        else:
            score = result

        reward_extra_info.setdefault("acc", score)
        return {"reward_score": score, "reward_extra_info": reward_extra_info}
