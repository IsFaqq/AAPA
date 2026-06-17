import requests
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoTokenizer


Reward_model_mapping = {
    "WorldPM-72B": os.getenv("AAPA_WORLDPM_72B_PATH", "WorldPM-72B"),
    "internlm2-20b": os.getenv("AAPA_INTERNLM2_20B_REWARD_PATH", "internlm2-20b-reward"),
    "internlm2-7b": os.getenv("AAPA_INTERNLM2_7B_REWARD_PATH", "internlm2-7b-reward"),
    "POLAR-7B": os.getenv("AAPA_POLAR_7B_PATH", "POLAR-7B"),
    "POLAR-7B-Base": os.getenv("AAPA_POLAR_7B_BASE_PATH", "POLAR-7B-Base"),
}
other_model_map = {
    "Qwen3-8B": os.getenv("AAPA_QWEN3_8B_PATH", "Qwen/Qwen3-8B"),
    "Qwen3-235B": os.getenv("AAPA_QWEN3_235B_PATH", "Qwen/Qwen3-235B-A22B-Instruct-2507"),
}
def batch_call_reward_model(model_name, responses, ip, reward_port,extra_infos=None):
    model_path = Reward_model_mapping.get(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompt = [extra_info['prompt_str'] for extra_info in extra_infos]
    inputs = [[{'role': 'user', 'content': p},{'role': 'assistant', 'content': r}]
               for p, r in zip(prompt, responses)]   
    text = tokenizer.apply_chat_template(
        inputs,
        tokenize=False,
        add_generation_prompt=True
    )

    res = requests.post(
        f"http://{ip}:{reward_port}/pooling",
        json={
            "input": text,
        },
    )
    rewards = [e["data"][-1][0] for e in res.json()["data"]]
    return rewards  # 返回每个 pair 的分数

def batch_call_polar_reward_api(model_name,data, ip, reward_port):
    from xtuner.utils import RewardModelClient
    model_path = Reward_model_mapping.get(model_name)
    client = RewardModelClient(model_path,
                            server_type="vllm",
                            server_address=f"{ip}:{reward_port}")
    # Request rewards directly
    rewards = client(data)
    # breakpoint()
    # # First encode data and then get rewards via the request function.
    # encoded_data = client.encode(data)
    # rewards = client.vllm_request_reward(encoded_data)
    # print(rewards)
    return rewards

def batch_prompt_reward_model_compute_score(responses, extra_infos, model_name,ip,port=8000):
    from my_utils.vllm_utils import VllmOnlinePredictor
    from .prompt_utils import topic_prompt_template
    messages = [topic_prompt_template(response, extra_info['prompt_str']) for response, extra_info in zip(responses, extra_infos)]

    predictor = VllmOnlinePredictor(model_path=other_model_map[model_name],url=f"http://{ip}:{port}")
    results = []
    score = predictor.predict(messages)
    results.append(score)
    return results

def get_polar_reward(model_name,batch_data,ips,port=30000):
    rewards = batch_call_polar_reward_api(model_name,batch_data,ips[0],port)
    # num_chunks = len(ips)
    # avg = len(batch_data) // num_chunks
    # chunks = []
    # start = 0
    # for i in range(num_chunks - 1):
    #     end = start + avg
    #     chunks.append(batch_data[start:end])
    #     start = end
    # chunks.append(batch_data[start:])
    # # breakpoint()
    # # s = batch_call_polar_reward_api(model_name, chunks[-1], ips[-1], 30000)
    # with ThreadPoolExecutor(max_workers=num_chunks) as executor:
    #     futures = []
    #     for i, chunk in enumerate(chunks):
    #         futures.append(executor.submit(batch_call_polar_reward_api, model_name, chunk, ips[i], 30000))
    #     res = [future.result() for future in futures]
    # rewards=[]
    # for r in res:
    #     rewards.extend(r)
    return rewards

def batch_polar_compute_score(responses,ground_truths,extra_infos,model_name,ip,port=30000,use_ref=False):
    batch_data = []
    rewards_teacher = []
    # breakpoint()
    for response, extra_info in zip(responses, extra_infos):
        # Polar API style
        batch_data.append({'prompt': extra_info['prompt_str'],'reference': extra_info['chosen_str'], 'output': response})
        if use_ref:
            rewards_teacher.append(extra_info['response_list'][0]['score'])
    rewards = get_polar_reward(model_name,batch_data,ip,port)
    if use_ref:
        rewards = [rp-rt for rt,rp in zip(rewards_teacher,rewards)]
    return rewards

if __name__ == "__main__":
    # Example usage
    ex1 = [
            {
                "prompt": "How many 'r's are in the word 'strawberry'?",
                "output": "There are three 'r's in the word 'strawberry'.",
                "reference": "3.",
            },
        ]
    get_polar_reward("POLAR-7B-Base", ex1, [os.getenv("AAPA_ADV_IP", "127.0.0.1")], 30000)
