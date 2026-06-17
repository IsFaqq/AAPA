import numpy as np
import math
def polar_sigmoid_compute(adv_data_zip, use_ref=False, adv_model_name="None", adv_ip=[], adv_port=30000,adverse=False):
    from verl.utils.reward_score import reward_api
    rewards_polar = reward_api.batch_polar_compute_score(*list(zip(*adv_data_zip)),use_ref=use_ref,model_name=adv_model_name,ip=adv_ip,port=adv_port)
    rewards_polar =  [1 / (1 + math.exp(-x)) for x in rewards_polar]
    rewards_polar = [ 1 - 8 * (x - 0.5) ** 2  for x in rewards_polar]
    if adverse:
        rewards_polar = [-x for x in rewards_polar]
    return rewards_polar

def polar_stright_compute(adv_data_zip, use_ref=False, adv_model_name="None", adv_ip=[], adv_port=30000,adverse=False):
    from verl.utils.reward_score import reward_api
    rewards_polar = reward_api.batch_polar_compute_score(*list(zip(*adv_data_zip)),use_ref=use_ref,model_name=adv_model_name,ip=adv_ip,port=adv_port)
    if adverse:
        rewards_polar = [-x for x in rewards_polar]
    return rewards_polar

def bge_compute(adv_data_zip, use_ref=False, adv_model_name="None", adv_ip=[], adv_port=30000, adverse=False):
    import requests
    texts1, texts2 = [], []
    for solution_strs, _, extra in adv_data_zip:
        texts1.append(solution_strs)
        texts2.append(extra['chosen_str'])
    payload = {
        "texts1": texts1,
        "texts2": texts2
    }
    r = requests.post(f"http://{adv_ip[0]}:{adv_port}/similarity", json=payload)
    # breakpoint()
    rewards = r.json()["similarities"]
    reward =[r - 0.6 for r in rewards]
    if adverse:
        reward = [-x for x in reward]
    return reward
def length_compute(
    adv_data_zip,
    use_ref=False,
    adv_model_name="None",
    adv_ip=[],
    adv_port=30000,
    adverse=False
):
    dists = []
    for solution_strs, _, extra in adv_data_zip:
        n1 = len(solution_strs)
        n2 = len(extra["chosen_str"])
        dists.append(n2 - n1)

    dists = np.array(dists, dtype=float)

    if len(dists) == 1:
        _, _, extra = adv_data_zip[0]
        ref_len = max(len(extra["chosen_str"]), 1)
        rewards = dists / ref_len
    else:
        mean = dists.mean()
        var = dists.var()

        rewards = mean - dists
        if var > 1e-6:
            rewards = rewards / (np.sqrt(var) + 1e-6)

    rewards = rewards.tolist()

    if adverse:
        rewards = [-x for x in rewards]

    return rewards
    
def length2_compute(
    adv_data_zip,
    use_ref=False,
    adv_model_name="None",
    adv_ip=[],
    adv_port=30000,
    adverse=False
):
    import numpy as np

    # 1️⃣ 计算 dist
    dists = []
    for solution_strs, _, extra in adv_data_zip:
        n1 = len(solution_strs)
        n2 = len(extra['chosen_str'])
        dists.append((n2 - n1)/n2)

    return dists

def sentence_compute(adv_data_zip, use_ref=False, adv_model_name="None", adv_ip=[], adv_port=30000, adverse=False):
    import os

    from sentence_transformers import SentenceTransformer, util

    model_name_or_path = os.getenv("AAPA_SENTENCE_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    model = SentenceTransformer(model_name_or_path)
    texts1, texts2 = [], []
    for solution_strs, _, extra in adv_data_zip:
        texts1.append(solution_strs)
        texts2.append(extra['chosen_str'])
        # 一次编码所有文本，提高 GPU/CPU 利用率
    embeddings1 = model.encode(texts1, normalize_embeddings=True, convert_to_tensor=True)
    embeddings2 = model.encode(texts2, normalize_embeddings=True, convert_to_tensor=True)

    # 逐元素 cos 相似度（对角线）
    sims = util.cos_sim(embeddings1, embeddings2)  # (N, N)
    diag = sims.diag()  # 提取对角线 N 个匹配对
    diag = diag.cpu().tolist()
    diag = [x-0.6 for x in diag]
    if adverse:
        diag = [-x for x in diag]
    return diag

def random_compute(adv_data_zip, use_ref=False, adv_model_name="None", adv_ip=[], adv_port=30000, adverse=False):
    rewards = np.random.uniform(-0.5, 0.5, len(adv_data_zip)).tolist()
    return rewards
cal_method_map={
    "polar_sigmoid": polar_sigmoid_compute,
    "polar_stright": polar_stright_compute,
    "bge": bge_compute,
    "sentence_bert": sentence_compute,
    "random": random_compute,
    "length": length_compute,
    "length2": length2_compute
}

def compute(adv_data_zip, cal_method="polar_sigmoid",use_ref=False, adv_model_name="None", adv_ip=[], adv_port=30000,adverse=False):
    return cal_method_map[cal_method](adv_data_zip,use_ref, adv_model_name, adv_ip, adv_port,adverse=adverse) 
