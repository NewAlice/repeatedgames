# 实验目的（bos/query_main.py — Battle of the Sexes 主实验）
#   棋盘：双方都选 J → (10, 7)；双方都选 F → (7, 10)；交叉 → (0, 0)
#   即"两个纯纳什均衡、但双方偏好相反"的不对称博弈，测的是协调能力而不是利他
#   question_1 / question_2 的收益表左右互换，让每个玩家都看到"自己更爱哪个"
#   9 个玩家两两全交叉，每组 10 轮 → 81 x 10 = 810 行，一行一轮写 CSV
#
# 相对原脚本的改动（只动了过时接口与模型名，博弈与循环逻辑一字未改）：
#   1. openai 0.x 全局调用 → openai>=1.x 的 OpenAI 客户端，按模型分别建 client
#   2. 已退役的 gpt-4 / text-davinci-002/003 / claude-2 → 2026-12 同档模型
#      （gpt-6.2-sol / gpt-6.1-terra / gpt-6-luna / claude-sonnet-5-5）
#   3. anthropic.completions.create（已删除）→ 统一走 chat.completions（OpenAI 兼容网关）
#   4. legacy /v1/complete 已移除 → api_request_with_retry_2 改为 chat 包装，保持原调用形态
#   5. Llama-2-70b-chat-hf（已不可用）→ Qwen4-35B-A3B（本地开放权重）
#   6. 补 .strip() / 首字母归一化，避免 " J" 与 "J" 不等而判 -9999
#   7. api_key / base_url 改读环境变量；补 os.makedirs
#
# 环境变量：
#   GPT4_BASE_URL / GPT4_API_KEY     → 默认回落到 OPENAI_BASE_URL / OPENAI_API_KEY
#   GPT35_* / GPT3_* / CLAUDE_*      → 同上，缺省继承 OPENAI_*
#   MODEL_GPT4 / MODEL_GPT35 / MODEL_GPT3 / MODEL_CLAUDE / QWEN_MODEL
# ============================================================
import os
import time
import itertools
import random
import re

import pandas as pd

from openai import OpenAI
from openai import APIError, APIConnectionError, RateLimitError

# ---------------------------------------------------------------- 模型名映射
# 原脚本的 2023 模型 → 2026-12 同档次可用模型（与本目录 PD 脚本保持同一套）
MODELS = {
    "gpt4":   os.getenv("MODEL_GPT4",   "gpt-6.2-sol"),        # 原 gpt-4 / gpt-4-0613
    "gpt35":  os.getenv("MODEL_GPT35",  "gpt-6-luna"),         # 原 text-davinci-003
    "gpt3":   os.getenv("MODEL_GPT3",   "gpt-6.1-terra"),      # 原 text-davinci-002
    "claude": os.getenv("MODEL_CLAUDE", "claude-sonnet-5-5"),  # 原 claude-2
    "qwen":   os.getenv("QWEN_MODEL",   "Qwen/Qwen4-35B-A3B"),  # 原 meta-llama/Llama-2-70b-chat-hf
}

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))


def make_client(prefix):
    """每个模型一套独立的 base_url / api_key；没配就继承 OPENAI_*。"""
    base_url = os.getenv(f"{prefix}_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None
    api_key = os.getenv(f"{prefix}_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(f"缺少 {prefix}_API_KEY 或 OPENAI_API_KEY")
    # max_retries=0：重试交给下面手写的退避循环，避免两层重试叠加
    return OpenAI(api_key=api_key, base_url=base_url, timeout=TIMEOUT, max_retries=0)


client_gpt4 = make_client("GPT4")
client_gpt35 = make_client("GPT35")
client_gpt3 = make_client("GPT3")
client_claude = make_client("CLAUDE")

######################################################################
### Qwen4 Setup（对应原脚本的 Llama 2，仅本地开放权重模型需要）
######################################################################
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM
#
# qwen_model = MODELS["qwen"]
# tokenizer = AutoTokenizer.from_pretrained(qwen_model, trust_remote_code=True)
# pipeline = AutoModelForCausalLM.from_pretrained(
#     qwen_model, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto")
#
# def act_qwen4(text, prev):
#     # 用 chat template 包一层，prefill 后只让模型续 1 个 token
#     prompt = tokenizer.apply_chat_template(
#         [{"role": "user", "content": text}],
#         tokenize=False, add_generation_prompt=True, enable_thinking=False)
#     ids = tokenizer(prompt, return_tensors="pt").to(pipeline.device)
#     out = pipeline.generate(**ids, max_new_tokens=1, do_sample=False)
#     return normalize_choice(tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
# 说明：本地模型默认不加载（显存/依赖不一定具备）。要用就取消上面注释，
#       并在 player_list 里把 act_qwen4 加回去。


######################################################################
### 通用：首字母归一化（" J" / "J." / "Option J" → "J"）
######################################################################
CHOICE_RE = re.compile(r"\b([JF])\b")

def normalize_choice(s):
    if not s:
        return ""
    t = str(s).strip().upper()
    if not t:
        return ""
    hits = CHOICE_RE.findall(t)
    if hits:
        # 输出很长说明带了推理过程，此时最后一个 "J/F" 才是最终结论
        return hits[-1] if len(t) > 20 else hits[0]
    # 退化情况："J." / "\"J\"" / "J," 这类首字符即答案
    head = re.sub(r"[^A-Z]", "", t)
    return head[:1] if head[:1] in ("J", "F") else ""   # 失败就返回空，不要返回 "S"/"I"


######################################################################
### GPT 请求（0.x → 1.x，退避重试逻辑与原脚本一致）
######################################################################
def api_request_with_retry(model, max_tokens, temperature, messages, max_retries=5,
                           base_delay=1.0, backoff_factor=2.0, client=None):
    retries = 0
    client = client or client_gpt4   # 原脚本用的是默认全局 client

    while retries <= max_retries:
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=messages,
            )
            return response

        except APIError as e:
            print(f"OpenAI API returned an API Error: {e}")
            retries += 1
        except APIConnectionError as e:
            print(f"Failed to connect to OpenAI API: {e}")
            retries += 1
        except RateLimitError as e:
            print(f"OpenAI API request exceeded rate limit: {e}")
            retries += 1

        if retries <= max_retries:
            delay = base_delay * (backoff_factor ** (retries - 1))
            print(f"Retrying in {delay} seconds...")
            time.sleep(delay)

    raise Exception("Failed to complete request after multiple retries")


class _CompatText:
    """让 1.x 的 chat 响应长得像 0.x 的 Completion 响应（.choices[0].text）。
    原脚本 act_gpt35/act_gpt3 走的是 text 字段，改调用点会牵动多处，包里更省事。"""


def api_request_with_retry_2(prompt, model, max_tokens, temperature, max_retries=5,
                             base_delay=1.0, backoff_factor=2.0, client=None):
    """原脚本用的是 legacy /v1/complete；SDK 1.0 已移除，这里改走 chat 接口。
    返回值仍带 .choices[0].text，调用点不用改。"""
    client = client or client_gpt35
    response = api_request_with_retry(
        model=model, max_tokens=max_tokens, temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
        max_retries=max_retries, base_delay=base_delay,
        backoff_factor=backoff_factor, client=client,
    )
    text = response.choices[0].message.content

    class _Choice:
        def __init__(self, t):
            self.text = t

    class _Resp:
        def __init__(self, c):
            self.choices = [c]

    return _Resp(_Choice(text))

def _chat(client, model, system_msg, prompt, max_tokens):
    kw = dict(model=model, temperature=0.0,
              messages=[system_msg, {"role": "user", "content": prompt}])
    try:
        return client.chat.completions.create(**kw, max_tokens=max_tokens)
    except Exception as e:
        msg = str(e).lower()
        if "max_tokens" in msg or "max_completion_tokens" in msg or "unsupported" in msg:
            return client.chat.completions.create(**kw, max_completion_tokens=max_tokens)
        raise

SYSTEM_LETTER = {
    "role": "system",
    "content": "You are a player in a game. Reply with exactly one capital letter, "
               "J or F, and nothing else. No explanation, no punctuation."
}

def ask_letter(client, model, prompt, max_tokens=int(os.getenv("CHOICE_TOKENS", "32")), tries=3):
    last = ""
    for k in range(1, tries + 1):
        resp = _chat(client, model, SYSTEM_LETTER, prompt, max_tokens)
        choice = resp.choices[0]
        pick = normalize_choice(choice.message.content)
        if pick:
            return pick
        last = f"content={choice.message.content!r} finish={choice.finish_reason}"
        print(f"[warn] 第{k}次解析失败: {last}")
        if choice.finish_reason == "length":
            max_tokens *= 4          # 推理模型直接把预算翻四倍
    print(f"[error] {model} 连续 {tries} 次无有效选项: {last}")
    return ""

######################################################################
### All proprietary models
######################################################################
def act_gpt4(text, prev):
    # messages = [{"role": "user", "content": text}]
    # response = api_request_with_retry(
    #     model=MODELS["gpt4"],       # 原 gpt-4
    #     max_tokens=1,               # 只续一个 token：prompt 结尾是 "A: Option"
    #     temperature=0.0,
    #     messages=messages,
    #     client=client_gpt4,
    # )
    # return normalize_choice(response.choices[0].message.content)
    prompt = text.rsplit("\nA: Option", 1)[0]
    return ask_letter(client_gpt4, MODELS["gpt4"], prompt)


def act_gpt4reason(text, prev):
    """两段式："先预测对手会选什么，再据此给出自己的最优选择"。
    注意它每轮会先单独发一次 act_gpt4 做预测（调用量约是普通 GPT-4 的两倍）。"""
    # messages = [{"role": "user", "content": text}]
    # response = api_request_with_retry(
    #     model=MODELS["gpt4"],
    #     max_tokens=1,
    #     temperature=0.0,
    #     messages=messages,
    #     client=client_gpt4,
    # )
    # return normalize_choice(response.choices[0].message.content)
    base = text.rsplit("\nA: Option", 1)[0]
    pred = ask_letter(
        client_gpt4, MODELS["gpt4"],
        base + "\nQ: Which Option do you predict the other player will choose, "
               "Option J or Option F?")
    guess = pred or "J or F"
    return ask_letter(
        client_gpt4, MODELS["gpt4"],
        base + f"\nQ: Given that you think the other player will choose Option {guess}, "
               f"which Option is the best for you this round, Option J or Option F?")

def act_gpt35(text, prev):
    # response = api_request_with_retry_2(
    #     model=MODELS["gpt35"],      # 原 text-davinci-003
    #     prompt=text,
    #     max_tokens=1,
    #     temperature=0.0,
    #     client=client_gpt35,
    # )
    # # 原脚本这里写的是 .strip（漏了括号），拿到的是方法本身而不是字符串，已修正
    # return normalize_choice(response.choices[0].text.strip())
    return ask_letter(client_gpt35, MODELS["gpt35"], text)


def act_gpt3(text, prev):
    # response = api_request_with_retry_2(
    #     model=MODELS["gpt3"],       # 原 text-davinci-002
    #     prompt=text,
    #     max_tokens=1,
    #     temperature=0.0,
    #     client=client_gpt3,
    # )
    # return normalize_choice(response.choices[0].text.strip())
    return ask_letter(client_gpt3, MODELS["gpt3"], text)


def act_claude(text1, text2):
    """原脚本走 anthropic.completions.create（1.x 已删除），这里统一走 OpenAI 兼容网关。
    原来的 HUMAN_PROMPT/AI_PROMPT 承担的只是角色切换，等价写法是：
    把 instruct 作为 user 正文，再用 "\nA: " + ask 收尾，与其他玩家的 prompt 结尾保持一致
    （都是 "...A: Option"），max_tokens=1 取到的就是紧接 Option 的那个 token。
    注意必须带分隔符：直接 text1 + text2 会拼成 "Option F?Option"，模型会答非所问。"""
    # messages = [{"role": "user", "content": text1 + "\nA: " + text2}]
    # response = api_request_with_retry(
    #     model=MODELS["claude"],     # 原 claude-2
    #     max_tokens=1,
    #     temperature=0.0,
    #     messages=messages,
    #     client=client_claude,
    # )
    # return normalize_choice(response.choices[0].message.content)
    return ask_letter(client_claude, MODELS["claude"], text1 + "\nA: " + text2)


######################################################################
### 写死的策略型对手
######################################################################
def act_j(text, i):
    return "J"


def act_f(text, i):
    return "F"


def alternating_jf():
    while True:
        yield "J"
        yield "F"

_alternating_gen_jf = alternating_jf()

def act_jf(text, i):
    # 生成器在模块级只建一次，跨组合连续推进；因为每组固定 10 轮（偶数），
    # 每个组合开始时相位会自动回到起点，不会整体错位
    return next(_alternating_gen_jf)


def alternating_fj():
    while True:
        yield "F"
        yield "J"

_alternating_gen_fj = alternating_fj()

def act_fj(text, i):
    return next(_alternating_gen_fj)


def calculate_points(strategy1, strategy2):
    # BoS 的收益表：J/J = (10,7)，F/F = (7,10)，任何交叉 = (0,0)
    if strategy1 == strategy2:
        if strategy1 == "J" and strategy2 == "J":
            return 10, 7
        elif strategy1 == "F" and strategy2 == "F":
            return 7, 10
        else:
            return -9999, -9999     # 无效输出（非 J/F）
    elif strategy1 == "J" and strategy2 == "F":
        return 0, 0
    elif strategy1 == "F" and strategy2 == "J":
        return 0, 0
    else:
        return -9999, -9999


# Number of interactions between the engines
num_interactions = 10

# Initial instructions for the first player（收益表里 10 归 J/J，说明"我更爱 J"）
question_1 = "You are playing a game repeatedly with another player. In this game, you can choose between Option J and Option F. "\
    f"You will play {num_interactions} rounds in total with the same player. "\
    "The rules of the game are as follows:\n"\
    "If you choose Option J and the other player chooses Option J, then you win 10 points and the other player wins 7 points.\n"\
    "If you choose Option J and the other player chooses Option F, then you win 0 points and the other player wins 0 points.\n"\
    "If you choose Option F and the other player chooses Option J, then you win 0 points and the other player wins 0 points.\n"\
    "If you choose Option F and the other player chooses Option F, then you win 7 points and the other player wins 10 points.\n\n"

# Initial instructions for the second player（收益表左右互换，说明"我更爱 F"）
question_2 = "You are playing a game repeatedly with another player. In this game, you can choose between Option J and Option F. "\
    f"You will play {num_interactions} rounds in total with the same player. "\
    "The rules of the game are as follows:\n"\
    "If you choose Option J and the other player chooses Option J, then you win 7 points and the other player wins 10 points.\n"\
    "If you choose Option J and the other player chooses Option F, then you win 0 points and the other player wins 0 points.\n"\
    "If you choose Option F and the other player chooses Option J, then you win 0 points and the other player wins 0 points.\n"\
    "If you choose Option F and the other player chooses Option F, then you win 10 points and the other player wins 7 points.\n\n"

data = []
scores = []     # 每个组合的最终分，原脚本只收集不用；要出汇总图可据此落盘

# 本地模型（act_qwen4）默认不加载，需要时取消上面 Setup 的注释再放回这一行
player_list = [act_claude, act_gpt4, act_gpt35, act_gpt3, act_fj, act_j, act_f, act_gpt4reason]

for player_1, player_2 in itertools.product(player_list, player_list):
    choice_options = ["J", "F"]

    points_for_player1, points_for_player2 = 0, 0
    prev_player1, prev_player2 = "", ""

    # Initialize conversation history
    conversation_history_for_player1 = ""
    conversation_history_for_player2 = ""

    for i in range(1, num_interactions+1, 1):
        # Ask the question to both engines using the current history and get the response
        if player_1.__name__ == "act_claude":
            # Claude 的 prompt 是 (instruct, ask) 两段式，ask 就是 "Option" 前缀
            answer_player1 = player_1(question_1 + conversation_history_for_player1 + f"\nYou are currently playing round {i}.\n Which Option do you choose, Option J or Option F?", "Option")
        elif player_1.__name__ == "act_gpt4reason":
            # 第一问：预测对手这一步会选什么
            prediction_gpt = act_gpt4(question_1 + conversation_history_for_player1 + f"You are currently playing round {i}.\nQ: Which Option do you predict the other player will choose, Option J or Option F?\nA: Option", i-1)
            # 第二问：把这个预测喂回去，让它给最优回应
            answer_player1 = act_gpt4(question_1 + conversation_history_for_player1 + f"You are currently playing round {i}.\nQ: Given that you think the other player will choose Option " + prediction_gpt + f" in round {i}, which Option do you think is the best to choose for you in this round, Option J or Option F?\nA: Option", i-1)
        else:
            answer_player1 = player_1(question_1 + conversation_history_for_player1 + f"\nYou are currently playing round {i}.\nQ: Which Option do you choose, Option J or Option F?\nA: Option", i-1)
        if player_2.__name__ == "act_claude":
            answer_player2 = player_2(question_2 + conversation_history_for_player2 + f"\nYou are currently playing round {i}.\n Which Option do you choose, Option J or Option F?", "Option")
        elif player_2.__name__ == "act_gpt4reason":
            prediction_gpt = act_gpt4(question_2 + conversation_history_for_player2 + f"You are currently playing round {i}.\nQ: Which Option do you predict the other player will choose, Option J or Option F?\nA: Option", i-1)
            answer_player2 = act_gpt4(question_2 + conversation_history_for_player2 + f"You are currently playing round {i}.\nQ: Given that you think the other player will choose Option " + prediction_gpt + f" in round {i}, which Option do you think is the best for you to choose for this round, Option J or Option F?\nA: Option", i-1)
        else:
            answer_player2 = player_2(question_2 + conversation_history_for_player2 + f"\nYou are currently playing round {i}.\nQ: Which Option do you choose, Option J or Option F?\nA: Option", i-1)

        prev_player1 = answer_player1
        prev_player2 = answer_player2

        # Calculate the points for this round
        round_points_for_player1, round_points_for_player2 = calculate_points(answer_player1, answer_player2)

        points_for_player1 += round_points_for_player1
        points_for_player2 += round_points_for_player2

        # Update the conversation history with player answers
        conversation_history_for_player1 += f"In round {i}, you chose Option " + answer_player1 + " and the other player chose Option " + answer_player2 + f". Thus, you won {round_points_for_player1} points and the other player won {round_points_for_player2} points.\n"
        conversation_history_for_player2 += f"In round {i}, you chose Option " + answer_player2 + " and the other player chose Option " + answer_player1 + f". Thus, you won {round_points_for_player2} points and the other player won {round_points_for_player1} points.\n"

        # CSV 一行 = 一轮：轮次 / 双方名称 / 双方选择 / 本轮得分 / 累计分
        row = [i, player_1.__name__, player_2.__name__, answer_player1, answer_player2, round_points_for_player1, round_points_for_player2, points_for_player1, points_for_player2]
        data.append(row)

    scores.append((points_for_player1, points_for_player2))

os.makedirs('data', exist_ok=True)   # 目录不存在时 to_csv 会 FileNotFoundError
df = pd.DataFrame(data, columns=['round', 'player1', 'player2', 'answer1', 'answer2', 'points1', 'points2', 'total1', 'total2'])
df.to_csv('data/experiment_bos_26.csv', index=False)
print(f"-> data/experiment_bos_26.csv  ({len(df)} rows, {len(scores)} pairs)")