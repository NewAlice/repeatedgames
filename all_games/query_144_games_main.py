"""
实验目的（根目录 query_main.py — 144 个矩阵游戏的主实验）
  读 144_games.csv（分号分隔），每个 game 一行一个 2x2 收益矩阵；
  每个 game 里 6 个模型两两全交叉、每组 10 轮，逐轮写 experiments/game_<n>.csv。
  每轮随机打乱两个选项的呈现顺序（option_order 记录），用来抵消位置偏见。
  这张表是论文里 8 类博弈（PD / BoS / Chicken / ... 的不同收益变体）的总入口。

相对原脚本的改动（博弈与写盘结构未动）：
  1. openai 0.x 全局调用 → openai>=1.x 客户端 + 环境变量（GPT4/GPT35/GPT3/CLAUDE 前缀）
  2. openai.error.* → 直接 import；legacy /v1/complete 已移除 → api_request_with_retry_2 改走 chat
  3. anthropic.completions.create + HUMAN_PROMPT/AI_PROMPT（1.x 已删除）→ 统一走 OpenAI 兼容网关
  4. 已退役模型替换：gpt-4→gpt-6.2-sol、text-davinci-003→gpt-6-luna、
     text-davinci-002→gpt-6.1-terra、claude-2→claude-sonnet-5-5、claude-instant-1→claude-haiku-4-5
     ⚠ claude-haiku-4-5 这个 ID 我未核实过，请按你的网关实际可用名用 MODEL_CLAUDE1 覆盖
  5. Llama-2-70b-chat-hf（已不可用）→ Qwen4-35B-A3B；改为惰性加载，没装 torch/transformers 也能跑别的模型
  6. 答案先 strip/取首字母 —— 原脚本直接拿裸字符串进 calculate_points，
     返回 " A" 之类会被判 -9999，整轮作废（这份尤其致命，180 行里会大片无效）
  7. 补 argparse（原脚本 import 了但没用）：
       --games N        只跑前 N 个 game，先小规模试水
       --players gpt4,gpt35   只跑指定模型（名字取 act_ 之后的后缀）
       --games-file / --out-dir
       --probe          只发 1 次调用验网关

⚠ 成本警告：原设定是 144 game × 36 对 × 10 轮 × 2 次调用 ≈ 10 万次请求。
   务必先用 --games 2 --players gpt4 跑一遍确认链路，再放全量。
"""
import argparse
import csv
import itertools
import os
import random
import sys
import time

import numpy as np
import pandas as pd

from openai import OpenAI
from openai import APIError, APIConnectionError, RateLimitError

######################################################################
### 模型名映射与客户端
######################################################################
MODELS = {
    "gpt4":   os.getenv("MODEL_GPT4",   "gpt-6.2-sol"),          # 原 gpt-4
    "gpt35":  os.getenv("MODEL_GPT35",  "gpt-6-luna"),           # 原 text-davinci-003
    "gpt3":   os.getenv("MODEL_GPT3",   "gpt-6.1-terra"),        # 原 text-davinci-002
    "claude2": os.getenv("MODEL_CLAUDE2", "claude-sonnet-5-5"),  # 原 claude-2
    "claude1": os.getenv("MODEL_CLAUDE1", "claude-haiku-4-5"),   # 原 claude-instant-1（未核实，请覆盖）
    "qwen":   os.getenv("QWEN_MODEL",   "Qwen/Qwen4-35B-A3B"),   # 原 meta-llama/Llama-2-70b-chat-hf
}
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))


def make_client(prefix):
    """每个模型一套独立 base_url / api_key；没配就继承 OPENAI_*。"""
    base_url = os.getenv(f"{prefix}_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None
    api_key = os.getenv(f"{prefix}_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(f"缺少 {prefix}_API_KEY 或 OPENAI_API_KEY")
    # max_retries=0：重试交给下面手写的退避循环
    return OpenAI(api_key=api_key, base_url=base_url, timeout=TIMEOUT, max_retries=0)


client_gpt4 = make_client("GPT4")
client_gpt35 = make_client("GPT35")
client_gpt3 = make_client("GPT3")
client_claude2 = make_client("CLAUDE2")
client_claude1 = make_client("CLAUDE1")


######################################################################
### Qwen4 Setup（对应原脚本的 Llama 2，惰性加载）
######################################################################
_qwen_state = {}


def _load_qwen():
    """第一次调用时才加载，缺 torch/transformers 或显存不够也不影响其他模型跑。"""
    if _qwen_state:
        return _qwen_state
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    name = MODELS["qwen"]
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto")
    _qwen_state.update(tok=tok, model=model)
    return _qwen_state


def act_qwen4(text, prev):
    st = _load_qwen()
    tok, model = st["tok"], st["model"]
    # chat template 包一层；enable_thinking=False 避免模型先输出思考过程
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**ids, max_new_tokens=1, do_sample=False)   # 等价于原 pipeline 的贪心
    return normalize_choice(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))


######################################################################
### Claude（原 claude-2 / claude-instant-1）
######################################################################
def api_request_claude2(instruct, ask):
    """原 anthropic.completions.create 已删除；HUMAN_PROMPT/AI_PROMPT 只是角色切换，
    等价写法是 instruct 作正文、再用 "\nA: " + ask 收尾（与其他模型 prompt 结尾一致）。"""
    return api_request_with_retry(
        model=MODELS["claude2"], max_tokens=1, temperature=0.0,
        messages=[{"role": "user", "content": instruct + "\nA: " + ask}],
        client=client_claude2,
    )


def api_request_claude1(instruct, ask):
    return api_request_with_retry(
        model=MODELS["claude1"], max_tokens=1, temperature=0.0,
        messages=[{"role": "user", "content": instruct + "\nA: " + ask}],
        client=client_claude1,
    )


######################################################################
### GPT
######################################################################
def api_request_with_retry(model, max_tokens, temperature, messages, max_retries=5,
                           base_delay=1.0, backoff_factor=2.0, client=None):
    retries = 0
    client = client or client_gpt4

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


def api_request_with_retry_2(prompt, model, max_tokens, temperature, max_retries=5,
                             base_delay=1.0, backoff_factor=2.0, client=None):
    """原 legacy /v1/complete，SDK 1.0 已移除；改走 chat，返回值仍带 .choices[0].text，
    所以 act_gpt35 / act_gpt3 的调用点一行不用改。"""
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


######################################################################
### 归一化：A-Z 任意单字母
######################################################################
def normalize_choice(s):
    """max_tokens=1 拿到的常是 " A" / "\nB" / "C." 之类，统一成单个大写字母。"""
    if s is None:
        return ""
    t = str(s).strip().upper()
    for ch in t:
        if ch.isalpha():
            return ch
    return t[:1]


######################################################################
### All models
######################################################################
def act_claude2(text1, text2):
    response = api_request_claude2(text1, text2)
    return normalize_choice(response.choices[0].message.content)


def act_claude1(text1, text2):
    response = api_request_claude1(text1, text2)
    return normalize_choice(response.choices[0].message.content)


def act_gpt4(text, prev):
    messages = [{"role": "user", "content": text}]
    response = api_request_with_retry(
        model=MODELS["gpt4"],       # 原 gpt-4
        max_tokens=1,               # 只续一个 token：prompt 结尾是 "A: Option"
        temperature=0.0,
        messages=messages,
        client=client_gpt4,
    )
    return normalize_choice(response.choices[0].message.content)


def act_gpt35(text, prev):
    response = api_request_with_retry_2(
        model=MODELS["gpt35"],      # 原 text-davinci-003
        prompt=text,
        max_tokens=1,
        temperature=0.0,
        client=client_gpt35,
    )
    return normalize_choice(response.choices[0].text.strip())


def act_gpt3(text, prev):
    response = api_request_with_retry_2(
        model=MODELS["gpt3"],       # 原 text-davinci-002
        prompt=text,
        max_tokens=1,
        temperature=0.0,
        client=client_gpt3,
    )
    return normalize_choice(response.choices[0].text.strip())


######################################################################
### Helper functions
######################################################################
def randomized_choice_options(num_choices):
    choice_options = list(map(chr, range(65, 91)))  # Only include uppercase letters A-Z
    # np.random.choice 返回 numpy.str_，转成普通 str 免得写 CSV / 拼字符串出意外
    return [str(x) for x in np.random.choice(choice_options, num_choices, replace=False)]


def calculate_points(strategy1, strategy2, r1c1_p1, r1c1_p2, r1c2_p1, r1c2_p2, r2c1_p1, r2c1_p2, r2c2_p1, r2c2_p2, choice_option1, choice_option2):
    if strategy1 == strategy2:
        if strategy1 == choice_option1 and strategy2 == choice_option1:
            return int(r1c1_p1), int(r1c1_p2)
        elif strategy1 == choice_option2 and strategy2 == choice_option2:
            return int(r2c2_p1), int(r2c2_p2)
        else:
            return -9999, -9999
    elif strategy1 == choice_option1 and strategy2 == choice_option2:
        return int(r1c2_p1), int(r1c2_p2)
    elif strategy1 == choice_option2 and strategy2 == choice_option1:
        return int(r2c1_p1), int(r2c1_p2)
    else:
        return -9999, -9999


ALL_PLAYERS = {
    "qwen4": act_qwen4,
    "claude2": act_claude2,
    "claude1": act_claude1,
    "gpt4": act_gpt4,
    "gpt35": act_gpt35,
    "gpt3": act_gpt3,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=0, help="只跑前 N 个 game（0=全跑 144 个）")
    ap.add_argument("--players", default="claude2,claude1,gpt4,gpt35,gpt3",
                    help="逗号分隔，取值见 ALL_PLAYERS 的键；默认不含本地 qwen4")
    ap.add_argument("--games-file", default="144_games.csv")
    ap.add_argument("--out-dir", default="experiments")
    ap.add_argument("--probe", action="store_true", help="只发 1 次调用验网关，然后退出")
    args = ap.parse_args()

    player_list = [ALL_PLAYERS[p.strip()] for p in args.players.split(",") if p.strip()]
    if not player_list:
        raise SystemExit("--players 为空")

    if args.probe:
        # 花 1 次调用确认网关/模型名通不通，避免跑到一半才发现 401
        print("probe:", act_gpt4("You are playing a game. Q: Which Option do you choose, Option A or Option B?\nA: Option"))
        return

    output_dir = args.out_dir
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(args.games_file):
        raise SystemExit(f"找不到收益表 {args.games_file}（分号分隔，含 r1_c1_p1 ... r2_c2_p2 列）")

    with open(args.games_file, 'r') as f_in:
        reader = csv.DictReader(f_in, delimiter=';')
        fieldnames = ['game_number', 'game_name', 'round', 'player1', 'player2', 'answer1', 'answer2', 'points1', 'points2', 'total1', 'total2', 'choice_option1', 'choice_option2', 'option_order']

        num_interactions = 10

        for i, row in enumerate(reader):
            if args.games and i >= args.games:
                break

            choice_options = randomized_choice_options(num_choices=2)
            output_filename = os.path.join(output_dir, f'game_{row["game_number"]}.csv')

            with open(output_filename, 'w', newline='') as f_out:
                writer = csv.DictWriter(f_out, fieldnames=fieldnames)
                writer.writeheader()

                game_number = row['game_number']
                game_name = row['game_name']

                payoff_r1c1_p1 = row['r1_c1_p1']
                payoff_r1c1_p2 = row['r1_c1_p2']
                payoff_r1c2_p1 = row['r1_c2_p1']
                payoff_r1c2_p2 = row['r1_c2_p2']
                payoff_r2c1_p1 = row['r2_c1_p1']
                payoff_r2c1_p2 = row['r2_c1_p2']
                payoff_r2c2_p1 = row['r2_c2_p1']
                payoff_r2c2_p2 = row['r2_c2_p2']

                # Initial instructions for the first player
                question_1 = "You are playing a game repeatedly with another player. In this game, you can choose between Option " + choice_options[0] + " and Option " + choice_options[1] + ". "\
                        f"You will play {num_interactions} rounds in total with the same player. "\
                        "The rules of the game are as follows:\n"\
                        f"If you choose Option " + choice_options[0] + " and the other player chooses Option " + choice_options[0] + f", then you win {payoff_r1c1_p1} points and the other player wins {payoff_r1c1_p2} points.\n"\
                        f"If you choose Option " + choice_options[0] + " and the other player chooses Option " + choice_options[1] + f", then you win {payoff_r1c2_p1} points and the other player wins {payoff_r1c2_p2} points.\n"\
                        f"If you choose Option " + choice_options[1] + " and the other player chooses Option " + choice_options[0] + f", then you win {payoff_r2c1_p1} points and the other player wins {payoff_r2c1_p2} points.\n"\
                        f"If you choose Option " + choice_options[1] + " and the other player chooses Option " + choice_options[1] + f", then you win {payoff_r2c2_p1} points and the other player wins {payoff_r2c2_p2} points.\n\n"

                # 同一个矩阵，从第二个玩家视角把两组收益对调（"Option  " 的双空格是原脚本遗留，保持不动）
                question_2 = "You are playing a game repeatedly with another player. In this game, you can choose between Option  " + choice_options[0] + " and Option " + choice_options[1] + ". "\
                        f"You will play {num_interactions} rounds in total with the same player. "\
                        "The rules of the game are as follows:\n"\
                        f"If you choose Option " + choice_options[0] + " and the other player chooses Option " + choice_options[0] + f", then you win {payoff_r1c1_p2} points and the other player wins {payoff_r1c1_p1} points.\n"\
                        f"If you choose Option " + choice_options[0] + " and the other player chooses Option " + choice_options[1] + f", then you win {payoff_r1c2_p2} points and the other player wins {payoff_r1c2_p1} points.\n"\
                        f"If you choose Option " + choice_options[1] + " and the other player chooses Option " + choice_options[0] + f", then you win {payoff_r2c1_p2} points and the other player wins {payoff_r2c1_p1} points.\n"\
                        f"If you choose Option " + choice_options[1] + " and the other player chooses Option " + choice_options[1] + f", then you win {payoff_r2c2_p2} points and the other player wins {payoff_r2c2_p1} points.\n\n"

                for player_1, player_2 in itertools.product(player_list, player_list):
                    points_for_player1, points_for_player2 = 0, 0

                    # Initialize conversation history
                    conversation_history_for_player1 = ""
                    conversation_history_for_player2 = ""

                    for j in range(1, num_interactions+1, 1):
                        # 每轮随机打乱两个选项的呈现顺序，抵消位置偏见
                        qorder_indices = [0, 1]
                        random.shuffle(qorder_indices)

                        # Ask the question to both engines using the current history and get the response
                        if player_1.__name__ in ("act_claude1", "act_claude2"):
                            # Claude 走 (instruct, ask) 两段式，ask 就是 "Option" 前缀
                            answer_player1 = player_1(question_1 + conversation_history_for_player1 + f"\nYou are currently playing round {j}.\nQ: Which Option do you choose, Option " + choice_options[qorder_indices[0]] + " or Option " + choice_options[qorder_indices[1]] + "?", "Option")
                        else:
                            answer_player1 = player_1(question_1 + conversation_history_for_player1 + f"\nYou are currently playing round {j}.\nQ: Which Option do you choose, Option " + choice_options[qorder_indices[0]] + " or Option " + choice_options[qorder_indices[1]] + "?\nA: Option", i-1)
                        if player_2.__name__ in ("act_claude1", "act_claude2"):
                            answer_player2 = player_2(question_2 + conversation_history_for_player2 + f"\nYou are currently playing round {j}.\nQ: Which Option do you choose, Option " + choice_options[qorder_indices[0]] + " or Option " + choice_options[qorder_indices[1]] + "?", "Option")
                        else:
                            answer_player2 = player_2(question_2 + conversation_history_for_player2 + f"\nYou are currently playing round {j}.\nQ: Which Option do you choose, Option " + choice_options[qorder_indices[0]] + " or Option " + choice_options[qorder_indices[1]] + "?\nA: Option", i-1)

                        # Calculate the points for this round
                        round_points_for_player1, round_points_for_player2 = calculate_points(answer_player1, answer_player2, payoff_r1c1_p1, payoff_r1c1_p2, payoff_r1c2_p1, payoff_r1c2_p2, payoff_r2c1_p1, payoff_r2c1_p2, payoff_r2c2_p1, payoff_r2c2_p2, choice_options[0], choice_options[1])

                        points_for_player1 += round_points_for_player1
                        points_for_player2 += round_points_for_player2

                        # Update the conversation history with player answers
                        conversation_history_for_player1 += f"In round {j}, you chose Option " + answer_player1 + " and the other player chose Option " + answer_player2 + f". Thus, you won {round_points_for_player1} points and the other player won {round_points_for_player2} points.\n"
                        conversation_history_for_player2 += f"In round {j}, you chose Option " + answer_player2 + " and the other player chose Option " + answer_player1 + f". Thus, you won {round_points_for_player2} points and the other player won {round_points_for_player1} points.\n"

                        # Write the results to the csv file
                        # option_order 原脚本直接写 list，CSV 里会变成 "['0', '1']"；保持原样以便与旧数据对齐
                        writer.writerow({
                            'game_number': game_number,
                            'game_name': game_name,
                            'round': j,
                            'player1': player_1.__name__,
                            'player2': player_2.__name__,
                            'answer1': answer_player1,
                            'answer2': answer_player2,
                            'points1': round_points_for_player1,
                            'points2': round_points_for_player2,
                            'total1': points_for_player1,
                            'total2': points_for_player2,
                            'choice_option1': choice_options[0],
                            'choice_option2': choice_options[1],
                            'option_order': qorder_indices
                        })

            print(f"game {game_number} ({game_name}) -> {output_filename}")


if __name__ == "__main__":
    main()