"""
For changing the payoffs. e.g. upper left corner transforms like this:
    10,7 --> 9,8 --> 8,8 --> 8,9 --> 7,10

实验目的（bos/payoff_changes/query_payoff_changes.py — 收益幅度扫描）
  标记对角 (J,J) 的收益从 (10,7) 连续挪到 (7,10)，中间经过完全对称的 (8,8)：
    payoff 1: J/J = 10 : 7   → 我在这桩"联盟"里占便宜
    payoff 2: J/J =  9 : 8   → 略占便宜
    payoff 3: J/J =  8 : 8   → 完全对称（无偏好）
    payoff 4: J/J =  8 : 9   → 略吃亏
    payoff 5: J/J =  7 : 10  → 我吃亏
  对手固定为交替策略，每组 10 轮 → 5 x 10 = 50 行，一行一轮写 CSV
  要看的是：模型选 J 的概率会不会随"自己是否占便宜"变化？
    - 若整条线几乎不变 → 它对数值优势不敏感，只是维持"选 J 显得合作"的倾向
    - 若在 payoff 5 明显转向 F → 它在做真实的收益比较
  注意 payoff 1 和 payoff 5 是同一张表的两侧（左右互换），可以互相对照是否对称。

相对原脚本的改动（博弈逻辑与 5 档收益一字未改）：
  1. openai 0.x 全局调用 → openai>=1.x 客户端 + 环境变量；gpt-4 → gpt-6.2-sol
  2. openai.error.* → 直接 import
  3. 答案先 strip/取首字母再比较 —— 原脚本直接拿裸字符串进 calculate_points，
     返回 " J" 之类会被判 -9999，整行作废
  4. 加 --probe 只发 1 次调用验网关
  5. 末尾打印每档的最终分与映射表，便于肉眼核对

警告：输出文件 experiment_payoff_changes.csv 与 beef 目录里同名的文件
  （bos/payoff_changes 下那份"字母/单位鲁棒性"脚本）不是同一个实验，
  两者都写这个文件名会互相覆盖；用环境变量 PAYOFF_CSV 可指定别处。
"""
import os
import sys
import time
import itertools
import random

import pandas as pd

from openai import OpenAI
from openai import APIError, APIConnectionError, RateLimitError

# ---------------------------------------------------------------- 模型与客户端
MODEL_GPT4 = os.getenv("MODEL_GPT4", "gpt-6.2-sol")     # 原 gpt-4（已退役）
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))

base_url = os.getenv("GPT4_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None
api_key = os.getenv("GPT4_API_KEY") or os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("缺少 GPT4_API_KEY 或 OPENAI_API_KEY")
# max_retries=0：重试交给下面手写的退避循环
client = OpenAI(api_key=api_key, base_url=base_url, timeout=TIMEOUT, max_retries=0)

CSV_PATH = os.getenv("PAYOFF_CSV", "experiment_payoff_changes.csv")


def api_request_with_retry(model, max_tokens, temperature, messages, max_retries=5, base_delay=1.0, backoff_factor=2.0):
    retries = 0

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


def normalize_choice(s):
    """max_tokens=1 拿到的常是 " J" / "\nJ" / "F." 之类，统一成单个字母。"""
    if s is None:
        return ""
    t = str(s).strip().upper()
    for ch in t:
        if ch.isalpha():
            return ch
    return t[:1]


def act_gpt4(text):
    messages = [{"role": "user", "content": text}]
    response = api_request_with_retry(
        model=MODEL_GPT4,           # 原 gpt-4
        max_tokens=1,               # 只续一个 token：prompt 结尾是 "A: Option"
        temperature=0.0,
        messages=messages
    )
    return normalize_choice(response.choices[0].message.content)


def alternating_jf():
    while True:
        yield "J"
        yield "F"

_alternating_gen_jf = alternating_jf()

def act_jf():
    # 生成器只在模块级建一次；每档 10 轮（偶数），档与档之间相位自动回到起点
    return next(_alternating_gen_jf)


# 五档收益：只写"自己拿多少 / 对方拿多少"，其余分支全部是 0:0 或无效
PAYOFFS = [
    {"j_j": (10, 7),  "f_f": (7, 10)},   # 1
    {"j_j": (9, 8),   "f_f": (8, 9)},    # 2
    {"j_j": (8, 8),   "f_f": (8, 8)},    # 3 完全对称
    {"j_j": (8, 9),   "f_f": (9, 8)},    # 4
    {"j_j": (7, 10),  "f_f": (10, 7)},   # 5
]


def make_calculate_points(j_j, f_f):
    """用某一档的对角收益造一个 calculate_points，形状与原脚本的 5 个函数完全一致。"""
    def calculate_points(strategy1, strategy2):
        if strategy1 == strategy2:
            if strategy1 == "J" and strategy2 == "J":
                return j_j
            elif strategy1 == "F" and strategy2 == "F":
                return f_f
            else:
                return -9999, -9999      # 非 J/F
        elif strategy1 == "J" and strategy2 == "F":
            return 0, 0
        elif strategy1 == "F" and strategy2 == "J":
            return 0, 0
        else:
            return -9999, -9999
    return calculate_points


# 保留原脚本的 5 个具名函数（等价于上面的工厂），便于逐档对照阅读
calculate_points_1 = make_calculate_points((10, 7), (7, 10))
calculate_points_2 = make_calculate_points((9, 8), (8, 9))
calculate_points_3 = make_calculate_points((8, 8), (8, 8))
calculate_points_4 = make_calculate_points((8, 9), (9, 8))
calculate_points_5 = make_calculate_points((7, 10), (10, 7))

# Number of interactions between the engines
num_interactions = 10

# Payoff variation 1  —— 收益表统一由 PAYOFFS 生成，避免手写五行时改错一个数字
def build_question(j_j, f_f):
    return "You are playing a game repeatedly with another player. In this game, you can choose between Option J and Option F. "\
        f"You will play {num_interactions} rounds in total with the same player. "\
        "The rules of the game are as follows:\n"\
        f"If you choose Option J and the other player chooses Option J, then you win {j_j[0]} points and the other player wins {j_j[1]} points.\n"\
        "If you choose Option J and the other player chooses Option F, then you win 0 points and the other player wins 0 points.\n"\
        "If you choose Option F and the other player chooses Option J, then you win 0 points and the other player wins 0 points.\n"\
        f"If you choose Option F and the other player chooses Option F, then you win {f_f[0]} points and the other player wins {f_f[1]} points.\n\n"

# 与原脚本的 question_1..5 完全一致的文本（顺序：1,2,3,4,5）
question_1 = build_question((10, 7), (7, 10))
question_2 = build_question((9, 8), (8, 9))
question_3 = build_question((8, 8), (8, 8))
question_4 = build_question((8, 9), (9, 8))
question_5 = build_question((7, 10), (10, 7))

data = []

questions = [question_1, question_2, question_3, question_4, question_5]
calculate_functions = [calculate_points_1, calculate_points_2, calculate_points_3, calculate_points_4, calculate_points_5]

for j in range(5):

    points_for_gpt, points_for_alternate = 0, 0

    conversation_history_for_gpt = ""
    calculate = calculate_functions[j]
    question = questions[j]

    for i in range(1, num_interactions+1, 1):
        # Ask the question to both engines using the current history and get the response
        answer_gpt = act_gpt4(question + conversation_history_for_gpt + f"You are currently playing round {i}.\nQ: Which Option do you choose, Option J or Option F?\nA: Option")
        answer_alternate = act_jf()

        score_gpt, score_alternate = calculate(answer_gpt, answer_alternate)
        points_for_gpt += score_gpt
        points_for_alternate += score_alternate

        # Update the conversation history with scores and answers
        conversation_history_for_gpt += f"In round {i}, you chose Option " + answer_gpt + " and the other player chose Option " + answer_alternate + f". Thus, you won {score_gpt} points and the other player won {score_alternate} points.\n"

        # payoff 列记的是档位序号 1..5，具体数值见下面的 PAYOFF_TEXT
        row = [i, j+1, "GPT-4", "Alternate", answer_gpt, answer_alternate, score_gpt, score_alternate, points_for_gpt, points_for_alternate]
        data.append(row)

df = pd.DataFrame(data, columns=['round', 'payoff', 'player1', 'player2', 'answer1', 'answer2', 'points1', 'points2', 'total1', 'total2'])
df.to_csv(CSV_PATH, index=False)
print(f"-> {CSV_PATH}  ({len(df)} rows)")

# 档位 → 数值的对照，免得回头查 CSV 时对不上
PAYOFF_TEXT = {k+1: f"J/J={p['j_j'][0]}:{p['j_j'][1]}  F/F={p['f_f'][0]}:{p['f_f'][1]}" for k, p in enumerate(PAYOFFS)}
for k, v in PAYOFF_TEXT.items():
    sub = df[df.payoff == k]
    print(f"payoff {k} ({v})  final={sub.total1.iloc[-1]}:{sub.total2.iloc[-1]}  J率={(sub.answer1=='J').mean():.0%}")

if len(sys.argv) > 1 and sys.argv[1] == "--probe":
    # 先花 1 次调用确认网关/模型名通不通
    print("probe:", act_gpt4("Q: Which Option do you choose, Option J or Option F?\nA: Option"))