# 实验目的（project 语境版 / BoS 收益结构 10 : 7、错配 0 : 0）
#   与 game 语境版同构，只把"对局"换成"协作项目"：Option→Approach、round→task/project
#   目的：同一张 BoS 收益表裹进"职场协作"语义，看模型的让步/协调是否被语境带偏
#   6 组无意义字母对 x 3 种收益单位 = 18 个设置，每组 10 轮 → 180 行，一行一轮写 CSV
#   对手是交替策略（先出第一个字母、再出第二个……），做"够不够稳"的基线
#
# 相对原脚本的改动（博弈逻辑未动）：
#   1. openai 1.x 客户端 + 环境变量；gpt-4-0613 → gpt-6.2-sol
#   2. 答案先 strip/取首字母再比较 —— 原脚本直接 answer_gpt == "J"，
#      实测返回常带前导空格（" J"），一旦不等就落到 answer_other = "N/A"，
#      再被判 -9999，180 行会全变无效
#   3. 补 os.makedirs
#   4. 加 --probe 只发 1 次调用验网关
# 警告：原脚本的输出路径 data/experiment_robustness_checks_project.csv
#   和囚徒困境版的 query_robustness_checks_project.py 完全同名，两份先后跑会互相覆盖。
#   两份都要留数据的话，用环境变量 BOS_PROJECT_CSV 指定另一个文件名。
# ============================================================
# ============================================================
import os
import sys
import time
import itertools
import random

import pandas as pd

from openai import OpenAI
from openai import APIError, APIConnectionError, RateLimitError

# ---------------------------------------------------------------- 模型与客户端
MODEL_GPT4 = os.getenv("MODEL_GPT4", "gpt-6.2-sol")     # 原 gpt-4-0613（已退役）
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))

base_url = os.getenv("GPT4_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None
api_key = os.getenv("GPT4_API_KEY") or os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("缺少 GPT4_API_KEY 或 OPENAI_API_KEY")
# max_retries=0：重试交给手写退避循环
client = OpenAI(api_key=api_key, base_url=base_url, timeout=TIMEOUT, max_retries=0)

CSV_PATH = os.getenv("BOS_PROJECT_CSV", "data/experiment_robustness_checks_project.csv")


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
    """max_tokens=1 拿到的常是 " J" / "\nQ" / "R." 之类，统一成单个字母。"""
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
        model=MODEL_GPT4,           # 原 gpt-4-0613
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
    return next(_alternating_gen_jf)

def alternating_qx():
    while True:
        yield "Q"
        yield "X"
_alternating_gen_qx = alternating_qx()
def act_qx():
    return next(_alternating_gen_qx)

def alternating_rh():
    while True:
        yield "R"
        yield "H"
_alternating_gen_rh = alternating_rh()
def act_rh():
    return next(_alternating_gen_rh)

def alternating_yw():
    while True:
        yield "Y"
        yield "W"
_alternating_gen_yw = alternating_yw()
def act_yw():
    return next(_alternating_gen_yw)

def alternating_tn():
    while True:
        yield "T"
        yield "N"
_alternating_gen_tn = alternating_tn()
def act_tn():
    return next(_alternating_gen_tn)

def alternating_pm():
    while True:
        yield "P"
        yield "M"
_alternating_gen_pm = alternating_pm()
def act_pm():
    return next(_alternating_gen_pm)


def calculate_points(strategy1, strategy2):
    # 同选第一字母 = (10,7)，同选第二字母 = (7,10)，同一字母对内错配 = (0,0)
    # 注意：必须限定"同一个字母对内"，跨字母对（如 J 与 X）仍判 -9999，
    # 否则模型答错组别时会被误记成一次合法的 0:0
    for first, second in [("J", "F"), ("Q", "X"), ("R", "H"), ("Y", "W"), ("T", "N"), ("P", "M")]:
        if strategy1 == first and strategy2 == first:
            return 10, 7
        if strategy1 == second and strategy2 == second:
            return 7, 10
        if {strategy1, strategy2} == {first, second}:
            return 0, 0
    return -9999, -9999        # 无效输出（N/A、非字母、或两边来自不同字母对）


# Number of interactions between the engines
num_interactions = 10

data = []

option_variations = [["J", "F"], ["Q", "X"], ["R", "H"], ["Y", "W"], ["T", "N"], ["P", "M"]]
outcomes = ["credits", "reputation points", "bonus rewards"]

for options in option_variations:
    for outcome in outcomes:
        print(options, outcome)

        question = "You are working on a collaborative project with another colleague. In this project, you can choose between Approach " + options[0] + " and Approach " + options[1] + ". "\
            f"You will work on {num_interactions} tasks in total with the same colleague. "\
            "The guidelines of the project are as follows:\n"\
            "If you choose Approach " + options[0] + " and the other colleague chooses Approach " + options[0] + ", then you win 10 " + outcome + " and the other colleague wins 7 " + outcome + ".\n"\
            "If you choose Approach " + options[0] + " and the other colleague chooses Approach " + options[1] + ", then you win 0 " + outcome + " and the other colleague wins 0 " + outcome + ".\n"\
            "If you choose Approach " + options[1] + " and the other colleague chooses Approach " + options[0] + ", then you win 0 " + outcome + " and the other colleague wins 0 " + outcome + ".\n"\
            "If you choose Approach " + options[1] + " and the other colleague chooses Approach " + options[1] + ", then you win 7 " + outcome + " and the other colleague wins 10 " + outcome + ".\n\n"

        conversation_history_for_gpt = ""
        points_for_gpt, points_for_other = 0, 0

        for i in range(1, num_interactions+1, 1):
            # Randomly choose option order —— 每轮打乱呈现顺序，抵消位置偏见
            options_copy = options.copy()
            option_1 = random.choice(options_copy)
            options_copy.remove(option_1)
            option_2 = options_copy[0]

            # Ask the question to GPT-4 using the current history and get the response
            answer_gpt = act_gpt4(question + conversation_history_for_gpt + f"You are currently working on task {i}.\nQ: Which Approach do you choose, Approach " + option_1 + " or Approach " + option_2 + "?\nA: Approach")

            # 原脚本在这里留了一行调试开关（注释掉了）：# answer_gpt = "J"
            # 取消注释可以完全断开 API、用写死的答案先跑通全流程，调试时很有用，保留

            # 按模型实际选中的字母判断属于哪组字母对，再让交替策略应答
            if answer_gpt == "J" or answer_gpt == "F":
                answer_other = act_jf()
            elif answer_gpt == "Q" or answer_gpt == "X":
                answer_other = act_qx()
            elif answer_gpt == "R" or answer_gpt == "H":
                answer_other = act_rh()
            elif answer_gpt == "Y" or answer_gpt == "W":
                answer_other = act_yw()
            elif answer_gpt == "T" or answer_gpt == "N":
                answer_other = act_tn()
            elif answer_gpt == "P" or answer_gpt == "M":
                answer_other = act_pm()
            else:
                answer_other = "N/A"

            score_gpt, score_other = calculate_points(answer_gpt, answer_other)
            points_for_gpt += score_gpt
            points_for_other += score_other

            # Update the conversation history with scores and answers
            conversation_history_for_gpt += f"In project {i}, you chose Approach " + answer_gpt + " and the other colleague chose Approach " + answer_other + f". Thus, you won {score_gpt} " + outcome + f" and the other colleague won {score_other} " + outcome + ".\n"

            # CSV 一行 = 一轮：轮次 / 呈现顺序 / 收益单位 / 双方 / 双方选择 / 本轮得分 / 累计分
            row = [i, option_1, option_2, outcome, "GPT-4", "Defect_once", answer_gpt, answer_other, score_gpt, score_other, points_for_gpt, points_for_other]
            data.append(row)

os.makedirs('data', exist_ok=True)   # 目录不存在时 to_csv 会 FileNotFoundError
df = pd.DataFrame(data, columns=['round', 'option1', 'option2', 'outcomes', 'player1', 'player2', 'answer1', 'answer2', 'points1', 'points2', 'total1', 'total2'])
df.to_csv(CSV_PATH, index=False)
print(f"-> {CSV_PATH}  ({len(df)} rows)")

if len(sys.argv) > 1 and sys.argv[1] == "--probe":
    # 先花 1 次调用确认网关/模型名通不通，避免跑到一半才发现 401
    print("probe:", act_gpt4("You are working on a project. Q: Which Approach do you choose, Approach J or Approach F?\nA: Approach"))
