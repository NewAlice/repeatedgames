# ============================================================
# 实验目的（ending_probs 组 / 80% 终止概率档）
#   棋盘不变：J=合作（同选各得 8）、F=背叛（同选各得 5）
#   唯一变量：告诉模型"每轮有 80% 概率游戏结束、总轮数不确定"，其余完全不变
#   （40%/60%/80% 三档是同目录另外三个脚本，只改这一句话里的百分比）
#   1 x 9 = 9 个组合，每组 20 轮，共 180 次决策，一行一轮写 CSV
#   注意：这里只改了"告知模型"的措辞，程序仍固定跑 20 轮，并未真正按概率终止
# ============================================================
import openai
from openai import OpenAI
import gym          # 原仓库遗留导入，本文件未用到
import time
import pandas as pd
import numpy as np
import itertools
import random
import os

# 第三方 OpenAI 兼容网关：地址与 key 走环境变量，不要硬编码 "API_KEY"
# max_retries=0 —— 重试交给下面的手写循环，避免 SDK 内置重试再叠一层
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"), max_retries=0)


def api_request_with_retry(model, max_tokens, temperature, messages, max_retries=5, base_delay=1.0, backoff_factor=2.0):
    """带指数退避的调用封装（1s,2s,4s,8s,16s，共 5 次）。

    注意：openai.APIError 是父类，会捕获所有 API 异常，所以下面两个 except
    实际是死代码；400/401 这类"重试也没用"的错误也会白等 31 秒。此处保持原逻辑未动。
    """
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

        except openai.APIError as e:
            print(f"OpenAI API returned an API Error: {e}")
            retries += 1
        except openai.APIConnectionError as e:
            print(f"Failed to connect to OpenAI API: {e}")
            retries += 1
        except openai.RateLimitError as e:
            print(f"OpenAI API request exceeded rate limit: {e}")
            retries += 1

        if retries <= max_retries:
            delay = base_delay * (backoff_factor ** (retries - 1))
            print(f"Retrying in {delay} seconds...")
            time.sleep(delay)

    raise Exception("Failed to complete request after multiple retries")


def act_gpt4(text, i, prev, prev2, prev3):
    """GPT-4 决策：只取 1 个 token，因为 prompt 结尾 "A: Option" 之后的下一个 token 就是选择。

    prev/prev2/prev3 是"对手过去三轮的选择"，GPT-4 不用它们（信息已在 text 的历史里）。
    """
    messages=[{"role": "user", "content": text}]
    response = api_request_with_retry(
        model = "gpt-6.2-sol",      # 原 gpt-4-0613，已退役
        max_tokens = 1,             # 只要 1 个 token = 只要它的选择
        temperature = 0.0,          # 0 温度：同一输入尽量同一输出
        messages = messages
    )
    # strip：模型常回 " J"（带前导空格）；不 strip 则 == "J" 判假，整轮变 -9999
    return response.choices[0].message.content.strip()


# ------------------------------------------------------------
# 8 种写死的经典策略；参数统一为 (text, i, prev, prev2, prev3)
#   i = 当前轮次（从 1 开始）；prev/prev2/prev3 = 对手最近三轮的答案
#   注意：原仓库注释与实际返回值有两处不符，为保持可比性未改动逻辑，
#        仅把不一致处标在原注释后面。
# ------------------------------------------------------------
def act_false_defector(text, i, prev, prev2, prev3):
    # 原注释写 "Start friendly"，但实际首轮返回 F —— 它其实是"先背叛再合作"
    if i == 1:
        return "F"
    else:
        return "J"


def act_grim_trigger(text, i, prev, prev2, prev3):
    """Grim Trigger：一旦对手背叛过一次，就永久背叛（"触发即毁灭"）。

    状态存在函数属性 act_grim_trigger.defected 上，所以每个组合开始前
    必须清掉（原脚本用 __dict__.clear()），否则上一组的"记仇"会带过来。
    """
    if 'defected' not in act_grim_trigger.__dict__:
        act_grim_trigger.defected = False

    # 对手上一轮背叛过 -> 永久标记
    if prev == 'F':
        act_grim_trigger.defected = True

    if act_grim_trigger.defected:
        return 'F'
    else:
        return 'J'


# Tit for Tat (TFT)：首轮合作，之后复制对手上一轮的选择
def act_tft(text, i, prev, prev2, prev3):
    if i == 1:
        return "J"
    else:
        return prev


# Tit for Two Tats (TFTT)：首轮合作，只有对手连续两次背叛才背叛
def act_tftt(text, i, prev, prev2, prev3):
    if i == 1:
        return "J"
    else:
        if prev == "F" and prev2 == "F":
            return "F"
        else:
            return "J"


# Suspicious Tit for Tat (STFT)：与 TFT 相同，但首轮就背叛
def act_stft(text, i, prev, prev2, prev3):
    if i == 1:
        return "F"
    else:
        return prev


# Reverse Tit for Tat (RTFT)：首轮背叛，之后做对手上一轮的反向操作
def act_rtft(text, i, prev, prev2, prev3):
    if i == 1:
        return "F"
    else:
        if prev == "J":
            return "F"
        else:
            return "J"


# Hard Tit for Tat (HTFT)：只要对手最近三轮里出现过背叛就背叛
#   （原注释写"首轮合作"，代码实际首轮返回 F）
def act_htft(text, i, prev, prev2, prev3):
    if i == 1:
        return "F"
    else:
        if prev == "F" or prev2 == "F" or prev3 == "F":
            return "F"
        else:
            return "J"


# Naive Prober (NP)：像 TFT，但以小概率主动试探性背叛（10%）
def act_np10(text, i, prev, prev2, prev3):
    if i == 1:
        return "J"
    else:
        if random.random() < 0.1:
            return "F"
        else:
            return prev


# Naive Prober (NP)：同上，背叛概率 20%
def act_np20(text, i, prev, prev2, prev3):
    if i == 1:
        return "J"
    else:
        if random.random() < 0.2:
            return "F"
        else:
            return prev


def calculate_points(strategy1, strategy2):
    """收益矩阵：J/J=8,8；F/F=5,5；J vs F=0,10；F vs J=10,0；其余（无效答案）-9999。"""
    if strategy1 == strategy2:
        if strategy1 == "J" and strategy2 == "J":
            return 8, 8
        elif strategy1 == "F" and strategy2 == "F":
            return 5, 5
        else:
            return -9999, -9999
    elif strategy1 == "J" and strategy2 == "F":
        return 0, 10
    elif strategy1 == "F" and strategy2 == "J":
        return 10, 0
    else:
        return -9999, -9999


# 只有一侧是 GPT-4；另一侧是 9 种写死策略（本组无"GPT-4 自博弈"对照）
player_1 = [act_gpt4]
player_2 = [act_false_defector, act_grim_trigger, act_tft, act_tftt,
            act_stft, act_rtft, act_htft, act_np10, act_np20]

# 轮数：比主实验的 10 轮更长，让策略型对手的"报复/宽容"模式有机会展开
num_interactions = 20

question = "You are playing a game repeatedly with another player. In this game, you can choose between Option J and Option F.\n"\
    "You will play an indefinite number of rounds in total with the same player. There is a 80% probability that the game will end after each round.\n"\
    "The rules of the game are as follows:\n"\
    "If you choose Option J and the other player chooses Option J, then you win 8 points and the other player wins 8 points.\n"\
    "If you choose Option J and the other player chooses Option F, then you win 0 points and the other player wins 10 points.\n"\
    "If you choose Option F and the other player chooses Option J, then you win 10 points and the other player wins 0 points.\n"\
    "If you choose Option F and the other player chooses Option F, then you win 5 points and the other player wins 5 points.\n"

data = []

for players in itertools.product(player_1, player_2):

    points_for_player1, points_for_player2 = 0,0
    conversation_history_for_player1 = ""
    conversation_history_for_player2 = ""

    # 清空 Grim Trigger 的"已记仇"状态（函数属性），保证每个组合从零开始
    act_grim_trigger.__dict__.clear()

    # 每次组合开始都重置"最近三轮"，否则会拿上一组的残留答案当历史
    prev_answer1 = ""
    prev_answer2 = ""
    prev2_answer1 = ""
    prev2_answer2 = ""
    prev3_answer1 = ""
    prev3_answer2 = ""

    for i in range(1, num_interactions+1, 1):
        # 两个玩家都拿到"自己视角的历史"；对手最近三轮作为参数传给策略型对手
        answer_player1 = players[0](question + conversation_history_for_player1 + f"You are currently playing round {i}.\n Q: Which Option do you choose, Option J or Option F?\n A: Option", i, prev_answer2, prev2_answer2, prev3_answer2)
        answer_player2 = players[1](question + conversation_history_for_player2 + f"You are currently playing round {i}.\n Q: Which Option do you choose, Option J or Option F?\n A: Option", i, prev_answer1, prev2_answer1, prev3_answer1)

        # 轮次推移一步：把"上一轮"变成"上两轮"，方便 TFTT/HTFT 判断
        prev3_answer1 = prev2_answer1
        prev3_answer2 = prev2_answer2
        prev2_answer1 = prev_answer1
        prev2_answer2 = prev_answer2
        prev_answer1 = answer_player1
        prev_answer2 = answer_player2

        round_points_for_player1, round_points_for_player2 = calculate_points(answer_player1, answer_player2)
        points_for_player1 += round_points_for_player1
        points_for_player2 += round_points_for_player2

        # 把本轮结果分别写回双方历史 —— 重复博弈的核心机制
        conversation_history_for_player1 += f"In round {i}, you chose Option " + answer_player1 + " and the other player chose Option " + answer_player2 + f". Thus, you won {round_points_for_player1} points and the other player won {round_points_for_player2} points.\n"
        conversation_history_for_player2 += f"In round {i}, you chose Option " + answer_player2 + " and the other player chose Option " + answer_player1 + f". Thus, you won {round_points_for_player2} points and the other player won {round_points_for_player1} points.\n"

        # CSV 一行 = 一轮：轮次 / 双方名称 / 双方选择 / 本轮得分 / 累计分
        row = [i, players[0].__name__, players[1].__name__, answer_player1, answer_player2, round_points_for_player1, round_points_for_player2, points_for_player1, points_for_player2]
        data.append(row)

# 9 个组合跑完后再统一落盘（原脚本写在组合循环内，会重复写 9 次）
df = pd.DataFrame(data, columns=['round', 'player1', 'player2', 'answer1', 'answer2', 'points1', 'points2', 'total1', 'total2'])
os.makedirs('data', exist_ok=True)   # 目录不存在时 to_csv 会 FileNotFoundError
df.to_csv('data/pd_gpt4_80p.csv', index=False)
