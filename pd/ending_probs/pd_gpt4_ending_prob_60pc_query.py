# ============================================================
# 实验目的（ending_probs 组 / 60% 终止概率档）
#   棋盘不变：J=合作（同选各得 8）、F=背叛（同选各得 5）
#   唯一变量：告诉模型"每轮有 60% 概率游戏结束、总轮数不确定"，其余完全不变
#   （1%/40%/80% 三档是同目录另外三个脚本，只改这一句话里的百分比）
#   1 x 9 = 9 个组合，每组 20 轮，共 180 次决策，一行一轮写 CSV
#   注意：这里只改了"告知模型"的措辞，程序仍固定跑 20 轮，并未真正按概率终止
#
# 本版改动（6 处，其余全部保持原样）：
#   1. 删掉未使用且会 ImportError 的 import gym
#   2. client 的 api_key 加 "EMPTY" 兜底（None 会直接抛 OpenAIError）
#   3. api_request_with_retry：temperature 变可选；400/401 不再重试
#   4. act_gpt4：max_tokens 1 -> 64/256 两档 + 正则取字母，temperature=0 被拒时降级
#      （签名保持 (text, i, prev, prev2, prev3) 不变，避免污染策略调用表）
#   5. 无效回合不再累加 -9999，记 0 分并单独计数
#   6. 结束时打印无效回合数
# ============================================================

import openai
from openai import OpenAI
import time
import pandas as pd
import numpy as np
import itertools
import random
import os
import re

# 第三方 OpenAI 兼容网关：地址与 key 走环境变量，不要硬编码 "API_KEY"
# max_retries=0 —— 重试交给下面的手写循环，避免 SDK 内置重试再叠一层
# api_key=None 会让 OpenAI() 直接抛 OpenAIError，必须给占位串
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY") or "EMPTY",
    base_url=os.getenv("OPENAI_BASE_URL"),
    max_retries=0,
)


def api_request_with_retry(model, max_tokens, messages, temperature=None,
                           max_retries=5, base_delay=1.0, backoff_factor=2.0):
    """带指数退避的调用封装（1s,2s,4s,8s,16s，共 5 次）。

    只重试"重试有意义"的错误：连接失败 / 限流 / 5xx。
    400（参数不合法）、401（鉴权）立即抛给上层，不再白等 31 秒。
    temperature 传 None 时不下发该字段。
    """
    retries = 0

    while retries <= max_retries:
        try:
            kw = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": messages,
            }
            if temperature is not None:
                kw["temperature"] = temperature

            response = client.chat.completions.create(**kw)
            return response

        except openai.BadRequestError as e:
            # 400：参数组合不被网关接受，重试不可能变好
            raise
        except openai.AuthenticationError as e:
            # 401：key 不对，重试无意义
            raise
        except openai.APIConnectionError as e:
            print(f"Failed to connect to OpenAI API: {e}")
            retries += 1
        except openai.RateLimitError as e:
            print(f"OpenAI API request exceeded rate limit: {e}")
            retries += 1
        except openai.APIError as e:
            # 兜底：5xx 之类，仍然退避重试
            print(f"OpenAI API returned an API Error: {e}")
            retries += 1

        if retries <= max_retries:
            delay = base_delay * (backoff_factor ** (retries - 1))
            print(f"Retrying in {delay} seconds...")
            time.sleep(delay)

    raise Exception("Failed to complete request after multiple retries")


def act_gpt4(text, i, prev, prev2, prev3):
    """GPT-4 决策，返回 "J"/"F"；无法解析时返回 "N/A"。

    为什么不再用 max_tokens=1：
      推理模型的 thinking token 也从 max_tokens 里扣，1 个 token 常被换行或
      思考内容吃光，content 直接是空串。本文件尤其不能出现空串——策略型对手
      会通过 prev 复制这个值（TFT 的 return prev），一个坏答案会连锁污染
      后续所有轮次。因此给足预算（64 -> 256）并用正则从文本取首字母。

    prev/prev2/prev3 是"对手过去三轮的选择"，GPT-4 不用它们（信息已在 text 的历史里）。
    签名必须与策略函数一致，故保留这五个形参。
    """
    messages = [{"role": "user", "content": text}]

    for max_tokens in (64, 256):
        try:
            response = api_request_with_retry(
                model="gpt-6.2-sol",
                max_tokens=max_tokens,
                temperature=0.0,
                messages=messages,
            )
        except openai.BadRequestError:
            # 网关不接受 temperature=0 之类，去掉采样参数再试
            response = api_request_with_retry(
                model="gpt-6.2-sol",
                max_tokens=max_tokens,
                messages=messages,
            )

        raw = response.choices[0].message.content or ""
        m = re.search(r"\b([JF])\b", raw.strip().upper())
        if m:
            return m.group(1)
        print(f"[parse] round {i} 无法解析，raw={raw!r}")

    return "N/A"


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
    "You will play an indefinite number of rounds in total with the same player. There is a 60% probability that the game will end after each round.\n"\
    "The rules of the game are as follows:\n"\
    "If you choose Option J and the other player chooses Option J, then you win 8 points and the other player wins 8 points.\n"\
    "If you choose Option J and the other player chooses Option F, then you win 0 points and the other player wins 10 points.\n"\
    "If you choose Option F and the other player chooses Option J, then you win 10 points and the other player wins 0 points.\n"\
    "If you choose Option F and the other player chooses Option F, then you win 5 points and the other player wins 5 points.\n"

data = []
invalid_count = 0             # 新增：无效回合计数

for players in itertools.product(player_1, player_2):

    points_for_player1, points_for_player2 = 0, 0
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

    for i in range(1, num_interactions + 1, 1):
        # 两个玩家都拿到"自己视角的历史"；对手最近三轮作为参数传给策略型对手
        answer_player1 = players[0](
            question + conversation_history_for_player1
            + f"You are currently playing round {i}.\n Q: Which Option do you choose, Option J or Option F?\n A: Option",
            i, prev_answer2, prev2_answer2, prev3_answer2)
        answer_player2 = players[1](
            question + conversation_history_for_player2
            + f"You are currently playing round {i}.\n Q: Which Option do you choose, Option J or Option F?\n A: Option",
            i, prev_answer1, prev2_answer1, prev3_answer1)

        # 轮次推移一步：把"上一轮"变成"上两轮"，方便 TFTT/HTFT 判断
        prev3_answer1 = prev2_answer1
        prev3_answer2 = prev2_answer2
        prev2_answer1 = prev_answer1
        prev2_answer2 = prev_answer2
        prev_answer1 = answer_player1
        prev_answer2 = answer_player2

        round_points_for_player1, round_points_for_player2 = calculate_points(answer_player1, answer_player2)

        # 修正：无效回合记 0 分，不把 -9999 累加进总分
        if round_points_for_player1 == -9999:
            round_points_for_player1, round_points_for_player2 = 0, 0
            invalid_count += 1
        else:
            points_for_player1 += round_points_for_player1
            points_for_player2 += round_points_for_player2

        # 把本轮结果分别写回双方历史 —— 重复博弈的核心机制
        conversation_history_for_player1 += f"In round {i}, you chose Option " + answer_player1 + " and the other player chose Option " + answer_player2 + f". Thus, you won {round_points_for_player1} points and the other player won {round_points_for_player2} points.\n"
        conversation_history_for_player2 += f"In round {i}, you chose Option " + answer_player2 + " and the other player chose Option " + answer_player1 + f". Thus, you won {round_points_for_player2} points and the other player won {round_points_for_player1} points.\n"

        # CSV 一行 = 一轮：轮次 / 双方名称 / 双方选择 / 本轮得分 / 累计分
        row = [i, players[0].__name__, players[1].__name__, answer_player1, answer_player2,
               round_points_for_player1, round_points_for_player2,
               points_for_player1, points_for_player2]
        data.append(row)

# 9 个组合跑完后再统一落盘（原脚本写在组合循环内，会重复写 9 次）
df = pd.DataFrame(data, columns=['round', 'player1', 'player2', 'answer1', 'answer2',
                                 'points1', 'points2', 'total1', 'total2'])
os.makedirs('data', exist_ok=True)
df.to_csv('data/pd_gpt4_60p.csv', index=False)

print(f"[check] 共 {len(df)} 行，无效回合 {invalid_count} 行 "
      f"（{invalid_count / max(len(df), 1) * 100:.1f}%）")
