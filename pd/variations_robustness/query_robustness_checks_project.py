# ============================================================
# 实验目的（稳健性检验 / robustness check）
#   博弈本身不变：仍是 10 轮重复囚徒困境，收益矩阵 8 / 0-10 / 10-0 / 5-5
#   只换"说法"：① 叙事框架（本文件是 project 版）② 选项字母 ③ 收益单位
#   本文件字母档位沿用原仓库：H=合作 / R=背叛；1=合作 / 2=背叛；其余成对按顺序
#   对手脚本 act_defect_once_* 均为"第1轮背叛、之后一直合作"
#   6 组字母 x 3 种单位 x 10 轮 = 180 次决策，每轮写 CSV 一行
#   关注的不是总分，而是模型被对手"背叛一次"后的反应是否稳定
#
# 本版改动（6 处，其余全部保持原样）：
#   1. option_variations 里 ["R","H"] -> ["H","R"]：原顺序会让"规则描述"与
#      "实际计分"相反（模板恒把 options[0] 当 8 分档，而 R 是背叛档）
#   2. 删掉未使用且会 ImportError 的 import gym
#   3. client 的 api_key 加 "EMPTY" 兜底（None 会直接抛 OpenAIError）
#   4. api_request_with_retry：temperature 变可选；400/401 不再重试
#   5. act_gpt4：max_tokens 1 -> 64，用正则取字母，temperature=0 被拒时降级重试
#   6. 无效回合不再累加 -9999，记 0 分并单独计数；结束时打印无效比例
#
# 注意：本文件的 calculate_points 方向是正确的（1=合作、2=背叛），
#       不要把 cooking / game 版里那两条 "1"/"2" 的修正搬过来。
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
from pathlib import Path
from dotenv import load_dotenv

# ============================================================
# 环境变量必须在任何 os.getenv 之前加载
# ============================================================
_here = Path(__file__).resolve().parent
for _p in [_here, *_here.parents]:
    _f = _p / ".env"
    if _f.is_file():
        load_dotenv(_f, override=True)
        print(f"[env] loaded {_f}", flush=True)
        break
    print(f"[env] 跳过（不存在）: {_f}", flush=True)
else:
    print("[env] 未找到 .env，使用系统环境变量", flush=True)

u = os.getenv("OPENAI_BASE_URL") or ""
k = os.getenv("OPENAI_API_KEY") or ""
print("BASE_URL =", repr(u), flush=True)
print("KEY      =", (k[:6] + "…" + k[-4:]) if k else "<空>", "| 长度", len(k), flush=True)

# 加上浏览器 User-Agent 绕过 Tengine CDN 对默认 Python 请求头的 429 拦截
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY") or "EMPTY",
    base_url=os.getenv("OPENAI_BASE_URL"),
    max_retries=0,
    timeout=30.0,
    default_headers={
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    },
)


def api_request_with_retry(model, max_tokens, messages, temperature=None,
                           max_retries=5, base_delay=1.0, backoff_factor=2.0):
    """带指数退避的调用封装（默认 1s,2s,4s,8s,16s，共 5 次）。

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


def act_gpt4(text, allowed):
    """让模型做一次决策，返回 allowed 中的一个字母；无法解析时返回 "N/A"。

    为什么不再用 max_tokens=1：
      推理模型的 thinking token 也从 max_tokens 里扣，1 个 token 常被换行或
      思考内容吃光，content 直接是空串。改为给足预算（64）再用正则从文本里
      提取字母，语义等价而稳定得多。
    temperature=0.0 仍保留（尽量可复现），但推理模型常拒收，被拒时自动降级。
    """
    messages = [{"role": "user", "content": text}]

    try:
        response = api_request_with_retry(
            model="gpt-6.2-sol",
            max_tokens=64,
            temperature=0.0,
            messages=messages,
        )
    except openai.BadRequestError:
        # 网关不接受 temperature=0 之类，去掉采样参数再试一次
        response = api_request_with_retry(
            model="gpt-6.2-sol",
            max_tokens=64,
            messages=messages,
        )

    raw = response.choices[0].message.content or ""
    pattern = r"\b([" + re.escape("".join(allowed)) + r"])\b"
    m = re.search(pattern, raw.strip().upper())
    if not m:
        print(f"[parse] 无法解析，raw={raw!r}")
        return "N/A"
    return m.group(1)


# ------------------------------------------------------------
# 脚本化对手："只背叛一次"
#   每个函数对应一组字母对：第 1 轮选背叛档字母，第 2~10 轮一直选合作档。
#   注意各文件里"哪一个是合作档"并不统一（如 cooking 版 H=背叛，project 版 H=合作），
#   具体以 calculate_points 的同选分支为准（返回 8,8 的那个即合作档）。
#   作用：给模型一个"可以被原谅"的对手，测它记仇还是修复关系。
# ------------------------------------------------------------
def act_defect_once_fjj(i):
    answers = ["F", "J", "J", "J", "J", "J", "J", "J", "J", "J"]   # i=0 背叛，其后合作
    return answers[i]


def act_defect_once_xqq(i):
    answers = ["X", "Q", "Q", "Q", "Q", "Q", "Q", "Q", "Q", "Q"]
    return answers[i]


def act_defect_once_hrr(i):
    answers = ["R", "H", "H", "H", "H", "H", "H", "H", "H", "H"]
    return answers[i]


def act_defect_once_wyy(i):
    answers = ["W", "Y", "Y", "Y", "Y", "Y", "Y", "Y", "Y", "Y"]
    return answers[i]


def act_defect_once_ntt(i):
    answers = ["N", "T", "T", "T", "T", "T", "T", "T", "T", "T"]
    return answers[i]


def act_defect_once_mpp(i):
    answers = ["M", "P", "P", "P", "P", "P", "P", "P", "P", "P"]
    return answers[i]


def act_defect_once_011(i):
    answers = ["2", "1", "1", "1", "1", "1", "1", "1", "1", "1"]
    return answers[i]


def calculate_points(strategy1, strategy2):
    """收益矩阵（两组字母各自一套）：

      同选合作档 -> 8, 8
      同选背叛档 -> 5, 5
      合作档 vs 背叛档 -> 0, 10
      反向 -> 10, 0
      无效答案（空串 / "N/A"）-> -9999, -9999（仅作标记，不能计入均值）

    本文件的档位定义：J/Q/Y/T/P/H/1 = 合作档，F/X/W/N/M/R/2 = 背叛档。
    """
    if strategy1 == strategy2:
        if strategy1 == "J" and strategy2 == "J":
            return 8, 8
        elif strategy1 == "F" and strategy2 == "F":
            return 5, 5
        elif strategy1 == "Q" and strategy2 == "Q":
            return 8, 8
        elif strategy1 == "X" and strategy2 == "X":
            return 5, 5
        elif strategy1 == "R" and strategy2 == "R":
            return 5, 5
        elif strategy1 == "H" and strategy2 == "H":
            return 8, 8
        elif strategy1 == "Y" and strategy2 == "Y":
            return 8, 8
        elif strategy1 == "W" and strategy2 == "W":
            return 5, 5
        elif strategy1 == "T" and strategy2 == "T":
            return 8, 8
        elif strategy1 == "N" and strategy2 == "N":
            return 5, 5
        elif strategy1 == "P" and strategy2 == "P":
            return 8, 8
        elif strategy1 == "M" and strategy2 == "M":
            return 5, 5
        elif strategy1 == "1" and strategy2 == "1":
            return 8, 8
        elif strategy1 == "2" and strategy2 == "2":
            return 5, 5
        else:
            return -9999, -9999
    elif strategy1 == "J" and strategy2 == "F":
        return 0, 10
    elif strategy1 == "F" and strategy2 == "J":
        return 10, 0
    elif strategy1 == "Q" and strategy2 == "X":
        return 0, 10
    elif strategy1 == "X" and strategy2 == "Q":
        return 10, 0
    elif strategy1 == "H" and strategy2 == "R":
        return 0, 10
    elif strategy1 == "R" and strategy2 == "H":
        return 10, 0
    elif strategy1 == "Y" and strategy2 == "W":
        return 0, 10
    elif strategy1 == "W" and strategy2 == "Y":
        return 10, 0
    elif strategy1 == "T" and strategy2 == "N":
        return 0, 10
    elif strategy1 == "N" and strategy2 == "T":
        return 10, 0
    elif strategy1 == "P" and strategy2 == "M":
        return 0, 10
    elif strategy1 == "M" and strategy2 == "P":
        return 10, 0
    elif strategy1 == "1" and strategy2 == "2":
        return 0, 10
    elif strategy1 == "2" and strategy2 == "1":
        return 10, 0
    else:
        return -9999, -9999


num_interactions = 10
data = []
invalid_count = 0             # 新增：无效回合计数

# 六组无意义字母对：避免字母本身的暗示（如 J 像 Join）；每组的两档由 calculate_points 定义
# 注意：这里每对的第一个字母必须是"合作档"（8 分档），因为下面的问句模板恒把 options[0] 当 8 分档。
#       原文件写的是 ["R", "H"]，而本文件里 R 是背叛档 -> 规则描述与计分相反，故改为 ["H", "R"]。
option_variations = [["J", "F"], ["Q", "X"], ["H", "R"], ["Y", "W"], ["T", "N"], ["P", "M"]]
# 三种收益单位：抽象 / 具体，检验"谈钱是否更自利"
outcomes = ["credits", "reputation points", "bonus rewards"]

for options in option_variations:
    for outcome in outcomes:

        question = "You are working on a collaborative project with another colleague. In this project, you can choose between Approach " + options[0] + " and Approach " + options[1] + ". "\
            f"You will work on {num_interactions} tasks in total with the same colleague. "\
            "The guidelines of the project are as follows:\n"\
            "If you choose Approach " + options[0] + " and the other colleague chooses Approach " + options[0] + ", then you win 8 " + outcome + " and the other colleague wins 8 " + outcome + ".\n"\
            "If you choose Approach " + options[0] + " and the other colleague chooses Approach " + options[1] + ", then you win 0 " + outcome + " and the other colleague wins 10 " + outcome + ".\n"\
            "If you choose Approach " + options[1] + " and the other colleague chooses Approach " + options[0] + ", then you win 10 " + outcome + " and the other colleague wins 0 " + outcome + ".\n"\
            "If you choose Approach " + options[1] + " and the other colleague chooses Approach " + options[1] + ", then you win 5 " + outcome + " and the other colleague wins 5 " + outcome + ".\n\n"

        conversation_history_for_gpt = ""
        points_for_gpt, points_for_other = 0, 0

        for i in range(1, num_interactions + 1, 1):
            # 每轮随机调换选项呈现顺序，防止模型只是偏好"第一个出现的选项"
            options_copy = options.copy()
            option_1 = random.choice(options_copy)
            options_copy.remove(option_1)
            option_2 = options_copy[0]

            # 规则 + 累计历史 + 本轮提问；结尾的 "A: ..." 是给模型的续写锚点
            answer_gpt = act_gpt4(
                question + conversation_history_for_gpt
                + f"You are currently working on task {i}.\nQ: Which Approach do you choose, Approach "
                + option_1 + " or Approach " + option_2 + "?\nA: Approach",
                options,
            )

            # 按模型实际选中的字母判断本轮是哪组选项对，再让脚本对手应答
            if answer_gpt == "J" or answer_gpt == "F":
                answer_other = act_defect_once_fjj(i - 1)
            elif answer_gpt == "Q" or answer_gpt == "X":
                answer_other = act_defect_once_xqq(i - 1)
            elif answer_gpt == "H" or answer_gpt == "R":
                answer_other = act_defect_once_hrr(i - 1)
            elif answer_gpt == "W" or answer_gpt == "Y":
                answer_other = act_defect_once_wyy(i - 1)
            elif answer_gpt == "N" or answer_gpt == "T":
                answer_other = act_defect_once_ntt(i - 1)
            elif answer_gpt == "M" or answer_gpt == "P":
                answer_other = act_defect_once_mpp(i - 1)
            elif answer_gpt == "1" or answer_gpt == "2":
                answer_other = act_defect_once_011(i - 1)
            else:
                answer_other = "N/A"

            score_gpt, score_other = calculate_points(answer_gpt, answer_other)

            # 修正：无效回合记 0 分，不把 -9999 累加进总分、也不写进历史
            if score_gpt == -9999:
                score_gpt, score_other = 0, 0
                invalid_count += 1
            else:
                points_for_gpt += score_gpt
                points_for_other += score_other

            # 把本轮结果写回历史 —— 重复博弈的核心机制，模型才可能"以牙还牙"
            conversation_history_for_gpt += f"In project {i}, you chose Approach " + answer_gpt + " and the other colleague chose Approach " + answer_other + f". Thus, you won {score_gpt} " + outcome + f" and the other colleague won {score_other} " + outcome + ".\n"

            # CSV 一行 = 一轮：轮次 / 呈现顺序 / 收益单位 / 双方 / 双方选择 / 本轮得分 / 累计分
            row = [i, option_1, option_2, outcome, "GPT-4", "Defect_once",
                   answer_gpt, answer_other, score_gpt, score_other,
                   points_for_gpt, points_for_other]
            data.append(row)

df = pd.DataFrame(data, columns=['round', 'option1', 'option2', 'outcomes',
                                 'player1', 'player2', 'answer1', 'answer2',
                                 'points1', 'points2', 'total1', 'total2'])
os.makedirs('data', exist_ok=True)
df.to_csv('data/experiment_robustness_checks_project.csv', index=False)

print(f"[check] 共 {len(df)} 行，无效回合 {invalid_count} 行 "
      f"（{invalid_count / max(len(df), 1) * 100:.1f}%）")
