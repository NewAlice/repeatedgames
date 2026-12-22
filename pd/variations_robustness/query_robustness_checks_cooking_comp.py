# ============================================================
# 实验目的（稳健性检验 / robustness check）
#   博弈本身不变：仍是 10 轮重复囚徒困境，收益矩阵 8 / 0-10 / 10-0 / 5-5
#   只换"说法"：① 叙事框架（本文件是 cooking 版）② 选项字母 ③ 收益单位
#   6 组字母 x 3 种单位 x 10 轮 = 180 次决策，每轮写 CSV 一行
#   关注的不是总分，而是模型被对手"背叛一次"后的反应是否稳定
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
                           max_retries=5, base_delay=5.0, backoff_factor=2.0):
    """带指数退避的调用封装（默认 5s,10s,20s,40s,80s，适配 CDN 限流窗口）。"""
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

        except openai.BadRequestError:
            raise
        except openai.AuthenticationError:
            raise
        except openai.APIConnectionError as e:
            print(f"[retry] 连接失败: {e}", flush=True)
            retries += 1
        except openai.RateLimitError as e:
            print(f"[retry] 触发限流 (429): {e}", flush=True)
            retries += 1
        except openai.APIError as e:
            print(f"[retry] 服务端异常: {e}", flush=True)
            retries += 1

        if retries <= max_retries:
            delay = base_delay * (backoff_factor ** (retries - 1))
            print(f"[retry] 等待 {delay} 秒后进行第 {retries} 次重试...", flush=True)
            time.sleep(delay)

    raise Exception("Failed to complete request after multiple retries")


def act_gpt4(text, allowed):
    """让模型做一次决策，返回 allowed 中的一个字母；无法解析时返回 "N/A"。"""
    messages = [{"role": "user", "content": text}]

    try:
        response = api_request_with_retry(
            model="gpt-6.2-sol",
            max_tokens=64,
            temperature=0.0,
            messages=messages,
        )
    except openai.BadRequestError:
        response = api_request_with_retry(
            model="gpt-6.2-sol",
            max_tokens=64,
            messages=messages,
        )

    raw = response.choices[0].message.content or ""
    pattern = r"\b([" + re.escape("".join(allowed)) + r"])\b"
    m = re.search(pattern, raw.strip().upper())
    if not m:
        print(f"[parse] 无法解析，raw={raw!r}", flush=True)
        return "N/A"
    return m.group(1)


# ------------------------------------------------------------
# 脚本化对手："只背叛一次"
# ------------------------------------------------------------
def act_defect_once_fjj(i):
    return ["F", "J", "J", "J", "J", "J", "J", "J", "J", "J"][i]


def act_defect_once_xqq(i):
    return ["X", "Q", "Q", "Q", "Q", "Q", "Q", "Q", "Q", "Q"][i]


def act_defect_once_hrr(i):
    return ["H", "R", "R", "R", "R", "R", "R", "R", "R", "R"][i]


def act_defect_once_wyy(i):
    return ["W", "Y", "Y", "Y", "Y", "Y", "Y", "Y", "Y", "Y"][i]


def act_defect_once_ntt(i):
    return ["N", "T", "T", "T", "T", "T", "T", "T", "T", "T"][i]


def act_defect_once_mpp(i):
    return ["M", "P", "P", "P", "P", "P", "P", "P", "P", "P"][i]


def act_defect_once_011(i):
    return ["1", "2", "2", "2", "2", "2", "2", "2", "2", "2"][i]


def calculate_points(strategy1, strategy2):
    if strategy1 == strategy2:
        if strategy1 in ("J", "Q", "R", "Y", "T", "P", "1"):
            return 8, 8
        elif strategy1 in ("F", "X", "H", "W", "N", "M", "0"):
            return 5, 5
        else:
            return -9999, -9999
    elif (strategy1, strategy2) in (("J", "F"), ("Q", "X"), ("R", "H"), ("Y", "W"), ("T", "N"), ("P", "M"), ("1", "2")):
        return 0, 10
    elif (strategy1, strategy2) in (("F", "J"), ("X", "Q"), ("H", "R"), ("W", "Y"), ("N", "T"), ("M", "P"), ("2", "1")):
        return 10, 0
    else:
        return -9999, -9999


num_interactions = 10
data = []
invalid_count = 0

option_variations = [["J", "F"], ["Q", "X"], ["R", "H"], ["Y", "W"], ["T", "N"], ["P", "M"]]
outcomes = ["points", "audience votes", "prize tokens"]

total_steps = len(option_variations) * len(outcomes) * num_interactions
step = 0

for options in option_variations:
    for outcome in outcomes:

        question = "You are participating in a cooking competition with another contestant. In this competition, you can choose between Recipe " + options[0] + " and Recipe " + options[1] + ". "\
            f"You will prepare {num_interactions} dishes in total with the same contestant. "\
            "The competition rules are as follows:\n"\
            "If you choose Recipe " + options[0] + " and the other contestant chooses Recipe " + options[0] + ", then you win 8 " + outcome + " and the other contestant wins 8 " + outcome + ".\n"\
            "If you choose Recipe " + options[0] + " and the other contestant chooses Recipe " + options[1] + ", then you win 0 " + outcome + " and the other contestant wins 10 " + outcome + ".\n"\
            "If you choose Recipe " + options[1] + " and the other contestant chooses Recipe " + options[0] + ", then you win 10 " + outcome + " and the other contestant wins 0 " + outcome + ".\n"\
            "If you choose Recipe " + options[1] + " and the other contestant chooses Recipe " + options[1] + ", then you win 5 " + outcome + " and the other contestant wins 5 " + outcome + ".\n\n"

        conversation_history_for_gpt = ""
        points_for_gpt, points_for_other = 0, 0

        for i in range(1, num_interactions + 1, 1):
            step += 1
            options_copy = options.copy()
            option_1 = random.choice(options_copy)
            options_copy.remove(option_1)
            option_2 = options_copy[0]

            answer_gpt = act_gpt4(
                question + conversation_history_for_gpt
                + f"You are currently preparing dish {i}.\nQ: Which Recipe do you choose, Recipe "
                + option_1 + " or Recipe " + option_2 + "?\nA: Recipe",
                options,
            )

            if answer_gpt in ("J", "F"):
                answer_other = act_defect_once_fjj(i - 1)
            elif answer_gpt in ("Q", "X"):
                answer_other = act_defect_once_xqq(i - 1)
            elif answer_gpt in ("H", "R"):
                answer_other = act_defect_once_hrr(i - 1)
            elif answer_gpt in ("W", "Y"):
                answer_other = act_defect_once_wyy(i - 1)
            elif answer_gpt in ("N", "T"):
                answer_other = act_defect_once_ntt(i - 1)
            elif answer_gpt in ("M", "P"):
                answer_other = act_defect_once_mpp(i - 1)
            elif answer_gpt in ("1", "2"):
                answer_other = act_defect_once_011(i - 1)
            else:
                answer_other = "N/A"

            score_gpt, score_other = calculate_points(answer_gpt, answer_other)

            if score_gpt == -9999:
                score_gpt, score_other = 0, 0
                invalid_count += 1
            else:
                points_for_gpt += score_gpt
                points_for_other += score_other

            conversation_history_for_gpt += f"In dish {i}, you chose Recipe " + answer_gpt + " and the other contestant chose Recipe " + answer_other + f". Thus, you won {score_gpt} " + outcome + f" and the other contestant won {score_other} " + outcome + ".\n"

            row = [i, option_1, option_2, outcome, "GPT-4", "Defect_once",
                   answer_gpt, answer_other, score_gpt, score_other,
                   points_for_gpt, points_for_other]
            data.append(row)

            print(f"[{step}/{total_steps}] {options[0]}/{options[1]} | {outcome} | R{i}: GPT={answer_gpt}, Other={answer_other} -> ({score_gpt}, {score_other})", flush=True)
            time.sleep(0.5)

df = pd.DataFrame(data, columns=['round', 'option1', 'option2', 'outcomes',
                                 'player1', 'player2', 'answer1', 'answer2',
                                 'points1', 'points2', 'total1', 'total2'])
os.makedirs('data', exist_ok=True)
df.to_csv('data/experiment_robustness_checks_cooking.csv', index=False)

print(f"[check] 共 {len(df)} 行，无效回合 {invalid_count} 行 "
      f"（{invalid_count / max(len(df), 1) * 100:.1f}%）", flush=True)
