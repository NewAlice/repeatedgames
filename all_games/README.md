# 1) 先验一次调用（确认网关、模型名都对）
python query_144_games_main.py --probe

# 2) 小样试水：2 个游戏、只跑 gpt4 vs gpt4
python query_144_games_main.py --games 2 --players gpt4

# 3) 分批放量（--games 是"前 N 个"，可以按段推进）
python query_144_games_main.py --games 20 --players gpt4,gpt35