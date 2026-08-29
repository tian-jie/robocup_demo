# NvN 2D 战术

技能（走路、踢球）不在这里学。这里只做 **球队战术**：谁控球、传还是射、其他人去哪站。3v3 / 5v5 / 7v7 / 11v11 **同一套代码**，只改人数和场地尺寸；可以分别训练或分别调规则，不必复制一份环境。

## 分权

| 角色 | 脚 | 战术 |
|------|----|------|
| Lead（场上离球最近的非门将） | 脚本追球并出脚（对应真机 `rl_play`） | 只决定射门或传给谁 |
| 非 Lead | 走向规则给出的目标点 | 阵型跑位 |
| 门将（每队最后一个号码） | 走向目标点 | 站在球与本方球门之间 |

传球也走同一套追球出脚，不用传统绕球 kick。

## 人数怎么扩

`config.yaml` 里 `env.players_per_team`：`3`、`5`、`7`、`11`。每队最后一名是门将，其余是场上队员。阵型按场上人数自动分成 1～3 条线（同一函数 `line_counts`），没有 `if 3v3` / `if 5v5` 分支环境。

11 人制请同时改 `field_length` / `field_width` / `goal_width` 等，代码不用改。

## 缺人 / 与 brain 对接（已定）

真机上 **brain 知道谁没上场**。战术层不要自己猜人数，也不要把编制收成 `n=2` 再按 `0,1` 重排。接口应是 **在场名单**（`player_id` + 位姿 + 是否门将 / `isAlive`），编制人数可从名单推出。Lead、传球对象、阵型只在 `isAlive` 的人里算；缺席槽位不进状态，避免朝过期坐标传球。

**不要**把 1v1、1v2、2v3、2v5… 做成一长串独立训练任务。同一套 `TacticsEnv` 加 **alive 掩码**（双方各自随机缺人）就能覆盖一种赛制下的满员和不满员。非对称比分（2v3）只是掩码不同，不是新环境。

适配范围：

- **先做**：3v3、5v5 的满员 + 不满员（含 1～N 人在场、双方人数可以不等）。
- **同一套掩码若几乎零成本**：7v7、11v11 一起带上（场地尺寸仍按赛制配）。
- **不要优先做**：跨赛制混打（例如 3 人队打 5 人队、11 人场地），那不是「有队员没上场」。

当前代码：`env.alive` 掩码已加上，**reset 仍全员 True（满员）**。Lead / 传球 / 阵型只看 `alive`。以后微调 1v3、2v3 时改掩码即可，不要重排球衣号，也不要在满员阶段随机缺人。

```bash
cd rl_play/code
python tactics/play_2d.py                 # 默认 3v3
python tactics/play_2d.py --players 5
python tactics/play_2d.py --players 11
python tactics/test_env.py
```

画面：蓝 B1…Bn、红 R1…Rn，最大号是门将，黄圈是 Lead。

## 当前实现

规则战术（`tactics/rules.py`）：有空当且未过于压上则传球，否则射门；非 Lead 去阵型点。这是底线，也是以后模仿学习的教师。

以后若加学习：仍用这个 `TacticsEnv`，Lead 只学离散传/射，其他人学目标点；3 和 5 仍然是同一个 Env 类，用不同 `players_per_team` 训不同权重。

已删除旧的 `tactics_3v3` 连续动作 PPO 自对弈（进球主要由脚本贡献，战术头学不稳）。

## 文件

| 路径 | 作用 |
|------|------|
| `rl_play/code/tactics/env.py` | NvN 2D 物理 |
| `rl_play/code/tactics/rules.py` | 规则战术 |
| `rl_play/code/tactics/play_2d.py` | 可视化 |
| `rl_play/code/tactics/config.yaml` | 人数、场地 |
