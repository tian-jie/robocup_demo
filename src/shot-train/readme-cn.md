# 足球地面摩擦力

MuJoCo 回放里，机器人和足球使用两层独立地面，避免改球的摩擦时影响走路。

- `floor_robot`：机器人脚底接触，`condim="1"`，不要改这里的摩擦。
- `floor_ball`：只和球接触，用来调滚动摩擦。
- `<exclude body1="floor_robot" body2="ball"/>`：球不要再碰到机器人那层无摩擦地面。

## MuJoCo（`play_mujoco.py`）

改 `resources/T1.xml`。`friction` 三个数依次是 **滑动、扭转、滚动**。接触摩擦取两物体的逐元素最小值，所以球和球地面要一起改，只改一边往往无效。

```xml
<geom name="ground_ball" ... condim="6" friction="1.0 0.005 0.25" ... />
<geom name="ball_geom" ... condim="6" friction="1.0 0.005 0.25" ... />
```

滚动摩擦更大：把第三个数调高（例如 `0.4`）。更滑则调低。不要改 `floor_robot` / `ground` 的 `condim` 或 `friction`，否则走路会变。

## Isaac Gym（训练 / `play.py`）

训练里球的减速不是 PhysX 滚动摩擦，而是 `_push_robots` 沿速度反向施加的力。大小在 `envs/T1.yaml`：

```yaml
ball_friction:
  range: [0.3, 0.6]
```

数值越大球停得越快。这项只作用在球上，不会改脚底摩擦。
