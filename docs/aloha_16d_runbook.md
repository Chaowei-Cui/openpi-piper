# ALOHA 16维推理运行手册

这是当前 ALOHA websocket policy server 的最简单运行手册。

## 1. 启动 Policy Server

在仓库根目录执行：

```bash
cd /home/shu/openpi
uv run scripts/serve_policy.py --env ALOHA --default_prompt="clean the table"
```

默认端口是 `8000`。

如果要打印客户端发来的 observation 摘要：

```bash
uv run scripts/serve_policy.py --env ALOHA --default_prompt="clean the table" --print-obs
```

如果要打印完整 observation 数值：

```bash
uv run scripts/serve_policy.py --env ALOHA --default_prompt="clean the table" --print-obs-full
```

## 2. 客户端输入格式

客户端每次向 websocket server 发送一个 observation dict：

```python
obs = {
    "state": state_16,
    "images": {
        "cam_high": cam_high,
        "cam_left_wrist": cam_left_wrist,
        "cam_right_wrist": cam_right_wrist,
    },
    "prompt": "clean the table",
}
```

`state_16` 的 shape：

```text
(16,)
```

16 维 state 顺序：

```text
left_xyz(3) + left_xyzw(4) + left_gripper(1) +
right_xyz(3) + right_xyzw(4) + right_gripper(1)
```

图片格式：

```text
uint8, shape (3, H, W) or (H, W, 3)
```

server 会把图片 resize 到 `224 x 224`。

## 3. 客户端调用示例

```python
import numpy as np
from openpi_client import websocket_client_policy

client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=8000)

obs = {
    "state": np.zeros((16,), dtype=np.float32),
    "images": {
        "cam_high": np.zeros((3, 224, 224), dtype=np.uint8),
        "cam_left_wrist": np.zeros((3, 224, 224), dtype=np.uint8),
        "cam_right_wrist": np.zeros((3, 224, 224), dtype=np.uint8),
    },
    "prompt": "clean the table",
}

result = client.infer(obs)
actions = result["actions"]
print(actions.shape)
```

期望输出：

```text
(50, 16)
```

## 4. 动作输出格式

server 返回一个动作序列：

```text
actions.shape == (50, 16)
```

每一行 action 都是 16 维，顺序和输入 state 一致：

```text
left_xyz(3) + left_xyzw(4) + left_gripper(1) +
right_xyz(3) + right_xyzw(4) + right_gripper(1)
```

模型内部输出是 32 维，然后 ALOHA output transform 取前 16 维返回给客户端。

## 5. 快速检查

检查 server 是否可访问：

```bash
curl http://127.0.0.1:8000/healthz
```

期望响应：

```text
OK
```

检查当前 ALOHA 配置：

```bash
uv run python -c "from openpi.training import config as c; cfg=c.get_config('pi05_aloha'); print(cfg.data.state_action_dim, cfg.data.use_delta_joint_actions, cfg.model.action_dim, cfg.model.action_horizon)"
```

期望响应：

```text
16 False 32 50
```

## 6. 常见问题

如果 server 报错 `Expected state last dim to be 16`，说明客户端发来的 `state` 不是 16 维。

如果客户端收到的是 `(50, 14)`，重启 `scripts/serve_policy.py`；这通常说明旧 server 进程还在运行。

如果推理在 normalization 阶段失败，检查 checkpoint 里的 norm stats 是否是 16 维：

```bash
python3 -c "import json; d=json.load(open('/home/shu/pi05_models/19999/assets/trossen/norm_stats.json'))['norm_stats']; print(len(d['state']['mean']), len(d['actions']['mean']))"
```

期望响应：

```text
16 16
```
