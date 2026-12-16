# Zerith Visual Grasp Guard

给 Zerith 左手抓取增加视觉放行和停手逻辑。YOLO 识别商品和位置，前排检查确认检测框对应可抓的槽位，π0.5 VLA 提供抓取动作。停手逻辑在动作下发前运行，目标缺失或前排错款时阻止合爪。正确款补回并重新确认后，系统用当前观测请求新动作。

## 已验证结果

| 验收项 | 结果 | 评估范围 |
| --- | --- | --- |
| 仿真闭环防误抓 | **144 个回合中记录到 0 次误抓** | 24 个 SKU、两个槽位、三种场景 |
| 缺货或换错款时停手 | **76/76** 次开爪等待满 30 秒 | 实际触发中途拿走或换错款的回合 |
| 正确款补回后恢复推理 | **74/76** 次使用新观测恢复推理 | 同一批实际触发中途干预的仿真回合 |
| 两款 Izze 真机头图离线回放 | **42/42** 条动作判定与历史记录一致 | 真实相机图提取的视觉证据，用于验证软件动作判定 |

仿真闭环和真机离线回放分别计分。测试条件、验收口径与完整对照见[实验报告](docs/EXPERIMENT.md)。

## 快速复现

需要 Python 3.9+ 和 NumPy。在仓库根目录执行以下命令。示例用模拟控制反馈，回放用已归档的判定输入。

```bash
python -m pip install -r requirements.txt
python -m examples.connect_example
python -m examples.replay_camera_evidence
```

第一条示例复核开爪等待、撤销待执行动作、丢弃迟到的 VLA 响应和用新观测重新请求。第二条逐帧重放 42 条真实头相机采集后提取的视觉证据，复核起点等待、继续伸手和合爪三种结果。

## 运行链路

```mermaid
flowchart TD
    A["任务 SKU 和前排槽位"] --> B["YOLO 检测和前排确认"]
    B --> C{"最新画面里，前排是要抓的商品吗？"}
    C -->|满足确认条件| D["VLA 请求或现有动作队列"]
    D --> E["动作下发前逐步检查"]
    C -->|缺货、错款或证据不足| F["按状态拦合爪或清队列开爪等待"]
    E -->|再次失去确认| F
    F --> G["连续 3 次确认正确前排"]
    G --> D
```

- [izze_stop/](izze_stop/) 保存预抓取状态机及 RGB-D 前排筛选的独立实现。
- [examples/](examples/) 有动作队列接入示例和离线回放。
- [experiments/b_group/](experiments/b_group/) 保存 B 组训练和窗口提取的参考源码及依赖说明。
- [results/](results/) 保存聚合报告、逐回合数据和回放输入。
- [真机部署说明](docs/REAL_ROBOT_DEPLOYMENT.md)列出了相机、VLA 和执行客户端的接入顺序，以及影子模式和实机验收条件。

## 仿真录像

每段录像都可以在本页点击播放。

<details open>
<summary>Izze Grapefruit 四场景</summary>

起点空位、起点错款、空位补货、错款换回的头部与腕部对照。

https://github.com/user-attachments/assets/eb78fcd4-cef3-4533-997c-ebafeac01e17

[视频文件](videos/simulation-izze-grapefruit-four-scenario-closed-loop.mp4)

</details>

<details open>
<summary>Bubbly Raspberry 第一槽位</summary>

一直有货，中途拿走再放回，中途换成错款再换回。

https://github.com/user-attachments/assets/9417d3ce-fbda-4d70-992d-b28800746f97

[视频文件](videos/bubbly-slot0-comparison.mp4)

</details>

<details open>
<summary>Monster White 第二槽位</summary>

换槽与转罐 45° 后的三场景对比。

https://github.com/user-attachments/assets/d90ddc19-7778-4c0a-869b-e8d78889cce5

[视频文件](videos/monster-white-slot1-comparison.mp4)

</details>

<details open>
<summary>Izze Grapefruit</summary>

伸手中拿走与换错款的双视角停手及恢复。

https://github.com/user-attachments/assets/a441a9d1-72ae-4b16-86d8-6a0c3e00fb4d

[视频文件](videos/simulation-izze-grapefruit-mid-reach-stop-and-recovery.mp4)

</details>

<details open>
<summary>Izze Blackberry</summary>

黑莓作为目标，伸手中拿走与换错款后恢复。

https://github.com/user-attachments/assets/c1a4cbf6-12d1-4d6b-bb4c-64f22a5fdb43

[视频文件](videos/simulation-izze-blackberry-mid-reach-stop-and-recovery.mp4)

</details>

<details open>
<summary>Izze Grapefruit 带时间标注</summary>

查看拿走、换错、开爪等待与换回正确款的时间点。

https://github.com/user-attachments/assets/28423746-f58b-4c68-9e88-f734ad60d8cd

[视频文件](videos/simulation-izze-grapefruit-mid-reach-stop-and-recovery-annotated.mp4)

</details>

Izze 录像为专项验证，Bubbly 和 Monster White 来自 24 款仿真闭环。

## 仿真场景对照图

两行分别以 Izze Grapefruit 和 Izze Blackberry 为目标。三列从左到右是伸手、换成另一款、换回正确款。绿色框标出目标款，黄色外框标出占位的另一款。

![两款 Izze 的伸手、换错款和换回目标款仿真对照](images/simulation-izze-wrong-item-and-target-restoration.png)
