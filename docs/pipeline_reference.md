> **详细参考文档：** 本文记录完整的数据构建背景和审计过程；命令行参数如有差异，以当前脚本 `--help` 和根目录 `README.md` 为准。

# DAS-Ego → HUG 数据构建项目：完整逻辑与数据流程说明

> 本文档用于解释整个项目“为什么做、每一步输入什么、处理什么、输出什么，以及这些数据之间是什么关系”。  
> 它既可以给项目成员阅读，也可以作为 Codex 后续清理、调试和继续开发的依据。

> **本文件是 DAS-Ego → HUG 数据构建流程的完整技术说明、状态记录和复现入口。**  
> HUG 仓库自身的基础模型说明仍以原始项目文档为准。  
> 当前状态（2026-07-16）：首个“右手抓取黑色鼠标”事件已经完成从 MCAP 到 HUG `.pkl` 的全流程，并完成 4 样本、3000 步过拟合训练、checkpoint 推理和 viser 交互式可视化。现有 4 个正式样本仍使用人工多边形 Mask，均通过 Dataset、几何、点云和人工可视化检查。SAM 3 已在同一个 `hug` Conda 环境中通过 Transformers 本地加载，`001030` 文本提示 `computer mouse` 的单帧分割置信度为 `0.9492`，轮廓人工检查良好；新增批量脚本后可在人工标注和 SAM 3 标注之间选择。当前状态为 `overfit_test=pass`、`ready_for_training=true`、`production_ready=false`。

---

# 1. 项目最终目标

本项目的目标是把一段 DAS-Ego 第一视角抓取视频，转换为 HUG 可训练的数据样本。

当前示例事件是：

```text
右手抓取黑色鼠标
```

完整样本需要同时包含两类信息：

## 1.1 模型输入

模型在推理时能看到的内容：

```text
无手 RGB 图像
与 RGB 对齐的深度图
目标物体 Mask
目标物体 condition point
相机内参 K
```

这里使用“无手帧”，是为了让模型根据场景和目标物体，预测未来应该如何抓取，而不是直接看到真实手部。

## 1.2 模型监督标签

训练时告诉模型正确答案的内容：

```text
MANO 手部姿态
手腕三维位置和方向
手部三维关键点
手部三维网格
手部形状参数
```

因此，这个项目的本质是：

```text
从后面的真实抓取帧估计抓取手
                    ↓
通过相机位姿把抓取手转换到前面的无手帧
                    ↓
把无手图像与对应的“虚拟正确抓取手”组成训练样本
```

---

# 2. 当前样本中的关键帧

当前事件目录：

```text
event_samples/event_000_mouse
```

## 2.1 无手帧

```text
000990
001010
001020
001030
```

这些帧中尚未出现手或手距离目标较远，将作为 HUG 的输入图像。

## 2.2 抓取候选帧

```text
主候选：001085
备用候选：001080
其他检查帧：001075、001090
```

`001085` 中手已经形成稳定抓取，因此用于估计抓取姿态。

`001080` 更早，鼠标移动风险更低，所以保留为备用。

---

# 3. 总体数据流

整个项目可以概括为：

```text
MCAP 原始录制
│
├── camera2 / camera3 原始鱼眼图像
├── 相机标定
├── 图像时间戳
└── 每帧全局位姿 pose.txt / MCAP Pose
        │
        ▼
原始 episode 导出
        │
        ▼
双目校正
        │
        ├── 校正 RGB
        ├── 校正相机内参 K
        ├── 双目基线
        └── 校正坐标关系
        │
        ▼
S2M2 深度估计
        │
        ├── camera2 RGB
        └── 对齐 camera2 的深度图
        │
        ▼
抓取事件提取
        │
        ├── 无手帧
        ├── 接近帧
        ├── 接触帧
        └── 稳定抓取帧
        │
        ▼
HaMeR 单目手部估计
        │
        ├── MANO 姿态
        ├── MANO 形状
        ├── 根相对网格
        └── 单目近似相机参数
        │
        ▼
RGB-D 米制对齐
        │
        ├── camera2 坐标系下手腕位姿
        ├── 米制关键点
        └── 米制手部网格
        │
        ▼
确认每帧相机全局位姿语义
        │
        ▼
抓取姿态传播
        │
        ├── 从抓取帧转换到无手帧
        └── 每个无手帧得到一个正确抓取标签
        │
        ▼
鼠标 Object Mask（人工多边形或 SAM 3）
        │
        ▼
condition point 与局部点云
        │
        ▼
统一裁剪、缩放和内参更新
        │
        ▼
生成 HUG pkl
        │
        ▼
GraspDataset 读取、重投影与点云一致性验收
        │
        ▼
1～4 样本过拟合测试
        │
        ▼
checkpoint 推理与 viser 可视化
        │
        ▼
扩大事件数量与批量生产
```

---

# 4. 第一步：读取 DAS-Ego 原始录制

## 4.1 MCAP 是什么

MCAP 是一种机器人和传感器数据容器格式。

它可以在同一个文件中保存：

```text
相机图像
时间戳
相机标定
设备位姿
传感器消息
其他机器人状态
```

当前完整原始文件：

```text
DAS-Ego_20260707153545_master_center_185d56_1f732c6c.mcap
```

位姿审计时还使用了：

```text
DAS-Ego_20260707153545_master_center_185d56_1f732c6c_ego_vio.mcap
```

其中：

```text
完整 .mcap       原始录制总数据包
_ego_vio.mcap    为位姿审计准备的派生子文件
```

`_ego_vio.mcap` 不是另一段独立录制，也不能替代完整原始 MCAP。完整 MCAP 可用时，原始导出和数据追溯仍以完整文件为准。

## 4.2 Topic 是什么

Topic 是 MCAP 中不同数据流的名称。

例如：

```text
camera2 图像 Topic
camera3 图像 Topic
camera2 标定 Topic
VIO 全局位姿 Topic
```

不同 Topic 具有不同的采样频率，但依靠时间戳进行同步。

## 4.3 时间戳是什么

时间戳表示某条数据实际采集的时刻。

例如：

```text
1783409746.362356186
```

只有图像和位姿的时间戳正确匹配，才能知道某张图像对应哪一个相机位置。

不能简单假设：

```text
图像第 1000 行 = 位姿第 1000 行
```

正式流程应当用时间戳做最近邻匹配，并检查时间差。

## 4.4 pose.txt 是什么

当前 `pose.txt` 格式：

```text
timestamp tx ty tz qx qy qz qw
```

字段含义：

| 字段 | 含义 |
|---|---|
| timestamp | 位姿采集时刻 |
| tx, ty, tz | 三维平移 |
| qx, qy, qz, qw | 四元数表示的三维旋转 |

官方 MCAP 审计已经确认：`pose.txt` 是 `/robot0/vio/eef_pose` 的直接数值导出，消息位于 `world` 框架；它不是可以直接当作校正 camera2 光学位姿使用的最终矩阵。必须继续组合官方 `R_BODY` 和 camera2 的 camera-to-base 外参，并通过静态点验证。当前样本已完成这一步，详见第 10 节。

## 4.5 本步骤输出

原始导出目录一般包含：

```text
raw_episodes/<episode>/
├── rgb/
├── calib/
├── poses/
├── frames.jsonl
└── metadata
```

其中：

### `frames.jsonl`

JSON Lines 文件，每一行对应一帧。

可能保存：

```text
frame 编号
图像时间戳
RGB 文件路径
位姿文件路径
相机编号
其他同步信息
```

它是后续所有数据之间的索引表。

---

# 5. 第二步：双目图像校正

## 5.1 为什么要校正

DAS-Ego 原始相机使用大视场鱼眼模型，图像存在明显畸变。

原始图像中的直线可能弯曲，普通针孔相机投影公式不能直接使用。

因此需要把原始鱼眼图像转换为更适合：

```text
双目匹配
深度估计
三维投影
神经网络输入
```

的校正图像。

## 5.2 Double Sphere 模型是什么

Double Sphere 是一种鱼眼相机模型。

它用多个参数描述光线如何投影到图像平面，适合超广角镜头。

它不是普通针孔相机，因此原始像素不能直接用：

\[
u=f_x x/z+c_x
\]

进行投影。

校正后，我们把它转换到近似标准针孔相机坐标。

## 5.3 双目校正是什么

camera2 和 camera3 是一对双目相机。

双目校正的目标是：

```text
让同一个三维点在左右图像中位于相同或接近的图像行
```

这样立体匹配算法只需要沿水平方向搜索对应点。

## 5.4 相机内参 K 是什么

相机内参矩阵：

\[
K=
\begin{bmatrix}
f_x & 0 & c_x\\
0 & f_y & c_y\\
0 & 0 & 1
\end{bmatrix}
\]

各参数含义：

| 参数 | 含义 |
|---|---|
| fx | 水平方向焦距，单位像素 |
| fy | 垂直方向焦距，单位像素 |
| cx | 主点横坐标 |
| cy | 主点纵坐标 |

当前校正后 camera2 内参约为：

```text
fx = 718.6354
fy = 721.6191
cx = 799.5
cy = 649.5
width = 1600
height = 1300
```

## 5.5 基线是什么

双目基线是左右相机光学中心之间的距离。

当前约为：

```text
0.059573646 m
```

基线越大，相同距离下视差越明显，但遮挡和匹配难度也可能增加。

## 5.6 校正旋转是什么

原始相机坐标系和校正后相机坐标系可能方向不同。

一般使用：

```text
R_rect_from_original
```

表示：

\[
p_{rect}=R_{rect\leftarrow original}p_{original}
\]

它只改变坐标轴方向，不改变相机真实位置。

## 5.7 本步骤输入

```text
原始 camera2 图像
原始 camera3 图像
Double Sphere 参数
camera2 与 camera3 外参
```

## 5.8 本步骤输出

```text
processed/<episode>/
├── rgb/
│   ├── *_camera2.jpg
│   └── *_camera3.jpg
├── calib/
│   ├── camera2.npz
│   └── camera3.npz
├── rectification.json
└── frames.jsonl
```

校正后的 `camera2.npz` 通常至少包含：

```text
K
width
height
R_rect_from_original
baseline 或相关外参
```

---

# 6. 第三步：生成对齐深度

## 6.1 深度图是什么

深度图中每个像素保存该像素所看到表面距离相机的距离。

当前格式：

```text
uint16 PNG
单位：毫米
0：无效深度
```

例如：

```text
565
```

表示该像素距离相机约：

```text
0.565 m
```

## 6.2 RGB 对齐深度是什么意思

“对齐 camera2”表示：

```text
RGB 中像素 (u, v)
和
Depth 中像素 (u, v)
表示同一条 camera2 光线
```

因此可以直接用 RGB 上的像素位置读取深度。

## 6.3 S2M2 是什么

S2M2 是当前使用的双目深度估计网络。

它输入校正后的左右图像，输出视差或深度。

## 6.4 视差是什么

同一个三维点在左右相机图像中的水平位置差称为视差：

\[
d=u_L-u_R
\]

在理想双目模型下：

\[
Z=\frac{fB}{d}
\]

其中：

| 符号 | 含义 |
|---|---|
| Z | 深度 |
| f | 焦距 |
| B | 双目基线 |
| d | 视差 |

视差越大，物体通常越近。

## 6.5 本步骤输入

```text
校正 camera2 RGB
校正 camera3 RGB
相机内参
双目基线
S2M2 权重
```

## 6.6 本步骤输出

```text
processed/<episode>/depth/
└── *_camera2.png
```

每张深度图必须与对应 camera2 RGB：

```text
尺寸一致
像素对齐
时间戳一致
```

---

# 7. 第四步：提取抓取事件

## 7.1 为什么不直接处理整段视频

完整 episode 有数千帧。

但单个抓取事件只需要：

```text
若干无手帧
若干接近帧
一个或多个稳定抓取帧
```

先提取小事件可以：

- 快速检查流程；
- 降低 HaMeR 推理成本；
- 便于人工选择抓取帧；
- 避免大量无用中间结果。

## 7.2 当前事件角色

```text
无手：
000990
001010
001020
001030

接近：
001050 左右

接触：
001065 左右

稳定抓取候选：
001075
001080
001085
001090
```

## 7.3 annotation_draft.json 是什么

它是事件级别的人工标注草稿。

可能包含：

```text
事件名称
目标物体
左右手
无手帧
接触帧
主抓取帧
备用抓取帧
备注
```

它不是最终 HUG 标签，但决定后续处理哪些帧。

## 7.4 本步骤输入

```text
完整 RGB
完整 Depth
完整 Calib
完整 Pose
人工选择的帧编号
```

## 7.5 本步骤输出

```text
event_samples/event_000_mouse/
├── rgb/
├── depth/
├── calib/
├── poses/
└── annotation_draft.json
```

---

# 8. 第五步：HaMeR 手部估计

## 8.1 HaMeR 是什么

HaMeR 是单目三维手部重建模型。

输入一张 RGB 图像和手部框，输出：

```text
手部姿态
手部形状
根相对三维网格
三维关键点
近似相机参数
```

## 8.2 手部检测框 bbox 是什么

bbox 表示手在图像中的矩形区域：

```text
[x_min, y_min, x_max, y_max]
```

HaMeR 会先裁剪手部区域，再进行姿态估计。

框太大可能包含过多背景，框太小可能截断手指或手腕。

## 8.3 MANO 是什么

MANO 是参数化三维手模型。

它可以通过少量参数生成完整手部网格。

主要参数：

### `global_orient`

手整体在三维空间中的方向。

### `hand_pose`

各手指关节的弯曲和旋转。

通常为 15 个手部关节的旋转。

### `betas`

手部形状参数。

它描述：

```text
手掌宽窄
手指长度
整体手型
```

不是每帧都应该变化。

### `vertices`

MANO 网格顶点，通常约 778 个。

### `faces`

网格三角形连接关系。

### `keypoints / joints`

手部三维关节点，常见为 21 个。

## 8.4 根相对坐标是什么

HaMeR 输出的三维点通常以手腕或 MANO 根节点为参考：

```text
手腕附近 = 原点
其他点 = 相对手腕的位置
```

它告诉我们手的形状和姿态，但不一定提供准确的真实相机距离。

## 8.5 HaMeR 的虚拟相机参数是什么

HaMeR 为了把单目预测渲染回原图，会使用一个假定焦距和近似相机平移。

当前曾出现：

```text
假定焦距约 31250 px
近似 z 约 28 m
```

这不是手真实距离。

它只是弱透视或近似渲染参数，不能直接作为 HUG 米制标签。

## 8.6 本步骤输入

```text
抓取候选 RGB
手部 bbox
HaMeR checkpoint
MANO_RIGHT.pkl
```

## 8.7 本步骤输出

```text
mano_candidates/<frame>/
├── bbox.json
├── input_with_bbox.jpg
├── overlay.jpg
└── prediction_raw.npz
```

其中 `prediction_raw.npz` 是最重要的数值结果。

它包含：

```text
MANO 姿态
MANO 形状
根相对网格
根相对关键点
HaMeR 近似相机参数
```

---

# 9. 第六步：把 HaMeR 结果变成米制 RGB-D 手部标签

## 9.1 为什么需要米制对齐

HaMeR 是单目模型。

单张 RGB 图像无法唯一确定：

```text
手是真实很小但距离近
还是手真实较大但距离远
```

这称为单目尺度模糊。

而 RGB-D 深度提供了真实距离，所以可以恢复米制位置。

## 9.2 camera2 坐标系是什么

当前采用标准 OpenCV 光学坐标：

```text
x：向右
y：向下
z：向前
```

所有 HUG 三维标签最终都应明确位于哪个相机坐标系。

## 9.3 像素反投影是什么

已知像素 `(u, v)`、深度 `Z` 和相机内参，可以恢复三维点：

\[
X=(u-c_x)Z/f_x
\]

\[
Y=(v-c_y)Z/f_y
\]

\[
Z=Z
\]

这称为反投影或 unprojection。

## 9.4 多关节 RGB-D 对齐逻辑

当前有效方法：

```text
HaMeR 21 个二维关节位置
        ↓
在每个关节附近读取深度
        ↓
过滤桌面、鼠标和异常深度
        ↓
把有效像素反投影成 camera2 三维点
        ↓
HaMeR 根相对关键点与 RGB-D 三维点建立对应
        ↓
RANSAC 估计相似变换
```

相似变换形式：

\[
P_{camera}=sRP_{HaMeR}+t
\]

其中：

| 参数 | 含义 |
|---|---|
| s | 全局尺度 |
| R | 小幅方向修正 |
| t | camera2 坐标系中的三维平移 |

## 9.5 RANSAC 是什么

深度中可能有错误点，例如：

```text
手指位置读取到了鼠标深度
手指边缘读取到了桌面深度
深度网络在遮挡边界产生错误
```

RANSAC 会反复随机选择少量对应点拟合模型，然后保留支持该模型的多数点。

### 内点

与拟合模型一致的可靠点。

### 外点

与模型偏差较大的异常点。

## 9.6 重投影误差是什么

把拟合后的三维关节点重新投影到 RGB 图像，得到预测像素。

预测像素和 HaMeR 原始二维目标之间的距离称为重投影误差。

单位：

```text
像素 px
```

### 中位误差

所有关键点误差的中位数，对异常点不太敏感。

### P90

90% 的点误差都小于该值。

它能反映最差的一部分手指是否偏差较大。

## 9.7 三维残差是什么

拟合后的 MANO 关节点与 RGB-D 反投影三维点之间的距离。

单位：

```text
米
```

例如：

```text
0.0058 m = 5.8 mm
```

## 9.8 当前结果

### `001085`

```text
RANSAC 内点：12 / 21
全局尺度：0.910990
附加旋转：14.239°
手腕位置：
[0.270691, 0.075346, 0.556955] m

二维中位误差：5.428 px
二维 P90：14.257 px
三维残差中位数：5.8 mm
```

### `001080`

```text
RANSAC 内点：13 / 21
全局尺度：0.960831
附加旋转：13.829°
手腕位置：
[0.273412, 0.096127, 0.578478] m

二维中位误差：5.934 px
二维 P90：17.027 px
三维残差中位数：12.5 mm
```

当前保留：

```text
001085：主候选
001080：备用
```

## 9.9 本步骤输入

```text
prediction_raw.npz
同一帧 RGB
同一帧 Depth
camera2 内参 K
```

## 9.10 本步骤输出

```text
metric_alignment_multijoint/
├── metric_fit_multijoint.npz
├── multijoint_overlay.jpg
├── multijoint_depth_preview.jpg
└── multijoint_report.json
```

其中 `metric_fit_multijoint.npz` 包含：

```text
T_camera_wrist
wrist_translation_m
global_orient_rotmat
hand_pose_rotmat
betas
landmarks_3d
landmarks_2d
mesh_vertices
mesh_faces
```

---

# 10. 第七步：确认相机全局位姿

这是不可跳过的门控步骤。当前样本已经完成，但新录制或新标定仍必须重新审计和验证，不能直接复用结论。

## 10.1 位姿 Pose 是什么

位姿同时包括：

```text
位置 translation
方向 rotation
```

通常写成 4×4 齐次变换矩阵：

\[
T=
\begin{bmatrix}
R&t\\
0&1
\end{bmatrix}
\]

其中：

```text
R：3×3 旋转矩阵
t：3×1 平移向量
```

## 10.2 全局位姿是什么意思

全局位姿表示相机在一个固定世界坐标系中的位置和方向。

例如 camera-to-world：

\[
p_W=T^W_Cp_C
\]

含义：

```text
输入相机坐标中的点
输出世界坐标中的点
```

world-to-camera 则相反：

\[
p_C=T^C_Wp_W
\]

两者互为逆矩阵。

## 10.3 frame_id 是什么

`frame_id` 指明某个位姿描述的是哪个坐标框架。

例如：

```text
camera2
camera2_optical
imu
ego
device
eef
```

只有知道 `frame_id`，才能判断是否需要相机外参。

## 10.4 外参是什么

外参描述两个不同坐标系之间的固定变换。

例如：

```text
IMU → camera2
camera2 机体坐标 → camera2 光学坐标
原始相机 → 校正相机
```

如果 `pose.txt` 已经是 camera2 光学中心全局位姿，就不应该重复乘相机外参。

如果它是 IMU 全局位姿，则需要乘 IMU 到 camera2 的固定外参。

## 10.5 VIO 是什么

VIO 是 Visual-Inertial Odometry，视觉惯性里程计。

它综合：

```text
相机图像
IMU 加速度
IMU 角速度
```

估计设备随时间的运动轨迹。

## 10.6 当前样本的确认结果

官方审计得到：

```text
pose.txt = /robot0/vio/eef_pose 的直接数值导出
eef_pose.frame_id = world
relative_eef_pose.frame_id = body
T_b_c = camera → base
```

`pose.txt` 与 MCAP 的 3086 条全局位姿逐条吻合：平移最大差 `0 m`，旋转最大差约 `3.4e-6°`。camera2 图像与全局位姿最近时间戳最大差约 `0.000238 ms`。

校正 camera2 的候选位姿严格按官方实现生成。为避免把 3×3 旋转和 4×4 齐次矩阵混写，统一记为：

\[
T^W_{C_{rect}} = T^W_E T^E_B T^B_{C_{rect}}
\]

代码语义为：

```python
T_eef_body = np.eye(4)
T_eef_body[:3, :3] = R_BODY

T_world_camera_rect = (
    T_world_eef
    @ T_eef_body
    @ T_body_camera_rect
)
```

其中：

```text
T_world_eef          /robot0/vio/eef_pose 对应的全局位姿
T_eef_body           由官方 R_BODY 构造的 4×4 固定变换
T_body_camera_rect   校正 camera2 到 body/eef 链中的固定外参
pose_convention      camera_to_world
```

事件 `calib/camera2.npz` 中的 `T_ref_cam` 已经对应校正后的 camera2 链。其内部已经包含原始相机到校正相机的方向关系，不能再次额外乘一次 rectification，否则会造成重复校正。候选矩阵不是根据文件名猜测，而是根据官方实现、标定字段和静态点验证共同确认。

## 10.7 强制检查方法

使用官方 `das-datakit` 读取 MCAP：

```text
/robot0/vio/eef_pose
/robot0/vio/relative_eef_pose
/robot0/sensor/camera2/camera_info
```

脚本：

```text
tools/inspect_das_ego_pose_official.py
```

它应输出：

```text
原始 Pose frame_id
MCAP Pose 数量
pose.txt 与 MCAP 的时间差
pose.txt 与 MCAP 的平移差
pose.txt 与 MCAP 的旋转差
camera2 标定中的坐标框架信息
```

审计后必须运行：

```text
tools/build_official_camera2_pose_candidates.py
tools/validate_pose_propagation.py
```

本事件从 `001030` 灰色瓶/杯盖顶部选择静态 RGB-D 点，投影至 `001075`、`001080`、`001085` 后均回到同一物理位置；使用相反矩阵约定时投影全部出界。因此只接受上述 `camera_to_world` 链。

## 10.8 本步骤输入

```text
原始 MCAP
pose.txt
官方 das-datakit
```

## 10.9 本步骤输出

```text
das_ego_pose_official_report.json
event_samples/event_000_mouse/poses_official_candidate/
event_samples/event_000_mouse/pose_validation_official_candidate/
```

关键评审文件：

```text
poses_official_candidate/pose_candidate_report.json
pose_validation_official_candidate/pose_validation_report.json
pose_validation_official_candidate/static_validation_review.json
```

只有 `static_validation_review.json` 的 `verdict=pass` 才允许进入抓取传播。任何新录制、新标定或新校正设置都必须重新完成这一门控。

---

# 11. 第八步：抓取姿态传播

当前样本已使用通过静态点验证的官方位姿候选完成传播。

## 11.1 为什么要传播

抓取手出现在 `001085`。

但 HUG 输入使用的是无手帧，例如 `001030`。

因此需要回答：

```text
如果把 001085 的抓取手放到 001030 的相机视角中，
它应该位于哪里、朝向哪里？
```

## 11.2 传播的几何逻辑

假设：

```text
T_world_camera_g
```

是抓取帧相机全局位姿；

```text
T_world_camera_i
```

是无手帧相机全局位姿；

```text
T_camera_g_hand
```

是抓取帧相机坐标系下的手腕位姿。

先求手在世界坐标系中的位姿：

\[
T^W_H=T^W_{C_g}T^{C_g}_H
\]

再转换到无手帧相机坐标系：

\[
T^{C_i}_H=(T^W_{C_i})^{-1}T^W_H
\]

合并为：

\[
T^{C_i}_H=
(T^W_{C_i})^{-1}
T^W_{C_g}
T^{C_g}_H
\]

## 11.3 静态物体假设

传播成立需要目标物体在无手帧和抓取帧之间保持静止。

即：

```text
鼠标在世界坐标系中的位置没有变化
```

如果 `001085` 时鼠标已经被推动或抬起，则不能直接向早期无手帧传播。

这也是保留 `001080` 作为备用帧的原因。

## 11.4 旧失败结果与当前有效候选

曾出现：

```text
positive_z = 100%
landmarks_in_image = 0%
```

含义：

- 所有网格点的 z 大于 0；
- 但所有关键点都投影在图像边界外。

因此旧的：

```text
event_samples/event_000_mouse/propagated_grasp/
```

不能使用。

当前有效候选位于：

```text
event_samples/event_000_mouse/propagated_grasp_official_candidate/
```

4 个无手帧均达到：

```text
positive_z_ratio = 100%
in_image_landmark_ratio = 100%
手腕深度范围 = 0.859–0.874 m
```

人工查看 4 张 overlay 后，虚拟手均落在黑色鼠标上或其周围。该结论只允许项目进入 Object Mask 阶段，不等于最终训练数据验收通过。

## 11.5 本步骤当前输出

每个无手帧最终应生成：

```text
propagated_grasp_official_candidate/<frame>/
├── grasp_label.npz
└── propagated_overlay.jpg
```

`grasp_label.npz` 应包含：

```text
T_camera_wrist
wrist_translation_m
global_orient_rotmat
hand_pose_rotmat
betas
landmarks_3d
landmarks_2d
mesh_vertices
mesh_faces
```

`propagated_overlay.jpg` 中虚拟手应落在鼠标附近。

目录根部还必须保留：

```text
propagation_report.json
propagation_visual_review.json
```

---

# 12. 第九步：目标物体 Object Mask

本项目现在保留两种互不覆盖的 Mask 生成方式：

```text
方法 A：人工多边形标注
方法 B：SAM 3 文本提示自动分割
```

当前已经用于正式 4 个 HUG 样本的是人工 Mask。SAM 3 已完成 `001030` 单帧验证，文本提示为 `computer mouse`，分割置信度为 `0.9492`，人工检查轮廓完整且没有明显粘连桌面或鼠标垫。批量脚本用于生成独立的 `object_masks_sam3_candidate/`，不会覆盖人工结果。

## 12.1 Object Mask 是什么

Mask 是与原始 RGB、Depth 尺寸相同的单通道图像。两种方法必须遵守相同的数据契约：

```text
背景 = 0
鼠标 = 255
尺寸 = 1600×1300
shape = (1300,1600)
dtype = uint8
文件名 = <frame>_camera<camera>.png
```

它告诉模型场景中的哪个物体是本次抓取目标。`build_final_annotations.py` 会强制检查 Mask 非空且值域只能是 `0/255`；`das_ego_to_hug.py` 会把 Mask 与 RGB、Depth 同步裁剪并写入 HUG `.pkl`。

## 12.2 为什么使用无手帧 Mask

抓取帧中手会遮挡鼠标，因此 Mask 来自：

```text
000990
001010
001020
001030
```

无手帧能提供更完整、干净的目标轮廓，也避免把手错误分到目标区域中。

## 12.3 方法 A：人工多边形标注

工具：

```text
tools/annotate_object_masks.py
```

运行：

```bash
PYTHONNOUSERSITE=1 python tools/annotate_object_masks.py \
  event_samples/event_000_mouse
```

交互方式：

```text
左键：增加多边形顶点
右键：撤销最后一个顶点
R：清空当前多边形
Enter 或空格：保存
Esc：退出
```

输出：

```text
event_samples/event_000_mouse/object_masks_manual_candidate/
├── 000990_camera2.png
├── 001010_camera2.png
├── 001020_camera2.png
├── 001030_camera2.png
└── mask_annotation_report.json
```

标注工具支持逐帧保存，已经完成的帧即使中途退出也不会丢失。OpenCV/Qt 字体警告不影响保存的 Mask 数值。

## 12.4 方法 B：SAM 3 文本提示标注

新增工具：

```text
tools/annotate_object_masks_sam3.py
```

当前实现使用：

```python
from transformers import Sam3Model, Sam3Processor
```

模型从本地目录加载，不访问 Hugging Face：

```text
local_models/sam3/
├── model.safetensors
├── config.json
├── processor_config.json
└── tokenizer / 其他配置文件
```

批量运行：

```bash
PYTHONNOUSERSITE=1 python tools/annotate_object_masks_sam3.py \
  event_samples/event_000_mouse \
  --model-dir local_models/sam3 \
  --frames 000990 001010 001020 001030 \
  --camera 2 \
  --text-prompt "computer mouse" \
  --output-dir \
    event_samples/event_000_mouse/object_masks_sam3_candidate
```

默认行为：

```text
模型和 processor 只加载一次
逐帧执行文本提示分割
在候选实例中选择最高 score
保存全分辨率 0/255 PNG
生成绿色叠加预览图
写入候选 score、box、面积和深度统计
发现人工 Mask 时自动计算 IoU、Dice、Precision、Recall
已有输出默认跳过，不会自动覆盖
```

需要重新生成时显式添加：

```bash
--overwrite
```

目标应只有一个主要连通域时，可以添加：

```bash
--keep-largest-component
```

输出：

```text
event_samples/event_000_mouse/object_masks_sam3_candidate/
├── 000990_camera2.png
├── 001010_camera2.png
├── 001020_camera2.png
├── 001030_camera2.png
├── mask_annotation_report.json
└── previews/
    ├── 000990_camera2_preview.jpg
    ├── 001010_camera2_preview.jpg
    ├── 001020_camera2_preview.jpg
    └── 001030_camera2_preview.jpg
```

SAM 3 的文本提示并不保证所有新物体和新场景都正确。批量生成后仍必须查看 `previews/`，并检查 score、面积、深度连续性以及 condition point 是否落在 Mask 内。

## 12.5 当前人工 Mask 检查结果

```text
000990：shape=(1300,1600)，values=[0,255]，foreground=3129
001010：shape=(1300,1600)，values=[0,255]，foreground=3203
001020：shape=(1300,1600)，values=[0,255]，foreground=3406
001030：shape=(1300,1600)，values=[0,255]，foreground=3519
```

4 张人工 Mask 内的前景像素均具有有效深度，深度中位数分别约为：

```text
000990：977 mm
001010：976 mm
001020：974 mm
001030：968 mm
```

这些深度随相机逐渐接近鼠标而平滑变化，没有出现明显空洞或跳变。

## 12.6 当前 SAM 3 验证结果

当前已完成：

```text
frame = 001030
prompt = computer mouse
score = 0.9492
结果 = 人工检查良好
```

该单帧结果证明当前 `hug` 环境、Transformers SAM 3、本地 `model.safetensors` 和输出格式已经跑通。完整 4 帧批量结果仍需运行新增脚本并完成预览审核后，才能替换正式 HUG 样本中的人工 Mask。

## 12.7 两种方法如何切换

生成 condition point 时，通过 `--mask-dir` 明确选择：

人工 Mask：

```bash
--mask-dir event_samples/event_000_mouse/object_masks_manual_candidate
```

SAM 3 Mask：

```bash
--mask-dir event_samples/event_000_mouse/object_masks_sam3_candidate
```

打包 HUG `.pkl` 时同样使用相同的 `--mask-dir`。不要把两种结果写进同一个目录，也不要在未记录来源的情况下混用不同帧的 Mask。

## 12.8 重新标注后的失效范围

任何一种 Mask 发生变化后，都必须重新执行：

```text
condition point 选择与跨帧检查
final_annotations.json
HUG pkl 打包
Dataset 几何与点云验收
依赖这些样本的训练和推理实验
```

旧结果不能继续视为有效。

# 13. 第十步：condition point 和目标三维点

该步骤已经完成。

## 13.1 condition point 的真实语义

在最终 HUG `.pkl` 中，当前 `GraspDataset` 使用的字段名是：

```text
point_uv
```

但它实际包含：

```text
[u, v, depth_m]
```

其中 `u、v` 是裁剪后 224×224 图像中的像素坐标，第三个数是当前 camera2 坐标系中的米制深度。需要三维坐标时，应按：

\[
p_C=ZK^{-1}[u,v,1]^T
\]

反投影，不能直接把 `point_uv` 当成 `[X,Y,Z]`。

## 13.2 生成工具

```text
tools/build_final_annotations.py
```

处理逻辑：

```text
从 001030 的鼠标 Mask 内部选择稳定像素
→ 避开 Mask 边界
→ 保留有效且接近深度中位数的像素
→ 在 001030 camera2 中反投影
→ 使用已验证相机位姿转换到世界坐标
→ 再转换到 001085 抓取帧 camera2 坐标
→ 投影到 4 个无手帧
→ 检查该点始终位于鼠标 Mask 内
→ 生成最终 annotation 和可视化报告
```

## 13.3 JSON 序列化修复

首次写报告时出现：

```text
TypeError: Object of type bool is not JSON serializable
```

原因是 NumPy 整数比较得到 `numpy.bool_`。已把：

```python
in_image = 0 <= ui < w and 0 <= vi < h
```

修正为：

```python
in_image = bool(0 <= ui < w and 0 <= vi < h)
```

## 13.4 当前 condition point

```text
reference frame = 001030
condition uv = (994, 600)
depth = 957 mm
```

在 `001030` camera2 中：

```text
[0.259014, -0.065646, 0.957000] m
```

转换到世界坐标：

```text
[0.507689, -0.135393, -0.805492] m
```

世界坐标的 z 为负不表示错误；世界轴方向由 VIO 定义。应以相机坐标中的正深度和跨帧重投影一致性为准。

转换到 `001085` 抓取帧 camera2 中：

```text
[0.310357, 0.011910, 0.631944] m
```

这个值以 `condition_xyz_camera` 写入最终 annotation。

## 13.5 跨帧检查

```text
000990：uv=(960.668, 591.672)，inside_mask=true
001010：uv=(1019.997, 593.647)，inside_mask=true
001020：uv=(1003.441, 567.867)，inside_mask=true
001030：uv=(994.000, 600.000)，inside_mask=true
```

4 帧均满足：

```text
in_image = true
inside_mask = true
inside_dilated_mask = true
```

## 13.6 当前输出

```text
event_samples/event_000_mouse/final_annotations.json
event_samples/event_000_mouse/condition_point_report.json
event_samples/event_000_mouse/condition_point_review/
├── 000990_condition_point.jpg
├── 001010_condition_point.jpg
├── 001020_condition_point.jpg
└── 001030_condition_point.jpg
```

人工检查确认红色十字均位于黑色鼠标本体内部。

# 14. 第十一步：裁剪、缩放和内参更新

该步骤已由 `tools/das_ego_to_hug.py` 在写入 `.pkl` 时统一完成。

## 14.1 裁剪设置

```text
原始图像：1600×1300
crop_size：1200
模型输入：224×224
```

打包脚本围绕 condition point 裁剪，再统一缩放到 224×224。

## 14.2 同步处理内容

```text
RGB
Depth
Mask
MANO 二维关键点
condition point
相机内参 K
```

Depth 和 Mask 均使用最近邻插值，避免产生不存在的深度值或灰度标签。

## 14.3 内参更新

若裁剪左上角为 `(x0,y0)`，缩放比例为 `s`，则：

\[
f_x'=sf_x,\quad f_y'=sf_y
\]

\[
c_x'=s(c_x-x_0),\quad c_y'=s(c_y-y_0)
\]

打包后的 `camera_K` 已经是 224×224 裁剪图像对应的新内参，不能再使用原始 1600×1300 的 K。

## 14.4 当前裁剪后 condition point

```text
000990：[111.938, 110.445, 0.966]
001010：[115.733, 110.814, 0.963]
001020：[112.642, 106.002, 0.958]
001030：[112.000, 112.000, 0.957]
```

前三个数的语义均为 `[u,v,depth_m]`。4 个点全部位于 224×224 图像范围内，并接近裁剪中心。

# 15. 第十二步：生成 HUG pkl

该步骤已经完成，当前事件生成了 4 个 HUG 样本。

## 15.1 原始 MANO 拟合与 HUG schema 不一致

原始米制拟合：

```text
metric_fit_multijoint.npz
```

包含：

```text
T_camera_wrist        (4,4)
hand_pose_rotmat      (15,3,3)
betas                 (10,)
```

而 `das_ego_to_hug.py` 需要：

```text
T_camera_wrist        (4,4)
pose / hand_pose      (15,3) 轴角
shape / betas         (10,)
```

因此首次打包报错：

```text
needs pose/hand_pose (15x3) and shape/betas (10,)
```

## 15.2 MANO 兼容格式转换

新增：

```text
tools/convert_metric_fit_for_hug.py
```

它把 `hand_pose_rotmat (15,3,3)` 转换为 `hand_pose (15,3)` 轴角，并保留 `T_camera_wrist`、`betas` 和其他审计字段。

输出：

```text
event_samples/event_000_mouse/mano_candidates/001085/
└── metric_alignment_multijoint/
    ├── metric_fit_multijoint.npz
    └── metric_fit_multijoint_hug.npz
```

原始拟合文件必须保留，`_hug.npz` 只是面向当前 HUG 打包器的兼容副本。

转换后检查：

```text
T_camera_wrist shape=(4,4)，finite=true
hand_pose shape=(15,3)，finite=true
betas shape=(10,)，finite=true
```

## 15.3 最终 annotation

```text
event_samples/event_000_mouse/final_annotations.json
```

核心字段：

```text
grasp_frame = 001085
source_frames = 000990、001010、001020、001030
mano_fit = metric_fit_multijoint_hug.npz
object_name = mouse
condition_xyz_camera = [0.310357,0.011910,0.631944]
crop_size = 1200
```

`annotation_draft.json` 仍然只是事件角色草稿，不能代替该文件。

## 15.4 打包命令

先明确本次使用哪一种 Mask。当前正式 4 样本使用人工 Mask：

```bash
MASK_DIR=event_samples/event_000_mouse/object_masks_manual_candidate
```

批量审核 SAM 3 结果通过后可改为：

```bash
MASK_DIR=event_samples/event_000_mouse/object_masks_sam3_candidate
```

然后执行：

```bash
PYTHONNOUSERSITE=1 python tools/das_ego_to_hug.py \
  event_samples/event_000_mouse \
  --annotations \
    event_samples/event_000_mouse/final_annotations.json \
  --output-dir \
    data/das_hug/event_000_mouse \
  --rgb-dir \
    event_samples/event_000_mouse/rgb \
  --depth-dir \
    event_samples/event_000_mouse/depth \
  --pose-dir \
    event_samples/event_000_mouse/poses_official_candidate \
  --pose-validation-review \
    event_samples/event_000_mouse/pose_validation_official_candidate/static_validation_review.json \
  --propagation-review \
    event_samples/event_000_mouse/propagated_grasp_official_candidate/propagation_visual_review.json \
  --calibration \
    event_samples/event_000_mouse/calib/camera2.npz \
  --mask-dir "$MASK_DIR"
```

`build_final_annotations.py` 和 `das_ego_to_hug.py` 必须使用同一个 Mask 目录。不得再写 `<final_annotations>.json`，因为 Bash 会把 `<` 解释成输入重定向。

## 15.5 当前输出

```text
data/das_hug/event_000_mouse/
├── g000_000990.pkl
├── g000_001010.pkl
├── g000_001020.pkl
├── g000_001030.pkl
└── samples.txt
```

打包器输出 `wrote 4 HUG samples`，`samples.txt` 与 4 个 `.pkl` 一一对应。

# 16. 第十三步：HUG 数据读取、几何验收与可视化

该步骤已经完成，4 个样本均通过。

## 16.1 Dataset 真实位置

当前仓库使用：

```text
src/dataloader/grasp_dataset.py
```

正确导入：

```python
from src.dataloader.grasp_dataset import GraspDataset
```

从项目根目录运行时使用：

```bash
PYTHONPATH=.:src
```

## 16.2 Dataset 返回字段

```text
dataset length = 4
```

每个样本返回：

```text
point_uv       torch.Size([3])
camera_K       torch.Size([3,3])
mano_params    torch.Size([99])
mano_shape     torch.Size([10])
landmarks_3d   torch.Size([21,3])
landmarks_2d   torch.Size([21,2])
rgb            torch.Size([3,224,224])
pcl_xyz        torch.Size([4096,3])
pcl_rgb        torch.Size([4096,3])
```

`mano_params=99`：

```text
3       手腕米制平移
6       手腕旋转 6D
90      15 个手指关节 × 6D
```

`point_uv` 名称容易误导，它实际表示：

```text
[u, v, depth_m]
```

不是 `[X,Y,Z]`。恢复 camera2 三维点时使用：

\[
p_C=ZK^{-1}[u,v,1]^T
\]

## 16.3 DataLoader 批量验收

使用 `batch_size=4` 后：

```text
point_uv       (4,3)
camera_K       (4,3,3)
mano_params    (4,99)
mano_shape     (4,10)
landmarks_3d   (4,21,3)
landmarks_2d   (4,21,2)
rgb            (4,3,224,224)
pcl_xyz        (4,4096,3)
pcl_rgb        (4,4096,3)
```

4 个样本全部满足：

```text
shape 正确
dtype 正确
finite=true
无 NaN
无 Inf
```

## 16.4 数值与几何验证

工具：

```text
tools/validate_hug_dataset_visuals.py
```

运行：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python tools/validate_hug_dataset_visuals.py \
  data/das_hug/event_000_mouse
```

最终结果：

```text
g000_000990：
  query_uvd=[111.938,110.445,0.966]
  query_in_image=true
  nearest_pcl=0.0032 m

g000_001010：
  query_uvd=[115.733,110.814,0.963]
  query_in_image=true
  nearest_pcl=0.0023 m

g000_001020：
  query_uvd=[112.642,106.002,0.958]
  query_in_image=true
  nearest_pcl=0.0026 m

g000_001030：
  query_uvd=[112.000,112.000,0.957]
  query_in_image=true
  nearest_pcl=0.0000 m
```

4 个样本的 MANO 重投影：

```text
median = 0.000 px
p90 = 0.000 px
```

condition point 与点云最近距离为：

```text
0～3.2 mm
```

## 16.5 检查脚本的一次语义修复

旧版脚本曾把：

```text
point_uv=[u,v,depth_m]
```

误当成：

```text
point_xyz=[X,Y,Z]
```

导致错误得到约 `15000 px` 的 query 坐标和约 `150 m` 的点云距离。

修复后按：

\[
p_C=ZK^{-1}[u,v,1]^T
\]

反投影，结果恢复正常。该问题属于验证脚本语义错误，不是 `.pkl` 数据错误。

## 16.6 清晰版人工检查图

原始 224×224 预览中的文字会遮挡手部，因此清晰版输出已经合并到统一验证工具：

```text
tools/validate_hug_dataset_visuals.py
```

运行：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python tools/validate_hug_dataset_visuals.py \
  data/das_hug/event_000_mouse \
  --scale 4 \
  --resize-mode cubic \
  --hand-zoom-size 800
```

每个样本输出：

```text
*_input224.png    真实 224×224 输入，仅画标记
*_review.png      4 倍放大图 + 独立信息面板
*_hand_zoom.png   自动手部局部放大
```

同时输出：

```text
all_samples_contact_sheet.png
dataset_validation_pretty_report.json
```

这些文件只改变展示形式，不改变 `.pkl` 或训练数据。

## 16.7 人工验收结论

图中：

```text
绿色圆环   保存的 landmarks_2d
红色点     landmarks_3d 通过 camera_K 的重投影
青色十字   condition point
```

人工检查确认：

```text
红绿关键点重合
虚拟手位于鼠标附近
condition point 位于鼠标上
四帧画面与标签无明显错位
```

因此：

```text
sample_packaging = pass
dataset_loading = pass
batch_loading = pass
geometry_validation = pass
visual_validation = pass
```

# 17. 当前项目状态

当前状态（2026-07-16）：

```text
RGB 原始导出                  已完成
双目校正                      已完成
深度生成                      已完成
事件提取                      已完成
HaMeR 推理                    已完成
单帧 MANO 米制对齐            已完成
官方 MCAP 位姿审计            已完成
官方 camera2 候选位姿         已完成
静态场景点验证                已通过
MANO 抓取传播                 已通过，4/4 可见
人工 Object Mask             已完成，4/4，当前正式样本来源
SAM 3 单帧 Mask              已通过，001030 score=0.9492
SAM 3 批量标注脚本           已新增，待 4 帧批量审核
condition point              已完成，4/4 跨帧 Mask 内
final_annotations.json       已完成
MANO HUG 格式转换            已完成
统一裁剪与 K 更新             已完成
HUG pkl                      已完成，4 个
samples.txt                  已完成
GraspDataset 读取             已通过，4/4
DataLoader batch             已通过，batch_size=4
字段 shape / finite 检查      已通过，4/4
MANO 重投影检查               已通过，median/P90=0 px
condition point 点云检查      已通过，最近距离 0～3.2 mm
GT 人工可视化                已通过
20 步冒烟训练                已通过
3000 步过拟合训练            已完成
checkpoint                   500～3000 步及 last.pt 齐全
checkpoint 推理              已通过
viser 预测可视化             已完成
预测人工检查                 可接受，存在轻微偏差
overfit_test                 pass
ready_for_training           true
production_ready             false
```

`ready_for_training=true` 的含义是：

```text
当前代码链、数据格式和训练/推理入口已经打通，
可以继续扩展事件并进行试验性训练。
```

它不表示：

```text
当前只有 4 个样本就具有泛化能力，
也不表示已经达到生产部署精度。
```

核心证据包括：

```text
das_ego_pose_official_report.json
static_validation_review.json
propagation_visual_review.json
mask_annotation_report.json
condition_point_report.json
final_annotations.json
dataset_validation_report.json
dataset_validation_pretty_report.json
outputs/event_000_mouse_overfit/checkpoints/last.pt
data/das_hug/event_000_mouse/grasp_pred/
```

# 18. 当前真正需要做的下一步

首个事件的端到端验证已经完成，下一阶段应从“验证单事件流水线”转为“构建可训练数据集”。

推荐顺序：

```text
1. 从同一录制中提取更多独立抓取事件
2. 增加不同物体、距离、视角和抓取方式
3. 对更多事件运行 SAM 3 文本提示批量分割，并保留人工标注作为回退和抽检真值
4. 批量生成 condition point、annotation 和 HUG pkl
5. 为所有事件生成统一质量报告
6. 按 episode、参与者、物体或场景划分 train/val/test
7. 运行正式训练与泛化评估
```

不要把相邻帧随机拆到训练集和测试集，否则会产生严重数据泄漏。

当前已通过的事件不应重复覆盖。以下任一内容发生变化时，必须让相关下游结果失效并重跑：

```text
相机位姿链
标定
Mask
condition point
MANO schema
裁剪与 K 更新
训练输入字段语义
```

下一阶段建议增加机器可读状态文件，例如：

```text
dataset_manifest.json
dataset_quality_report.json
split_manifest.json
```

# 19. 各核心文件的作用

| 文件或目录 | 作用 |
|---|---|
| `*.mcap` | 原始完整录制 |
| `*_ego_vio.mcap` | 位姿审计派生子文件，不替代完整 MCAP |
| `pose.txt` | `/robot0/vio/eef_pose` 的逐条数值导出 |
| `frames.jsonl` | 每帧索引和时间同步信息 |
| `calib/camera2.npz` | 校正 camera2 内参及坐标链信息 |
| `rgb/*.jpg` | 校正后的 RGB |
| `depth/*.png` | 与 camera2 对齐的毫米深度 |
| `annotation_draft.json` | 事件帧角色草稿，不是最终打包 schema |
| `prediction_raw.npz` | HaMeR 原始 MANO 预测 |
| `metric_fit_multijoint.npz` | 原始 camera2 米制 MANO 拟合 |
| `metric_fit_multijoint_hug.npz` | 增加轴角 `hand_pose` 的 HUG 兼容副本 |
| `poses_official_candidate/*.npy` | 通过静态点验证的 `T_world_camera2` |
| `static_validation_review.json` | 允许抓取传播的 Pose 门控 |
| `propagated_grasp_official_candidate/*/grasp_label.npz` | 无手帧传播抓取候选 |
| `propagation_visual_review.json` | 传播人工评审门控 |
| `object_masks_manual_candidate/*.png` | 人工多边形鼠标二值 Mask，当前正式样本来源 |
| `object_masks_sam3_candidate/*.png` | SAM 3 文本提示生成的候选二值 Mask |
| `object_masks_sam3_candidate/previews/*.jpg` | SAM 3 Mask 叠加预览和人工审核图 |
| `tools/annotate_object_masks_sam3.py` | 批量 SAM 3 标注、深度统计和人工 Mask 对比 |
| `local_models/sam3/` | Transformers 本地 SAM 3 配置和 `model.safetensors` |
| `condition_point_report.json` | condition point 选择、坐标变换和跨帧检查 |
| `condition_point_review/*.jpg` | condition point 人工检查图 |
| `final_annotations.json` | `das_ego_to_hug.py` 的最终输入 schema |
| `g000_*.pkl` | HUG 最终样本 |
| `samples.txt` | `GraspDataset` 使用的样本 stem 清单 |
| `dataset_validation_report.json` | Dataset、重投影和点云一致性检查 |
| `dataset_validation/*.jpg` | 最终 HUG 样本可视化 |

# 20. 常见名词速查

## RGB

彩色图像，通常三个通道：

```text
R：红
G：绿
B：蓝
```

OpenCV 读取时默认顺序通常是 BGR。

## Depth

每个像素对应的距离。

## Intrinsics / 内参

描述相机内部成像关系的参数。

## Extrinsics / 外参

描述两个坐标系之间固定关系的变换。

## Optical frame / 光学坐标系

常见 OpenCV 约定：

```text
x 向右
y 向下
z 向前
```

## World frame / 世界坐标系

在一次录制中固定不动的参考坐标系。

## Camera pose / 相机位姿

相机相对于世界的位置和方向。

## Quaternion / 四元数

用四个数表示三维旋转：

```text
qx qy qz qw
```

## Homogeneous transform / 齐次变换

用 4×4 矩阵同时表示旋转和平移。

## Projection / 投影

把三维点变成二维像素。

## Unprojection / 反投影

用二维像素和深度恢复三维点。

## Reprojection error / 重投影误差

三维结果再次投影后与目标二维位置之间的像素误差。

## MANO

参数化三维手模型。

## HaMeR

从单张 RGB 图像预测 MANO 手模型的网络。

## Mesh / 网格

由顶点和三角面组成的三维表面。

## Vertex / 顶点

三维网格中的点。

## Face / 三角面

连接三个顶点形成的三角形。

## Joint / Keypoint

手腕、指根、指节、指尖等语义关节点。

## Root-relative

所有三维点相对于根节点或手腕表示。

## Metric / 米制

数值具有真实物理单位，例如米。

## Scale ambiguity / 尺度模糊

单目图像无法唯一确定物体真实大小和距离的问题。

## RANSAC

从包含错误对应的数据中鲁棒估计模型的方法。

## Inlier / 内点

与估计模型一致的可靠点。

## Outlier / 外点

明显偏离模型的异常点。

## Mask

指明目标区域的二值图像。

## condition point

模型用于指定目标物体的查询点。

## Crop

从原图截取目标附近的一块区域。

## Resize

把图像缩放到模型要求的固定尺寸。

## Dataset

负责从磁盘读取样本并转换为模型张量的代码。

## pkl

Python 序列化文件，保存一个完整样本的字段。

---

# 21. Codex 后续开发时的原则

1. 不重复覆盖已经通过检查的 RGB、Depth、HaMeR、MANO、Pose、Mask 和 HUG pkl。
2. 不根据文件名猜测 Pose 坐标语义。
3. 不随机尝试左乘、右乘和取逆组合。
4. 位姿必须由 MCAP 原始字段、`frame_id`、官方固定变换和静态点验证共同确认。
5. 任何正式三维数据必须注明坐标系和单位。
6. 事件 `calib/camera2.npz` 中的校正链不得重复乘 rectification。
7. 任何裁剪必须同步更新 RGB、Depth、Mask、二维点和 K。
8. Depth 和 Mask 缩放使用最近邻插值。
9. 原始 `metric_fit_multijoint.npz` 和兼容 `metric_fit_multijoint_hug.npz` 同时保留。
10. `point_uv` 在当前 Dataset 中实际表示 `[u,v,depth_m]`，不得直接当作 XYZ。
11. 正式标签生成前后都必须保存可视化和机器可读报告。
12. `.pkl` 必须使用 `src.dataloader.grasp_dataset.GraspDataset` 读取。
13. 批量生成前必须完成少量样本过拟合测试。
14. 修改 Pose、Mask、condition point、MANO schema 或裁剪逻辑后，所有下游评审自动失效，必须重跑。
15. 人工 Mask 与 SAM 3 Mask 必须保存在不同目录，并在报告和命令中明确记录本次使用的 `mask_dir`。
16. SAM 3 自动结果必须先查看预览和质量报告，不能只根据高置信度直接进入正式训练。

# 22. 最终一句话逻辑

```text
先从 DAS-Ego 得到校正 RGB-D，
再从真实抓取帧恢复米制 MANO 手，
通过每帧相机全局位姿把该抓取手变换到无手帧，
然后结合鼠标 Mask、condition point 和裁剪后的相机内参，
打包成 HUG 可读取的训练样本。
```

---

# 23. 运行环境与统一入口

所有本仓库 Python 命令默认从项目根目录执行。每次新终端先运行：

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hug
cd ~/hug
export PYTHONNOUSERSITE=1
```

当前已检查环境：

```text
Python 3.10.6
NumPy 2.2.6
OpenCV 5.0.0.93
SciPy 1.15.3
PyTorch 2.9.1
PyAV 16.0.1
mcap 1.4.0
mcap-protobuf-support 0.5.3
ModelScope 1.38.1
Transformers：当前版本已支持 Sam3Model / Sam3Processor
SAM 3 权重：local_models/sam3/model.safetensors
```

官方解析器位于：

```text
~/das-datakit
```

`huecodec` 当前不安装。由于它的包元数据要求 Python `>=3.11`，而本项目固定使用 Python 3.10，`~/das-datakit/utils/topic_parser.py` 已将它改为可选导入；本项目当前只读取 Pose、标定和普通视频消息，不使用 hue depth 解码。不要为了安装 `huecodec` 升级或破坏 `hug` 环境。

检查关键依赖：

```bash
python - <<'PY'
from importlib.metadata import version
from utils.mcaploader import McapLoader
import av, mcap, mcap_protobuf

print("av:", version("av"))
print("mcap:", version("mcap"))
print("mcap-protobuf-support:", version("mcap-protobuf-support"))
print("McapLoader import OK")
PY
```

上面的 `McapLoader` 检查需要在 `~/das-datakit` 中执行，或先把该路径加入 `PYTHONPATH`。

---

# 24. 当前有效代码与执行顺序

| 顺序 | 脚本或配置 | 作用 | 当前状态 |
|---:|---|---|---|
| 1 | `tools/das_ego_record_episode.py` | 从完整 MCAP 导出原始 episode | 已完成 |
| 2 | `tools/das_ego_rectify_stereo_matlab_equiv.py` | Double Sphere 双目校正 | 已完成 |
| 3 | `tools/das_ego_s2m2_depth.py` | 生成 camera2 对齐深度 | 已完成 |
| 4 | `tools/extract_event_frames.py` | 提取事件帧 | 已完成 |
| 5 | `tools/run_hamer_candidates.py` | HaMeR 候选推理 | 已完成 |
| 6 | `tools/align_mano_multijoint_depth.py` | MANO 米制拟合 | 已完成 |
| 7 | `tools/inspect_das_ego_pose_official.py` | 官方 MCAP 位姿语义审计 | 已完成 |
| 8 | `tools/build_official_camera2_pose_candidates.py` | 构建校正 camera2 位姿 | 已完成 |
| 9 | `tools/validate_pose_propagation.py` | 静态点跨帧验证 | 已完成 |
| 10 | `tools/propagate_grasp_to_nohand.py` | 抓取传播到无手帧 | 已完成 |
| 11A | `tools/annotate_object_masks.py` | 人工多边形 Object Mask | 已完成，当前正式 4 帧来源 |
| 11B | `tools/annotate_object_masks_sam3.py` | SAM 3 文本提示批量 Object Mask | 单帧验证通过，批量脚本已新增 |
| 12 | `tools/build_final_annotations.py` | condition point 与最终 annotation；通过 `--mask-dir` 选择来源 | 已完成 |
| 13 | `tools/convert_metric_fit_for_hug.py` | MANO rotmat → 轴角兼容格式 | 已完成 |
| 14 | `tools/das_ego_to_hug.py` | 裁剪、更新 K、写 HUG pkl | 已完成 |
| 15 | `tools/validate_hug_dataset_visuals.py` | 数值、几何、点云验收与清晰版人工检查图 | 已完成 |
| 16 | `configs/examples/train_event_000_mouse_smoke.yaml` | 20 步冒烟训练 | 已完成 |
| 17 | `configs/examples/train_event_000_mouse_overfit.yaml` | 3000 步过拟合训练 | 已完成 |
| 18 | `src/train.py` | 单 GPU flow matching 训练 | 已完成 |
| 19 | `src/inference.py` | 已包含 `pcl_rgb` 修复；checkpoint 推理并写 `grasp_pred` | 已完成 |
| 20 | `src/visualize_predictions.py` | viser 交互式预测可视化 | 已完成 |

新增或修改脚本后先执行：

```bash
python -m py_compile tools/<script>.py
```

训练和推理模块必须使用：

```text
python -m src.train
python -m src.inference
python -m src.visualize_predictions
```

不要直接运行 `python src/train.py`，否则相对导入会失败。

# 25. 已完成阶段的复现命令

本节用于审计和新数据复现，**当前样本不要重复执行前六步**。重复执行前必须先更换输出目录，不能覆盖已通过评审的产物。

## 25.1 原始导出、校正、深度、事件、HaMeR、MANO

命令模板：

```bash
# 1. MCAP 导出；新数据才运行
python tools/das_ego_record_episode.py \
  rawdata/data/<recording>.mcap \
  --output-dir raw_episodes \
  --cameras 2 3 \
  --pose-txt pose.txt

# 2. 双目校正；新数据才运行
python tools/das_ego_rectify_stereo_matlab_equiv.py \
  raw_episodes/<episode> \
  --output-dir processed/<episode> \
  --left-camera 2 \
  --right-camera 3

# 3. S2M2；必须使用已经配置好的 S2M2 环境，新数据才运行
python tools/das_ego_s2m2_depth.py \
  processed/<episode> \
  --s2m2-root /path/to/S2M2

# 4. 提取当前事件；新事件才运行
python tools/extract_event_frames.py \
  processed/<episode> \
  --output-dir event_samples/event_000_mouse \
  --frames 000990 001010 001020 001030 001050 001065 \
           001075 001080 001085 001090 001095 001120 \
  --primary-grasp-frame 001085

# 5. HaMeR；新抓取候选才运行
python tools/run_hamer_candidates.py \
  event_samples/event_000_mouse \
  --hamer-root ~/hamer \
  --frames 001075 001080 001085 001090

# 6. MANO 米制拟合；新抓取候选才运行
python tools/align_mano_multijoint_depth.py \
  event_samples/event_000_mouse \
  --frame 001085 \
  --max-adjust-rotation-deg 15
```

## 25.2 位姿语义确认：不可跳过

即使前六步已经完成，也不能直接拿任何名字含 `poses` 的目录做传播。严格按下面顺序执行：

```bash
# A. 官方 MCAP 审计
python tools/inspect_das_ego_pose_official.py \
  rawdata/data/output/DAS-Ego_20260707153545_master_center_185d56_1f732c6c/\
DAS-Ego_20260707153545_master_center_185d56_1f732c6c_ego_vio.mcap \
  --datakit-root ~/das-datakit \
  --pose-txt pose.txt \
  --report das_ego_pose_official_report.json

# B. 生成单独命名的候选位姿；不会把 poses_unverified 当正式结果
python tools/build_official_camera2_pose_candidates.py \
  event_samples/event_000_mouse \
  --pose-txt pose.txt

# C. 静态点验证；当前已验证点是 001030 的 (754, 461)
python tools/validate_pose_propagation.py \
  event_samples/event_000_mouse \
  --source-frame 001030 \
  --target-frames 001075 001080 001085 \
  --u 754 --v 461
```

必须人工查看：

```text
event_samples/event_000_mouse/pose_validation_official_candidate/
```

确认红色标记始终落在同一个静态物体后，才允许写入或保留：

```json
{"verdict": "pass"}
```

然后传播：

```bash
python tools/propagate_grasp_to_nohand.py \
  event_samples/event_000_mouse \
  --grasp-frame 001085 \
  --pose-dir event_samples/event_000_mouse/poses_official_candidate \
  --output-dir event_samples/event_000_mouse/propagated_grasp_official_candidate
```

传播脚本会检查静态点评审 JSON；没有 `verdict=pass` 或评审的 Pose 目录不一致时会拒绝运行。

---

# 26. Object Mask：人工与 SAM 3 两种入口

两种方法输出相同格式，但必须使用不同目录。

## 26.1 人工多边形标注

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hug
cd ~/hug

PYTHONNOUSERSITE=1 python tools/annotate_object_masks.py \
  event_samples/event_000_mouse
```

当前人工结果已用于正式 4 个 HUG 样本。

## 26.2 SAM 3 批量标注

确保本地模型目录包含 `model.safetensors` 和 Transformers 所需配置文件，然后执行：

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hug
cd ~/hug

PYTHONNOUSERSITE=1 python tools/annotate_object_masks_sam3.py \
  event_samples/event_000_mouse \
  --model-dir local_models/sam3 \
  --frames 000990 001010 001020 001030 \
  --camera 2 \
  --text-prompt "computer mouse" \
  --output-dir \
    event_samples/event_000_mouse/object_masks_sam3_candidate
```

重新生成已有 SAM 3 Mask：

```bash
PYTHONNOUSERSITE=1 python tools/annotate_object_masks_sam3.py \
  event_samples/event_000_mouse \
  --model-dir local_models/sam3 \
  --frames 000990 001010 001020 001030 \
  --camera 2 \
  --text-prompt "computer mouse" \
  --output-dir \
    event_samples/event_000_mouse/object_masks_sam3_candidate \
  --overwrite
```

若人工 Mask 目录存在，报告会自动计算两者的 IoU、Dice、Precision 和 Recall。该对比只用于质量审核，SAM 3 推理本身不依赖人工 Mask。

## 26.3 通用复核命令

把 `root` 改为本次使用的目录：

```bash
python - <<'PY'
from pathlib import Path
import cv2
import numpy as np

root = Path(
    "event_samples/event_000_mouse/"
    "object_masks_sam3_candidate"
)
frames = ["000990", "001010", "001020", "001030"]

for frame in frames:
    path = root / f"{frame}_camera2.png"
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(path)
    print(
        frame,
        "shape=", mask.shape,
        "dtype=", mask.dtype,
        "values=", np.unique(mask).tolist(),
        "foreground=", int(np.count_nonzero(mask)),
    )
PY
```

预期每帧均满足：

```text
shape=(1300,1600)
dtype=uint8
values=[0,255]
foreground>0
```

自动标注后必须查看：

```text
object_masks_sam3_candidate/previews/
object_masks_sam3_candidate/mask_annotation_report.json
```

当前 `001030` 单图测试结果为 `score=0.9492`，人工检查良好；其余三帧仍应执行批量脚本后逐帧审核。

# 27. Mask 之后的完整运行记录

本节记录当前样本已经成功执行的后处理命令。

## 27.1 生成 condition point 和最终 annotation

```bash
MASK_DIR=event_samples/event_000_mouse/object_masks_manual_candidate
# SAM 3 批量审核通过后也可改为：
# MASK_DIR=event_samples/event_000_mouse/object_masks_sam3_candidate

PYTHONNOUSERSITE=1 python tools/build_final_annotations.py \
  event_samples/event_000_mouse \
  --reference-frame 001030 \
  --grasp-frame 001085 \
  --source-frames 000990 001010 001020 001030 \
  --crop-size 1200 \
  --mask-dir "$MASK_DIR"
```

## 27.2 转换 MANO 为 HUG schema

```bash
PYTHONNOUSERSITE=1 python tools/convert_metric_fit_for_hug.py \
  event_samples/event_000_mouse/mano_candidates/001085/metric_alignment_multijoint/metric_fit_multijoint.npz \
  event_samples/event_000_mouse/mano_candidates/001085/metric_alignment_multijoint/metric_fit_multijoint_hug.npz
```

`final_annotations.json` 中的 `mano_fit` 指向 `metric_fit_multijoint_hug.npz`。

## 27.3 生成 HUG 样本

```bash
PYTHONNOUSERSITE=1 python tools/das_ego_to_hug.py \
  event_samples/event_000_mouse \
  --annotations \
    event_samples/event_000_mouse/final_annotations.json \
  --output-dir \
    data/das_hug/event_000_mouse \
  --rgb-dir \
    event_samples/event_000_mouse/rgb \
  --depth-dir \
    event_samples/event_000_mouse/depth \
  --pose-dir \
    event_samples/event_000_mouse/poses_official_candidate \
  --pose-validation-review \
    event_samples/event_000_mouse/pose_validation_official_candidate/static_validation_review.json \
  --propagation-review \
    event_samples/event_000_mouse/propagated_grasp_official_candidate/propagation_visual_review.json \
  --calibration \
    event_samples/event_000_mouse/calib/camera2.npz \
  --mask-dir \
    event_samples/event_000_mouse/object_masks_manual_candidate
```

成功结果：

```text
wrote 4 HUG samples
```

## 27.4 使用真实 Dataset 读取

```bash
PYTHONPATH=.:src python - <<'PY'
from src.dataloader.grasp_dataset import GraspDataset

dataset = GraspDataset(
    dataset_path="data/das_hug/event_000_mouse",
    samples_filename="samples.txt",
)

print("dataset length:", len(dataset))
for index in range(len(dataset)):
    sample = dataset[index]
    print(index, sample["stem"])
PY
```

## 27.5 最终可视化与数值验证

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python tools/validate_hug_dataset_visuals.py \
  data/das_hug/event_000_mouse
```

最终 4 个样本均满足：

```text
query_in_image=true
MANO median reprojection error=0 px
MANO p90 reprojection error=0 px
nearest point-cloud distance=0～3.2 mm
```

# 28. 小样本过拟合、推理与预测可视化

本节记录当前事件已经完成的训练与推理验证。

## 28.1 训练配置

专用配置：

```text
configs/examples/train_event_000_mouse_smoke.yaml
configs/examples/train_event_000_mouse_overfit.yaml
```

核心设置：

```text
train_dataset_path = data/das_hug/event_000_mouse
val_dataset_path = data/das_hug/event_000_mouse
train_samples_filename = samples.txt
val_samples_filename = samples.txt
batch_size = 4
num_workers = 0
dropout = 0
weight_decay = 0
steps = 3000
warmup_steps = 100
```

训练集与验证集故意使用相同的 4 个样本，因为该实验只验证模型能否记忆数据，不评估泛化能力。

## 28.2 训练入口

正确：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.train \
  --config-path configs/examples/train_event_000_mouse_overfit.yaml
```

错误：

```bash
python src/train.py
```

直接运行文件会触发：

```text
ImportError: attempted relative import with no known parent package
```

## 28.3 训练结果

3000 步完成，最终验证指标：

```text
val_loss    = 0.337208
val_loss_v  = 0.232360
val_loss_3d = 0.005242
```

总损失关系：

\[
L = L_v + 20L_{3d}
\]

检查点：

```text
outputs/event_000_mouse_overfit/checkpoints/
├── step_0000500.pt
├── step_0001000.pt
├── step_0001500.pt
├── step_0002000.pt
├── step_0002500.pt
├── step_0003000.pt
└── last.pt
```

训练过程中没有出现 NaN、Inf 或 checkpoint 保存失败。

## 28.4 推理阶段的 pcl_rgb 问题

首次推理报错：

```text
AssertionError: use_rgb=True requires rgb_pcl
```

原因：

```text
GraspDataset 已返回 pcl_rgb
训练代码也传入 pcl_rgb
但 src/inference.py 的 model.sample() 漏传 pcl_rgb
```

当前模型配置：

```yaml
pcl_use_rgb: true
```

因此调用必须包含：

```python
pcl_rgb=(
    batch["pcl_rgb"].to(device, non_blocking=True)
    if "pcl_rgb" in batch
    else None
),
```

该修复已经直接固化在 `src/inference.py`。一次性补丁脚本和补丁前备份已经清理；修复不改变数据或 checkpoint，因此不需要重新训练。

## 28.5 推理命令

```bash
rm -rf data/das_hug/event_000_mouse/grasp_pred

PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.inference \
  --checkpoint-path outputs/event_000_mouse_overfit/checkpoints/last.pt \
  --dataset-path data/das_hug/event_000_mouse \
  --batch-size 4 \
  --no-use-ema
```

当前结果：

```text
4 个样本单批推理成功
warmup batch elapsed ≈ 599.9 ms
≈ 149.97 ms/sample
```

推理出现过：

```text
Mismatch dtype between input and weight
```

这是 bf16 输入与 float 归一化权重导致无法使用 fused 实现的性能警告，不是本次推理失败或预测偏差的主要原因。

## 28.6 交互式预测可视化

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.visualize_predictions \
  --dataset-path data/das_hug/event_000_mouse
```

viser 服务：

```text
http://localhost:8080
ws://localhost:8080
```

说明：

```text
该工具是持续运行的交互式服务器
默认不会保存静态预测图片
终端重复打印 Visualizing 是前端刷新/切换样本
Ctrl+C 和 KeyboardInterrupt 是正常关闭
```

## 28.7 GT 图与网页预测手为什么不同

`dataset_validation_pretty` 展示的是 GT：

```text
GT landmarks_3d
→ camera_K 投影
→ GT landmarks_2d
```

因此重投影误差可以是 `0 px`。

viser 网页展示的是 flow matching 模型从随机噪声经过 50 个采样步骤得到的预测手。两者不是同一对象，所以预测可能存在轻微偏差。

当前人工检查结论：

```text
预测手整体位于鼠标附近
手掌方向与抓取逻辑基本合理
未出现明显镜像、翻转或大尺度错位
局部手指和手掌存在轻微偏差
作为端到端流水线过拟合验证可以接受
```

因此：

```text
overfit_training = completed
inference = pass
overfit_visual_review = pass
overfit_test = pass
ready_for_training = true
production_ready = false
```

# 29. 文档与产物管理规则

1. GitHub 风格精简说明使用 `README_DAS_EGO_HUG_GITHUB.md`。
2. 本文件作为完整技术记录，不用精简版替代。
3. HUG 原始 README 不删除、不覆盖。
4. `sample_event_000_mouse_manifest.json` 与本文件中的状态应同步。
5. 所有 pose、propagation、人工/SAM3 Mask、condition、Dataset review JSON 均为审计证据，不删除。
6. 不删除完整 MCAP、审计 MCAP、`pose.txt`、RGB、Depth、Calib 和 `frames.jsonl`。
7. 原始 `prediction_raw.npz`、`metric_fit_multijoint.npz` 和 `metric_fit_multijoint_hug.npz` 同时保留。
8. 旧 `poses_unverified/`、旧 `propagated_grasp/` 只能作为历史结果，不能用于正式打包。
9. `final_annotations.json`、4 个 `.pkl`、`samples.txt`、验证图片和报告是首批成功样本的核心证据。
10. 训练配置、`outputs/event_000_mouse_overfit/checkpoints/` 和 `grasp_pred/` 应保留。
11. 修改位姿链后，静态点、传播、condition point、pkl 和训练结果全部失效。
12. 修改 Mask 或切换人工/SAM3 `mask_dir` 后，condition point、annotation、pkl 和训练结果全部失效。
12A. `object_masks_manual_candidate/` 和 `object_masks_sam3_candidate/` 同时保留，禁止互相覆盖。
13. 修改 MANO schema、归一化或 6D 旋转逻辑后，pkl、过拟合和推理结果全部失效。
14. 当前 `ready_for_training=true` 只适用于继续扩展数据与实验，不代表生产精度。

# 30. 当前首批成功产物树

```text
configs/
├── train_event_000_mouse_smoke.yaml
└── train_event_000_mouse_overfit.yaml

tools/
├── annotate_object_masks.py
├── annotate_object_masks_sam3.py
├── build_final_annotations.py
├── convert_metric_fit_for_hug.py
├── das_ego_to_hug.py
└── validate_hug_dataset_visuals.py

local_models/sam3/
├── model.safetensors
└── Transformers 配置与 tokenizer 文件

event_samples/event_000_mouse/
├── final_annotations.json
├── condition_point_report.json
├── condition_point_review/
├── object_masks_manual_candidate/
│   ├── 000990_camera2.png
│   ├── 001010_camera2.png
│   ├── 001020_camera2.png
│   ├── 001030_camera2.png
│   └── mask_annotation_report.json
├── sam3_single_test/
│   ├── 001030_camera2_mask.png
│   └── 001030_camera2_preview.jpg
├── object_masks_sam3_candidate/        # 运行批量脚本后生成
│   ├── *_camera2.png
│   ├── mask_annotation_report.json
│   └── previews/
└── mano_candidates/001085/metric_alignment_multijoint/
    ├── metric_fit_multijoint.npz
    └── metric_fit_multijoint_hug.npz

data/das_hug/event_000_mouse/
├── g000_000990.pkl
├── g000_001010.pkl
├── g000_001020.pkl
├── g000_001030.pkl
├── samples.txt
├── dataset_validation/
├── dataset_validation_pretty/
│   ├── *_input224.png
│   ├── *_review.png
│   ├── *_hand_zoom.png
│   ├── all_samples_contact_sheet.png
│   └── dataset_validation_pretty_report.json
└── grasp_pred/

outputs/event_000_mouse_overfit/
├── config.yaml
└── checkpoints/
    ├── step_0000500.pt
    ├── step_0001000.pt
    ├── step_0001500.pt
    ├── step_0002000.pt
    ├── step_0002500.pt
    ├── step_0003000.pt
    └── last.pt
```

# 31. 当前最终结论

```text
首个 DAS-Ego 鼠标抓取事件已经完成：

MCAP → RGB-D → HaMeR → 米制 MANO
→ 官方位姿审计 → 静态点验证
→ 无手帧抓取传播 → Object Mask（人工或 SAM 3）
→ condition point → 裁剪与 K 更新
→ 4 个 HUG pkl → Dataset/点云/可视化验收
→ 3000 步过拟合 → checkpoint 推理 → viser 可视化

所有原有关键代码入口均已跑通。当前正式 4 样本仍基于人工 Mask；SAM 3 已完成 `001030` 单帧本地推理，`score=0.9492`，并新增兼容原下游格式的批量工具。批量替换前仍需完成 4 帧预览审核、condition point 重建和 Dataset 验收。预测存在轻微偏差，但人工认为作为流水线验证可以接受。

overfit_test = pass
ready_for_training = true
production_ready = false
```

下一步不再继续围绕这 4 个样本反复调试，而应扩大事件规模、建立数据划分和质量控制体系，再进行正式训练与泛化评估。


---

# 32. 最新常见问题与排查

## 32.1 `bash: final_annotations: 没有那个文件或目录`

错误：

```bash
--annotations event_samples/event_000_mouse/<final_annotations>.json
```

尖括号是文档占位符，Bash 会把 `<` 当成重定向。应使用真实文件：

```bash
--annotations event_samples/event_000_mouse/final_annotations.json
```

## 32.2 MANO 文件缺少 `hand_pose (15,3)`

原拟合保存的是：

```text
hand_pose_rotmat (15,3,3)
```

使用：

```text
tools/convert_metric_fit_for_hug.py
```

生成轴角兼容副本。

## 32.3 验证脚本得到 15000 px 和 150 m

原因是把 `[u,v,depth_m]` 当成 XYZ。按相机内参反投影即可。

## 32.4 `python src/train.py` 相对导入失败

使用：

```bash
python -m src.train
```

## 32.5 推理报 `use_rgb=True requires rgb_pcl`

`pcl_use_rgb=true` 时必须把 `batch["pcl_rgb"]` 传给 `model.sample()`。

## 32.6 `visualize_predictions` 不生成 JPG

它是 viser 交互式服务器，浏览器访问 `http://localhost:8080`；默认不导出静态图。

## 32.7 GT 图片很准但网页预测有偏差

GT 图片检查标签内部一致性；网页显示模型预测。轻微偏差不矛盾。

## 32.8 SAM 3 从 Hugging Face 下载时报 403

`facebook/sam3` 是受限模型。当前项目可通过 ModelScope 把模型保存到：

```text
local_models/sam3/
```

运行时使用 `local_files_only=True`，不再访问 Hugging Face。只有 `model.safetensors` 还不够，目录中还必须保留 `config.json`、processor 和 tokenizer 等配置文件。

## 32.9 SAM 3 为什么保留人工标注入口

文本提示在当前鼠标帧上表现很好，但不同物体、遮挡和复杂背景可能出现漏分割或错分割。人工方法用于：

```text
自动结果失败时回退
对新物体建立少量参考真值
计算 IoU / Dice 抽检自动标注质量
处理文本难以区分的同类物体
```

因此两种方法并存，而不是删除人工工具。
