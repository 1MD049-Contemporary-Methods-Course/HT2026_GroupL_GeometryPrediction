# 自拍视频实验（E5）操作说明：从拍完视频到把结果推到 GitHub

本文写给负责自拍视频的组员，按顺序照做即可。整个流程大约需要：上传 10 分钟，预处理 1 分钟，GPU 排队加运行通常 10–30 分钟，出图 1 分钟，再加上写 README 和推送 GitHub 的时间。

做什么：把一段手机视频切成帧，交给项目里已经装好的四个模型（π3、DVLT、ZipMap、LingBot-Map），每个模型都会预测每一帧的相机位姿、深度和点云。视频没有真值（GT），所以不算准确率，只做三项不需要真值的检查：
1. **回环误差**：视频起点和终点在同一位置，重建出来的首尾相机离得越近，说明漂移越小；
2. **模型间一致性**：四个模型的轨迹、深度对齐后互相比较；
3. **点云渲染图**：从同一个虚拟视角看四个模型的点云。

最后把 CSV 表格和图片（不包括视频本身）提交到组里的 GitHub 仓库 `results/e5/`。

---

## 0. 开始前需要准备

| 需要 | 怎么确认 / 获取 |
|---|---|
| UPPMAX 账号，并且已加入项目 `uppmax2026-1-299` | 登录 Pelle 后运行 `groups`，输出里要有 `uppmax2026-1-299`。没有的话在 SUPR 上申请加入项目。 |
| 能登录 Pelle | `ssh <你的用户名>@pelle.uppmax.uu.se`（UPPMAX 密码 + UPPMAX 的 TOTP 动态码，不是 SUPR 密码） |
| 对 GitHub 仓库有写权限 | 仓库：https://github.com/1MD049-Contemporary-Methods-Course/HT2026_GroupL_GeometryPrediction 。没有权限的话请仓库所有者把你加为 collaborator；或者 fork 后提 PR。 |
| 自己电脑上有 `git` 和 `scp` | Windows 10/11 的 PowerShell 自带 `scp`；macOS / Linux 也自带。 |

模型环境和权重已经装在 `/proj/uppmax2026-1-299/jimcai/task3/` 下，**对你是只读的**：可以直接用，但不能写入。所有输出都放到你自己的目录（见第 2 步）。

下文中 `<user>` 代表你的 UPPMAX 用户名，`<scene>` 代表你给场景起的短名字（只用字母、数字、下划线，例如 `atrium`）。

---

## 1. 拍视频（如果已经拍好，对照检查一下）

要求：

- **横屏**，只用 1× 主摄，中途不要切换镜头或变焦。
- 关掉视频防抖、HDR、电影模式；拍之前长按屏幕锁定对焦和曝光。
- 主视频 2–4 分钟，**边走边拍**（相机要有平移，别站在原地转），慢走，转身要慢。
- **最后回到起点，朝向和开始时一样**，回环误差就是靠这个算的。
- 场景静止，避免拍到人，尤其是人脸：渲染图会放进公开仓库。
- 可选：用卷尺量两三段距离（门宽、桌长），记下来，以后可以检查尺度。

拍完在电脑上看一遍，确认画面清楚、没有大段对着地面或天花板。顺便记下：地点、日期、视频文件名、量过的距离。第 8 步写 README 时要用。

---

## 2. 把视频传到 Pelle

在**自己的电脑**上执行（把 `<user>` 和文件名换成自己的）：

```bash
# 在 Pelle 上建立自己的工作目录
ssh <user>@pelle.uppmax.uu.se "mkdir -p /proj/uppmax2026-1-299/<user>/task3_video/video"

# 上传视频（iPhone 的 .MOV / HEVC 格式可以直接用，不用转换）
scp IMG_1234.MOV <user>@pelle.uppmax.uu.se:/proj/uppmax2026-1-299/<user>/task3_video/video/
```

4K 视频一分钟大约 300–400 MB，上传可能要几分钟。

---

## 3. 在 Pelle 上取代码、设置环境

登录 Pelle：`ssh <user>@pelle.uppmax.uu.se`，然后执行：

```bash
W=/proj/uppmax2026-1-299/<user>/task3_video
cd $W
git clone https://github.com/1MD049-Contemporary-Methods-Course/HT2026_GroupL_GeometryPrediction.git repo
```

（仓库是公开的，clone 不需要登录。）

之后**每次重新登录 Pelle**，都要先执行下面这段，设置环境：

```bash
W=/proj/uppmax2026-1-299/<user>/task3_video
module load Python/3.12.3-GCCcore-13.3.0
source /proj/uppmax2026-1-299/jimcai/task3/envs/geo/bin/activate
export T3_WORK=$W          # 告诉脚本：数据和结果都写到你自己的目录
cd $W/repo/eval
```

`T3_WORK` 很重要：不设置的话，脚本会试图写到别人的目录，然后报 `Permission denied`。

---

## 4. 预处理：视频 → 模型输入

还在 `$W/repo/eval` 目录里，执行：

```bash
python prepare_video.py --video $W/video/IMG_1234.MOV --name <scene> --start 1 --end 1
```

- `--start 1 --end 1`：去掉开头、结尾各 1 秒（按下录制键时的抖动）。如果开头或结尾还有别的无关内容，就把数字调大。
- 默认每秒取 5 帧，最多 512 帧（`--fps`、`--max-frames` 可以改；512 是四个模型在 H100 上都跑得动的上限，见 `results/e2`）。

输出示例（3 分钟视频）：

```
...IMG_1234.MOV: 3840x2160, 30.00 fps, 5400 frames (180.0 s)
taken 512 frames (2.86 per s), 3 look blurry (...); kept anyway
own/<scene>/full: 512 frames, img_518 518x294, img_504 504x280 -> .../data/clips/own/<scene>__full.npz
own/<scene>/n064: 64 frames, ...
contact sheet: .../data/clips/own/<scene>_contact.jpg
```

生成两个片段：

- `full`：整段视频均匀取帧，四个模型都跑；
- `n064`：从 `full` 里再均匀取 64 帧，作为小规模对照。

**检查缩略图**：在自己电脑上下载缩略图看一眼（64 帧拼成一张），确认画面方向正确、帧内容正常：

```bash
scp <user>@pelle.uppmax.uu.se:/proj/uppmax2026-1-299/<user>/task3_video/data/clips/own/<scene>_contact.jpg .
```

如果提示 `portrait`（竖屏），最好重新横屏拍。实在不行就加 `--allow-portrait`，但会更慢、更占显存。

---

## 5. 提交 GPU 任务：四个模型各一个

还在 `$W/repo/eval` 里（必须在这个目录提交，并且已经 `export T3_WORK`）：

```bash
sbatch predict_video.sbatch pi3     e5
sbatch predict_video.sbatch dvlt    e5
sbatch predict_video.sbatch zipmap  e5
sbatch predict_video.sbatch lingbot e5 --lingbot-kf 2
```

- 每个任务申请一张 H100，最长 45 分钟。实际运行只要几分钟，大部分时间在排队。
- `--lingbot-kf 2`：LingBot-Map 每隔一帧取一个关键帧，能避免长序列漂移（见 `results/e4`）。
- 任务结束或失败时，系统会发邮件到你在 SUPR 登记的邮箱。

查看进度：

```bash
squeue -u $USER                                   # PD = 排队中，R = 运行中，消失 = 结束
sacct -u $USER --starttime today --format=JobID,JobName,State,Elapsed
tail -n 20 t3video_<任务号>.out                    # 日志就在 eval/ 目录里
```

每个模型的日志最后几行应该类似：

```
own/<scene>/full: n=512 ...s ...GB depth(512, 294, 518) median ...
own/<scene>/n064: n=64 ...
```

预测结果保存在 `$W/runs/e5/<模型>/own/` 下，每个片段一个 `.npz`。这些文件很大，**留在 Pelle 上，不要传到 GitHub**。

---

## 6. 无 GT 评估和出图

四个任务都显示 `COMPLETED` 后（登录节点上就能跑，用 CPU，约 1 分钟）：

```bash
python eval_video.py --exp $W/runs/e5 --name <scene> --out $W/repo/results/e5 --ply
```

`results/e5/` 下会生成：

| 文件 | 内容 |
|---|---|
| `metrics_video.csv` | 每个片段 × 每个模型一行；各列含义见 `eval/eval_video.py` 开头的说明 |
| `trajectories.png` | 俯视相机轨迹，所有模型对齐到 π3；圆点是起点，方块是终点 |
| `clouds_full.png`、`clouds_n064.png` | 四个模型的点云，同一个虚拟相机 |
| `ply/*.ply` | 彩色点云，可以下载到本地用 MeshLab / CloudCompare 打开查看。**不要提交到 GitHub**（文件太大） |

几列主要指标怎么读：

- `loop_gap_rel`：首尾相机距离 ÷ 轨迹总长。越接近 0 漂移越小；超过 0.1 说明漂移明显。
- `loop_rot_deg`：首尾相机的朝向差（度），越接近 0 越好。前提是拍摄时确实回到了起点、朝向相同。
- `ate_vs_ref_rel`、`rot_vs_ref_deg`、`depth_absrel_vs_ref`、`depth_d125_vs_ref`：和参考模型（π3）的一致程度，**不是准确率**。两个模型可能同样错。
- `infer_s`、`peak_mem_gb`：推理时间和显存峰值。

如果某个模型因为显存不足（OOM）没有输出，`eval_video.py` 会提示并跳过它，其余模型照常出结果。

---

## 7. 把结果拿回自己的电脑

GitHub 推送建议在自己电脑上做（Pelle 上没有你的 GitHub 登录信息）。在自己的电脑上：

```bash
git clone https://github.com/1MD049-Contemporary-Methods-Course/HT2026_GroupL_GeometryPrediction.git
cd HT2026_GroupL_GeometryPrediction
mkdir -p results/e5
scp "<user>@pelle.uppmax.uu.se:/proj/uppmax2026-1-299/<user>/task3_video/repo/results/e5/*.{csv,png}" results/e5/
```

如果之前已经 clone 过，就先 `git pull`，不用重新 clone。

PowerShell 不认识 `*.{csv,png}` 这种写法，就分两次下载：`.../e5/*.csv` 和 `.../e5/*.png`。

想看 3D 点云的话，`ply/` 也可以下载到本地，但别放进仓库目录里。

---

## 8. 写 `results/e5/README.md`

在 `results/e5/` 里新建 `README.md`，格式参考 `results/e1/README.md`，**用英文写**（仓库内容统一用英文）。**不要写人名**，作者署名由组里在做幻灯片时统一决定。模板：

```markdown
# E5: own course-scene video (no ground truth)

Filmed <date> at <place>, <phone model>, <resolution> <fps> fps, <duration> s, landscape, 1x lens,
stabilisation off. Path: <short description, e.g. one loop around the atrium, ending at the start>.
Measured distances (optional): <door width 0.90 m, ...>.

Processed with `eval/prepare_video.py --fps 5 --max-frames 512 --start 1 --end 1`
(<N> frames, 518x294 / 504x280), `eval/predict_video.sbatch` on one H100 per model
(LingBot-Map with keyframe interval 2), `eval/eval_video.py` (reference model: pi3).
Raw predictions stay on Pelle.

![trajectories](trajectories.png)
![clouds](clouds_full.png)

## Results

<table copied from metrics_video.csv: model, loop_gap_rel, loop_rot_deg, ate_vs_ref_rel, depth_absrel_vs_ref, infer_s, peak_mem_gb>

## Reading

- <which model drifts least / most (loop_gap_rel), and whether that matches the trajectory plot>
- <where the models disagree (ate/depth vs ref), and what is in the frames there (glass, white wall, ...)>
- <anything odd in the point clouds>
```

---

## 9. 提交并推送到 GitHub

在自己电脑上的仓库目录里：

```bash
git status                       # 应该只看到 results/e5/ 下的 csv、png、README.md
git add results/e5
git commit -m "Add E5 own-video results"
git push
```

推送前确认以下文件**没有**被加进去：视频文件、抽出的帧、`.npz`、`.ply`。`git status` 里如果出现这些，就不要 `git add` 它们。

没有推送权限的话：fork 仓库，推到自己的 fork，再在 GitHub 上提 Pull Request；或者直接把 `results/e5/` 打包发给仓库所有者。

推送后告诉组里：结果已经在 `results/e5/`，并说明 Pelle 上的原始文件位置（`/proj/uppmax2026-1-299/<user>/task3_video/`）。

---

## 常见问题

| 现象 | 处理 |
|---|---|
| `Permission denied` 写 `/proj/.../jimcai/...` | 没有 `export T3_WORK=...`，或者是在新开的终端里忘了重新执行第 3 步那段命令。 |
| `T3_WORK: export T3_WORK=... first` | 同上，提交 `sbatch` 之前要先 `export T3_WORK`。 |
| `cannot open ...MOV` | 先在 Pelle 上转码：`module load FFmpeg/7.0.2-GCCcore-13.3.0`，然后 `ffmpeg -i in.MOV -c:v libx264 -crf 18 out.mp4`，再用 `out.mp4`。 |
| 日志里有 `OOM` | 减少帧数重新跑：`prepare_video.py ... --max-frames 256`，然后重新提交那个模型的任务。 |
| 加载权重时报 `OSError` / `LocalEntryNotFoundError` | 共享权重可能被移动或删除了，联系维护 `jimcai/task3` 的人。 |
| 任务一直 `PD` | GPU 正忙，等待即可；`-t` 设得越短越容易排上（例如 `sbatch -t 0:20:00 predict_video.sbatch ...`）。 |
| 轨迹图乱成一团 | 先看缩略图：画面是否太模糊、有没有大段对着白墙或玻璃。可以试 `--fps 3`，或者用 `--start`/`--end` 裁掉坏的片段后重跑。 |
| 想重跑 | 重新执行 `prepare_video.py` 会覆盖同名 `<scene>` 的片段；换一个 `e5b` 之类的实验名就能保留旧结果。 |

不用的东西做完就删：`rm -r $W/runs/e5 $W/data`（只删你自己目录下的）。项目磁盘是全组共用的 1 TB。
