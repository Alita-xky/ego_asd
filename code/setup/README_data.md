# EgoCom 说话人标注 + 训练缓存：存在哪、换租约怎么恢复

## 永久存放（/workspace/ego_asd，换租约不丢）
- `labels_out/<对话>/`：每段对话的标注（63 段）
  - `labels_P<n>.csv`：机位 n 里每张人脸每一帧的状态。speaking（按转写，主标签）、sound（近讲话筒听到声音，含笑声）。
  - `frames_P<n>.csv`：机位 n 每一帧的状态。戴眼镜的人在不在说话；画面外有没有人在说话。
  - `identity.json`：每条人脸轨迹是谁（person / 镜子里的倒影 / 认不出）。
  - `<对话>.rttm`：转写时钟的说话时段。`<对话>_P<n>.rttm`：机位 n 自己时钟的说话时段。
  - `work/`：人脸检测轨迹（含五点关键点）和音频分析结果，每段约 19 MB。训练缓存靠它重建，不用再跑人脸检测。
  - `DONE2`：这段已完整存好。
- `labels_out/_v1/<对话>/`：11-20 第一版标注，用来和新版核对。
- `labels_out/_batch/`：批处理的状态和日志。
- `code.tgz`：全部代码（labels 标注、avsl 框架、setup 部署脚本）。
- `setup/`：部署要用的脚本和下载清单。

## 不永久存放（/scratch，租约结束即删）
- EgoCom 原始视频和音频，约 110 GB，下载约 45 分钟。
- 训练缓存 `avsl_cache/`，约 130 GB。/workspace 只有约 0.8 MB/s，存不下，所以每个租约在本地重新生成。
- Python 环境，重装约 10 分钟。

## 换新租约：一条命令恢复
1. 解开代码：`mkdir -p /scratch/ego_label/code && tar xzf /workspace/ego_asd/code.tgz -C /scratch/ego_label/code`
2. 启动部署，后台运行，日志在 `/scratch/ego_label/deploy.log`：
   `setsid nohup env -i PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash /scratch/ego_label/code/setup/deploy_all.sh > /dev/null 2>&1 < /dev/null &`
3. 部署会依次完成：重装环境和下载数据（同时进行）→ 装 Zhao 和 DOLPHIN → 批处理。批处理里，已有 DONE2 的对话不重新标注，只从 /workspace 拷回标注和 `work/`，再重建训练缓存（每 75 分钟视频约 6 分钟）；没有 DONE2 的对话才从头标注。
4. 全部完成后，`deploy.log` 最后一行是 `DEPLOY_END`。
