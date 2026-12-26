# VectorDBBench 宿主机 CPU 隔离

仅适配本机 32 核、64 线程的拓扑。宿主机需要 Python 3.8+、systemd 249 或以上、统一 cgroup v2、支持 cpuset 分区的内核、本机 rootful Docker 使用 systemd 驱动。运行前与其他用户约定时间，普通任务可用物理核会降至 16 个。请先停掉旧容器中正在测试的数据库和压测进程，避免 CPU 亲和性被内核调整。脚本不会代停服务或迁移数据。

默认使用 [16 并发校准结果](../../../results/VectorDBBench/cpu_calibration/报告.md) 选出的 9+7。自动选核时以预检结果和容器内 pin layout 输出为准。

| 任务 | 物理核数 | CPU 编号 |
|---|---:|---|
| 专用实验容器 | 16 | 0-15,32-47 |
| 其中数据库 | 9 | 0-8,32-40 |
| 其中压测客户端 | 7 | 9-15,41-47 |
| 其他用户和普通服务 | 16 | 16-31,48-63 |

## 宿主机操作

将本目录复制到宿主机仅管理员可写的路径，核对脚本后执行。请勿直接以 root 运行其他用户可替换的脚本。

```bash
./vdb-cpu plan
sudo ./vdb-cpu check --cores auto
# 按上一步输出执行 install --cores 对应编号，成功后再查看状态
sudo /usr/local/sbin/vdb-cpu status
```

auto 仅读取当前 cgroup 的 cpuset.cpus，避开已有显式限制的物理核及同核线程，不检查已停止的容器、未来任务或进程级 taskset。请先核对其他用户的约定和运行计划。若输出选择 16-31，则执行 `sudo ./vdb-cpu install --cores 16-31`。安装再次检查冲突。

安装会创建 /usr/local/sbin/vdb-cpu 和 /etc/systemd/system 下的 vdbbench.slice、vdb-cpu.service。先建立空分区，再启动容器。服务在开机时先于 Docker 尝试恢复，失败不会阻塞其他用户的 Docker。每次重启、CPU 上下线和正式测试前后都要重新 verify。若失败请暂停实验，查看 sudo journalctl -u vdb-cpu.service -b。不要强制覆盖已有 CPU 分区。

专用容器要在创建时指定父 slice。下面的示例需要把 IMAGE 换成具备项目依赖的本地镜像，把 WORKSPACE 换成宿主机上准备好的独立实验目录，目录中应包含 VectorDBBench、数据集、数据库程序和专用数据目录。原容器的可写层、环境变量和未挂载文件不会自动复制。不要让两个数据库进程同时打开同一数据目录。

```bash
sudo docker run -d --name vdb-exp --cgroup-parent=vdbbench.slice \
  --cgroupns=private --memory=96g --memory-swap=96g \
  --mount "type=bind,src=${WORKSPACE:?},dst=/home" \
  --workdir /home/VectorDBBench --entrypoint /bin/sleep "${IMAGE:?}" infinity
sudo /usr/local/sbin/vdb-cpu verify vdb-exp
sudo docker exec -it vdb-exp bash
```

使用 Compose 时在实验服务设置 cgroup_parent: vdbbench.slice 和 mem_limit: 96g，并保持私有 cgroup 命名空间。若使用已有部署，请在原部署配置中保留所有必要的挂载和环境变量。无需使用 --cpus，也无需另设 --cpuset-cpus。分区内只运行一个实验容器，不在该容器内运行 IDE 或其他用户的任务。

## 容器内操作

以下以已有 MyScaleDB 路径为例，在第一个终端前台启动数据库，在第二个终端通过 docker exec 进入相同容器执行压测。受控组需要服务与客户端共享回环地址、PID 可见性和 96 GiB 容器内存预算。内存预算包含客户端。

```bash
cd /home/VectorDBBench
scripts/cpu_isolation/pin db /home/MyScaleDB/build/programs/clickhouse server --config-file /home/tmp/msdb/config.xml
```

```bash
cd /home/VectorDBBench
ps -eo pid,comm,args | grep '[c]lickhouse'
scripts/cpu_isolation/pin layout
(set -C; scripts/cpu_isolation/pin profile > msdb.json)
```

将 msdb.json 的 server_pids 改为容器内实际服务 PID 列表，填写版本和存储，确认专用部署后再将 exclusive 设为 true。重启后重新核对 PID。若数据库自行修改线程亲和性，须先调整数据库配置并通过 fair_suite 校验。pin 只对启动的进程及继承其亲和性的子进程生效。

## 使用校准结果

`pin` 读取同目录的 allocation.json。启动数据库和客户端都使用该入口。容器内的启动命令沿用上节的例子。客户端自动设置 FAIR_CH_MAX_THREADS 为数据库逻辑核数，用于 fair_clients.py 的 CK、MS 和 MSDB 向量连接。pin profile 只生成模板，尚需核对服务器 PID、存储和版本。用以下方式查看实际分配。

```bash
scripts/cpu_isolation/pin layout
scripts/cpu_isolation/pin db python -c 'import os; print(sorted(os.sched_getaffinity(0)))'
scripts/cpu_isolation/pin client python -c 'import os; print(sorted(os.sched_getaffinity(0)))'
```

可在两个终端分别设置 VDB_DB_CORES 覆盖默认物理核数，客户端自动取其余物理核。切换配额须重新启动本次数据库和客户端，重新生成 profile。不要只改一端。复现本次独立实例校准见[方法与命令](../../../results/VectorDBBench/cpu_calibration/复现说明.md)。

## 复核 12+2 和 12+4

此节是独立的固定 12 核长测。启动数据库、生成 profile 时也要在对应终端先执行 `export VDB_DB_CORES=12`。capacity.py 强制使用此布局。

先按补实验说明准备数据和真值。以下命令使用现有 fair_suite，创建和清理临时表，每个配置跑 3 轮，每轮预热 10 秒并测量 60 秒。每次对照固定数据库 12 核和 16 路查询，客户端分别使用 2 核、4 核。可用 --reverse 反转顺序排查热机影响。请把校准目录与正式汇总分开。

```bash
python scripts/cpu_isolation/capacity.py --profile msdb.json --exp 1
python scripts/cpu_isolation/capacity.py --profile msdb.json --exp 4
```

查看各次 fair_runs 子目录的 capacity.json。cpu_avg_pct 是测量窗口内客户端逻辑 CPU 平均忙碌比例，busiest_cpu_pct 是最忙逻辑 CPU 的窗口平均值，包含系统活动。avg_outstanding 为 QPS × 平均毫秒 / 1000，包含客户端等待和解析时间。接近 16 只说明查询循环保持繁忙。混合组还应核对 rate_ok 和 actual_rate。

若 2 核到 4 核的 QPS 和 P99 差异落在重复测量的自然波动内、CPU 有余量且写入达标，支持采用 4 核。若差异明显，不能由此断定 4 核已足够。可另做固定数据库 8 核、客户端 4 核与 8 核的对照，保持总预算并单独标注数据库核数。要直接验证 12 核数据库搭配更多客户端核心，需要额外的独占核或独立压测机。不同 CPU 预算的结果分开报告。校准只覆盖所选数据和工作负载。

## 回滚与限制

先正常关闭数据库、退出压测，再在宿主机执行以下命令。若使用自动重启策略，先防止旧容器在撤销分区后自动启动。

```bash
sudo docker stop vdb-exp
sudo /usr/local/sbin/vdb-cpu remove
cat /sys/fs/cgroup/cpuset.cpus.effective
```

移除操作拒绝有子组或任务的分区，保留容器、挂载和数据。对原有进程手工设置的 taskset 掩码，必要时单独恢复。已停止的实验容器以后如需启动，先重新安装隔离服务。

普通用户无法靠 taskset 越过有效 cpuset。拥有 root、Docker 管理权限或等效权限的用户仍可调整分区或在其中启动任务。脚本不迁移硬件中断，不修改 GRUB、irqbalance 或其他容器配置。CPU 0 可能有额外内核活动，内存带宽、缓存、功耗和磁盘也仍共享。CPU 独占不能消除全部噪声。

参考 [Linux 5.15 cpuset 分区](https://docs.kernel.org/5.15/admin-guide/cgroup-v2.html#cpuset) 和 [Docker run](https://docs.docker.com/reference/cli/docker/container/run/)。
