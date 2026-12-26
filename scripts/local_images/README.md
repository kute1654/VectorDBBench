# 本机运行 Milvus 和 Pinecone Local

本目录供 /home/VectorDBBench 所在的 Linux amd64 实验容器使用。本机已完成镜像下载和解包。客户端依赖本项目 Python 环境、requests、PyMilvus 和 Cohere 100k 三份数据文件。脚本使用 Bash、flock、setpriv、curl 和项目的 CPU 绑定工具，以当前容器的 root 启动，服务降权到 nobody。服务可能监听容器内全部接口，请保持测试网络隔离，不要对外发布端口。

## 已有镜像

```bash
cd /home/tmp/vdb_local
sha256sum -c SHA256SUMS
cd /home/VectorDBBench
scripts/cpu_isolation/pin layout
bash scripts/local_images/run.sh milvus
bash scripts/local_images/run.sh pinecone_local
```

两条命令依次执行。每次启动一个进程，验证端口和健康状态，核对服务 CPU 亲和性，执行 compare.sh 并在退出时停止本次进程。运行脚本固定 VDB_DB_CORES=9。结果路径打印在控制台并写入镜像目录下的时间戳日志。检查服务日志、结果目录中的 complete 及两个逐请求跟踪文件。Milvus v2.5.4 关闭内嵌 etcd 时观察到 CloseEtcdClient 报 context canceled，启动脚本已禁用该进程的 core 文件，运行脚本会报告非零退出码。退出异常需要结合 complete 和时间戳判断，不能忽略测量期的错误。

- Milvus 用镜像内的 Standalone 进程、内嵌 etcd、RocksMQ 和本地存储。数据目录为 run/milvus/state。保留现有实例的数据文件，每轮只清理自身随机集合。
- Pinecone 用旧版单索引模拟器 run/engine。固定回环地址 5081，独立 namespace，内存数据随退出释放。控制面 run/control 随镜像保留，压测不调用它。客户端禁用系统代理和持久连接，避免模拟器在长批次写入期间关闭连接。线上 pinecone 入口仍要求独立 HTTPS 端点和在线组配置。
- 每库运行实验 1 与实验 3 的 label_0.5p，预热 10 秒，采集 60 秒，并发 16，单轮。Milvus 基准参数 16/100/100。模拟器的索引参数留空。只作冒烟对照。

复核时将两个结果目录的 points.jsonl 传给 audit.py。脚本校验时间窗口、数据摘要、测试协议、查询延迟、吞吐和召回，并对共同查询 ID 先按 ID 汇总再等权平均。以下命令使用本次已完成的运行目录。

```bash
cd /home/VectorDBBench
python scripts/local_images/audit.py /tmp/local-comparison.csv \
  ../results/VectorDBBench/fair_runs/f89f5cca1e2345169c7de7a99a0ae8da/points.jsonl \
  ../results/VectorDBBench/fair_runs/28a1a270f7ab43949da05333eb966cbe/points.jsonl
```

## 离线迁移和重新准备镜像

已有目录下 oci 存放镜像布局，三个 tar 为 docker load 格式，SHA256SUMS 记录归档摘要。本机没有 Docker 守护进程，未实际执行导入。有 Docker 的机器可逐个执行以下命令。

```bash
cd /home/tmp/vdb_local
sha256sum -c SHA256SUMS
docker load -i milvus.tar
docker load -i pinecone-local.tar
docker load -i pinecone-index.tar
```

如需重新下载，在全新目录执行以下命令。准备脚本从 Docker Hub 和 GHCR 拉取固定摘要的镜像，核对清单、配置和各层的 SHA-256，解包指定程序并校验归档中未压缩层的 diff_id。需要 Python 3.12 以上和网络。已有 run 目录时直接使用上面的运行命令。

```bash
cd /home/VectorDBBench
export VDB_IMAGES=/home/tmp/vdb_local_fresh
bash scripts/local_images/prepare.sh
```

## 复核低吞吐

```bash
cd /home/VectorDBBench
bash scripts/local_images/run.sh milvus diagnose
bash scripts/local_images/run.sh pinecone_local diagnose
bash scripts/local_images/run.sh milvus stable
```

每条命令预热 5 秒、测量 15 秒、单轮，适合排查变量。每库仅创建一个集合或 namespace，按顺序查询无过滤和 label_0.5p，每个场景尝试所有读取模式。运行中每秒用 psutil 记录服务与客户端的累计 CPU 时间。服务端日志和 CPU 数据在镜像目录，以服务名与启动时间命名。CPU 差分除以采样时长得到每秒 CPU 秒数，18 个逻辑 CPU 的理论上限为 18。

- Milvus 的 diagnose 按 Strong、Session、Bounded 顺序覆盖查询一致性，集合保持 Strong。stable 只在本次启动时将 dataCoord.compaction.enableAutoCompaction 设为 false，避免自动合并改变索引。两次启动各建一张表，不把不同构建的结果合并计算中位数。
- Pinecone Local 的 diagnose 依次测试 HTTP close 和 keep-alive-reconnect。写入保持 close。查询进程各自独享一个 requests.Session。模拟器在无限制复用时出现过连接重置，所以复用模式每 32 次调用或 8 秒回收一次连接池，先到者为准。keep-alive 遇错直接退出，keep-alive-reconnect 只在查询出现 ConnectionError 时重连一次，耗时计入延迟，reconnects_including_warmup 含预热和首次试查。二次失败仍报错。若更换版本，先核验响应是否允许复用连接。
- 单独跑与 VectorDBBench 默认 Milvus 读一致性相同的 60 秒静态基准可执行 `bash scripts/local_images/run.sh milvus session`。不加第二个参数仍复现原先的 Strong 方案。写读混合实验只允许 Milvus Strong，读写分属不同进程，Session 无法保证读进程看见写进程的最新确认批次。

已有服务也可以给 fair_suite.py 的 plan 或 run 指定 `--milvus-consistency Strong Session Bounded`，或给 pinecone_local 指定 `--pinecone-local-connection close keep-alive-reconnect`。请同时显式选择静态场景 `--experiments 1 3`。结果中的 read_mode 参与汇总分组与绘图，跟踪文件名包含该值。旧版无 read_mode 的历史结果按当时真实设置映射为 Strong 或 close。

多模式复核入口是 `python scripts/local_images/check_modes.py 输出.csv 结果目录/points.jsonl --cpu 服务名-时间戳.samples.csv`。每次传入同一个库的一次完整诊断，省略 --cpu 可只核对逐请求数据。脚本检查索引标识、时窗、请求数、查询覆盖、吞吐、延迟和召回，再计算该库各模式在共同查询 ID 上的等权召回。原有 audit.py 仅适用于两库各单模式的静态运行。
