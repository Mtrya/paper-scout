---
name: paper-source
description: "从配置的来源发现近期论文与研究博客候选,并获取精读文本。默认论文源是 Hugging Face Papers,博客源通过统一 RSS/Atom 订阅列表拉取。"
user-invocable: true
---

# paper-source

本技能负责研究候选的发现与全文获取。

## 要收集什么

每个候选条目保留足够支撑后续分诊的元数据:

- 标题
- 来源与类型(`paper` 或 `blog_post`)
- 论文 id、文章 id 及其他标识符
- 作者与发布日期
- 摘要或概要片段
- 项目主页、代码仓库、模型卡、数据集卡、引用论文与系列文章等链接(如有)

如果将候选池落盘,写入 `drafts/`(暂存区,可被覆盖)——绝不写入 `runs/`,那里只放持久笔记。

## 通用 RSS/Atom 获取

`scripts/fetch-rss.py` 是所有订阅源共用的零依赖拉取器,支持 RSS 2.0 与 Atom。默认向标准输出写候选 JSON 数组;给 `--output <path>` 时改为把条目合并进该路径的 JSON 数组(按 id 去重,后写的覆盖先写的),批量拉多个源时用它,产物才是一份合法 JSON。`--feed-url` 与 `--source` 必填;`--kind` 默认为 `blog_post`,`--since YYYY-MM-DD` 与 `--limit` 控制时间窗和条数。同一站点有多个官方域名时,用 `--canonical-host` 统一文章 URL 与 id。新网站只需提供这些参数及其筛选、精读规则,不必新增解析器。

## 发现源 A:Hugging Face Papers

用 `hf` CLI 做快速的论文侦查、扫读与筛选,不用于精读。

列出论文:

```bash
hf papers ls --sort trending --limit N
hf papers ls --date YYYY-MM-DD --limit N
hf papers ls --week YYYY-Www --limit N
```

获取论文元数据:

```bash
hf papers info <paper-id>
```

按关键词搜索:

```bash
hf papers search "<query>" --limit N
```

结构化输出更易处理时,使用 `--format json`。

## 发现源 B:研究博客订阅

以下研究博客只保留能稳定解析的 RSS/Atom 源(含科学空间)。全部走同一个 `fetch-rss.py`,批量拉取后与论文池合并进同一份候选列表:

| source id | feed | canonical host |
|---|---|---|
| scientific_spaces | https://spaces.ac.cn/feed | spaces.ac.cn |
| sander_ai | https://sander.ai/feed.xml | sander.ai |
| lilianweng | https://lilianweng.github.io/index.xml | lilianweng.github.io |
| bair | https://bair.berkeley.edu/blog/feed.xml | bair.berkeley.edu |
| raschka | https://sebastianraschka.com/rss_feed.xml | sebastianraschka.com |
| interconnects | https://www.interconnects.ai/feed | interconnects.ai |
| mjbots | https://blog.mjbots.com/index.xml | blog.mjbots.com |
| scaron | https://scaron.info/feeds/all.atom.xml | scaron.info |
| argmin | https://www.argmin.net/feed | argmin.net |
| caseyhandmer | https://blog.caseyhandmer.com/feed.xml | blog.caseyhandmer.com |
| jasonwei | https://www.jasonwei.net/blog?format=rss | jasonwei.net |
| epoch_ai | https://epoch.ai/atom.xml | epoch.ai |
| thegradient | https://thegradient.pub/rss/ | thegradient.pub |
| deepmind | https://deepmind.google/blog/rss.xml | deepmind.google |

批量获取,按上次巡航日期留少量重叠。每次批量先清掉旧候选文件——`--output` 是合并语义,重跑不重置会残留窗口外与已失败源的条目:

```bash
rm -f drafts/blog-rss.json
while IFS='|' read -r source feed host; do
  python3 .agents/skills/paper-source/scripts/fetch-rss.py \
    --source "$source" --feed-url "$feed" --canonical-host "$host" \
    --since YYYY-MM-DD --limit 10 \
    --output drafts/blog-rss.json \
    || echo "skip $source" >&2
done <<'LIST'
scientific_spaces|https://spaces.ac.cn/feed|spaces.ac.cn
sander_ai|https://sander.ai/feed.xml|sander.ai
lilianweng|https://lilianweng.github.io/index.xml|lilianweng.github.io
bair|https://bair.berkeley.edu/blog/feed.xml|bair.berkeley.edu
raschka|https://sebastianraschka.com/rss_feed.xml|sebastianraschka.com
interconnects|https://www.interconnects.ai/feed|interconnects.ai
mjbots|https://blog.mjbots.com/index.xml|blog.mjbots.com
scaron|https://scaron.info/feeds/all.atom.xml|scaron.info
argmin|https://www.argmin.net/feed|argmin.net
caseyhandmer|https://blog.caseyhandmer.com/feed.xml|blog.caseyhandmer.com
jasonwei|https://www.jasonwei.net/blog?format=rss|jasonwei.net
epoch_ai|https://epoch.ai/atom.xml|epoch.ai
thegradient|https://thegradient.pub/rss/|thegradient.pub
deepmind|https://deepmind.google/blog/rss.xml|deepmind.google
LIST
```

单源失败就跳过该源继续,不要因为一条订阅挂了停掉整轮侦查(`scientific_spaces` 在 `spaces.ac.cn` 不可达时可改用备选地址 `https://kexue.fm/feed` 并保留相同的 `--canonical-host spaces.ac.cn`);全部失败时退回 HF 论文源并说明缺口。RSS 正文若有截断,只用于发现与分诊,不用于精读。博客条目的覆盖 id 默认用经 `--canonical-host` 归一的 URL;`scientific_spaces` 沿用既有 `scientific-spaces:<archive-id>` 记法。

### 全文获取

博客全文一般直接从原页读,不需要 MinerU;公式密集或需反复引用的文章存到 `papers/<area>/<slug>-<host>.md`,其余留在暂存区。摘要被截断时以原页为准。

**科学空间全文与历史检索**:选中科学空间文章后,可按 archive id 从非官方镜像 [`spaces-index`](https://github.com/caojiaolong/spaces-index) 获取 Markdown:

```bash
curl -fL "https://raw.githubusercontent.com/caojiaolong/spaces-index/main/data/articles/<archive-id>/article.md" -o "papers/<area>/<slug>-spaces-<archive-id>.md"
```

镜像的 `data/posts_classified.json` 可按需下载到 `drafts/`,用于关键词、引用论文与系列上下文检索;不要每轮克隆全站正文或重跑镜像抓取器。镜像尚未收录、正文校验失败或公式可疑时回科学空间原页。报告引用仍链接原站,不把镜像全文复制进报告或运行包。

### 权重与分诊

博客与论文进同一个候选池,共用同一套质量与兴趣筛选——作者身份不替代质量筛选,不设每轮入选配额,也不因"是博客"加分或减分。评论某篇论文的文章可作为该论文的外部信号(相关论文按 arXiv id 去重),原创推导或机制剖析文章可独立成为研究线程(获取全文后遵循 `paper-deep-dive`)。区别只在交付形态:

- 一篇写得极好的深度文章(原创推导、机制剖析、经得起追问的经验总结),纳入“推荐读原文”机制处理:在报告里给简短导读,说明好在哪里、正文该带着什么问题读,并附上原文链接,绝不作低质量压缩。
- 其他博客文章与普通论文一样参与筛选,进入短名单或深度线程,不额外拔高。

公司新闻、产品发布、榜单解读与社区转述不改变研究判断,不作为候选。

## 其他发现源

HF 是默认论文池,但不是唯一的网。主动检查当前环境里可用的其他论文来源与数据工具(搜索插件、arXiv 接口、订阅源等),在 HF 覆盖不足时用起来——尤其是按领域和日期做补充扫荡。

## 精读载体:arXiv PDF + 本地 MinerU

精读论文用 arXiv PDF + 本地 MinerU 4.x,全文与图表抽取更可靠。

端到端脚本:

```bash
.agents/skills/paper-source/scripts/arxiv-mineru-parse.sh <paper-id> <area> <slug>
```

脚本将 PDF 下载到 `drafts/`,调用本地 `mineru` 解析,把产出的 Markdown 复制到 `papers/<area>/<slug>-<paper-id>.md`,然后清理临时 PDF。依赖 `curl` 和本地 `mineru`(经 `uv tool install 'mineru[all]'` 安装)。

MinerU 4.x 是客户端-服务架构,一次性配置:

```bash
mineru-models-download --tier basic -s modelscope   # standard/advanced 需要带 CUDA 工具链的 VLM 引擎,本机没有
mineru config set parse_server.local.mode self_hosted
mineru config set parse_server.local.self_hosted_url http://127.0.0.1:8000
```

每次使用前要起两个常驻服务(脚本会检查健康端点,不通则报错并提示):

```bash
mineru server start
mineru-api --port 8000 --tier basic --no-advanced --no-flash   # 用后台任务起,不要用 shell 内 &
```

常用选项:

```bash
.agents/skills/paper-source/scripts/arxiv-mineru-parse.sh <paper-id> <area> <slug> --tier basic
.agents/skills/paper-source/scripts/arxiv-mineru-parse.sh <paper-id> <area> <slug> --copy-images
```

`--copy-images` 把抽取的图片按 `doc:...` locator 逐张导出到 `drafts/images/<slug>-<paper-id>/`,便于深挖与写作时引用;进入报告的图片再按 `paper-deep-dive` 的证据规则晋升到运行包。

只需要 PDF 审计产物时:

```bash
.agents/skills/paper-source/scripts/fetch-arxiv-pdf.sh <paper-id> <slug>
```
