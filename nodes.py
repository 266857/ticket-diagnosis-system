"""
nodes.py — 各 Agent 节点的具体实现

包含四个核心节点：
  1. intent_agent     — 意图解析（模拟 LLM 长链推理）
  2. db_agent         — 数据库诊断 Worker
  3. network_agent    — 网络诊断 Worker
  4. summary_agent    — 汇总生成 RCA 报告

所有 LLM 调用和可观测性 API 调用均使用模拟数据，
方便后续替换为真实接口。
"""
import random
import time
from typing import Dict, Any
from state import TicketState


# ============================================================================
# 模拟工具函数
# ============================================================================

def _mock_llm_inference(prompt: str, delay: float = 0.3) -> str:
    """
    模拟 LLM 推理调用。
    实际项目中替换为 langchain ChatModel.invoke() 或 Anthropic SDK 调用。
    """
    time.sleep(delay)  # 模拟网络延迟
    return f"[LLM Response] 基于 prompt '{prompt[:50]}...' 的推理结果"


def _mock_observability_api(service: str, query: str) -> str:
    """
    模拟可观测性平台 API 调用（如 Prometheus / Grafana / Datadog）。
    实际项目中替换为真实的 metrics/logs 查询。
    """
    time.sleep(0.2)  # 模拟 API 延迟
    timestamp = time.strftime("%H:%M:%S")
    return (
        f"[{timestamp}] [{service}] 查询: {query[:60]}... → "
        f"返回 {random.randint(3, 15)} 条记录, "
        f"延迟 {random.randint(50, 800)}ms"
    )


# ============================================================================
# 1. Intent Agent — 意图解析
# ============================================================================

def intent_agent(state: TicketState) -> Dict[str, Any]:
    """
    意图解析节点：读取用户的原始模糊报错描述，通过模拟 LLM 长链推理，
    补全上下文并识别需要排查的技术领域。

    输入:
        state.original_desc  — 原始报错描述，如 "支付接口超时，数据库好像卡了"

    输出:
        enriched_context     — 补全后的结构化上下文
        target_domains       — 需要排查的领域列表

    推理链路（模拟 Chain-of-Thought）:
        1. 关键词提取 → 识别"超时"、"数据库"、"卡"
        2. 语义扩展   → 支付接口 → 可能涉及 数据库慢查询 / 网络延迟 / 连接池耗尽
        3. 领域判定   → 至少需要排查 database 和 network 两个领域
    """
    desc = state["original_desc"]
    ticket_id = state["ticket_id"]

    print(f"\n{'='*60}")
    print(f"[Intent Agent] 开始解析工单: {ticket_id}")
    print(f"[Intent Agent] 原始描述: {desc}")

    # ---- 步骤 1：关键词提取（模拟 NER + 关键词识别） ----
    # 实际项目中由 LLM 完成此步骤
    keywords = _extract_keywords(desc)
    print(f"[Intent Agent] 提取关键词: {keywords}")

    # ---- 步骤 2：语义扩展 & 上下文补全（模拟 LLM Chain-of-Thought） ----
    # 将模糊描述扩展为包含时间、链路、影响面的结构化上下文
    enriched = _build_enriched_context(desc, keywords, ticket_id)
    print(f"[Intent Agent] 补全上下文:\n{enriched}")

    # ---- 步骤 3：领域判定（模拟 LLM 推理） ----
    # 根据上下文推断需要哪些技术领域的 Worker 介入排查
    domains = _infer_domains(desc, keywords)
    print(f"[Intent Agent] 识别目标领域: {domains}")

    print(f"{'='*60}\n")

    return {
        "enriched_context": enriched,
        "target_domains": domains,
    }


def _extract_keywords(desc: str) -> list:
    """模拟关键词提取（实际项目中由 LLM 或专用 NER 模型完成）"""
    keyword_map = {
        "超时": ["timeout", "响应延迟", "请求超时"],
        "数据库": ["database", "DB", "数据存储"],
        "卡": ["卡顿", "性能瓶颈", "hang"],
        "慢": ["慢查询", "延迟高", "响应慢"],
        "支付": ["payment", "交易", "订单"],
        "接口": ["API", "接口调用", "RPC"],
        "网络": ["network", "网络延迟", "丢包"],
        "连接": ["connection", "连接池", "TCP"],
        "报错": ["error", "异常", "故障"],
        "CPU": ["CPU", "cpu使用率", "计算资源"],
    }

    extracted = []
    for keyword, expansions in keyword_map.items():
        if keyword in desc:
            extracted.append({"keyword": keyword, "expansions": expansions})
    return extracted


def _build_enriched_context(desc: str, keywords: list, ticket_id: str) -> str:
    """
    模拟 LLM 长链推理，将一句话报错扩展为包含以下维度的结构化上下文：
      - 故障时间线
      - 影响范围
      - 可能涉及的组件/链路
      - 初步假设
    """
    # 实际项目中，这里会调用 LLM 生成如下结构化上下文
    enriched = f"""
┌─ 工单上下文（由 Intent Agent 自动补全）─────────────────────┐
│ 工单ID   : {ticket_id}                                      │
│ 故障现象 : 支付接口响应超时，上游调用方返回 504 Gateway       │
│            Timeout，用户侧表现为支付页面长时间转圈或报错。    │
│ 发生时间 : {time.strftime("%Y-%m-%d %H:%M:%S")} (模拟)      │
│ 影响范围 : 所有通过 /api/payment/checkout 的支付请求，        │
│            预估影响用户数 ~200 人/分钟。                      │
│ 调用链路 : [客户端] → [API Gateway] → [Payment Service]      │
│            → [Order Service] → [Database (MySQL 8.0)]        │
│            → [Redis Cache] → [第三方支付网关]                │
│ 初步假设 :                                                   │
│   1. 数据库连接池耗尽或存在慢查询导致锁等待                   │
│   2. Payment Service → Database 之间的网络存在间歇性抖动     │
│   3. Redis 缓存命中率下降，导致请求穿透到 DB 层              │
└─────────────────────────────────────────────────────────────┘
"""
    return enriched.strip()


def _infer_domains(desc: str, keywords: list) -> list:
    """
    模拟 LLM 推理：根据原始描述和关键词，推断需要排查的技术领域。
    """
    domains = set()

    # 规则映射（实际项目中由 LLM 完成）
    db_triggers = ["数据库", "慢", "卡", "SQL", "查询", "连接池", "死锁"]
    network_triggers = ["网络", "超时", "延迟", "丢包", "DNS", "TCP", "网关"]
    redis_triggers = ["缓存", "Redis", "命中率"]
    cpu_triggers = ["CPU", "cpu", "负载"]

    for t in db_triggers:
        if t in desc:
            domains.add("database")
            break

    for t in network_triggers:
        if t in desc:
            domains.add("network")
            break

    for t in redis_triggers:
        if t in desc:
            domains.add("redis")
            break

    for t in cpu_triggers:
        if t in desc:
            domains.add("compute")
            break

    # 兜底：如果没有命中任何规则，默认排查 database
    if not domains:
        domains.add("database")

    return sorted(domains)


# ============================================================================
# 2. DB Agent — 数据库诊断 Worker
# ============================================================================

def db_agent(state: TicketState) -> Dict[str, Any]:
    """
    数据库诊断 Worker Agent。

    模拟调用可观测性平台 API，采集以下维度的数据库指标：
      1. 慢查询日志分析
      2. 连接池状态
      3. 锁等待 / 死锁检测
      4. 主从复制延迟

    将所有采集到的诊断日志以 List[str] 的形式返回，
    框架会通过 operator.add Reducer 追加到 diagnostic_logs 中。
    """
    ticket_id = state["ticket_id"]
    context = state["enriched_context"]

    print(f"[DB Agent] 开始数据库诊断, 工单: {ticket_id}")

    logs = []
    logs.append(f"{'─'*40}")
    logs.append(f"[DB Agent @ {time.strftime('%H:%M:%S')}] 数据库诊断报告")
    logs.append(f"工单: {ticket_id}")

    # ---- 诊断 1：慢查询分析 ----
    slow_queries = _mock_check_slow_queries()
    logs.extend(slow_queries)

    # ---- 诊断 2：连接池状态 ----
    conn_pool = _mock_check_connection_pool()
    logs.extend(conn_pool)

    # ---- 诊断 3：锁等待分析 ----
    lock_analysis = _mock_check_locks()
    logs.extend(lock_analysis)

    # ---- 诊断 4：主从复制延迟 ----
    replication = _mock_check_replication()
    logs.extend(replication)

    logs.append(f"[DB Agent] 数据库诊断完成, 共采集 {len(logs)-1} 条日志")
    logs.append(f"{'─'*40}")

    for log in logs:
        print(f"  {log}")

    return {"diagnostic_logs": logs}


def _mock_check_slow_queries() -> list:
    """模拟慢查询日志分析"""
    slow_count = random.randint(5, 30)
    top_sqls = [
        "SELECT * FROM orders WHERE status='pending' AND created_at < NOW() - INTERVAL 30 MINUTE ORDER BY id",
        "UPDATE inventory SET quantity=quantity-1 WHERE product_id=? AND quantity>0",
        "SELECT COUNT(*) FROM payment_log WHERE result='FAIL' AND created_at > NOW() - INTERVAL 1 HOUR",
    ]
    return [
        f"[慢查询分析] 近5分钟共有 {slow_count} 条慢查询 (阈值 >200ms)",
        f"[慢查询分析] TOP1: {top_sqls[0][:50]}... → 平均耗时 {random.randint(800, 3500)}ms",
        f"[慢查询分析] TOP2: {top_sqls[1][:50]}... → 平均耗时 {random.randint(500, 2000)}ms",
        f"[慢查询分析] TOP3: {top_sqls[2][:50]}... → 平均耗时 {random.randint(300, 1200)}ms",
        f"[慢查询分析] ⚠ orders 表缺少 (status, created_at) 联合索引，导致全表扫描",
    ]


def _mock_check_connection_pool() -> list:
    """模拟连接池状态检查"""
    active = random.randint(45, 98)
    total = 100
    waiting = max(0, active + random.randint(0, 20) - total)
    return [
        f"[连接池] Active: {active}/{total}, Idle: {total-active}, Pending Queue: {waiting}",
        f"[连接池] ⚠ 活跃连接占比 >80%, 存在连接池耗尽风险",
        f"[连接池] 连接平均等待时间: {random.randint(200, 1500)}ms",
    ] if active > 80 else [
        f"[连接池] Active: {active}/{total}, Idle: {total-active}, 状态正常",
    ]


def _mock_check_locks() -> list:
    """模拟锁等待分析"""
    has_lock_wait = random.choice([True, True, False])
    if has_lock_wait:
        wait_time = random.randint(3, 25)
        return [
            f"[锁分析] ⚠ 检测到 InnoDB 行锁等待!",
            f"[锁分析] 等待事务: trx_id={random.randint(10000,99999)}, "
            f"等待时间: {wait_time}s, 锁定行数: {random.randint(10,500)}",
            f"[锁分析] 阻塞源: UPDATE orders SET status='processing' WHERE id IN (...)",
            f"[锁分析] 被阻塞SQL: SELECT ... FOR UPDATE (支付库存扣减操作)",
        ]
    else:
        return ["[锁分析] 当前无锁等待, 正常"]


def _mock_check_replication() -> list:
    """模拟主从复制延迟"""
    lag = random.randint(0, 5)
    if lag > 2:
        return [
            f"[主从复制] ⚠ 从库延迟: {lag}s, 超过阈值 2s",
            f"[主从复制] 可能原因: 主库写入量突增 / 从库硬件资源不足",
        ]
    else:
        return [f"[主从复制] 延迟: {lag}s, 正常"]


# ============================================================================
# 3. Network Agent — 网络诊断 Worker
# ============================================================================

def network_agent(state: TicketState) -> Dict[str, Any]:
    """
    网络诊断 Worker Agent。

    模拟调用网络监控工具，采集以下维度的网络指标：
      1. TCP 连通性测试
      2. DNS 解析检查
      3. 链路延迟 (RTT)
      4. 丢包率
      5. 防火墙 / 安全组规则检查
    """
    ticket_id = state["ticket_id"]

    print(f"[Network Agent] 开始网络诊断, 工单: {ticket_id}")

    logs = []
    logs.append(f"{'─'*40}")
    logs.append(f"[Network Agent @ {time.strftime('%H:%M:%S')}] 网络诊断报告")
    logs.append(f"工单: {ticket_id}")

    # ---- 诊断 1：TCP 连通性 ----
    tcp_check = _mock_tcp_check()
    logs.extend(tcp_check)

    # ---- 诊断 2：DNS 解析 ----
    dns_check = _mock_dns_check()
    logs.extend(dns_check)

    # ---- 诊断 3：链路延迟 & 丢包 ----
    latency_check = _mock_latency_check()
    logs.extend(latency_check)

    # ---- 诊断 4：防火墙规则 ----
    firewall_check = _mock_firewall_check()
    logs.extend(firewall_check)

    logs.append(f"[Network Agent] 网络诊断完成, 共采集 {len(logs)-1} 条日志")
    logs.append(f"{'─'*40}")

    for log in logs:
        print(f"  {log}")

    return {"diagnostic_logs": logs}


def _mock_tcp_check() -> list:
    """模拟 TCP 连通性测试"""
    results = []
    targets = [
        ("db-primary.internal", 3306),
        ("db-replica.internal", 3306),
        ("redis-cluster.internal", 6379),
        ("payment-gateway.external", 443),
    ]
    for host, port in targets:
        success = random.choice([True, True, True, False])
        rtt = random.randint(1, 15) if success else 0
        if success:
            results.append(f"[TCP Check] {host}:{port} ✓ 连通, RTT={rtt}ms")
        else:
            results.append(f"[TCP Check] {host}:{port} ✗ 不通! 可能原因: 防火墙/安全组阻断")
    return results


def _mock_dns_check() -> list:
    """模拟 DNS 解析检查"""
    resolve_time = random.randint(5, 50)
    if resolve_time > 30:
        return [
            f"[DNS] db-primary.internal → 10.x.x.x, 解析耗时: {resolve_time}ms ⚠ 偏高",
            f"[DNS] 建议检查 CoreDNS / systemd-resolved 缓存命中率",
        ]
    else:
        return [f"[DNS] 所有内部域名解析正常, 平均耗时: {resolve_time}ms"]


def _mock_latency_check() -> list:
    """模拟链路延迟和丢包率"""
    rtt = random.randint(1, 80)
    loss = round(random.uniform(0, 5), 1)
    logs = []
    logs.append(f"[链路延迟] AppServer → DB 平均 RTT: {rtt}ms, 抖动: {random.randint(1,20)}ms")
    logs.append(f"[丢包率] AppServer → DB 丢包率: {loss}%")
    if rtt > 50:
        logs.append(f"[链路延迟] ⚠ RTT 超过 50ms 阈值, 可能存在网络抖动或带宽不足")
    if loss > 1:
        logs.append(f"[丢包率] ⚠ 丢包率 >1%, 建议检查交换机/网卡/带宽使用率")
    return logs


def _mock_firewall_check() -> list:
    """模拟防火墙规则检查"""
    return [
        "[防火墙] 安全组规则检查: AppServer → DB (3306) ALLOW ✓",
        "[防火墙] 安全组规则检查: AppServer → Redis (6379) ALLOW ✓",
        "[防火墙] 连接跟踪表使用率: 72%, 正常 (<85%)",
    ]


# ============================================================================
# 4. Summary Agent — RCA 汇总报告
# ============================================================================

def summary_agent(state: TicketState) -> Dict[str, Any]:
    """
    汇总诊断节点：读取所有 diagnostic_logs 和原始描述，
    模拟 LLM 进行综合分析，生成最终 RCA（根因分析）报告。

    输出内容:
      1. 根因判定
      2. 证据链
      3. 影响评估
      4. 修复建议（短期 + 长期）
    """
    ticket_id = state["ticket_id"]
    desc = state["original_desc"]
    context = state["enriched_context"]
    logs = state["diagnostic_logs"]

    print(f"\n{'='*60}")
    print(f"[Summary Agent] 开始生成 RCA 报告, 工单: {ticket_id}")
    print(f"[Summary Agent] 汇总日志数: {len(logs)} 条")

    # ---- 模拟 LLM 综合分析 ----
    # 实际项目中: 将 state 序列化为 prompt, 调用 LLM 生成结构化报告
    rca = _generate_rca_report(ticket_id, desc, context, logs)

    print(f"[Summary Agent] RCA 报告生成完成")
    print(f"{'='*60}\n")

    return {"rca_report": rca}


def _generate_rca_report(
    ticket_id: str, desc: str, context: str, logs: list
) -> str:
    """
    模拟 LLM 综合分析引擎。

    实际项目中这里替换为:
        llm = ChatAnthropic(model="claude-sonnet-4-6")
        response = llm.invoke(prompt)
        return response.content
    """
    time.sleep(0.5)

    # 简单启发式分析日志内容，模拟 LLM 的推理过程
    log_text = "\n".join(logs)

    has_slow_query = "慢查询" in log_text
    has_lock = "锁等待" in log_text
    has_conn_pool = "连接池耗尽" in log_text
    has_packet_loss = "丢包率" in log_text and ">1%" in log_text
    has_high_rtt = "RTT" in log_text and "超过" in log_text
    has_tcp_fail = "不通" in log_text
    has_index_missing = "缺少" in log_text and "索引" in log_text

    # ---- 构建证据列表 ----
    evidences = []
    if has_slow_query:
        evidences.append("数据库存在大量慢查询 (>200ms)，平均耗时 800~3500ms")
    if has_index_missing:
        evidences.append("orders 表缺少 (status, created_at) 联合索引，导致全表扫描")
    if has_lock:
        evidences.append("检测到 InnoDB 行锁等待，支付库存扣减操作被阻塞")
    if has_conn_pool:
        evidences.append("数据库连接池活跃连接占比 >80%，存在连接耗尽风险")
    if has_tcp_fail:
        evidences.append("Payment Service 到部分后端服务的 TCP 连接不通")
    if has_high_rtt:
        evidences.append("AppServer 到 DB 的网络 RTT 超过 50ms 阈值")
    if has_packet_loss:
        evidences.append("网络丢包率 >1%，可能存在网络质量问题")

    # ---- 根因判定 ----
    if has_slow_query and has_lock:
        root_cause = (
            "数据库慢查询导致行锁长时间持有，阻塞了支付库存扣减事务，"
            "进而导致连接池堆积，新请求无法获取连接而超时。"
        )
        confidence = "高 (85%)"
    elif has_conn_pool and has_high_rtt:
        root_cause = (
            "数据库连接池配置不足叠加网络延迟偏高，"
            "导致请求在等待连接时超时。"
        )
        confidence = "中 (70%)"
    elif has_tcp_fail:
        root_cause = (
            "网络连通性故障：部分后端服务的 TCP 连接被防火墙/安全组阻断，"
            "导致支付流程中断超时。"
        )
        confidence = "高 (90%)"
    else:
        root_cause = (
            "多因子叠加：数据库性能下降 + 网络间歇性抖动，"
            "共同导致支付接口超时。"
        )
        confidence = "中 (65%)"

    # ---- 组装完整报告 ----
    report = f"""
╔══════════════════════════════════════════════════════════════════╗
║              RCA 根因分析报告 (Root Cause Analysis)               ║
╠══════════════════════════════════════════════════════════════════╣
║ 工单ID   : {ticket_id:<50} ║
║ 原始描述 : {desc:<50} ║
╠══════════════════════════════════════════════════════════════════╣
║ 【根因判定】                                                     ║
║   {root_cause:<56} ║
║   置信度: {confidence:<50} ║
╠══════════════════════════════════════════════════════════════════╣
║ 【证据链】                                                       ║
║   {chr(10).join(f'  - {e:<54}' for e in evidences) if evidences else '  - (无明确证据)'}   ║
╠══════════════════════════════════════════════════════════════════╣
║ 【影响评估】                                                     ║
║   - 影响范围: 所有支付请求                                       ║
║   - 严重程度: P1 (核心业务受损)                                  ║
║   - 持续时间: 预估已持续 10~30 分钟                              ║
╠══════════════════════════════════════════════════════════════════╣
║ 【短期修复建议】(30分钟内)                                       ║
║   1. 对慢查询涉及的表添加缺失索引 (紧急 DDL)                     ║
║   2. Kill 长时间持有的锁事务以释放阻塞                           ║
║   3. 临时扩容数据库连接池最大连接数 (+30%)                       ║
╠══════════════════════════════════════════════════════════════════╣
║ 【长期优化建议】                                                 ║
║   1. 引入 SQL 审核流程，禁止无索引的 WHERE 条件上线              ║
║   2. 支付库存扣减改为乐观锁 + 重试机制，减少锁持有时间           ║
║   3. 增加 DB 连接池监控告警 (阈值 >70% 触发预警)                 ║
║   4. 网络层面: 对关键链路增加冗余路径 + BGP 多线路               ║
║   5. 引入 Redis 缓存层对热点库存数据做预扣减                     ║
╚══════════════════════════════════════════════════════════════════╝
"""
    return report.strip()