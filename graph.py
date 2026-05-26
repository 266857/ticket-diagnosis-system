"""
graph.py — LangGraph 流程图构建 & 编译

核心架构: Router-Worker 模式
  - Intent Agent 解析意图后，由 Router（条件边）将任务分发给对应的 Worker Agent
  - Worker Agent 并行执行诊断，结果通过 Reducer 追加到 State
  - 所有 Worker 完成后汇聚到 Summary Agent 生成 RCA 报告

流程图:
  START
    │
    ▼
  ┌──────────────┐
  │ intent_agent │  ← 意图解析
  └──────┬───────┘
         │
         ▼ (条件路由 — route_to_workers)
    ═════╤═════
    ║    │    ║  ← 并行分发 (Send API)
    ▼    ▼    ▼
  ┌────┐ ┌────┐
  │ DB │ │ NET│  ← Worker Agents (并行执行)
  └──┬─┘ └─┬──┘
     │      │
     └──┬───┘
        ▼
  ┌──────────────┐
  │summary_agent │  ← RCA 汇总
  └──────┬───────┘
         ▼
        END
"""
from langgraph.graph import StateGraph, START, END
from langgraph.constants import Send

from state import TicketState
from nodes import intent_agent, db_agent, network_agent, summary_agent


# ============================================================================
# Router — 条件路由函数
# ============================================================================

def route_to_workers(state: TicketState):
    """
    条件路由函数：根据 target_domains 将工单分发给对应的 Worker Agent。

    支持两种路由模式：
      1. 并行分发 (Fan-out): 如果命中多个领域，返回 List[Send]，
         框架会将每个 Send 对象分发到对应的 Worker，并行执行。
      2. 直接跳过: 如果无匹配 Worker（target_domains 为空或未知领域），
         直接返回字符串 "summary_agent"，跳到汇总节点。

    Send 对象的作用:
      Send(node="db_agent", arg=state) 告诉 LangGraph:
      "将当前 state 的一份快照发送到 db_agent 节点执行"
      多个 Send 会并行执行，各自返回的 dict 通过 Reducer 合并。

    扩展方式:
      在 domain_worker_map 中注册新的领域 → Worker 映射即可，无需修改路由逻辑。
    """
    domains = state.get("target_domains", [])

    # 领域名称 → Worker 节点名称 映射表
    # 新增 Worker 时只需在此注册即可完成路由扩展
    domain_worker_map = {
        "database": "db_agent",
        "network": "network_agent",
        # 预留扩展:
        # "redis":   "redis_agent",
        # "compute": "compute_agent",
        # "k8s":     "k8s_agent",
    }

    sends: list = []
    for domain in domains:
        worker_name = domain_worker_map.get(domain)
        if worker_name:
            sends.append(Send(worker_name, state))
            print(f"[Router] 分发 → {worker_name} (领域: {domain})")
        else:
            print(f"[Router] ⚠ 未找到 '{domain}' 对应的 Worker, 跳过")

    if not sends:
        # 无匹配 Worker：直接进入汇总阶段
        print(f"[Router] 无匹配 Worker, 直接跳转到 summary_agent")
        return "summary_agent"

    print(f"[Router] 并行分发完成, 共 {len(sends)} 个 Worker")
    return sends


# ============================================================================
# 图构建函数
# ============================================================================

def build_graph():
    """
    构建并编译 LangGraph StateGraph。

    Returns:
        CompiledGraph: 可执行的编译图对象，调用 .invoke(initial_state) 即可运行。
    """

    # Step 1: 创建 StateGraph，绑定 TicketState 作为状态类型
    graph = StateGraph(TicketState)

    # Step 2: 注册所有 Agent 节点
    # 节点名作为图中的唯一标识，函数签名需接受 TicketState 返回 dict
    graph.add_node("intent_agent", intent_agent)
    graph.add_node("db_agent", db_agent)
    graph.add_node("network_agent", network_agent)
    graph.add_node("summary_agent", summary_agent)

    # Step 3: 添加边 — 定义状态流转路径

    # 3a. 入口边：START → Intent Agent（流程起点）
    graph.add_edge(START, "intent_agent")

    # 3b. 条件路由边：Intent Agent → Router → Workers（或直接 → Summary）
    #     route_to_workers 返回 Send 列表时触发并行分发，
    #     返回字符串时走 path_map 直接跳转到 summary_agent
    graph.add_conditional_edges(
        "intent_agent",
        route_to_workers,
        path_map={"summary_agent": "summary_agent"},  # 字符串返回值的路由映射
    )

    # 3c. 汇聚边：各 Worker → Summary Agent
    #     所有 Worker 并行执行完毕后，自动汇聚到 summary_agent
    graph.add_edge("db_agent", "summary_agent")
    graph.add_edge("network_agent", "summary_agent")

    # 3d. 出口边：Summary Agent → END（流程终点）
    graph.add_edge("summary_agent", END)

    # Step 4: 编译图
    #     checkpointer 可选，用于持久化状态（中断恢复 / 人工审批等场景）
    compiled = graph.compile()
    print("[Graph] 图编译完成 ✓")
    print("[Graph] 节点列表:", list(compiled.nodes.keys()) if hasattr(compiled, 'nodes') else "N/A")

    return compiled


# ============================================================================
# 全局单例（模块级缓存）
# ============================================================================

# 编译一次，多处复用，避免重复编译开销
app = build_graph()