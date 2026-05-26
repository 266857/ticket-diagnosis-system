"""
main.py — 测试入口

提供多个模拟工单场景，演示完整的多 Agent 协作排查流程。
运行方式:
    python main.py
"""
import sys
import os
import time

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from state import TicketState
from graph import app


# ============================================================================
# 模拟工单场景
# ============================================================================

# 场景 1: 支付超时 — 同时命中 database + network
SCENARIO_PAYMENT_TIMEOUT = {
    "ticket_id": "INC-20240526-001",
    "original_desc": "支付接口超时，数据库好像卡了，用户反馈页面一直转圈",
    "enriched_context": "",
    "target_domains": [],
    "diagnostic_logs": [],
    "rca_report": "",
}

# 场景 2: 纯数据库慢查询
SCENARIO_SLOW_QUERY = {
    "ticket_id": "INC-20240526-002",
    "original_desc": "订单查询接口响应很慢，数据库CPU飙到90%，怀疑有慢SQL",
    "enriched_context": "",
    "target_domains": [],
    "diagnostic_logs": [],
    "rca_report": "",
}

# 场景 3: 纯网络故障
SCENARIO_NETWORK_ISSUE = {
    "ticket_id": "INC-20240526-003",
    "original_desc": "服务间调用偶发超时，监控看到网络丢包严重，请排查网络链路",
    "enriched_context": "",
    "target_domains": [],
    "diagnostic_logs": [],
    "rca_report": "",
}


# ============================================================================
# 运行函数
# ============================================================================

def run_ticket(scenario: dict, label: str):
    """
    执行单个工单的完整排查流程。

    Args:
        scenario: 初始 State 字典
        label: 场景标签（用于打印分隔符）
    """
    print("\n" + "█" * 70)
    print(f"█  场景: {label}")
    print(f"█  工单ID: {scenario['ticket_id']}")
    print(f"█  原始描述: {scenario['original_desc']}")
    print("█" * 70)

    start_time = time.time()

    # ---- 核心调用：LangGraph 图执行 ----
    # invoke() 返回最终的完整 State
    final_state = app.invoke(scenario)

    elapsed = time.time() - start_time

    # ---- 输出最终状态 ----
    print("\n" + "=" * 70)
    print("  执行完毕 — 最终状态摘要")
    print("=" * 70)
    print(f"  工单ID:       {final_state['ticket_id']}")
    print(f"  目标领域:     {final_state['target_domains']}")
    print(f"  诊断日志数:   {len(final_state['diagnostic_logs'])} 条")
    print(f"  总耗时:       {elapsed:.2f}s")
    print()

    # ---- 输出 RCA 报告 ----
    print(final_state["rca_report"])
    print()

    return final_state


# ============================================================================
# 主入口
# ============================================================================

if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     智能研发工单排查与诊断系统 — 多 Agent 协作演示      ║")
    print("║     Architecture: LangGraph Router-Worker Pattern       ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # ---- 运行场景 1: 支付超时（database + network 双领域） ----
    run_ticket(SCENARIO_PAYMENT_TIMEOUT, "支付接口超时 (DB + 网络)")

    # ---- 运行场景 2: 纯数据库慢查询 ----
    run_ticket(SCENARIO_SLOW_QUERY, "订单查询慢 (仅DB)")

    # ---- 运行场景 3: 纯网络故障 ----
    run_ticket(SCENARIO_NETWORK_ISSUE, "网络丢包 (仅网络)")

    print("\n" + "=" * 70)
    print("  所有场景执行完毕。")
    print("  提示: 接入真实 LLM 和可观测性 API 后，替换 nodes.py 中的 mock 函数即可。")
    print("=" * 70)