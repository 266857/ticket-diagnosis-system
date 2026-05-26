"""
state.py — 核心状态数据结构

定义 TicketState，作为整个 LangGraph 工作流的共享状态容器。
使用 TypedDict 以兼容 LangGraph 的 StateGraph 类型系统。
"""
import operator
from typing import Annotated, List
from typing_extensions import TypedDict


class TicketState(TypedDict):
    """
    工单排查全生命周期的状态容器。

    LangGraph 中每个节点返回 dict 类型的部分更新，
    框架会自动将返回值合并到当前 State 中。

    对于 diagnostic_logs 字段，使用 Annotated + operator.add 作为 Reducer，
    确保各 Worker 的日志是追加（Append）而非覆盖。
    """

    # ---- 工单标识 ----
    ticket_id: str

    # ---- 原始输入：用户提交的模糊报错描述 ----
    original_desc: str

    # ---- 意图解析后的补全上下文（Intent Agent 产出） ----
    enriched_context: str

    # ---- 需要排查的技术领域列表（Intent Agent 产出，Router 消费） ----
    target_domains: List[str]

    # ---- 各 Worker Agent 采集的诊断日志 ----
    # Reducer = operator.add，实现"追加到列表末尾"的语义
    diagnostic_logs: Annotated[List[str], operator.add]

    # ---- 最终 RCA（根因分析）报告（Summary Agent 产出） ----
    rca_report: str