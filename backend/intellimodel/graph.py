"""
The IntelliModel LangGraph pipeline (with human-in-the-loop gates).

    profile -> clarify_ask -> [gate_clarify] -> preprocess -> recommend
        -> [gate_select] -> validate -> [gate_review]
              ├─ rerecommend -> reset_selection -> recommend   (loop)
              ├─ improve -> improve -> [gate_confirm] -> train
              └─ train ----------------------------------> train
        train -> [gate_deploy] -> register -> END

Gates (in [brackets]) pause via ``interrupt()`` for a human/agent decision and
resume with ``Command(resume=...)``. A node that sets ``stage == error``
short-circuits to END. Compiled with a checkpointer, the graph gains
persistence and time-travel for free.
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from . import nodes
from .schemas import IntelliModelState, Stage

# User-facing rewind target -> the graph node to resume execution at.
STAGE_TO_NODE = {
    "clarify": "clarify_ask",
    "preprocess": "preprocess",
    "recommend": "gate_select",
    "model_selection": "gate_select",
    "validate": "validate",
    "validation": "validate",
    # Cheap "back to validation review" — re-interrupts at the review gate using
    # the existing validation results (no re-run). Used by the sequential Back button.
    "review": "gate_review",
    "improve": "improve",
    "improvement": "improve",
    "train": "train",
    "training": "train",
    "deploy": "gate_deploy",
    "deployment": "gate_deploy",
}


def _ok_or_error(dst: str):
    def _router(state: IntelliModelState) -> str:
        return "error" if state.stage == Stage.error else "ok"
    return {"router": _router, "map": {"ok": dst, "error": END}}


def _after_review(state: IntelliModelState) -> str:
    if state.stage == Stage.error:
        return "error"
    return state.review_action or "train"


def _after_deploy(state: IntelliModelState) -> str:
    return "register" if state.deploy_decision else "stop"


def build_graph(checkpointer=None):
    g = StateGraph(IntelliModelState)

    for name, fn in [
        ("profile", nodes.node_profile),
        ("clarify_ask", nodes.node_clarify_ask),
        ("gate_clarify", nodes.gate_clarify),
        ("preprocess", nodes.node_preprocess),
        ("recommend", nodes.node_recommend),
        ("gate_select", nodes.gate_select),
        ("validate", nodes.node_validate),
        ("gate_review", nodes.gate_review),
        ("reset_selection", nodes.node_reset_selection),
        ("improve", nodes.node_improve),
        ("gate_confirm", nodes.gate_confirm),
        ("train", nodes.node_train),
        ("gate_deploy", nodes.gate_deploy),
        ("register", nodes.node_register),
    ]:
        g.add_node(name, fn)

    g.set_entry_point("profile")

    # Linear stages with an error short-circuit on the compute nodes.
    profile_r = _ok_or_error("clarify_ask")
    g.add_conditional_edges("profile", profile_r["router"], profile_r["map"])
    g.add_edge("clarify_ask", "gate_clarify")
    g.add_edge("gate_clarify", "preprocess")
    pre_r = _ok_or_error("recommend")
    g.add_conditional_edges("preprocess", pre_r["router"], pre_r["map"])
    g.add_edge("recommend", "gate_select")
    g.add_edge("gate_select", "validate")
    val_r = _ok_or_error("gate_review")
    g.add_conditional_edges("validate", val_r["router"], val_r["map"])

    g.add_conditional_edges(
        "gate_review", _after_review,
        {"rerecommend": "reset_selection", "improve": "improve", "train": "train", "error": END},
    )
    g.add_edge("reset_selection", "recommend")

    imp_r = _ok_or_error("gate_confirm")
    g.add_conditional_edges("improve", imp_r["router"], imp_r["map"])
    g.add_edge("gate_confirm", "train")

    train_r = _ok_or_error("gate_deploy")
    g.add_conditional_edges("train", train_r["router"], train_r["map"])
    g.add_conditional_edges("gate_deploy", _after_deploy, {"register": "register", "stop": END})
    g.add_edge("register", END)

    return g.compile(checkpointer=checkpointer)
