"""
The IntelliModel LangGraph pipeline (with human-in-the-loop gates).

    profile -> clarify_ask -> [gate_clarify] -> plan -> [gate_plan_review]
        ├─ feedback -> plan   (loop until approved)
        └─ approved -> execute_preprocess -> recommend
        -> [gate_select] -> validate -> sanity_check -> [gate_sanity_review]
              ├─ fix  -> plan   (re-preprocess with fixed plan, loop back)
              └─ ok   -> [gate_review]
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
    "plan": "plan",
    "planned": "plan",
    "preprocess": "execute_preprocess",
    "recommend": "gate_select",
    "model_selection": "gate_select",
    "validate": "validate",
    "validation": "validate",
    "sanity_checked": "sanity_check",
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


def _after_plan_review(state: IntelliModelState) -> str:
    return "execute_preprocess" if state.plan_approved else "plan"


def _after_sanity_review(state: IntelliModelState) -> str:
    """Route to 'plan' when the user wants fixes, otherwise proceed to gate_review."""
    return "plan" if state.sanity_accepted is False else "gate_review"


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
        ("plan", nodes.node_plan),
        ("gate_plan_review", nodes.gate_plan_review),
        ("execute_preprocess", nodes.node_execute_preprocess),
        ("recommend", nodes.node_recommend),
        ("gate_select", nodes.gate_select),
        ("validate", nodes.node_validate),
        ("sanity_check", nodes.node_sanity_check),
        ("gate_sanity_review", nodes.gate_sanity_review),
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

    # clarify -> plan -> [gate_plan_review] -> (loop: plan | proceed: execute_preprocess)
    g.add_edge("gate_clarify", "plan")
    g.add_edge("plan", "gate_plan_review")
    g.add_conditional_edges("gate_plan_review", _after_plan_review, {"execute_preprocess": "execute_preprocess", "plan": "plan"})

    pre_r = _ok_or_error("recommend")
    g.add_conditional_edges("execute_preprocess", pre_r["router"], pre_r["map"])
    g.add_edge("recommend", "gate_select")
    g.add_edge("gate_select", "validate")
    # validate → sanity_check → gate_sanity_review → (gate_review | plan)
    val_r = _ok_or_error("sanity_check")
    g.add_conditional_edges("validate", val_r["router"], val_r["map"])
    g.add_edge("sanity_check", "gate_sanity_review")
    g.add_conditional_edges(
        "gate_sanity_review", _after_sanity_review,
        {"gate_review": "gate_review", "plan": "plan"},
    )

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
