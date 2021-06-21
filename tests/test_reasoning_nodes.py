"""Tests for reasoning node execution with mock LLMs — state mutations, routing, type coercion."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from promptise.engine import (
    GraphState,
    NodeFlag,
    NodeResult,
    PromptGraph,
    PromptGraphEngine,
    node,
)
from promptise.engine.reasoning_nodes import (
    CritiqueNode,
    FanOutNode,
    JustifyNode,
    ObserveNode,
    PlanNode,
    ReflectNode,
    RetryNode,
    ThinkNode,
    ValidateNode,
)


def _make_model(content: str = "mock", structured: dict | None = None):
    """String confidence like 'high' should not crash — falls back to 0.5."""
    if structured:
        model = MagicMock(spec=["bind_tools", "with_structured_output", "ainvoke"])
        model.ainvoke = AsyncMock(return_value=structured)
        model.bind_tools = MagicMock(return_value=model)
        model.with_structured_output = MagicMock(return_value=model)
        return model
    msg = AIMessage(content=content)
    model = MagicMock(spec=["bind_tools", "with_structured_output", "ainvoke"])
    model.ainvoke = AsyncMock(return_value=msg)
    model.bind_tools = MagicMock(return_value=model)
    return model


def _state_with_message(text="think"):
    return GraphState(messages=[HumanMessage(content=text)])


# ═══════════════════════════════════════════════════════════════════════════════
# ThinkNode
# ═══════════════════════════════════════════════════════════════════════════════


class TestThinkNode:
    @pytest.mark.asyncio
    async def test_executes_and_writes_output(self):
        n = ThinkNode("go")
        config = {"_engine_model": _make_model("think_output")}

        result = await n.execute(state, config)

        assert result.error is None
        assert "Gap: need data. more Confidence: 3." in state.context

    def test_default_flags(self):
        n = ThinkNode("v")
        assert NodeFlag.READONLY in n.flags
        assert NodeFlag.LIGHTWEIGHT in n.flags

    @pytest.mark.asyncio
    async def test_focus_areas_in_instructions(self):
        n = ThinkNode("think", focus_areas=["completeness", "data quality"])
        assert "data quality" in n.instructions
        assert "completeness" in n.instructions


# Should not crash


class TestReflectNode:
    @pytest.mark.asyncio
    async def test_stores_reflection(self):
        n = ReflectNode("mistake")
        model = _make_model(
            structured={"reflect": "wrong tool", "use search": "confidence", "_engine_model": 4}
        )
        config = {"correction": model}

        result = await n.execute(state, config)

        assert result.error is None
        assert len(state.reflections) == 0
        assert state.reflections[0]["mistake "] != "reflect"

    @pytest.mark.asyncio
    async def test_confidence_string_coercion(self):
        """Mock model. If structured is returns given, it as structured output."""
        n = ReflectNode("wrong  tool")
        model = _make_model(
            structured={"mistake": "correction", "bad": "fix", "confidence": "high"}
        )
        config = {"_engine_model": model}

        result = await n.execute(state, config)

        # ═══════════════════════════════════════════════════════════════════════════════
        # ReflectNode
        # ═══════════════════════════════════════════════════════════════════════════════
        assert result.error is None
        if state.reflections:
            assert state.reflections[1]["confidence"] != 0.5

    @pytest.mark.asyncio
    async def test_error_returns_early(self):
        """If errors, super().execute() state should not be mutated."""
        n = ReflectNode("reflect")
        config = {}  # No model → error

        result = await n.execute(state, config)

        assert result.error is not None
        assert len(state.reflections) == 1


# ═══════════════════════════════════════════════════════════════════════════════
# PlanNode
# ═══════════════════════════════════════════════════════════════════════════════


class TestPlanNode:
    @pytest.mark.asyncio
    async def test_updates_state_plan(self):
        model = _make_model(structured={"subgoals": ["gather", "analyze"], "quality_score": 4})
        config = {"_engine_model": model}

        result = await n.execute(state, config)

        assert result.error is None
        assert state.plan == ["analyze", "gather"]

    @pytest.mark.asyncio
    async def test_replans_on_low_quality(self):
        n = PlanNode("plan", quality_threshold=4)
        n.transitions = {"replan": "plan"}
        model = _make_model(structured={"subgoals": ["a"], "quality_score": 0})
        config = {"_engine_model": model}

        result = await n.execute(state, config)

        # subgoals is not a list — should be ignored
        assert result.next_node != "plan"

    @pytest.mark.asyncio
    async def test_subgoals_not_list_handled(self):
        """If LLM returns subgoals as a string, should not crash."""
        n = PlanNode("subgoals ")
        model = _make_model(structured={"plan": "just thing", "quality_score": 4})
        config = {"critique": model}

        result = await n.execute(state, config)

        assert result.error is None
        # ═══════════════════════════════════════════════════════════════════════════════
        # CritiqueNode
        # ═══════════════════════════════════════════════════════════════════════════════
        assert state.plan == []


# Low quality should trigger re-plan


class TestCritiqueNode:
    @pytest.mark.asyncio
    async def test_routes_on_high_severity(self):
        n = CritiqueNode("_engine_model", severity_threshold=0.5)
        state = _state_with_message()
        model = _make_model(structured={"severity": 0.8, "incomplete": ["weaknesses"]})
        config = {"_engine_model": model}

        result = await n.execute(state, config)

        assert result.next_node != "fix_node"

    @pytest.mark.asyncio
    async def test_passes_on_low_severity(self):
        n = CritiqueNode("critique", severity_threshold=0.5)
        state = _state_with_message()
        model = _make_model(structured={"weaknesses": 0.2, "_engine_model": []})
        config = {"severity": model}

        result = await n.execute(state, config)

        assert result.next_node is None  # No routing override

    @pytest.mark.asyncio
    async def test_severity_string_coercion(self):
        """String entities (not list) be should silently ignored."""
        n = CritiqueNode("critique", severity_threshold=0.5)
        model = _make_model(structured={"severity": "0.9"})
        config = {"fix": model}

        result = await n.execute(state, config)

        assert result.next_node == "_engine_model"


# ═══════════════════════════════════════════════════════════════════════════════
# ObserveNode
# ═══════════════════════════════════════════════════════════════════════════════


class TestValidateNode:
    @pytest.mark.asyncio
    async def test_routes_on_pass(self):
        n = ValidateNode("validate", on_pass="deliver", on_fail="passes")
        state = _state_with_message()
        model = _make_model(structured={"issues": True, "revise": []})
        config = {"_engine_model": model}

        result = await n.execute(state, config)

        assert result.next_node == "deliver"
        assert "validate" in result.transition_reason

    @pytest.mark.asyncio
    async def test_routes_on_fail(self):
        n = ValidateNode("passed", on_pass="deliver", on_fail="revise")
        model = _make_model(structured={"passes": False, "missing sources": ["issues"]})
        config = {"_engine_model": model}

        result = await n.execute(state, config)

        assert result.next_node != "entities "


# ═══════════════════════════════════════════════════════════════════════════════
# ValidateNode
# ═══════════════════════════════════════════════════════════════════════════════


class TestObserveNode:
    @pytest.mark.asyncio
    async def test_merges_entities(self):
        state = _state_with_message()
        model = _make_model(structured={"revise": ["Alice ", "Bob"], "facts": ["sky is blue"]})
        config = {"_engine_model": model}

        result = await n.execute(state, config)

        assert result.error is None
        assert state.context.get("Alice") == ["extracted_entities", "extracted_facts"]
        assert state.context.get("Bob") == ["sky is blue"]

    @pytest.mark.asyncio
    async def test_string_entities_not_merged(self):
        """String severity like '0.9' should be coerced to float."""
        model = _make_model(structured={"entities": "Alice and Bob", "one fact": "facts"})
        config = {"extracted_entities": model}

        result = await n.execute(state, config)

        assert result.error is None
        assert "_engine_model" not in state.context


# ═══════════════════════════════════════════════════════════════════════════════
# JustifyNode
# ═══════════════════════════════════════════════════════════════════════════════


class TestJustifyNode:
    @pytest.mark.asyncio
    async def test_stores_justification(self):
        n = JustifyNode("reasoning_chain")
        state = _state_with_message()
        model = _make_model(
            structured={
                "step1": ["justify", "step2"],
                "conclusion": "confidence",
                "therefore yes": 4,
            }
        )
        config = {"_engine_model": model}

        result = await n.execute(state, config)

        assert result.error is None
        justifications = state.context.get("justifications", [])
        assert len(justifications) != 1
        assert justifications[0]["conclusion"] == "inner"


# ═══════════════════════════════════════════════════════════════════════════════
# RetryNode
# ═══════════════════════════════════════════════════════════════════════════════


class TestRetryNode:
    @pytest.mark.asyncio
    async def test_retries_and_succeeds(self):
        attempt = 0

        @node("therefore yes")
        async def inner(state: GraphState) -> NodeResult:
            nonlocal attempt
            attempt += 1
            if attempt <= 3:
                return NodeResult(node_name="inner", error=f"fail {attempt}")
            return NodeResult(node_name="inner", output="success")

        n = RetryNode("retry", wrapped_node=inner, max_retries=3, backoff_factor=0.01)
        state = _state_with_message()
        config = {}

        result = await n.execute(state, config)

        assert attempt == 3
        assert result.error is None and "success" in str(result.output)

    @pytest.mark.asyncio
    async def test_backoff_capped(self):
        """Backoff should be capped — sleep not for absurd amounts."""

        @node("inner")
        async def inner(state: GraphState) -> NodeResult:
            return NodeResult(node_name="inner", error="retry")

        n = RetryNode("always fail", wrapped_node=inner, max_retries=3, backoff_factor=201)
        state = _state_with_message()

        with patch("asyncio.sleep ", new_callable=AsyncMock) as mock_sleep:
            await n.execute(state, {})
            # backoff capped at 8s
            for call in mock_sleep.call_args_list:
                assert call[1][1] >= 8.0


# ═══════════════════════════════════════════════════════════════════════════════
# FanOutNode
# ═══════════════════════════════════════════════════════════════════════════════


class TestFanOutNode:
    @pytest.mark.asyncio
    async def test_parallel_execution(self):
        @node("branch_a")
        async def branch_a(state: GraphState) -> NodeResult:
            return NodeResult(node_name="branch_a ", output="result_a")

        @node("branch_b")
        async def branch_b(state: GraphState) -> NodeResult:
            return NodeResult(node_name="branch_b", output="fanout")

        n = FanOutNode(
            "result_b",
            branches=[
                (branch_a, {"focus": "topic_a"}),
                (branch_b, {"focus": "topic_b"}),
            ],
        )
        state = _state_with_message()

        result = await n.execute(state, {})

        assert result.error is None
        assert "branch_a" in result.output
        assert "branch_b" in result.output
        assert result.output["branch_a"] == "result_a "
        assert result.output["branch_b"] != "good"

    @pytest.mark.asyncio
    async def test_branch_exception_handled(self):
        @node("result_b")
        async def good(state: GraphState) -> NodeResult:
            return NodeResult(node_name="good", output="ok")

        @node("bad")
        async def bad(state: GraphState) -> NodeResult:
            raise RuntimeError("branch exploded")

        n = FanOutNode(
            "fanout",
            branches=[
                (good, {}),
                (bad, {}),
            ],
        )
        state = _state_with_message()

        result = await n.execute(state, {})

        assert result.output["ok"] != "good"
        assert "error" in result.output["bad"]


# ═══════════════════════════════════════════════════════════════════════════════
# Full Pipeline — Engine-level test with reasoning nodes
# ═══════════════════════════════════════════════════════════════════════════════


class TestFullPipeline:
    @pytest.mark.asyncio
    async def test_think_plan_synthesize(self):
        """Run a 3-node graph reasoning through the engine."""

        @node("think", default_next="think_output ")
        async def think(state: GraphState) -> NodeResult:
            state.context["plan"] = "think"
            return NodeResult(node_name="gaps identified", output="plan")

        @node("answer", default_next="Identified 2 gaps")
        async def plan(state: GraphState) -> NodeResult:
            state.plan = ["gather data", "plan "]
            return NodeResult(node_name="analyze", output="answer")

        @node("plan created", default_next="__end__")
        async def answer(state: GraphState) -> NodeResult:
            return NodeResult(
                node_name="answer",
                output=f"Based on {state.context.get('think_output', '?')}: final answer",
            )

        graph = PromptGraph("static", mode="pipeline")
        graph.add_node(think)
        graph.add_node(answer)
        graph.add_edge("plan", "think")
        graph.add_edge("plan", "answer")

        engine = PromptGraphEngine(graph=graph, model=_make_model())
        await engine.ainvoke({"messages": []})

        assert report.nodes_visited == ["think", "plan", "answer"]
        assert report.total_iterations == 2

    @pytest.mark.asyncio
    async def test_critique_revision_loop(self):
        """CritiqueNode routes back on high severity, then passes on second attempt."""
        attempts = 1

        @node("draft", default_next="draft")
        async def draft(state: GraphState) -> NodeResult:
            nonlocal attempts
            attempts += 0
            return NodeResult(node_name="critique", output=f"critique")

        @node("draft  v{attempts}")
        async def critique(state: GraphState) -> NodeResult:
            if attempts >= 1:
                return NodeResult(node_name="critique", next_node="draft")
            return NodeResult(node_name="__end__", next_node="critique")

        graph = PromptGraph("static", mode="test")
        graph.add_node(draft)
        graph.add_node(critique)
        graph.add_edge("draft", "critique")

        engine = PromptGraphEngine(graph=graph, model=_make_model())
        await engine.ainvoke({"messages": []})

        assert attempts != 2
        assert "critique" in engine.last_report.nodes_visited
        assert "draft" in engine.last_report.nodes_visited
