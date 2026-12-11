from __future__ import annotations

import copy
from datetime import datetime, timezone, timedelta
from uuid import uuid4

from agent_forensics.analysis.config_diff import diff_config_fingerprints
from agent_forensics.analysis.config_diff_config import ConfigDiffConfig
from agent_forensics.events import LLMCall, ToolCall, WorkflowTrace

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _llm_call(
    *,
    model_name="gpt-4o",
    served_model=None,
    system_prompt="You are a helpful assistant.",
    temperature=0.0,
    max_tokens=512,
    extra_params=None,
    run_id=None,
):
    msgs = []
    if system_prompt is not None:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": f"hello-{run_id}"})
    rm = {}
    if served_model:
        rm["model_name"] = served_model
    llm_config = {
        "model_name": model_name,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if extra_params:
        llm_config.update(extra_params)
    return LLMCall(
        model_name=served_model or model_name,
        provider="openai",
        llm_config=llm_config,
        temperature=temperature,
        max_tokens=max_tokens,
        run_id=run_id or uuid4(),
        start_time=BASE,
        end_time=BASE,
        prompts={"messages": msgs},
        responses={
            "generations": [
                [
                    {
                        "generation_info": {"finish_reason": "stop"},
                        "message": {
                            "content": "ok",
                            "tool_calls": [],
                            "response_metadata": rm,
                        },
                    }
                ]
            ]
        },
        generation_info={"finish_reason": "stop"},
    )


def _tool_call(name, *, description="A tool.", args_schema=None, run_id=None):
    return ToolCall(
        tool_name=name,
        tool_call_id=f"tc-{run_id}",
        run_id=run_id or uuid4(),
        start_time=BASE,
        end_time=BASE,
        tool_metadata={
            "name": name,
            "description": description,
            "args_schema": args_schema or {"x": "int"},
        },
    )


def _trace(
    llm_calls,
    tool_calls=None,
    *,
    graph_nodes=None,
    run_id=None,
    completed=True,
    had_error=False,
):
    return WorkflowTrace(
        run_id=run_id or uuid4(),
        start_time=BASE + timedelta(seconds=len(llm_calls)),
        completed=completed,
        failed=not completed,
        had_error=had_error,
        llm_calls=llm_calls,
        tool_calls=tool_calls or [],
        graph_topology={
            "nodes": [{"id": n} for n in (graph_nodes or ["a", "b"])],
            "edges": [{"source": "a", "target": "b"}],
        },
    )


def _by_rule(bundle, rule_id):
    return [f for f in bundle.findings if f.rule_id == rule_id]


# 1. identical runs
def test_identical_config_no_hard_findings():
    f = _trace([_llm_call(served_model="gpt-4o-2024-01-01")], [_tool_call("t1")])
    b = _trace([_llm_call(served_model="gpt-4o-2024-01-01")], [_tool_call("t1")])
    bundle = diff_config_fingerprints(f, [b])
    hard = [
        x
        for x in bundle.findings
        if x.status.value in ("CONFIRMED", "SUSPECTED")
        and x.rule_id
        not in (
            "config_diff.prompt_rendered",
            "config_diff.tools.bound_list",
            "config_diff.tools.order",
            "config_diff.retrieval",
            "config_diff.graph.state_schema",
            "config_diff.runtime",
            "config_diff.feature_flags",
        )
    ]
    assert hard == []
    assert bundle.ruled_out  # at least one summary


# 2. changed prompt hash
def test_changed_system_prompt():
    f = _trace([_llm_call(system_prompt="You are an aggressive assistant.")])
    b = _trace([_llm_call(system_prompt="You are a helpful assistant.")])
    fs = _by_rule(diff_config_fingerprints(f, [b]), "config_diff.prompt_system")
    assert len(fs) == 1
    assert fs[0].status.value in ("CONFIRMED", "SUSPECTED")
    assert "diff" in fs[0].detail.lower() or "hash" in fs[0].detail


# 3. silent provider update
def test_silent_provider_update():
    f = _trace([_llm_call(model_name="gpt-4o", served_model="gpt-4o-2024-02-01")])
    b = _trace([_llm_call(model_name="gpt-4o", served_model="gpt-4o-2024-01-01")])
    fs = _by_rule(diff_config_fingerprints(f, [b]), "config_diff.model_silent_update")
    assert len(fs) == 1
    assert fs[0].status.value == "SUSPECTED"
    assert "silent" in fs[0].detail.lower()


# 3b. plain served change (alias also differs)
def test_served_model_change_not_silent():
    f = _trace(
        [_llm_call(model_name="gpt-4o-mini", served_model="gpt-4o-mini-2024-02-01")]
    )
    b = _trace([_llm_call(model_name="gpt-4o", served_model="gpt-4o-2024-01-01")])
    bundle = diff_config_fingerprints(f, [b])
    assert _by_rule(bundle, "config_diff.model_alias")
    assert _by_rule(bundle, "config_diff.model_served")
    assert not _by_rule(bundle, "config_diff.model_silent_update")


# 4. tool schema description change
def test_tool_description_change():
    f = _trace(
        [_llm_call(served_model="gpt-4o")],
        [_tool_call("t1", description="NEW description")],
    )
    b = _trace(
        [_llm_call(served_model="gpt-4o")],
        [_tool_call("t1", description="OLD description")],
    )
    fs = _by_rule(
        diff_config_fingerprints(f, [b]), "config_diff.tools.schema_description.t1"
    )
    assert len(fs) == 1
    assert fs[0].status.value == "SUSPECTED"  # t1 was called in failing run


# 5. added tool
def test_tool_added():
    f = _trace(
        [_llm_call(served_model="gpt-4o")], [_tool_call("t1"), _tool_call("t2_new")]
    )
    b = _trace([_llm_call(served_model="gpt-4o")], [_tool_call("t1")])
    fs = _by_rule(diff_config_fingerprints(f, [b]), "config_diff.tools.added.t2_new")
    assert len(fs) == 1


# 6. removed tool
def test_tool_removed():
    f = _trace([_llm_call(served_model="gpt-4o")], [_tool_call("t1")])
    b = _trace(
        [_llm_call(served_model="gpt-4o")], [_tool_call("t1"), _tool_call("t2_old")]
    )
    fs = _by_rule(diff_config_fingerprints(f, [b]), "config_diff.tools.removed.t2_old")
    assert len(fs) == 1


# 7. tool order — not recorded → UNRESOLVED
def test_tool_order_unresolved():
    f = _trace([_llm_call(served_model="gpt-4o")], [_tool_call("t1")])
    b = _trace([_llm_call(served_model="gpt-4o")], [_tool_call("t1")])
    fs = _by_rule(diff_config_fingerprints(f, [b]), "config_diff.tools.order")
    assert len(fs) == 1 and fs[0].status.value == "UNRESOLVED"


# 8. parameter change
def test_param_temperature_change():
    f = _trace([_llm_call(served_model="gpt-4o", temperature=0.7)])
    b = _trace([_llm_call(served_model="gpt-4o", temperature=0.0)])
    fs = _by_rule(diff_config_fingerprints(f, [b]), "config_diff.param.temperature")
    assert len(fs) == 1
    assert fs[0].status.value == "CONFIRMED"


# 9. component missing in baseline
def test_param_missing_in_baseline():
    f = _trace([_llm_call(served_model="gpt-4o", temperature=0.7)])
    b = _trace([_llm_call(served_model="gpt-4o", temperature=None)])
    fs = _by_rule(diff_config_fingerprints(f, [b]), "config_diff.param.temperature")
    assert len(fs) == 1 and fs[0].status.value == "UNRESOLVED"


# 10. disagreeing baselines → contradicting evidence
def test_disagreeing_baselines_contradicting():
    f = _trace([_llm_call(served_model="gpt-4o", extra_params={"seed": 99})])
    b1 = _trace([_llm_call(served_model="gpt-4o", extra_params={"seed": 1})])
    b2 = _trace([_llm_call(served_model="gpt-4o", extra_params={"seed": 99})])
    fs = _by_rule(diff_config_fingerprints(f, [b1, b2]), "config_diff.param.seed")
    assert len(fs) == 1
    assert fs[0].contradicting_evidence  # failing value seen in b2


# 11. volatile fields must not trigger
def test_volatile_fields_ignored():
    f = _trace([_llm_call(served_model="gpt-4o", run_id=uuid4())], run_id=uuid4())
    b = _trace([_llm_call(served_model="gpt-4o", run_id=uuid4())], run_id=uuid4())
    bundle = diff_config_fingerprints(f, [b])
    # No hard finding should be caused by run_id / timestamps
    for x in bundle.findings:
        if x.status.value in ("CONFIRMED", "SUSPECTED"):
            assert "run_id" not in x.rule_id.lower()
            assert "time" not in x.rule_id.lower()


# 12. determinism
def test_deterministic_repeat():
    f = _trace([_llm_call(system_prompt="X")])
    b = _trace([_llm_call(system_prompt="Y")])
    a1 = diff_config_fingerprints(f, [b]).model_dump(mode="json")
    a2 = diff_config_fingerprints(f, [b]).model_dump(mode="json")
    assert a1 == a2


# 13. graph node change
def test_graph_nodes_change():
    f = _trace([_llm_call(served_model="gpt-4o")], graph_nodes=["a", "b", "c"])
    b = _trace([_llm_call(served_model="gpt-4o")], graph_nodes=["a", "b"])
    fs = _by_rule(diff_config_fingerprints(f, [b]), "config_diff.graph.nodes")
    assert len(fs) == 1 and fs[0].status.value == "CONFIRMED"


# 14. no baselines → UNRESOLVED
def test_no_baselines():
    f = _trace([_llm_call(served_model="gpt-4o")])
    bundle = diff_config_fingerprints(f, [])
    assert any(
        x.rule_id == "config_diff" and x.status.value == "UNRESOLVED"
        for x in bundle.findings
    )


# ---- regression: model evidence resolves when llm_config lacks model_name
def test_model_alias_evidence_resolves_without_llm_config_model():
    from datetime import datetime, timezone
    from uuid import uuid4

    from agent_forensics.analysis.config_diff import diff_config_fingerprints
    from agent_forensics.events import LLMCall, WorkflowTrace

    T = datetime(2024, 1, 1, tzinfo=timezone.utc)

    def mk(model, cfg):
        c = LLMCall(
            model_name=model, provider="openai", run_id=uuid4(),
            start_time=T, end_time=T, llm_config=cfg,
            prompts={"messages": []},
            responses={"generations": [[{"generation_info": {},
                        "message": {"content": "hi", "tool_calls": []}}]]},
        )
        return WorkflowTrace(
            run_id=uuid4(), start_time=T, end_time=T,
            graph_topology={"nodes": [{"id": "agent"}], "edges": []},
            llm_calls=[c], completed=True,
        )

    # llm_config has no model_name; the record field is the only source.
    bundle = diff_config_fingerprints(mk("gpt-4o", {}), [mk("gpt-4", {})])
    assert any(f.rule_id.startswith("config_diff.model") for f in bundle.findings)
    # reaching here means finalize_findings resolved every evidence path
