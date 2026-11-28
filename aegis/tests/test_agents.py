"""Unit tests for individual specialist agents."""

from aegis.agents.data_analyst import DataAnalystAgent
from aegis.agents.planner import PlannerAgent
from aegis.agents.research import ResearchAgent
from aegis.agents.synthesizer import SynthesizerAgent
from aegis.agents.verification import VerificationAgent
from aegis.models.schemas import (
    AgentExecutionResult,
    AgentRole,
    ExecutionPlan,
    Finding,
    SpecialistOutput,
    SubTask,
    VerificationMetrics,
    VerificationResult,
)
from tests.fakes import FakeLLM, fake_text


def test_planner_agent():
    expected_plan = ExecutionPlan(
        task_id="plan-1",
        original_query="Analyse equipment data",
        objective="Analyze system telemetry and research guidelines",
        subtasks=[
            SubTask(
                id="st-1",
                title="Engineering Literature Review",
                description="Review operating guidelines",
                assigned_agent=AgentRole.RESEARCH,
                required_tools=["rag_search"],
            ),
            SubTask(
                id="st-2",
                title="Data Profiling",
                description="Profile dataset statistics",
                assigned_agent=AgentRole.DATA_ANALYST,
                required_tools=["sql_query"],
            ),
        ],
    )
    fake_llm = FakeLLM(responses=[expected_plan])
    planner = PlannerAgent(llm_provider=fake_llm)
    plan = planner.execute(
        query="Analyse equipment data",
        has_dataset=True,
    )
    assert len(plan.subtasks) == 2
    roles = [st.assigned_agent for st in plan.subtasks]
    assert AgentRole.RESEARCH in roles
    assert AgentRole.DATA_ANALYST in roles


def test_research_agent():
    out = SpecialistOutput(
        summary="Retrieved engineering standards for vibration limits.",
        findings=[Finding(statement="Vibration threshold standard defined.", evidence=[])],
        limitations=[],
    )
    fake_llm = FakeLLM(responses=[fake_text("Done searching."), out])
    researcher = ResearchAgent(llm_provider=fake_llm)
    st = SubTask(
        id="st-res",
        title="Literature Search",
        description="Lookup engineering guidelines",
        assigned_agent=AgentRole.RESEARCH,
    )
    res = researcher.execute(subtask=st)
    assert res.output_summary == "Retrieved engineering standards for vibration limits."
    assert len(res.findings) == 1


def test_data_analyst_agent():
    out = SpecialistOutput(
        summary="Data profiling complete.",
        findings=[Finding(statement="Dataset has 10 columns.", evidence=[])],
        limitations=[],
    )
    fake_llm = FakeLLM(responses=[fake_text("Done profiling."), out])
    analyst = DataAnalystAgent(llm_provider=fake_llm)
    st = SubTask(
        id="st-data",
        title="Data Analysis",
        description="Compute summary stats",
        assigned_agent=AgentRole.DATA_ANALYST,
    )
    res = analyst.execute(subtask=st)
    assert res.output_summary == "Data profiling complete."
    assert len(res.findings) == 1


def test_verification_agent():
    verifier = VerificationAgent(llm_provider=FakeLLM())
    out = SpecialistOutput(
        summary="Data analysis output",
        findings=[],
        limitations=[],
    )
    analyst = DataAnalystAgent(llm_provider=FakeLLM(responses=[fake_text("ok"), out]))
    res = analyst.execute(
        subtask=SubTask(id="st", title="test", description="test", assigned_agent=AgentRole.DATA_ANALYST)
    )
    v_res = verifier.execute(specialist_results=[res], original_query="Analyze equipment")
    # Per Blocker 4: empty findings has status needs_revision, quality_pass False, None metrics
    assert v_res.status == "needs_revision"
    assert v_res.metrics.supported_ratio is None
    assert v_res.metrics.quality_pass is False
    assert v_res.claims == []


def test_verification_agent_supports_cited_numeric_claim():
    from aegis.agents.verification import JudgeVerdict
    from aegis.models.schemas import EvidenceRef, ToolCallRecord

    judge_pass = JudgeVerdict(verdict="supported", quote_span="12.5", rationale="Matches SQL")
    verifier = VerificationAgent(llm_provider=FakeLLM(responses=[judge_pass]))
    call_id = "call-analyst-1"
    tool_rec = ToolCallRecord(
        call_id=call_id,
        tool_name="sql_query",
        arguments={},
        output={"pressure": 12.5},
        execution_time_ms=5.0,
        success=True,
    )
    finding = Finding(
        statement="Hydraulic pressure was 12.5 bar.",
        evidence=[EvidenceRef(kind="tool_call", ref_id=call_id)],
    )
    res = AgentExecutionResult(
        subtask_id="st",
        agent_role=AgentRole.DATA_ANALYST,
        output_summary="Data analysis output",
        findings=[finding],
        tool_calls=[tool_rec],
    )
    v_res = verifier.execute(specialist_results=[res], original_query="Analyze")
    assert v_res.metrics.quality_pass is True
    assert v_res.claims[0].status == "supported"
    assert v_res.claims[0].evidence_sources == [call_id]


def test_synthesizer_agent():
    from aegis.models.schemas import SynthesizerOutput

    draft = SynthesizerOutput(
        title="Equipment Health Inspection",
        final_finding="Telemetry and research confirm operational integrity.",
        key_conclusions=["All measured parameters within tolerance."],
        actionable_recommendations=["Maintain regular inspection cadence."],
    )
    synthesizer = SynthesizerAgent(llm_provider=FakeLLM(responses=[draft]))
    report = synthesizer.execute(
        task_id="t-synth",
        query="Inspect system",
        specialist_results=[],
        verification_result=VerificationResult(
            status="passed",
            claims=[],
            metrics=VerificationMetrics(quality_pass=True),
            unsupported_claims=[],
        ),
        trace_events=[],
    )
    assert report.executive_summary.final_finding == "Telemetry and research confirm operational integrity."
    assert len(report.executive_summary.key_conclusions) == 1
    assert len(report.executive_summary.actionable_recommendations) == 1
    assert report.executive_summary.overall_confidence is None
    assert report.executive_summary.business_impact == ""


def test_synthesizer_uses_unchecked_findings_when_verification_is_skipped():
    from aegis.models.schemas import SynthesizerOutput

    draft = SynthesizerOutput(title="Baseline", final_finding="Engine 3 needs inspection.")
    fake = FakeLLM(responses=[draft])
    synthesizer = SynthesizerAgent(llm_provider=fake)
    result = AgentExecutionResult(
        subtask_id="st",
        agent_role=AgentRole.DATA_ANALYST,
        output_summary="Analysis",
        findings=[Finding(statement="Engine 3 has the highest sensor_11 reading.", evidence=[])],
    )
    report = synthesizer.execute(
        task_id="t-skip",
        query="Which engine first?",
        specialist_results=[result],
        verification_result=VerificationResult(status="skipped"),
        trace_events=[],
    )
    prompt = fake.calls[0]["messages"][0].content[0].text
    assert "FINDINGS (NOT VERIFIED)" in prompt
    assert "Engine 3 has the highest sensor_11 reading." in prompt
    assert report.evidence_section["verification_skipped"] is True
    assert report.evidence_section["verified_claims"] == []
    assert any("Verification was turned off" in lim for lim in report.limitations)


def test_specialists_get_every_tool_their_role_allows():
    """A plan that lists only describe_dataset must not block the analyst's SQL."""
    analyst_llm = FakeLLM(responses=[fake_text("done"), SpecialistOutput(summary="s")])
    DataAnalystAgent(llm_provider=analyst_llm).execute(
        subtask=SubTask(id="st", description="Describe the data", assigned_agent=AgentRole.DATA_ANALYST, required_tools=["describe_dataset"])
    )
    assert sorted(t.name for t in analyst_llm.calls[0]["tools"]) == ["describe_dataset", "sql_query"]

    research_llm = FakeLLM(responses=[fake_text("done"), SpecialistOutput(summary="s")])
    ResearchAgent(llm_provider=research_llm).execute(
        subtask=SubTask(id="st", description="Look up sensor_11", assigned_agent=AgentRole.RESEARCH, required_tools=[])
    )
    assert [t.name for t in research_llm.calls[0]["tools"]] == ["rag_search"]


def test_planner_prompt_keeps_research_to_document_lookups():
    prompt = PlannerAgent.SYSTEM_PROMPT
    assert "Never give 'research' a subtask to summarise" in prompt
    assert "writer does that automatically" in prompt


def test_synthesizer_maps_citations_to_verified_claim_indexes():
    from aegis.models.llm_outputs import CitedStatement
    from aegis.models.schemas import ClaimVerification, SynthesizerOutput

    claims = [
        ClaimVerification(claim="Engine 20 has the highest Ps30.", status="supported"),
        ClaimVerification(claim="Engine 3 is fine.", status="unsupported"),
        ClaimVerification(claim="Trends beat single readings.", status="supported"),
    ]
    draft = SynthesizerOutput(
        title="T",
        final_finding="Inspect engine 20 first.",
        final_finding_claims=[1, 1, 9],  # duplicate and out-of-range numbers are dropped
        key_conclusions=["A plain conclusion"],
        actionable_recommendations=[CitedStatement(text="Inspect 20", claims=[1]), CitedStatement(text="Use trends", claims=[2, 0])],
    )
    fake = FakeLLM(responses=[draft])
    report = SynthesizerAgent(llm_provider=fake).execute(
        task_id="t", query="q", specialist_results=[],
        verification_result=VerificationResult(status="needs_revision", claims=claims), trace_events=[],
    )
    prompt = fake.calls[0]["messages"][0].content[0].text
    assert "[1] Engine 20 has the highest Ps30." in prompt and "[2] Trends beat single readings." in prompt
    assert "Engine 3 is fine." not in prompt.split("Audit Notes")[0]
    # Numbers 1 and 2 are the 1st and 2nd verified claims: indexes 0 and 2 in the claim list.
    assert report.citations.model_dump() == {
        "refers_to": "claims",
        "final_finding": [0],
        "key_conclusions": [[]],
        "actionable_recommendations": [[0], [2]],
    }
    assert report.executive_summary.actionable_recommendations == ["Inspect 20", "Use trends"]
    assert report.executive_summary.key_conclusions == ["A plain conclusion"]
