mod common;

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::temp_dir;
use nyx_agents::agent::{Agent, AgentEvent, AgentLimits, RunOptions};
use nyx_agents::memory::MemoryStore;
use nyx_agents::message::{Message, Role, ToolCall};
use nyx_agents::provider::MockProvider;
use nyx_agents::schema::{object_schema, simple_schema};
use nyx_agents::tools::{
    AuditOutcome, CancellationToken, Capability, FnTool, ToolPolicy, ToolRegistry, ToolSpec,
};
use nyx_agents::workflow::{
    evaluate_condition, is_truthy, lookup_path, render_json, render_template, Checkpoint, Step,
    StepKind, StepLog, Workflow, WorkflowContext, WorkflowResult, WorkflowRunner,
    CHECKPOINT_VERSION,
};
use nyx_agents::{AgentError, Result};
use nyx_json::Json;

fn j(s: &str) -> Json {
    Json::parse(s).unwrap()
}

fn calc_call(id: &str, expr: &str) -> ToolCall {
    let mut args = Json::obj();
    args.set("expression", Json::str(expr));
    ToolCall::new(id, "calculate", args)
}

fn shared_mock(name: &str) -> (Arc<MockProvider>, Agent) {
    let mock = Arc::new(MockProvider::new(name));
    let agent = Agent::new("test-agent", Box::new(Arc::clone(&mock)));
    (mock, agent)
}

// ---------------------------------------------------------------------------
// Agent loop
// ---------------------------------------------------------------------------

#[test]
fn agent_tool_loop_and_events() {
    let (mock, mut agent) = shared_mock("mock");
    agent.system_prompt = Some("You are a calculator assistant.".to_string());
    mock.push_tool_call("call-1", "calculate", j(r#"{"expression":"6*7"}"#));
    mock.push_text("The answer is 42.");

    let events: Arc<Mutex<Vec<AgentEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let ev = Arc::clone(&events);
    let run = agent
        .run_streaming("What is 6*7?", move |e| ev.lock().unwrap().push(e.clone()))
        .unwrap();

    assert_eq!(run.output, "The answer is 42.");
    assert_eq!(run.steps, 2);
    assert_eq!(run.finish_reason.as_deref(), Some("stop"));
    assert_eq!(run.tool_calls.len(), 1);
    let rec = &run.tool_calls[0];
    assert_eq!(rec.id, "call-1");
    assert_eq!(rec.name, "calculate");
    assert_eq!(
        rec.arguments.get("expression").unwrap().as_str(),
        Some("6*7")
    );
    assert_eq!(
        rec.result.as_ref().unwrap().get("value").unwrap().as_f64(),
        Some(42.0)
    );
    assert!(rec.error.is_none());
    assert!(run.usage.total_tokens > 0);
    assert_eq!(
        run.usage.total_tokens,
        run.usage.prompt_tokens + run.usage.completion_tokens
    );
    assert_eq!(agent.runs, 1);

    // Two provider requests: the second carries the tool result.
    let reqs = mock.requests();
    assert_eq!(reqs.len(), 2);
    let first = &reqs[0];
    assert_eq!(first.messages.len(), 2);
    assert_eq!(first.messages[0].role, Role::System);
    assert_eq!(first.messages[0].text(), "You are a calculator assistant.");
    assert_eq!(first.messages[1], Message::user("What is 6*7?"));
    assert_eq!(first.tools.len(), 2);
    assert!(first.tools.iter().any(|t| t.name == "calculate"));
    let second = &reqs[1];
    assert_eq!(second.messages.len(), 4);
    assert_eq!(second.messages[2].role, Role::Assistant);
    assert_eq!(second.messages[2].tool_calls.len(), 1);
    assert_eq!(second.messages[3].role, Role::Tool);
    assert_eq!(second.messages[3].tool_call_id.as_deref(), Some("call-1"));
    assert_eq!(second.messages[3].name.as_deref(), Some("calculate"));
    let payload = Json::parse(second.messages[3].text()).unwrap();
    assert_eq!(payload.get("value").unwrap().as_f64(), Some(42.0));

    // Conversation is retained for the next turn.
    assert_eq!(agent.conversation.len(), 4);
    assert_eq!(agent.conversation[0], Message::user("What is 6*7?"));
    assert_eq!(
        agent.conversation[3],
        Message::assistant("The answer is 42.")
    );

    // Event stream.
    let evs = events.lock().unwrap().clone();
    assert_eq!(
        evs[0],
        AgentEvent::RunStarted {
            agent: "test-agent".to_string()
        }
    );
    assert_eq!(evs[1], AgentEvent::StepStarted { step: 0 });
    assert!(
        matches!(&evs[2], AgentEvent::ToolCallStarted { id, name, .. } if id == "call-1" && name == "calculate")
    );
    assert!(
        matches!(&evs[3], AgentEvent::ToolCallFinished { id, ok: true, error: None, .. } if id == "call-1")
    );
    assert_eq!(evs[4], AgentEvent::StepStarted { step: 1 });
    let deltas: String = evs[5..evs.len() - 1]
        .iter()
        .map(|e| match e {
            AgentEvent::TextDelta(d) => d.as_str(),
            other => panic!("unexpected event {:?}", other),
        })
        .collect();
    assert_eq!(deltas, "The answer is 42.");
    assert!(evs.len() > 7, "expected streamed deltas");
    assert_eq!(
        evs.last().unwrap(),
        &AgentEvent::Completed {
            output: "The answer is 42.".to_string(),
            steps: 2,
            tool_calls: 1
        }
    );

    // Multi-turn: the third request includes the earlier exchange.
    mock.push_text("second answer");
    let run2 = agent.run("And 7*6?").unwrap();
    assert_eq!(run2.output, "second answer");
    assert_eq!(run2.steps, 1);
    let reqs = mock.requests();
    let third = reqs.last().unwrap();
    // [system, u1, assistant(tool calls), tool, a1, u2]
    assert_eq!(third.messages.len(), 6);
    assert_eq!(
        third.messages[0],
        Message::system("You are a calculator assistant.")
    );
    assert_eq!(third.messages[4], Message::assistant("The answer is 42."));
    assert_eq!(third.messages[5], Message::user("And 7*6?"));
    assert_eq!(agent.runs, 2);
    assert_eq!(agent.conversation.len(), 6);

    // Empty input is rejected without touching the provider.
    let before = mock.requests().len();
    assert!(matches!(agent.run("   "), Err(AgentError::Invalid(_))));
    assert_eq!(mock.requests().len(), before);
}

#[test]
fn agent_tool_errors_are_reported_to_model() {
    let (mock, mut agent) = shared_mock("mock");
    // Turn 1: a tool whose arguments fail schema validation; turn 2: a tool
    // whose invocation fails at runtime (division by zero).
    let mut bad_args = Json::obj();
    bad_args.set("wrong", Json::int(1));
    mock.push_tool_calls(vec![
        ToolCall::new("c1", "calculate", bad_args),
        calc_call("c2", "1/0"),
    ]);
    mock.push_text("Sorry, I could not compute that.");

    let run = agent.run("compute").unwrap();
    assert_eq!(run.output, "Sorry, I could not compute that.");
    assert_eq!(run.tool_calls.len(), 2);
    assert!(run.tool_calls[0].result.is_none());
    assert!(run.tool_calls[0]
        .error
        .as_ref()
        .unwrap()
        .contains("validation"));
    assert!(run.tool_calls[1].result.is_none());
    assert!(run.tool_calls[1]
        .error
        .as_ref()
        .unwrap()
        .contains("division by zero"));

    let reqs = mock.requests();
    let second = &reqs[1];
    // user, assistant(tool calls), tool, tool
    assert_eq!(second.messages.len(), 4);
    assert_eq!(second.messages[2].role, Role::Tool);
    assert_eq!(second.messages[2].tool_call_id.as_deref(), Some("c1"));
    let err1 = Json::parse(second.messages[2].text()).unwrap();
    assert_eq!(
        err1.get("error").unwrap().get("kind").unwrap().as_str(),
        Some("validation")
    );
    assert_eq!(second.messages[3].tool_call_id.as_deref(), Some("c2"));
    let err2 = Json::parse(second.messages[3].text()).unwrap();
    assert_eq!(
        err2.get("error").unwrap().get("kind").unwrap().as_str(),
        Some("validation")
    );

    // Both failures are visible in the audit log.
    let outcomes: Vec<AuditOutcome> = agent
        .tools
        .audit_entries()
        .iter()
        .map(|e| e.outcome)
        .collect();
    assert_eq!(
        outcomes,
        vec![AuditOutcome::InvalidArgs, AuditOutcome::Error]
    );
    // Errors are reported to the model, not treated as run failures.
    assert_eq!(agent.runs, 1);
}

#[test]
fn agent_unknown_and_denied_tools() {
    let mut reg = ToolRegistry::with_compute_tools();
    // Registered with a compute-only policy although it declares Network.
    reg.register(
        Box::new(FnTool::new(
            ToolSpec::new(
                "fetch_url",
                "network fetch",
                simple_schema("object"),
                vec![Capability::Network],
            ),
            |_, _| Ok(Json::str("should never run")),
        )),
        ToolPolicy::compute(),
    )
    .unwrap();
    let mock = Arc::new(MockProvider::new("mock"));
    let mut agent = Agent::new("a", Box::new(Arc::clone(&mock))).with_tools(reg);
    mock.push_tool_calls(vec![
        ToolCall::new("c1", "delete_everything", Json::obj()),
        ToolCall::new("c2", "fetch_url", j(r#"{"url":"http://example.com"}"#)),
    ]);
    mock.push_text("ok");

    let run = agent.run("do it").unwrap();
    assert_eq!(run.output, "ok");
    assert_eq!(run.tool_calls.len(), 2);
    assert!(run.tool_calls[0]
        .error
        .as_ref()
        .unwrap()
        .contains("tool not found"));
    assert!(run.tool_calls[1]
        .error
        .as_ref()
        .unwrap()
        .contains("permission denied"));

    let req = &mock.requests()[1];
    let e1 = Json::parse(req.messages[2].text()).unwrap();
    assert_eq!(
        e1.get("error").unwrap().get("kind").unwrap().as_str(),
        Some("tool_not_found")
    );
    let e2 = Json::parse(req.messages[3].text()).unwrap();
    assert_eq!(
        e2.get("error").unwrap().get("kind").unwrap().as_str(),
        Some("permission_denied")
    );
    let outcomes: Vec<AuditOutcome> = agent
        .tools
        .audit_entries()
        .iter()
        .map(|e| e.outcome)
        .collect();
    assert_eq!(outcomes, vec![AuditOutcome::NotFound, AuditOutcome::Denied]);
}

#[test]
fn agent_typed_custom_tool_arguments() {
    let mut reg = ToolRegistry::with_compute_tools();
    let mut units = simple_schema("string");
    units.set("enum", Json::arr(vec![Json::str("c"), Json::str("f")]));
    let schema = object_schema(
        vec![("city", simple_schema("string")), ("units", units)],
        &["city"],
    );
    reg.register_fn(
        ToolSpec::new(
            "get_weather",
            "Look up the weather",
            schema,
            vec![Capability::Compute],
        ),
        ToolPolicy::compute(),
        |args, _| {
            let city = args.get("city").and_then(|v| v.as_str()).unwrap();
            let units = args.get("units").and_then(|v| v.as_str()).unwrap_or("c");
            let temp = if units == "f" { 68 } else { 20 };
            let mut o = Json::obj();
            o.set("city", Json::str(city));
            o.set("units", Json::str(units));
            o.set("temp", Json::int(temp));
            Ok(o)
        },
    )
    .unwrap();

    let mock = Arc::new(MockProvider::new("mock"));
    let mut agent = Agent::new("weather", Box::new(Arc::clone(&mock))).with_tools(reg);
    // First call omits the required city; second uses an invalid enum value;
    // third is valid.
    mock.push_tool_calls(vec![
        ToolCall::new("w1", "get_weather", j(r#"{"units":"f"}"#)),
        ToolCall::new("w2", "get_weather", j(r#"{"city":"Paris","units":"k"}"#)),
        ToolCall::new("w3", "get_weather", j(r#"{"city":"Paris","units":"f"}"#)),
    ]);
    mock.push_text("It is 68F in Paris.");
    let run = agent.run("weather in Paris?").unwrap();
    assert_eq!(run.output, "It is 68F in Paris.");
    assert!(run.tool_calls[0].error.is_some());
    assert!(run.tool_calls[1].error.is_some());
    let ok = run.tool_calls[2].result.as_ref().unwrap();
    assert_eq!(ok.get("city").unwrap().as_str(), Some("Paris"));
    assert_eq!(ok.get("temp").unwrap().as_i64(), Some(68));
    assert_eq!(mock.requests()[0].tools.len(), 3);
}

#[test]
fn agent_step_and_tool_budgets_roll_back() {
    // max_steps exceeded.
    let (mock, mut agent) = shared_mock("mock");
    agent.limits = AgentLimits {
        max_steps: 2,
        provider_retries: 0,
        ..AgentLimits::default()
    };
    mock.push_tool_call("c1", "calculate", j(r#"{"expression":"1+1"}"#));
    mock.push_tool_call("c2", "calculate", j(r#"{"expression":"1+2"}"#));
    let e = agent.run("loop forever").unwrap_err();
    assert!(matches!(e, AgentError::BudgetExceeded(_)), "{:?}", e);
    assert!(e.to_string().contains("max_steps"));
    // Transactional rollback: conversation and run count are restored.
    assert!(agent.conversation.is_empty());
    assert_eq!(agent.runs, 0);
    assert_eq!(mock.requests().len(), 2);
    // Queued turns remain for a later run.
    assert_eq!(mock.pending_turns(), 0);

    // max_tool_calls exceeded mid-turn.
    let (mock, mut agent) = shared_mock("mock");
    agent.limits = AgentLimits {
        max_tool_calls: 1,
        provider_retries: 0,
        ..AgentLimits::default()
    };
    mock.push_tool_calls(vec![
        calc_call("c1", "2+2"),
        calc_call("c2", "3+3"),
        calc_call("c3", "4+4"),
    ]);
    let e = agent.run("many tools").unwrap_err();
    assert!(matches!(e, AgentError::BudgetExceeded(_)));
    assert!(e.to_string().contains("max_tool_calls"));
    assert!(agent.conversation.is_empty());
    // The first tool did execute and is audited.
    let entries = agent.tools.audit_entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].outcome, AuditOutcome::Ok);

    // After rollback the agent can still be used normally.
    mock.push_text("fresh");
    agent.limits.max_tool_calls = 16;
    let run = agent.run("hello again").unwrap();
    assert_eq!(run.output, "fresh");
    assert_eq!(agent.conversation.len(), 2);
    // Previous run's queued calls were consumed and rolled back; mock queue is empty.
    assert_eq!(mock.pending_turns(), 0);

    // Invalid configuration.
    let (_, mut agent) = shared_mock("mock");
    agent.limits.max_steps = 0;
    assert!(matches!(agent.run("hi"), Err(AgentError::Invalid(_))));
}

#[test]
fn agent_provider_retries_and_empty_responses() {
    let (mock, mut agent) = shared_mock("mock");
    agent.limits.provider_retries = 2;
    agent.limits.provider_retry_backoff_ms = 1;
    mock.push_error(AgentError::Transient("temporary glitch".to_string()));
    mock.push_error(AgentError::ProviderHttp {
        status: 503,
        message: "unavailable".to_string(),
    });
    mock.push_text("recovered");
    let run = agent.run("hi").unwrap();
    assert_eq!(run.output, "recovered");
    assert_eq!(run.steps, 1);
    assert_eq!(mock.requests().len(), 3);

    // Retries exhausted.
    let (mock, mut agent) = shared_mock("mock");
    agent.limits.provider_retries = 1;
    mock.push_error(AgentError::Transient("first".to_string()));
    mock.push_error(AgentError::Transient("second".to_string()));
    let e = agent.run("hi").unwrap_err();
    assert!(matches!(e, AgentError::Transient(_)));
    assert_eq!(mock.requests().len(), 2);
    assert!(agent.conversation.is_empty());

    // Non-transient provider errors are not retried.
    let (mock, mut agent) = shared_mock("mock");
    agent.limits.provider_retries = 3;
    mock.push_error(AgentError::Provider("bad request".to_string()));
    let e = agent.run("hi").unwrap_err();
    assert!(matches!(e, AgentError::Provider(_)));
    assert_eq!(mock.requests().len(), 1);

    // Provider returning neither content nor tool calls is an error.
    let (mock, mut agent) = shared_mock("mock");
    mock.push_text("   ");
    let e = agent.run("hi").unwrap_err();
    assert!(matches!(e, AgentError::Provider(_)));
    assert!(agent.conversation.is_empty());
}

#[test]
fn agent_cancellation_and_deadlines() {
    // Pre-cancelled token.
    let (mock, mut agent) = shared_mock("mock");
    let tok = CancellationToken::new();
    tok.cancel();
    let e = agent
        .run_with_options("hi", &RunOptions::new().with_cancel(tok), &mut |_| {})
        .unwrap_err();
    assert!(matches!(e, AgentError::Cancelled(_)));
    assert_eq!(mock.requests().len(), 0);
    assert!(agent.conversation.is_empty());

    // Expired deadline.
    let (mock, mut agent) = shared_mock("mock");
    let opts = RunOptions::new().with_deadline(Some(Instant::now() - Duration::from_millis(5)));
    let e = agent
        .run_with_options("hi", &opts, &mut |_| {})
        .unwrap_err();
    assert!(matches!(e, AgentError::Timeout(_)));
    assert_eq!(mock.requests().len(), 0);

    // A tool cancels the run; the loop stops and rolls back.
    let tok = CancellationToken::new();
    let mut reg = ToolRegistry::with_compute_tools();
    let tok_for_tool = tok.clone();
    reg.register_fn(
        ToolSpec::new(
            "stop_everything",
            "cancels the run",
            simple_schema("object"),
            vec![Capability::Compute],
        ),
        ToolPolicy::compute(),
        move |_, _| {
            tok_for_tool.cancel();
            Ok(Json::str("cancelled"))
        },
    )
    .unwrap();
    let mock = Arc::new(MockProvider::new("mock"));
    let mut agent = Agent::new("a", Box::new(Arc::clone(&mock))).with_tools(reg);
    mock.push_tool_call("c1", "stop_everything", Json::obj());
    mock.push_text("never reached");
    let e = agent
        .run_with_options("go", &RunOptions::new().with_cancel(tok), &mut |_| {})
        .unwrap_err();
    assert!(matches!(e, AgentError::Cancelled(_)));
    assert_eq!(mock.requests().len(), 1);
    assert!(agent.conversation.is_empty());

    // Slow cooperative tool exceeds the run deadline.
    let mut reg = ToolRegistry::with_compute_tools();
    reg.register_fn(
        ToolSpec::new(
            "slow",
            "sleeps",
            simple_schema("object"),
            vec![Capability::Compute],
        ),
        ToolPolicy::compute(),
        |_, ctx| {
            for _ in 0..100 {
                ctx.check()?;
                std::thread::sleep(Duration::from_millis(3));
            }
            Ok(Json::str("done"))
        },
    )
    .unwrap();
    let mock = Arc::new(MockProvider::new("mock"));
    let mut agent = Agent::new("a", Box::new(Arc::clone(&mock))).with_tools(reg);
    mock.push_tool_call("c1", "slow", Json::obj());
    let opts = RunOptions::new().with_timeout(Duration::from_millis(30));
    let started = Instant::now();
    let e = agent
        .run_with_options("go", &opts, &mut |_| {})
        .unwrap_err();
    assert!(matches!(e, AgentError::Timeout(_)), "{:?}", e);
    assert!(started.elapsed() < Duration::from_secs(1));
    assert!(agent.conversation.is_empty());
    // The timed-out tool call is in the audit log.
    let outcomes: Vec<AuditOutcome> = agent
        .tools
        .audit_entries()
        .iter()
        .map(|e| e.outcome)
        .collect();
    assert_eq!(outcomes, vec![AuditOutcome::Timeout]);
}

#[test]
fn agent_history_window_and_memory() {
    let mock = Arc::new(MockProvider::new("mock"));
    let memory = MemoryStore::new(128, 16).unwrap();
    let mut agent = Agent::new("mem", Box::new(Arc::clone(&mock)))
        .with_system_prompt("sys")
        .with_memory(memory)
        .with_limits(AgentLimits {
            max_history_messages: 2,
            memory_recall: 2,
            ..AgentLimits::default()
        });
    let run1 = agent.run("My name is Ada and I love Rust").unwrap();
    assert_eq!(run1.output, "echo: My name is Ada and I love Rust");
    assert_eq!(agent.memory.as_ref().unwrap().len(), 1);
    // No memories existed for the first request.
    assert_eq!(mock.requests()[0].messages.len(), 2);

    let run2 = agent.run("What is my name?").unwrap();
    assert_eq!(run2.output, "echo: What is my name?");
    let req2 = &mock.requests()[1];
    // [system prompt, recalled memories, history window -> starts at user]
    assert_eq!(req2.messages[0], Message::system("sys"));
    let mem_msg = &req2.messages[1];
    assert_eq!(mem_msg.role, Role::System);
    assert!(
        mem_msg.text().contains("Relevant memories:"),
        "{}",
        mem_msg.text()
    );
    assert!(mem_msg.text().contains("Ada"), "{}", mem_msg.text());
    // History window: last 2 messages of [u1, a1, u2] are [a1, u2]; truncated
    // history is advanced to the next user turn, so only u2 is included.
    assert_eq!(req2.messages[2], Message::user("What is my name?"));
    assert_eq!(req2.messages.len(), 3);

    // The full conversation is still kept locally.
    assert_eq!(agent.conversation.len(), 4);
    assert_eq!(agent.memory.as_ref().unwrap().len(), 2);

    // Without memory injection when disabled.
    agent.limits.memory_recall = 0;
    let _ = agent.run("third question").unwrap();
    let reqs3 = mock.requests();
    let req3 = reqs3.last().unwrap();
    assert!(req3
        .messages
        .iter()
        .all(|m| !m.text().contains("Relevant memories:")));

    // Dangling tool messages are never the first message of a request.
    let (mock2, mut agent2) = shared_mock("mock2");
    agent2.limits.max_history_messages = 1;
    mock2.push_tool_call("c1", "calculate", j(r#"{"expression":"1+1"}"#));
    mock2.push_text("two");
    let run = agent2.run("one").unwrap();
    assert_eq!(run.output, "two");
    let reqs = mock2.requests();
    for req in &reqs {
        assert_eq!(req.messages[0].role, Role::User, "{:?}", req.messages);
    }
}

fn weather_registry() -> ToolRegistry {
    let mut reg = ToolRegistry::with_compute_tools();
    reg.register_fn(
        ToolSpec::new(
            "probe",
            "counts invocations",
            object_schema(vec![("tag", simple_schema("string"))], &[]),
            vec![Capability::Compute],
        ),
        ToolPolicy::compute(),
        |args, _| {
            let mut o = Json::obj();
            o.set("tag", args.get("tag").cloned().unwrap_or(Json::str("none")));
            o.set("seen", Json::Bool(true));
            Ok(o)
        },
    )
    .unwrap();
    reg
}

#[test]
fn agent_state_checkpoint() {
    let dir = temp_dir("agent_state");
    let path = dir.join("agent_state.json");
    let mock = Arc::new(MockProvider::new("mock"));
    let mut agent = Agent::new("stateful", Box::new(Arc::clone(&mock)))
        .with_system_prompt("sys")
        .with_tools(weather_registry());
    mock.push_tool_call("c1", "probe", j(r#"{"tag":"alpha"}"#));
    mock.push_text("done one");
    agent.run("first").unwrap();
    assert_eq!(agent.runs, 1);
    agent.save_state(&path).unwrap();
    let state = Json::parse(&fs::read_to_string(&path).unwrap()).unwrap();

    // Restore into a fresh agent.
    let mock2 = Arc::new(MockProvider::new("mock2"));
    let mut restored = Agent::new("stateful", Box::new(Arc::clone(&mock2)))
        .with_system_prompt("sys")
        .with_tools(weather_registry());
    restored.load_state(&path).unwrap();
    assert_eq!(restored.conversation, agent.conversation);
    assert_eq!(restored.runs, 1);
    assert_eq!(restored.to_state_json(), state);
    mock2.push_text("done two");
    let run = restored.run("second").unwrap();
    assert_eq!(run.output, "done two");
    assert_eq!(restored.runs, 2);
    // The restored conversation was sent to the provider.
    let req = &mock2.requests()[0];
    let texts: Vec<&str> = req.messages.iter().map(|m| m.text()).collect();
    assert_eq!(
        texts,
        vec![
            "sys",
            "first",
            "",
            "{\"tag\":\"alpha\",\"seen\":true}",
            "done one",
            "second"
        ]
    );
    assert_eq!(req.messages[3].role, Role::Tool);
    // Tool calls survived the roundtrip in portable form.
    assert_eq!(req.messages[2].tool_calls.len(), 1);
    assert_eq!(req.messages[2].tool_calls[0].name, "probe");
    assert_eq!(
        req.messages[2].tool_calls[0]
            .arguments
            .get("tag")
            .unwrap()
            .as_str(),
        Some("alpha")
    );

    // Corrupted / invalid states are rejected.
    assert!(matches!(
        restored.load_state_json(&j(r#"{"runs": 1}"#)),
        Err(AgentError::Invalid(_))
    ));
    assert!(matches!(
        restored.load_state_json(&j(r#"{"conversation": [{"role":"wizard","content":"x"}]}"#)),
        Err(AgentError::Invalid(_))
    ));
    assert!(matches!(
        restored.load_state_json(&j(r#"{"conversation": [{"content":"x"}]}"#)),
        Err(AgentError::Invalid(_))
    ));
    assert!(matches!(
        restored.load_state(dir.join("missing.json")),
        Err(AgentError::Io(_))
    ));
    fs::write(dir.join("bad.json"), "not json").unwrap();
    assert!(matches!(
        restored.load_state(dir.join("bad.json")),
        Err(AgentError::Json(_))
    ));
    // Failed loads leave the existing state untouched.
    assert_eq!(restored.runs, 2);
    assert_eq!(restored.conversation.len(), 6);

    // Protocol state without tool_calls / optional fields loads.
    let mut minimal = Agent::new("m", Box::new(Arc::new(MockProvider::new("m"))));
    minimal
        .load_state_json(&j(r#"{"conversation":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]}"#))
        .unwrap();
    assert_eq!(minimal.runs, 0);
    assert_eq!(minimal.conversation.len(), 2);
    minimal.reset_conversation();
    assert!(minimal.conversation.is_empty());
}

// ---------------------------------------------------------------------------
// Workflows: templates, conditions, steps
// ---------------------------------------------------------------------------

fn wf_tools() -> Arc<ToolRegistry> {
    Arc::new(ToolRegistry::with_compute_tools())
}

fn run_wf(wf: Workflow, tools: &Arc<ToolRegistry>, vars: Json) -> Result<WorkflowResult> {
    WorkflowRunner::new(wf, Arc::clone(tools)).run(vars)
}

#[test]
fn workflow_templates_and_paths() {
    let vars = j(
        r#"{"a": {"b": [10, {"c": true}]}, "num": 7, "s": "str", "obj": {"k": 1}, "flag": false, "nil": null, "items": ["x", "y"]}"#,
    );
    assert_eq!(
        lookup_path(&vars, "a.b[0]").unwrap().unwrap().as_i64(),
        Some(10)
    );
    assert_eq!(
        lookup_path(&vars, "a.b[1].c").unwrap().unwrap().as_bool(),
        Some(true)
    );
    assert_eq!(
        lookup_path(&vars, "num").unwrap().unwrap().as_i64(),
        Some(7)
    );
    assert!(lookup_path(&vars, "a.missing").unwrap().is_none());
    assert!(lookup_path(&vars, "a.b[9]").unwrap().is_none());
    assert!(lookup_path(&vars, "num.x").unwrap().is_none());
    assert!(matches!(
        lookup_path(&vars, "a.b[x]"),
        Err(AgentError::Validation(_))
    ));
    assert!(matches!(
        lookup_path(&vars, ""),
        Err(AgentError::Validation(_))
    ));
    assert!(matches!(
        lookup_path(&vars, "a..b"),
        Err(AgentError::Validation(_))
    ));
    assert!(matches!(
        lookup_path(&vars, "[0]"),
        Err(AgentError::Validation(_))
    ));

    assert_eq!(
        render_template("n={{num}} s={{s}} o={{obj}} b={{a.b[1].c}}", &vars).unwrap(),
        "n=7 s=str o={\"k\":1} b=true"
    );
    assert_eq!(render_template("plain", &vars).unwrap(), "plain");
    assert_eq!(render_template("", &vars).unwrap(), "");
    // Missing variable, unterminated expression, malformed path.
    for bad in [
        "{{missing}}",
        "x {{nope}} y",
        "{{num",
        "{{a.b[oops]}}",
        "{{}}",
    ] {
        let e = render_template(bad, &vars).unwrap_err();
        assert!(matches!(e, AgentError::Validation(_)), "{} -> {:?}", bad, e);
    }
    assert!(render_template("hello {{missing}}", &vars)
        .unwrap_err()
        .to_string()
        .contains("missing"));

    // Typed rendering: a whole-string expression preserves JSON types.
    assert_eq!(
        render_json(&Json::str("{{num}}"), &vars).unwrap(),
        Json::int(7)
    );
    assert_eq!(
        render_json(&Json::str("{{flag}}"), &vars).unwrap(),
        Json::Bool(false)
    );
    assert_eq!(
        render_json(&Json::str("{{nil}}"), &vars).unwrap(),
        Json::Null
    );
    assert_eq!(
        render_json(&Json::str("{{obj}}"), &vars).unwrap(),
        j(r#"{"k":1}"#)
    );
    assert_eq!(
        render_json(&Json::str("{{items}}"), &vars).unwrap(),
        j(r#"["x","y"]"#)
    );
    assert_eq!(
        render_json(&Json::str("v={{num}}"), &vars).unwrap(),
        Json::str("v=7")
    );
    assert_eq!(
        render_json(&Json::str("{{num}} and {{num}}"), &vars).unwrap(),
        Json::str("7 and 7")
    );
    let nested = j(r#"{"a": ["{{num}}", "x{{s}}", 5, null, true], "b": {"c": "{{obj.k}}"}}"#);
    assert_eq!(
        render_json(&nested, &vars).unwrap(),
        j(r#"{"a": [7, "xstr", 5, null, true], "b": {"c": 1}}"#)
    );
    assert_eq!(
        render_json(&j(r#""{{a.b[1]}}""#), &vars).unwrap(),
        j(r#"{"c": true}"#)
    );

    // Truthiness.
    assert!(is_truthy(&Json::Bool(true)));
    assert!(!is_truthy(&Json::Null));
    assert!(!is_truthy(&Json::int(0)));
    assert!(!is_truthy(&Json::float(0.0)));
    assert!(is_truthy(&Json::int(-1)));
    assert!(!is_truthy(&Json::str("")));
    assert!(is_truthy(&Json::str(" ")));
    assert!(!is_truthy(&j("[]")));
    assert!(is_truthy(&j("[1]")));
    assert!(!is_truthy(&j("{}")));
    assert!(is_truthy(&j(r#"{"a":1}"#)));

    // Conditions.
    let eval = |c: &str| evaluate_condition(&j(c), &vars);
    assert!(eval(r#"{"truthy": "{{num}}"}"#).unwrap());
    assert!(!eval(r#"{"truthy": "{{flag}}"}"#).unwrap());
    assert!(!eval(r#"{"truthy": "{{nil}}"}"#).unwrap());
    assert!(eval(r#"{"truthy": "{{a.b[0]}}"}"#).unwrap());
    assert!(eval(r#"{"equals": ["{{num}}", 7]}"#).unwrap());
    assert!(eval(r#"{"equals": ["{{num}}", 7.0]}"#).unwrap());
    assert!(!eval(r#"{"equals": ["{{num}}", "7"]}"#).unwrap());
    assert!(eval(r#"{"not_equals": ["{{s}}", "other"]}"#).unwrap());
    assert!(eval(r#"{"compare": {"op": "gte", "left": "{{num}}", "right": 7}}"#).unwrap());
    assert!(eval(r#"{"compare": {"op": "lt", "left": "{{num}}", "right": 8}}"#).unwrap());
    assert!(!eval(r#"{"compare": {"op": "gt", "left": "{{num}}", "right": 7}}"#).unwrap());
    assert!(eval(r#"{"compare": {"op": "lt", "left": "{{s}}", "right": "zzz"}}"#).unwrap());
    assert!(eval(r#"{"compare": {"op": "ne", "left": "a", "right": "b"}}"#).unwrap());
    assert!(eval(r#"{"exists": "a.b[1].c"}"#).unwrap());
    assert!(!eval(r#"{"exists": "a.nope"}"#).unwrap());
    assert!(eval(r#"{"and": [{"truthy": "{{num}}"}, {"exists": "s"}]}"#).unwrap());
    assert!(!eval(r#"{"and": [{"truthy": "{{num}}"}, {"truthy": "{{flag}}"}]}"#).unwrap());
    assert!(eval(r#"{"or": [{"truthy": "{{flag}}"}, {"exists": "s"}]}"#).unwrap());
    assert!(!eval(r#"{"or": [{"truthy": "{{flag}}"}, {"truthy": "{{nil}}"}]}"#).unwrap());
    assert!(eval(r#"{"not": {"truthy": "{{flag}}"}}"#).unwrap());

    // Malformed conditions.
    for bad in [
        r#"[]"#,
        r#"{}"#,
        r#"{"truthy": true, "not": true}"#,
        r#"{"unknown": 1}"#,
        r#"{"equals": [1]}"#,
        r#"{"equals": "nope"}"#,
        r#"{"compare": {"op": "gt", "left": "a", "right": 1}}"#,
        r#"{"compare": {"op": "wat", "left": 1, "right": 1}}"#,
        r#"{"compare": {"op": "gt", "left": 1}}"#,
        r#"{"compare": "x"}"#,
        r#"{"exists": 5}"#,
        r#"{"and": []}"#,
        r#"{"or": "x"}"#,
        r#"{"truthy": "{{missing}}"}"#,
    ] {
        assert!(
            evaluate_condition(&j(bad), &vars).is_err(),
            "{} should fail",
            bad
        );
    }
}

#[test]
fn workflow_sequential_conditional_validate() {
    let tools = wf_tools();
    let cond_schema = j(
        r#"{"type":"object","properties":{"label":{"enum":["big","small"]}},"required":["label"],"additionalProperties":false}"#,
    );
    let wf = Workflow::new(
        "seq",
        vec![
            Step::set("a", Json::int(5)),
            Step::template("greeting", "Hello {{user}}, a={{a}}"),
            Step::tool("twice", "calculate", j(r#"{"expression":"{{a}} * 2"}"#)),
            Step::conditional(
                "branch",
                j(r#"{"compare":{"op":"gte","left":"{{a}}","right":5}}"#),
                vec![Step::template("label", "big")],
                vec![Step::template("label", "small")],
            ),
            Step::conditional(
                "branch2",
                j(r#"{"compare":{"op":"gt","left":"{{a}}","right":10}}"#),
                vec![Step::template("label2", "huge")],
                vec![Step::template("label2", "normal")],
            ),
            Step::validate("check", j(r#"{"label":"{{label}}"}"#), cond_schema),
            Step::sequence(
                "tail",
                vec![
                    Step::template("total", "{{greeting}} => {{twice.value}}"),
                    Step::new(
                        "copy",
                        StepKind::Set {
                            value: Json::str("{{label2}}"),
                            save_as: Some("final".into()),
                        },
                    ),
                ],
            ),
        ],
    );
    let res = run_wf(wf, &tools, j(r#"{"user":"Ada"}"#)).unwrap();
    assert!(res.completed);
    assert_eq!(res.steps_executed, 7);
    let v = &res.vars;
    assert_eq!(v.get("a").unwrap().as_i64(), Some(5));
    assert_eq!(v.get("greeting").unwrap().as_str(), Some("Hello Ada, a=5"));
    assert_eq!(
        v.get("twice").unwrap().get("value").unwrap().as_f64(),
        Some(10.0)
    );
    assert_eq!(v.get("label").unwrap().as_str(), Some("big"));
    assert_eq!(v.get("label2").unwrap().as_str(), Some("normal"));
    assert_eq!(
        v.get("total").unwrap().as_str(),
        Some("Hello Ada, a=5 => 10.0")
    );
    assert_eq!(v.get("final").unwrap().as_str(), Some("normal"));
    assert_eq!(v.get("user").unwrap().as_str(), Some("Ada")); // initial var preserved

    // Step logs include nested steps.
    let names: Vec<&str> = res.log.iter().map(|l| l.step.as_str()).collect();
    for expected in [
        "a", "greeting", "twice", "branch", "label", "branch2", "label2", "check", "tail", "total",
        "copy",
    ] {
        assert!(
            names.contains(&expected),
            "missing log for {} in {:?}",
            expected,
            names
        );
    }
    assert!(res.log.iter().all(|l| l.ok));
    assert!(res.log.iter().all(|l| l.error.is_none()));

    // Null initial vars mean an empty object.
    let res = WorkflowRunner::new(Workflow::new("empty", vec![]), Arc::clone(&tools))
        .run(Json::Null)
        .unwrap();
    assert!(res.completed);
    assert_eq!(res.steps_executed, 0);
    assert_eq!(res.vars, Json::obj());

    // Non-object initial vars are rejected.
    let e = WorkflowRunner::new(Workflow::new("empty", vec![]), Arc::clone(&tools))
        .run(Json::int(1))
        .unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)));

    // Validation failure aborts the step and later steps do not run.
    let wf = Workflow::new(
        "bad-validate",
        vec![
            Step::set("x", Json::str("nope")),
            Step::validate(
                "check",
                Json::str("{{x}}"),
                j(r#"{"type":"string","enum":["yes"]}"#),
            ),
            Step::set("after", Json::Bool(true)),
        ],
    );
    let e = run_wf(wf, &tools, Json::obj()).unwrap_err();
    assert!(matches!(e, AgentError::Validation(_)));
    assert!(e.to_string().contains("enum"), "{}", e);

    // Empty step names are rejected before anything executes.
    let wf = Workflow::new(
        "nameless",
        vec![Step::set("ok", Json::int(1)), Step::set("", Json::int(2))],
    );
    let e = run_wf(wf, &tools, Json::obj()).unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)));
}

#[test]
fn workflow_parallel_branches() {
    let tools = wf_tools();
    let wf = Workflow::new(
        "par",
        vec![
            Step::set("x", Json::int(2)),
            Step::parallel(
                "fan",
                vec![
                    Step::tool("p1", "calculate", j(r#"{"expression":"{{x}} + 1"}"#)),
                    Step::tool("p2", "calculate", j(r#"{"expression":"{{x}} * 10"}"#)),
                    Step::template("p3", "x={{x}}"),
                ],
            ),
            Step::template("done", "{{p3}} -> {{p1.value}}/{{p2.value}}"),
        ],
    );
    let res = run_wf(wf.clone(), &tools, Json::obj()).unwrap();
    assert_eq!(
        res.vars.get("p1").unwrap().get("value").unwrap().as_f64(),
        Some(3.0)
    );
    assert_eq!(
        res.vars.get("p2").unwrap().get("value").unwrap().as_f64(),
        Some(20.0)
    );
    assert_eq!(res.vars.get("p3").unwrap().as_str(), Some("x=2"));
    assert_eq!(
        res.vars.get("done").unwrap().as_str(),
        Some("x=2 -> 3.0/20.0")
    );
    assert_eq!(res.steps_executed, 3);
    // Nested branch logs are merged.
    for name in ["p1", "p2", "p3"] {
        assert!(
            res.log.iter().any(|l| l.step == name && l.ok),
            "missing {}",
            name
        );
    }

    // Conflicting writes to the same variable are rejected.
    let make = |a: &str, b: &str| {
        Workflow::new(
            "conflict",
            vec![Step::parallel(
                "fan",
                vec![
                    Step::new(
                        "b1",
                        StepKind::Set {
                            value: Json::str(a),
                            save_as: Some("shared".into()),
                        },
                    ),
                    Step::new(
                        "b2",
                        StepKind::Set {
                            value: Json::str(b),
                            save_as: Some("shared".into()),
                        },
                    ),
                ],
            )],
        )
    };
    let e = run_wf(make("one", "two"), &tools, Json::obj()).unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)), "{:?}", e);
    assert!(e.to_string().contains("conflicting"), "{}", e);
    assert!(e.to_string().contains("shared"), "{}", e);
    // Identical writes are fine.
    let res = run_wf(make("same", "same"), &tools, Json::obj()).unwrap();
    assert_eq!(res.vars.get("shared").unwrap().as_str(), Some("same"));

    // A failing branch fails the parallel step and nothing is merged.
    let wf = Workflow::new(
        "par-fail",
        vec![Step::parallel(
            "fan",
            vec![
                Step::set("good", Json::int(1)),
                Step::tool("bad", "calculate", j(r#"{"expression":"1/0"}"#)),
            ],
        )],
    );
    let e = run_wf(wf, &tools, Json::obj()).unwrap_err();
    assert!(matches!(e, AgentError::Validation(_)), "{:?}", e);

    // Branches actually run concurrently.
    let sleep_branch = |name: &'static str| {
        Step::function(name, move |_| {
            std::thread::sleep(Duration::from_millis(150));
            Ok(Json::str(name))
        })
    };
    let wf = Workflow::new(
        "par-time",
        vec![Step::parallel(
            "fan",
            vec![sleep_branch("f1"), sleep_branch("f2"), sleep_branch("f3")],
        )],
    );
    let started = Instant::now();
    let res = run_wf(wf, &tools, Json::obj()).unwrap();
    let elapsed = started.elapsed();
    assert_eq!(res.vars.get("f1").unwrap().as_str(), Some("f1"));
    assert_eq!(res.vars.get("f3").unwrap().as_str(), Some("f3"));
    assert!(
        elapsed >= Duration::from_millis(140) && elapsed < Duration::from_millis(400),
        "three 150ms branches took {:?}; they do not appear to run concurrently",
        elapsed
    );

    // Empty parallel step is a no-op.
    let res = run_wf(
        Workflow::new("par-empty", vec![Step::parallel("fan", vec![])]),
        &tools,
        Json::obj(),
    )
    .unwrap();
    assert!(res.completed);
}

fn counter_tool_registry() -> (Arc<ToolRegistry>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = Arc::clone(&calls);
    let mut reg = ToolRegistry::with_compute_tools();
    reg.register(
        Box::new(FnTool::new(
            ToolSpec::new(
                "flaky",
                "fails twice then succeeds",
                simple_schema("object"),
                vec![Capability::Compute],
            ),
            move |_, _| {
                let n = calls2.fetch_add(1, Ordering::SeqCst);
                if n < 2 {
                    Err(AgentError::Transient(format!("flaky failure {}", n)))
                } else {
                    let mut o = Json::obj();
                    o.set("ok", Json::Bool(true));
                    o.set("calls", Json::int((n + 1) as i64));
                    Ok(o)
                }
            },
        )),
        ToolPolicy::compute(),
    )
    .unwrap();
    reg.register(
        Box::new(FnTool::new(
            ToolSpec::new(
                "strict",
                "always fails validation",
                simple_schema("object"),
                vec![Capability::Compute],
            ),
            |_, _| Err(AgentError::Validation("not retryable".to_string())),
        )),
        ToolPolicy::compute(),
    )
    .unwrap();
    (Arc::new(reg), calls)
}

#[test]
fn workflow_retry_semantics() {
    let (tools, calls) = counter_tool_registry();
    let wf = Workflow::new(
        "retry-ok",
        vec![Step::retry(
            "try",
            vec![Step::tool("work", "flaky", Json::obj())],
            3,
            0,
        )],
    );
    let res = run_wf(wf.clone(), &tools, Json::obj()).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(
        res.vars.get("work").unwrap().get("ok").unwrap().as_bool(),
        Some(true)
    );
    assert_eq!(
        res.vars.get("work").unwrap().get("calls").unwrap().as_i64(),
        Some(3)
    );
    let attempts: Vec<usize> = res
        .log
        .iter()
        .filter(|l| l.step == "work")
        .map(|l| l.attempt)
        .collect();
    assert_eq!(attempts, vec![1, 2, 3]);
    let oks: Vec<bool> = res
        .log
        .iter()
        .filter(|l| l.step == "work")
        .map(|l| l.ok)
        .collect();
    assert_eq!(oks, vec![false, false, true]);
    let top = res.log.iter().find(|l| l.step == "try").unwrap();
    assert!(top.ok);
    assert_eq!(top.attempt, 1);

    // Exhausted retries produce RetryExhausted naming the step and attempts.
    calls.store(0, Ordering::SeqCst);
    let wf2 = Workflow::new(
        "retry-exhausted",
        vec![Step::retry(
            "try",
            vec![Step::tool("work", "flaky", Json::obj())],
            2,
            0,
        )],
    );
    let e = run_wf(wf2, &tools, Json::obj()).unwrap_err();
    assert!(matches!(e, AgentError::RetryExhausted(_)), "{:?}", e);
    assert!(e.to_string().contains("'try'"), "{}", e);
    assert!(e.to_string().contains("2 attempt"), "{}", e);
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // Non-retryable errors are returned immediately without retrying.
    calls.store(0, Ordering::SeqCst);
    let wf3 = Workflow::new(
        "retry-strict",
        vec![Step::retry(
            "try",
            vec![Step::tool("work", "strict", Json::obj())],
            5,
            0,
        )],
    );
    let e = run_wf(wf3, &tools, Json::obj()).unwrap_err();
    assert!(matches!(e, AgentError::Validation(_)), "{:?}", e);
    assert_eq!(e.to_string(), "validation error: not retryable");

    // Failed attempts do not leak variable writes into the workflow state.
    let counter = Arc::new(AtomicUsize::new(0));
    let counter2 = Arc::clone(&counter);
    let (tools2, calls2) = counter_tool_registry();
    let wf4 = Workflow::new(
        "retry-isolated",
        vec![
            Step::set("base", Json::int(100)),
            Step::retry(
                "try",
                vec![
                    Step::function("stamp", move |vars| {
                        assert_eq!(vars.get("base").unwrap().as_i64(), Some(100));
                        let n = counter2.fetch_add(1, Ordering::SeqCst);
                        Ok(Json::int(n as i64))
                    }),
                    Step::tool("work", "flaky", Json::obj()),
                    Step::template("after", "{{stamp}}"),
                ],
                4,
                0,
            ),
        ],
    );
    let res = run_wf(wf4, &tools2, Json::obj()).unwrap();
    assert_eq!(calls2.load(Ordering::SeqCst), 3);
    // Third attempt's stamp (index 2) and its template view are kept.
    assert_eq!(res.vars.get("stamp").unwrap().as_i64(), Some(2));
    assert_eq!(res.vars.get("after").unwrap().as_str(), Some("2"));
    assert!(res.vars.get("work").is_some());
    assert!(!res.vars.get("base").unwrap().is_null());
}

#[test]
fn workflow_human_approval() {
    let tools = wf_tools();
    let mk = |approved: Option<bool>| {
        let wf = Workflow::new(
            "approval",
            vec![
                Step::set("item", Json::str("prod-cluster")),
                Step::approval("ok", "Deploy to {{item}}?"),
                Step::template("result", "approved={{ok}}"),
            ],
        );
        let mut runner = WorkflowRunner::new(wf, Arc::clone(&tools));
        if let Some(a) = approved {
            runner = runner.with_approval(Arc::new(move |_| a));
        }
        runner.run(j(r#"{"api_key":"sk-super-secret","env":"prod"}"#))
    };

    // No handler -> denied.
    let e = mk(None).unwrap_err();
    assert!(matches!(e, AgentError::ApprovalDenied(_)), "{:?}", e);

    // Handler rejects -> denied.
    let e = mk(Some(false)).unwrap_err();
    assert!(matches!(e, AgentError::ApprovalDenied(_)));
    assert!(e.to_string().contains("ok"));

    // Handler sees the rendered prompt and redacted variables.
    let seen: Arc<Mutex<Vec<(String, String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen2 = Arc::clone(&seen);
    let wf = Workflow::new(
        "approval",
        vec![
            Step::set("item", Json::str("prod-cluster")),
            Step::approval("ok", "Deploy to {{item}}?"),
            Step::template("result", "approved={{ok}}"),
        ],
    );
    let runner = WorkflowRunner::new(wf, Arc::clone(&tools)).with_approval(Arc::new(move |req| {
        seen2.lock().unwrap().push((
            req.tool.clone(),
            req.description.clone(),
            req.arguments.stringify(),
        ));
        true
    }));
    let res = runner
        .run(j(r#"{"api_key":"sk-super-secret","env":"prod"}"#))
        .unwrap();
    assert_eq!(res.vars.get("ok").unwrap().as_bool(), Some(true));
    assert_eq!(
        res.vars.get("result").unwrap().as_str(),
        Some("approved=true")
    );
    let captured = seen.lock().unwrap().clone();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].0, "workflow:ok");
    assert_eq!(captured[0].1, "Deploy to prod-cluster?");
    assert!(captured[0].2.contains("[REDACTED]"));
    assert!(!captured[0].2.contains("sk-super-secret"));
    assert!(captured[0].2.contains("prod"));

    // An approval step without a template still needs a handler.
    let wf = Workflow::new("approval2", vec![Step::approval("ok", "Proceed?")]);
    let runner = WorkflowRunner::new(wf, Arc::clone(&tools)).with_approval(Arc::new(|_| true));
    let res = runner.run(Json::obj()).unwrap();
    assert_eq!(res.vars.get("ok").unwrap().as_bool(), Some(true));
}

// ---------------------------------------------------------------------------
// Checkpoints and resume
// ---------------------------------------------------------------------------

struct FlakyOnce;

impl FlakyOnce {
    fn registry(
        _name: &'static str,
        fail_first: bool,
    ) -> (Arc<ToolRegistry>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let probe_calls = Arc::new(AtomicUsize::new(0));
        let probe_calls2 = Arc::clone(&probe_calls);
        let flaky_calls = Arc::new(AtomicUsize::new(0));
        let flaky_calls2 = Arc::clone(&flaky_calls);
        let mut reg = ToolRegistry::with_compute_tools();
        reg.register(
            Box::new(FnTool::new(
                ToolSpec::new(
                    "probe",
                    "counts calls",
                    simple_schema("object"),
                    vec![Capability::Compute],
                ),
                move |_, _| {
                    let n = probe_calls2.fetch_add(1, Ordering::SeqCst) + 1;
                    let mut o = Json::obj();
                    o.set("n", Json::int(n as i64));
                    Ok(o)
                },
            )),
            ToolPolicy::compute(),
        )
        .unwrap();
        reg.register(
            Box::new(FnTool::new(
                ToolSpec::new(
                    "flaky_once",
                    "fails once",
                    simple_schema("object"),
                    vec![Capability::Compute],
                ),
                move |_, _| {
                    let n = flaky_calls2.fetch_add(1, Ordering::SeqCst);
                    if fail_first && n == 0 {
                        Err(AgentError::Validation(
                            "flaky_once: simulated failure".to_string(),
                        ))
                    } else {
                        let mut o = Json::obj();
                        o.set("done", Json::Bool(true));
                        Ok(o)
                    }
                },
            )),
            ToolPolicy::compute(),
        )
        .unwrap();
        (Arc::new(reg), probe_calls, flaky_calls)
    }
}

fn resumable_workflow() -> Workflow {
    Workflow::new(
        "resumable",
        vec![
            Step::tool("probe1", "probe", Json::obj()),
            Step::tool("flaky", "flaky_once", Json::obj()),
            Step::tool("probe2", "probe", Json::obj()),
            Step::template("summary", "n={{probe2.n}} done={{flaky.done}}"),
        ],
    )
}

#[test]
fn workflow_checkpoint_and_resume() {
    let dir = temp_dir("wf_ckpt");
    let ckpt_path = dir.join("ckpt.json");
    let (tools, probe_calls, flaky_calls) = FlakyOnce::registry("flaky_once", true);
    let wf = resumable_workflow();

    // First run fails at step 1; step 0 has completed and is checkpointed.
    let runner = WorkflowRunner::new(wf.clone(), Arc::clone(&tools)).with_checkpoint(&ckpt_path);
    let e = runner.run(Json::obj()).unwrap_err();
    assert!(matches!(e, AgentError::Validation(_)), "{:?}", e);
    assert_eq!(probe_calls.load(Ordering::SeqCst), 1);
    assert_eq!(flaky_calls.load(Ordering::SeqCst), 1);
    assert!(ckpt_path.exists());

    let ckpt = Checkpoint::load(&ckpt_path).unwrap();
    assert_eq!(ckpt.workflow, "resumable");
    assert_eq!(ckpt.next_step, 1);
    assert!(!ckpt.completed);
    assert_eq!(
        ckpt.vars.get("probe1").unwrap().get("n").unwrap().as_i64(),
        Some(1)
    );
    assert!(ckpt.vars.get("flaky").is_none());
    assert!(ckpt.log.iter().any(|l| l.step == "probe1" && l.ok));
    assert!(ckpt.log.iter().any(|l| l.step == "flaky" && !l.ok));

    // Resume with a fresh runner: step 0 is not re-executed.
    let runner2 = WorkflowRunner::new(wf.clone(), Arc::clone(&tools)).with_checkpoint(&ckpt_path);
    let res = runner2.resume().unwrap();
    assert!(res.completed);
    assert_eq!(res.steps_executed, 3);
    assert_eq!(
        probe_calls.load(Ordering::SeqCst),
        2,
        "probe1 must not re-run"
    );
    assert_eq!(flaky_calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        res.vars.get("probe1").unwrap().get("n").unwrap().as_i64(),
        Some(1)
    );
    assert_eq!(
        res.vars
            .get("flaky")
            .unwrap()
            .get("done")
            .unwrap()
            .as_bool(),
        Some(true)
    );
    assert_eq!(
        res.vars.get("probe2").unwrap().get("n").unwrap().as_i64(),
        Some(2)
    );
    assert_eq!(
        res.vars.get("summary").unwrap().as_str(),
        Some("n=2 done=true")
    );

    let done = Checkpoint::load(&ckpt_path).unwrap();
    assert!(done.completed);
    assert_eq!(done.next_step, 4);
    assert_eq!(done.vars, res.vars);

    // Resuming a completed checkpoint is a no-op that returns the stored result.
    let res_again = runner2.resume().unwrap();
    assert_eq!(res_again.steps_executed, 0);
    assert!(res_again.completed);
    assert_eq!(res_again.vars, res.vars);
    assert_eq!(probe_calls.load(Ordering::SeqCst), 2);
    assert_eq!(flaky_calls.load(Ordering::SeqCst), 2);

    // Resuming twice concurrently-style from the pre-completion state is not
    // possible here, but an explicit in-memory checkpoint works the same way.
    let mut mid = ckpt.clone();
    mid.log.clear();
    let res_mem = WorkflowRunner::new(wf.clone(), Arc::clone(&tools))
        .resume_from(&mid)
        .unwrap();
    assert_eq!(res_mem.steps_executed, 3);
    assert_eq!(probe_calls.load(Ordering::SeqCst), 3);

    // Mismatched workflow name.
    let other = Workflow::new("different", wf.steps.clone());
    let e = WorkflowRunner::new(other, Arc::clone(&tools))
        .resume_from(&ckpt)
        .unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)));
    assert!(e.to_string().contains("resumable"));

    // next_step beyond the workflow length.
    let mut bad = ckpt.clone();
    bad.workflow = "resumable".to_string();
    bad.completed = false;
    bad.next_step = 99;
    let e = WorkflowRunner::new(wf.clone(), Arc::clone(&tools))
        .resume_from(&bad)
        .unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)));

    // Resume without a configured checkpoint path.
    let e = WorkflowRunner::new(wf.clone(), Arc::clone(&tools))
        .resume()
        .unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)));
    assert!(e.to_string().contains("checkpoint_path"));

    // Corrupt checkpoint file.
    fs::write(dir.join("corrupt.json"), "{ not json").unwrap();
    let e = WorkflowRunner::new(wf.clone(), Arc::clone(&tools))
        .with_checkpoint(dir.join("corrupt.json"))
        .resume()
        .unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)));
    // Missing checkpoint file.
    let e = WorkflowRunner::new(wf.clone(), Arc::clone(&tools))
        .with_checkpoint(dir.join("absent.json"))
        .resume()
        .unwrap_err();
    assert!(matches!(e, AgentError::Io(_)));

    // Checkpoint validation.
    assert!(matches!(
        Checkpoint::from_json(&j("[]")),
        Err(AgentError::Invalid(_))
    ));
    assert!(matches!(
        Checkpoint::from_json(&j(
            r#"{"version":2,"next_step":0,"completed":false,"vars":{}}"#
        )),
        Err(AgentError::Invalid(_))
    ));
    assert!(matches!(
        Checkpoint::from_json(&j(
            r#"{"version":1,"next_step":-1,"completed":false,"vars":{}}"#
        )),
        Err(AgentError::Invalid(_))
    ));
    assert!(matches!(
        Checkpoint::from_json(&j(
            r#"{"version":1,"next_step":0,"completed":false,"vars":[]}"#
        )),
        Err(AgentError::Invalid(_))
    ));
    assert!(matches!(
        Checkpoint::from_json(&j(
            r#"{"version":1,"next_step":0,"completed":"no","vars":{}}"#
        )),
        Err(AgentError::Invalid(_))
    ));
    assert!(matches!(
        Checkpoint::from_json(&j(
            r#"{"version":1,"next_step":0,"completed":false,"vars":{},"log":[{"oops":1}]}"#
        )),
        Err(AgentError::Invalid(_))
    ));
    let ok = Checkpoint::from_json(&j(
        r#"{"version":1,"next_step":0,"completed":false,"vars":{}}"#,
    ))
    .unwrap();
    assert_eq!(ok.workflow, "");
    assert!(ok.log.is_empty());
    let mut c2 = ok.clone();
    c2.workflow = "w".to_string();
    c2.vars = j(r#"{"a":1}"#);
    c2.log.push(StepLog {
        step: "s".to_string(),
        attempt: 2,
        ok: true,
        elapsed_ms: 1.5,
        error: None,
    });
    assert_eq!(Checkpoint::from_json(&c2.to_json()).unwrap(), c2);
    let finished = Checkpoint {
        workflow: "w".to_string(),
        next_step: 0,
        completed: true,
        vars: j(r#"{"done":true}"#),
        log: vec![],
    };
    let res = WorkflowRunner::new(
        Workflow::new("w", vec![Step::set("never", Json::int(1))]),
        Arc::clone(&tools),
    )
    .resume_from(&finished)
    .unwrap();
    assert_eq!(res.steps_executed, 0);
    assert!(res.vars.get("never").is_none());
    assert_eq!(res.vars.get("done").unwrap().as_bool(), Some(true));
    assert_eq!(CHECKPOINT_VERSION, 1);
    assert_eq!(ckpt.to_json().get("version").unwrap().as_i64(), Some(1));
}

#[test]
fn workflow_compound_steps_are_atomic_checkpoints() {
    let dir = temp_dir("wf_atomic");
    let ckpt_path = dir.join("ckpt.json");
    let (tools, _probe, flaky_calls) = FlakyOnce::registry("flaky_once", true);
    // Top-level sequence: the first nested step succeeds, the second fails on
    // the first run.  Nothing from the failed compound step is checkpointed.
    let wf = Workflow::new(
        "compound",
        vec![
            Step::sequence(
                "seq",
                vec![
                    Step::set("inner1", Json::str("kept")),
                    Step::tool("inner_flaky", "flaky_once", Json::obj()),
                    Step::set("inner2", Json::str("also kept")),
                ],
            ),
            Step::template("after", "{{inner1}}/{{inner2}}"),
        ],
    );
    let runner = WorkflowRunner::new(wf.clone(), Arc::clone(&tools)).with_checkpoint(&ckpt_path);
    assert!(runner.run(Json::obj()).is_err());
    let ckpt = Checkpoint::load(&ckpt_path).unwrap();
    assert_eq!(ckpt.next_step, 0);
    assert!(!ckpt.completed);
    assert!(
        ckpt.vars.get("inner1").is_none(),
        "partial compound writes leaked: {:?}",
        ckpt.vars
    );
    assert!(ckpt.vars.get("inner2").is_none());
    assert_eq!(flaky_calls.load(Ordering::SeqCst), 1);

    // Resume re-executes the whole sequence; the flaky tool succeeds now.
    let runner2 = WorkflowRunner::new(wf.clone(), Arc::clone(&tools)).with_checkpoint(&ckpt_path);
    let res = runner2.resume().unwrap();
    assert_eq!(res.steps_executed, 2);
    assert_eq!(res.vars.get("inner1").unwrap().as_str(), Some("kept"));
    assert_eq!(res.vars.get("inner2").unwrap().as_str(), Some("also kept"));
    assert_eq!(
        res.vars.get("after").unwrap().as_str(),
        Some("kept/also kept")
    );
    assert_eq!(flaky_calls.load(Ordering::SeqCst), 2);
}

#[test]
fn workflow_json_definition_roundtrip() {
    let spec = r#"{
        "name": "json-wf",
        "steps": [
            {"name": "base", "type": "set", "value": 4},
            {"name": "p", "type": "parallel", "steps": [
                {"name": "sum", "type": "tool", "tool": "calculate", "arguments": {"expression": "{{base}} + 6"}},
                {"name": "label", "type": "template", "template": "base={{base}}"}
            ]},
            {"name": "check", "type": "conditional",
             "condition": {"equals": ["{{sum.value}}", 10]},
             "then": [{"name": "res", "type": "template", "template": "{{label}}/{{sum.value}}"}],
             "else": [{"name": "res", "type": "set", "value": "wrong"}]},
            {"name": "validated", "type": "validate_output", "value": "{{res}}",
             "schema": {"type": "string", "const": "base=4/10.0"}, "save_as": "final_text"},
            {"name": "again", "type": "retry", "max_attempts": 2, "steps": [
                {"name": "copy", "type": "set", "value": "{{final_text}}", "save_as": "copied"}
            ]},
            {"name": "approve", "type": "human_approval", "prompt": "Approve {{label}}?"}
        ]
    }"#;
    let wf = Workflow::from_json_str(spec).unwrap();
    assert_eq!(wf.name, "json-wf");
    assert_eq!(wf.steps.len(), 6);
    assert_eq!(wf.steps[1].name, "p");
    assert!(matches!(wf.steps[1].kind, StepKind::Parallel { .. }));
    let tools = wf_tools();
    let runner =
        WorkflowRunner::new(wf.clone(), Arc::clone(&tools)).with_approval(Arc::new(|_| true));
    let res = runner.run(Json::obj()).unwrap();
    assert_eq!(
        res.vars.get("sum").unwrap().get("value").unwrap().as_f64(),
        Some(10.0)
    );
    assert_eq!(res.vars.get("label").unwrap().as_str(), Some("base=4"));
    assert_eq!(res.vars.get("res").unwrap().as_str(), Some("base=4/10.0"));
    assert_eq!(
        res.vars.get("final_text").unwrap().as_str(),
        Some("base=4/10.0")
    );
    assert_eq!(
        res.vars.get("copied").unwrap().as_str(),
        Some("base=4/10.0")
    );
    assert_eq!(res.vars.get("approve").unwrap().as_bool(), Some(true));

    // to_json -> from_json -> identical execution.
    let serialized = wf.to_json().unwrap();
    let reparsed = Workflow::from_json(&serialized).unwrap();
    let res2 = WorkflowRunner::new(reparsed.clone(), Arc::clone(&tools))
        .with_approval(Arc::new(|_| true))
        .run(Json::obj())
        .unwrap();
    assert_eq!(res2.vars, res.vars);
    assert_eq!(reparsed.to_json().unwrap(), serialized);
    // Serialized form is valid JSON and can be re-run from text.
    let reparsed2 = Workflow::from_json_str(&serialized.stringify()).unwrap();
    assert_eq!(reparsed2.to_json().unwrap(), serialized);

    // Function steps cannot be serialized.
    let fn_step = Step::function("f", |_| Ok(Json::int(1)));
    assert!(matches!(fn_step.to_json(), Err(AgentError::Invalid(_))));
    let wf_fn = Workflow::new("fn", vec![fn_step.clone()]);
    assert!(matches!(wf_fn.to_json(), Err(AgentError::Invalid(_))));

    // JSON parse errors.
    for bad in [
        r#"[]"#,
        r#"{"name":"x"}"#,
        r#"{"steps":[{"type":"set"}]}"#,
        r#"{"steps":[{"name":"a"}]}"#,
        r#"{"steps":[{"name":"a","type":"teleport"}]}"#,
        r#"{"steps":[{"name":"a","type":"tool"}]}"#,
        r#"{"steps":[{"name":"a","type":"template"}]}"#,
        r#"{"steps":[{"name":"a","type":"conditional"}]}"#,
        r#"{"steps":[{"name":"a","type":"conditional","condition":{"truthy":true},"then":"nope"}]}"#,
        r#"{"steps":[{"name":"a","type":"retry","steps":[]}]}"#,
        r#"{"steps":[{"name":"a","type":"retry","max_attempts":0,"steps":[]}]}"#,
        r#"{"steps":[{"name":"a","type":"retry","max_attempts":2,"backoff_ms":-1,"steps":[]}]}"#,
        r#"{"steps":[{"name":"a","type":"validate_output","value":1}]}"#,
        r#"{"steps":[{"name":"a","type":"sequence","steps":"x"}]}"#,
        r#"{"steps":[{"name":"a","type":"function"}]}"#,
    ] {
        let parsed = Json::parse(bad).unwrap();
        assert!(Workflow::from_json(&parsed).is_err(), "{} should fail", bad);
    }
    assert!(matches!(
        Workflow::from_json_str("{oops"),
        Err(AgentError::Json(_))
    ));

    // Minimal steps parse with defaults; validate_output without save_as
    // checks the value but stores nothing.
    let wf = Workflow::from_json_str(
        r#"{"steps":[
            {"name":"v","type":"validate_output","value":{"k":"{{k}}"},"schema":{"type":"object","required":["k"]}},
            {"name":"a","type":"human_approval"},
            {"name":"b","type":"retry","max_attempts":1,"steps":[]},
            {"name":"c","type":"set","value":"{{k}}","save_as":"out"},
            {"name":"d","type":"fail","message":"stop because {{k}}"}
        ]}"#,
    )
    .unwrap();
    assert_eq!(wf.name, "workflow");
    let runner = WorkflowRunner::new(wf, Arc::clone(&tools)).with_approval(Arc::new(|_| true));
    let e = runner.run(j(r#"{"k":"value"}"#)).unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)));
    assert!(e.to_string().contains("stop because value"), "{}", e);
}

#[test]
fn workflow_output_schema_observer_cancellation() {
    let tools = wf_tools();
    // Output schema success and failure.
    let wf = Workflow::new("schema", vec![Step::set("n", Json::int(3))]).with_output_schema(j(
        r#"{"type":"object","properties":{"n":{"type":"integer","minimum":1}},"required":["n"]}"#,
    ));
    let res = run_wf(wf.clone(), &tools, Json::obj()).unwrap();
    assert_eq!(res.vars.get("n").unwrap().as_i64(), Some(3));
    let bad = Workflow::new("schema", vec![Step::set("n", Json::int(0))]).with_output_schema(j(
        r#"{"type":"object","properties":{"n":{"type":"integer","minimum":1}},"required":["n"]}"#,
    ));
    let e = run_wf(bad, &tools, Json::obj()).unwrap_err();
    assert!(matches!(e, AgentError::Validation(_)), "{:?}", e);
    assert!(e.to_string().contains("$.n"), "{}", e);

    // Fail step renders its message.
    let wf = Workflow::new(
        "fail",
        vec![
            Step::set("who", Json::str("world")),
            Step::fail("abort", "boom {{who}}"),
        ],
    );
    let e = run_wf(wf, &tools, Json::obj()).unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)));
    assert!(e.to_string().contains("'abort'"), "{}", e);
    assert!(e.to_string().contains("boom world"), "{}", e);

    // Observer sees every executed top-level step, including failures.
    let observed: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let obs2 = Arc::clone(&observed);
    let wf = Workflow::new(
        "observed",
        vec![
            Step::set("a", Json::int(1)),
            Step::fail("abort", "nope"),
            Step::set("b", Json::int(2)),
        ],
    );
    let runner =
        WorkflowRunner::new(wf, Arc::clone(&tools)).with_observer(Arc::new(move |l: &StepLog| {
            obs2.lock().unwrap().push(format!("{}:{}", l.step, l.ok))
        }));
    assert!(runner.run(Json::obj()).is_err());
    assert_eq!(*observed.lock().unwrap(), vec!["a:true", "abort:false"]);

    // Pre-cancelled runner executes nothing.
    let tok = CancellationToken::new();
    tok.cancel();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = Arc::clone(&calls);
    let wf = Workflow::new(
        "cancelled",
        vec![Step::function("f", move |_| {
            calls2.fetch_add(1, Ordering::SeqCst);
            Ok(Json::int(1))
        })],
    );
    let e = WorkflowRunner::new(wf, Arc::clone(&tools))
        .with_cancel(tok)
        .run(Json::obj())
        .unwrap_err();
    assert!(matches!(e, AgentError::Cancelled(_)));
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    // Cancellation raised inside a tool stops before the next step, and the
    // checkpoint records the completed step only.
    let dir = temp_dir("wf_cancel");
    let ckpt_path = dir.join("cancel.json");
    let tok = CancellationToken::new();
    let mut reg = ToolRegistry::with_compute_tools();
    let tool_tok = tok.clone();
    reg.register_fn(
        ToolSpec::new(
            "canceller",
            "cancels the run",
            simple_schema("object"),
            vec![Capability::Compute],
        ),
        ToolPolicy::compute(),
        move |_, _| {
            tool_tok.cancel();
            Ok(Json::str("triggered"))
        },
    )
    .unwrap();
    let wf = Workflow::new(
        "cancel-mid",
        vec![
            Step::tool("first", "canceller", Json::obj()),
            Step::set("second", Json::Bool(true)),
        ],
    );
    let runner = WorkflowRunner::new(wf.clone(), Arc::new(reg))
        .with_cancel(tok)
        .with_checkpoint(&ckpt_path)
        .run(Json::obj());
    let e = runner.unwrap_err();
    assert!(matches!(e, AgentError::Cancelled(_)), "{:?}", e);
    let ckpt = Checkpoint::load(&ckpt_path).unwrap();
    assert_eq!(ckpt.next_step, 1);
    assert_eq!(ckpt.vars.get("first").unwrap().as_str(), Some("triggered"));
    assert!(ckpt.vars.get("second").is_none());
    // Resuming without cancellation finishes the workflow.
    let res = WorkflowRunner::new(wf, Arc::clone(&tools))
        .with_checkpoint(&ckpt_path)
        .resume()
        .unwrap();
    assert_eq!(res.steps_executed, 1);
    assert_eq!(res.vars.get("second").unwrap().as_bool(), Some(true));

    // Past deadline.
    let wf = Workflow::new("late", vec![Step::set("a", Json::int(1))]);
    let e = WorkflowRunner::new(wf, Arc::clone(&tools))
        .with_deadline(Some(Instant::now() - Duration::from_millis(1)))
        .run(Json::obj())
        .unwrap_err();
    assert!(matches!(e, AgentError::Timeout(_)));

    // Tool-level timeout inside a workflow is surfaced as a Timeout error.
    let mut reg = ToolRegistry::with_compute_tools();
    reg.register_fn(
        ToolSpec::new(
            "sleepy",
            "sleeps",
            simple_schema("object"),
            vec![Capability::Compute],
        ),
        ToolPolicy::compute().with_timeout_ms(10),
        |_, ctx| {
            for _ in 0..100 {
                ctx.check()?;
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(Json::Null)
        },
    )
    .unwrap();
    let wf = Workflow::new("slow-wf", vec![Step::tool("s", "sleepy", Json::obj())]);
    let e = run_wf(wf, &Arc::new(reg), Json::obj()).unwrap_err();
    assert!(matches!(e, AgentError::Timeout(_)), "{:?}", e);
}

#[test]
fn workflow_context_is_plain_json() {
    // WorkflowContext::new validation.
    let ctx = WorkflowContext::new(Json::Null).unwrap();
    assert_eq!(ctx.vars, Json::obj());
    assert!(ctx.log.is_empty());
    assert!(WorkflowContext::new(Json::Array(vec![])).is_err());
    let ctx = WorkflowContext::new(j(r#"{"a":1}"#)).unwrap();
    assert_eq!(ctx.vars.get("a").unwrap().as_i64(), Some(1));
}
