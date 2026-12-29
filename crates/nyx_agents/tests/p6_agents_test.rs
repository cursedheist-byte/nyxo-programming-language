mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use nyx_agents::agent::{Agent, AgentEvent, AgentLimits};
use nyx_agents::message::{Message, ToolCall};
use nyx_agents::provider::MockProvider;
use nyx_agents::tools::{
    AuditOutcome, CallContext, Capability, ToolArgs, ToolEvent, ToolPolicy, ToolRegistry, ToolSpec,
};
use nyx_agents::AgentError;
use nyx_json::Json;

fn j(s: &str) -> Json {
    Json::parse(s).unwrap()
}

fn permissive_schema() -> Json {
    let mut o = Json::obj();
    o.set("type", Json::str("object"));
    o
}

fn call(id: &str, name: &str, args: Json) -> ToolCall {
    ToolCall::new(id, name, args)
}

fn obj(pairs: &[(&str, Json)]) -> Json {
    let mut o = Json::obj();
    for (k, v) in pairs {
        o.set(*k, v.clone());
    }
    o
}

fn register_permissive<F>(reg: &mut ToolRegistry, name: &str, f: F)
where
    F: Fn(&Json, &CallContext) -> nyx_agents::Result<Json> + Send + Sync + 'static,
{
    reg.register_fn(
        ToolSpec::new(
            name,
            "test tool",
            permissive_schema(),
            vec![Capability::Compute],
        ),
        ToolPolicy::compute(),
        f,
    )
    .unwrap();
}

// ---------------------------------------------------------------------------
// Typed tool arguments
// ---------------------------------------------------------------------------

#[test]
fn tool_args_typed_accessors_defaults_and_errors() {
    let args = j(r#"{
        "s":"hello",
        "b":true,
        "i":-5,
        "u":10,
        "f":1.5,
        "whole":3.0,
        "arr":[1,2],
        "strs":["a","b"],
        "mixed":["a",1],
        "obj":{"nested":1},
        "n":null
    }"#);
    let a = ToolArgs::new(&args);
    assert_eq!(a.raw(), &args);
    let keys = a.keys();
    assert!(keys.contains(&"s") && keys.contains(&"obj") && keys.contains(&"n"));
    assert_eq!(keys.len(), 11);
    assert!(a.has("s"));
    assert!(!a.has("n"), "null counts as absent");
    assert!(!a.has("missing"));
    assert_eq!(a.get("n"), Some(&Json::Null));
    assert_eq!(a.get("missing"), None);

    assert_eq!(a.str("s").unwrap(), "hello");
    assert_eq!(a.opt_str("s").unwrap(), Some("hello"));
    assert_eq!(a.opt_str("n").unwrap(), None);
    assert_eq!(a.opt_str("missing").unwrap(), None);

    assert!(a.bool("b").unwrap());
    assert_eq!(a.opt_bool("b").unwrap(), Some(true));
    assert_eq!(a.opt_bool("n").unwrap(), None);
    assert_eq!(a.opt_bool("missing").unwrap(), None);

    assert_eq!(a.i64("i").unwrap(), -5);
    assert_eq!(a.i64("whole").unwrap(), 3);
    assert_eq!(a.opt_i64("i").unwrap(), Some(-5));
    assert_eq!(a.opt_i64("n").unwrap(), None);
    assert_eq!(a.u64("u").unwrap(), 10);
    assert_eq!(a.opt_u64("u").unwrap(), Some(10));
    assert_eq!(a.opt_u64("n").unwrap(), None);
    assert_eq!(a.usize("u").unwrap(), 10);
    assert_eq!(a.f64("f").unwrap(), 1.5);
    assert_eq!(a.f64("i").unwrap(), -5.0);
    assert_eq!(a.opt_f64("f").unwrap(), Some(1.5));
    assert_eq!(a.opt_f64("n").unwrap(), None);

    assert_eq!(a.array("arr").unwrap().len(), 2);
    assert_eq!(a.opt_array("n").unwrap(), None);
    assert_eq!(a.object("obj").unwrap().len(), 1);
    assert_eq!(a.object("obj").unwrap()[0].0, "nested");
    assert_eq!(a.opt_object("obj").unwrap().map(|o| o.len()), Some(1));
    assert_eq!(a.opt_object("n").unwrap(), None);
    assert_eq!(a.str_list("strs").unwrap(), vec!["a", "b"]);
    assert_eq!(a.opt_str_list("strs").unwrap(), Some(vec!["a", "b"]));
    assert_eq!(a.opt_str_list("n").unwrap(), None);
    assert_eq!(a.opt_str_list("missing").unwrap(), None);

    let validation = |r: nyx_agents::Result<()>| match r {
        Err(AgentError::Validation(m)) => m,
        other => panic!("expected validation error, got {:?}", other),
    };
    assert_eq!(
        validation(a.str("missing").map(|_| ())),
        "'missing' is required"
    );
    assert_eq!(
        validation(a.str("n").and_then(|_| Ok(()))),
        "'n' is required"
    );
    assert_eq!(validation(a.str("i").map(|_| ())), "'i' must be a string");
    assert_eq!(validation(a.bool("s").map(|_| ())), "'s' must be a boolean");
    assert_eq!(validation(a.i64("s").map(|_| ())), "'s' must be an integer");
    assert_eq!(validation(a.i64("f").map(|_| ())), "'f' must be an integer");
    assert_eq!(
        validation(a.u64("i").map(|_| ())),
        "'i' must be a non-negative integer"
    );
    assert_eq!(
        validation(a.opt_u64("i").map(|_| ())),
        "'i' must be a non-negative integer"
    );
    assert_eq!(validation(a.f64("s").map(|_| ())), "'s' must be a number");
    assert_eq!(validation(a.array("s").map(|_| ())), "'s' must be an array");
    assert_eq!(
        validation(a.object("arr").map(|_| ())),
        "'arr' must be an object"
    );
    assert_eq!(
        validation(a.str_list("mixed").map(|_| ())),
        "'mixed'[1] must be a string"
    );

    assert!(a.reject_unknown_keys(&["s", "b"]).is_err());
    let all: Vec<&str> = a.keys().to_vec();
    assert!(a.reject_unknown_keys(&all).is_ok());
    let bad = obj(&[("ok", Json::int(1)), ("typo", Json::int(2))]);
    match ToolArgs::new(&bad).reject_unknown_keys(&["ok"]) {
        Err(AgentError::Validation(m)) => assert_eq!(m, "unknown argument 'typo'"),
        other => panic!("unexpected {:?}", other),
    }

    // Non-object arguments: no keys, lookups fail as validation errors.
    let scalar_value = Json::int(7);
    let scalar = ToolArgs::new(&scalar_value);
    assert!(scalar.keys().is_empty());
    assert!(!scalar.has("x"));
    assert!(scalar.reject_unknown_keys(&["x"]).is_ok());
    assert!(matches!(scalar.str("x"), Err(AgentError::Validation(_))));
}

#[test]
fn tool_args_in_registered_tool_and_audit() {
    let mut reg = ToolRegistry::new();
    reg.register_fn(
        ToolSpec::new(
            "typed",
            "typed tool",
            permissive_schema(),
            vec![Capability::Compute],
        ),
        ToolPolicy::compute(),
        |args, _ctx| {
            let a = ToolArgs::new(args);
            a.reject_unknown_keys(&["name", "count", "scale", "flag", "tags"])?;
            let name = a.str("name")?;
            let count = a.i64("count")?;
            let scale = a.opt_f64("scale")?.unwrap_or(1.0);
            let flag = a.opt_bool("flag")?.unwrap_or(false);
            let tags = a.opt_str_list("tags")?.unwrap_or_default();
            Ok(obj(&[
                ("name", Json::str(name)),
                ("scaled", Json::float(count as f64 * scale)),
                ("flag", Json::Bool(flag)),
                ("tags", Json::int(tags.len() as i64)),
            ]))
        },
    )
    .unwrap();
    let ctx = CallContext::new();

    let ok = reg
        .execute(
            "typed",
            &j(r#"{"name":"item","count":4,"scale":2.5,"flag":true,"tags":["x","y"]}"#),
            &ctx,
        )
        .unwrap();
    assert_eq!(ok.get("name").unwrap().as_str(), Some("item"));
    assert_eq!(ok.get("scaled").unwrap().as_f64(), Some(10.0));
    assert_eq!(ok.get("flag").unwrap().as_bool(), Some(true));
    assert_eq!(ok.get("tags").unwrap().as_i64(), Some(2));

    // Defaults for omitted optional fields.
    let ok = reg
        .execute("typed", &j(r#"{"name":"d","count":3}"#), &ctx)
        .unwrap();
    assert_eq!(ok.get("scaled").unwrap().as_f64(), Some(3.0));
    assert_eq!(ok.get("flag").unwrap().as_bool(), Some(false));
    assert_eq!(ok.get("tags").unwrap().as_i64(), Some(0));

    // Errors surface as Validation (schema is permissive so ToolArgs decides).
    let err = reg
        .execute("typed", &j(r#"{"name":"x","count":1,"extra":true}"#), &ctx)
        .unwrap_err();
    assert!(
        matches!(&err, AgentError::Validation(m) if m.contains("unknown argument 'extra'")),
        "{:?}",
        err
    );
    let err = reg
        .execute("typed", &j(r#"{"count":1}"#), &ctx)
        .unwrap_err();
    assert!(
        matches!(&err, AgentError::Validation(m) if m == "'name' is required"),
        "{:?}",
        err
    );
    let err = reg
        .execute("typed", &j(r#"{"name":"x","count":"many"}"#), &ctx)
        .unwrap_err();
    assert!(
        matches!(&err, AgentError::Validation(m) if m == "'count' must be an integer"),
        "{:?}",
        err
    );

    // Attempt counter for failed tool calls that got past schema validation is
    // still 1; all outcomes/arguments are audited.
    let audit = reg.audit_entries();
    assert_eq!(audit.len(), 5);
    assert_eq!(audit[0].outcome, AuditOutcome::Ok);
    assert_eq!(audit[1].outcome, AuditOutcome::Ok);
    assert_eq!(audit[2].outcome, AuditOutcome::Error);
    assert_eq!(audit[2].attempts, 1);
    assert!(audit[2]
        .error
        .as_ref()
        .unwrap()
        .contains("unknown argument"));
    assert!(audit[2].arguments.contains("\"extra\":true"));
    assert_eq!(audit[3].outcome, AuditOutcome::Error);
    assert_eq!(audit[4].outcome, AuditOutcome::Error);
}

// ---------------------------------------------------------------------------
// Registry: runs, event sink, and concurrent budget enforcement
// ---------------------------------------------------------------------------

#[test]
fn registry_run_ids_events_and_deferred_execution() {
    let mut reg = ToolRegistry::new();
    register_permissive(&mut reg, "echo", |args, _| Ok(args.clone()));
    let events: Arc<Mutex<Vec<ToolEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let sink_invocations = Arc::new(AtomicUsize::new(0));
    {
        let events = Arc::clone(&events);
        let count = Arc::clone(&sink_invocations);
        reg.set_event_sink(Arc::new(move |ev| {
            count.fetch_add(1, Ordering::SeqCst);
            events.lock().unwrap().push(ev.clone());
        }));
    }
    let ctx = CallContext::new();
    assert_eq!(reg.run_id(), 0);

    // Before the first begin_run: run id 0; execute() invokes the sink and
    // execute_deferred() returns the event without invoking it.
    reg.execute("echo", &j(r#"{"a":1}"#), &ctx).unwrap();
    let (res, ev) = reg.execute_deferred("echo", &j(r#"{"a":2}"#), &ctx);
    res.unwrap();
    let ev = ev.unwrap();
    assert_eq!(ev.run, 0);
    assert_eq!(ev.tool, "echo");
    assert!(ev.ok);
    assert_eq!(ev.outcome, AuditOutcome::Ok);
    assert_eq!(sink_invocations.load(Ordering::SeqCst), 1);
    assert_eq!(events.lock().unwrap().len(), 1);

    // begin_run increments the run id and resets per-run counters while the
    // audit log is retained.
    reg.begin_run();
    assert_eq!(reg.run_id(), 1);
    reg.execute("echo", &j(r#"{"a":3}"#), &ctx).unwrap();
    reg.execute("echo", &j(r#"{"a":4}"#), &ctx).unwrap();
    assert_eq!(reg.run_id(), 1);
    reg.begin_run();
    assert_eq!(reg.run_id(), 2);
    reg.execute("missing_tool", &j(r#"{}"#), &ctx).unwrap_err();

    let evs = events.lock().unwrap().clone();
    assert_eq!(evs.len(), 4);
    assert_eq!(
        evs.iter().map(|e| e.run).collect::<Vec<_>>(),
        vec![0, 1, 1, 2]
    );
    assert_eq!(evs[3].outcome, AuditOutcome::NotFound);
    assert!(!evs[3].ok);
    assert_eq!(evs[3].attempts, 0);
    assert_eq!(sink_invocations.load(Ordering::SeqCst), 4);

    let audit = reg.audit_entries();
    assert_eq!(audit.len(), 5);
    assert_eq!(
        audit.iter().map(|a| a.run).collect::<Vec<_>>(),
        vec![0, 0, 1, 1, 2]
    );
    assert_eq!(audit[4].outcome, AuditOutcome::NotFound);
    // The audit JSON exposes run ids for offline correlation.
    let audit_json = reg.audit_json();
    let items = audit_json.as_array().unwrap();
    assert_eq!(items.len(), 5);
    assert_eq!(items[4].get("run").unwrap().as_i64(), Some(2));
    assert_eq!(items[4].get("outcome").unwrap().as_str(), Some("not_found"));

    // Audit entries survive clear_audit; run counter does not reset.
    reg.clear_audit();
    assert!(reg.audit_entries().is_empty());
    assert_eq!(reg.run_id(), 2);
}

#[test]
fn registry_budget_is_atomic_under_concurrency() {
    let mut reg = ToolRegistry::new();
    let invocations = Arc::new(AtomicUsize::new(0));
    let inv = Arc::clone(&invocations);
    reg.register_fn(
        ToolSpec::new(
            "limited",
            "limited tool",
            permissive_schema(),
            vec![Capability::Compute],
        ),
        ToolPolicy::compute().with_max_calls(3),
        move |_args, _ctx| {
            inv.fetch_add(1, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(15));
            Ok(obj(&[("ok", Json::Bool(true))]))
        },
    )
    .unwrap();
    let mut reg = Arc::new(reg);
    Arc::get_mut(&mut reg)
        .unwrap()
        .set_event_sink(Arc::new(|_| {}));
    reg.begin_run();
    let reg = Arc::new(reg);
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let reg = Arc::clone(&reg);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            let ctx = CallContext::new();
            reg.execute("limited", &j(r#"{"n":1}"#), &ctx)
        }));
    }
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let ok_count = results.iter().filter(|r| r.is_ok()).count();
    let budget_errors = results
        .iter()
        .filter(|r| matches!(r, Err(AgentError::BudgetExceeded(_))))
        .count();
    assert_eq!(ok_count, 3, "exactly max_calls calls may run");
    assert_eq!(budget_errors, 5);
    assert_eq!(invocations.load(Ordering::SeqCst), 3, "tool body overshoot");

    let audit = reg.audit_entries();
    assert_eq!(audit.len(), 8);
    assert_eq!(
        audit
            .iter()
            .filter(|a| a.outcome == AuditOutcome::Ok)
            .count(),
        3
    );
    assert_eq!(
        audit
            .iter()
            .filter(|a| a.outcome == AuditOutcome::Denied)
            .count(),
        5
    );
    assert!(audit.iter().all(|a| a.run == 1));

    // Run-level total call limit behaves the same way across tools.
    let mut reg2 = ToolRegistry::new();
    register_permissive(&mut reg2, "a", |_, _| Ok(Json::int(1)));
    register_permissive(&mut reg2, "b", |_, _| Ok(Json::int(2)));
    reg2.set_run_call_limit(Some(4));
    reg2.begin_run();
    let reg2 = Arc::new(reg2);
    let barrier = Arc::new(std::sync::Barrier::new(6));
    let mut handles = Vec::new();
    for i in 0..6 {
        let reg2 = Arc::clone(&reg2);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            let ctx = CallContext::new();
            let name = if i % 2 == 0 { "a" } else { "b" };
            reg2.execute(name, &j(r#"{}"#), &ctx)
        }));
    }
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 4);
    assert_eq!(
        results
            .iter()
            .filter(|r| matches!(r, Err(AgentError::BudgetExceeded(_))))
            .count(),
        2
    );
    // begin_run resets the run-level counter.
    reg2.begin_run();
    assert!(reg2.execute("a", &j("{}"), &CallContext::new()).is_ok());
}

// ---------------------------------------------------------------------------
// Parallel agent tool execution
// ---------------------------------------------------------------------------

#[test]
fn agent_runs_tool_batch_in_parallel() {
    let expected = 4usize;
    let state = Arc::new((Mutex::new((0usize, 0usize, 0usize)), Condvar::new()));
    let mut reg = ToolRegistry::new();
    {
        let state = Arc::clone(&state);
        register_permissive(&mut reg, "rendezvous", move |args, _| {
            let key = ToolArgs::new(args).str("key")?.to_string();
            let (lock, cv) = &*state;
            let mut g = lock.lock().unwrap();
            g.0 += 1; // arrived
            g.1 += 1; // active
            g.2 = g.2.max(g.1); // peak active
            cv.notify_all();
            let deadline = Instant::now() + Duration::from_millis(1200);
            while g.0 < expected {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let (ng, _) = cv.wait_timeout(g, deadline - now).unwrap();
                g = ng;
            }
            let all_arrived = g.0 >= expected;
            let peak = g.2;
            g.1 -= 1;
            cv.notify_all();
            drop(g);
            Ok(obj(&[
                ("key", Json::str(key)),
                ("all_arrived", Json::Bool(all_arrived)),
                ("peak", Json::int(peak as i64)),
            ]))
        });
    }
    let reg = Arc::new(reg);
    let mock = Arc::new(MockProvider::new("mock"));
    mock.push_tool_calls(vec![
        call("c1", "rendezvous", j(r#"{"key":"a"}"#)),
        call("c2", "rendezvous", j(r#"{"key":"b"}"#)),
        call("c3", "rendezvous", j(r#"{"key":"c"}"#)),
        call("c4", "rendezvous", j(r#"{"key":"d"}"#)),
    ]);
    mock.push_text("done");
    let mut agent = Agent::new(
        "parallel",
        Box::new(Arc::clone(&mock) as Arc<dyn nyx_agents::provider::Provider>),
    );
    agent.tools = Arc::clone(&reg);
    agent.limits = AgentLimits {
        max_parallel_tools: 4,
        provider_retries: 0,
        ..AgentLimits::default()
    };
    let started = Instant::now();
    let run = agent.run("go").unwrap();
    let elapsed = started.elapsed();
    assert_eq!(run.output, "done");
    assert_eq!(run.tool_calls.len(), 4);
    for (i, key) in ["a", "b", "c", "d"].iter().enumerate() {
        let result = run.tool_calls[i].result.as_ref().unwrap();
        assert_eq!(result.get("key").unwrap().as_str(), Some(*key));
        assert_eq!(
            result.get("all_arrived").unwrap().as_bool(),
            Some(true),
            "call {} did not meet the other calls in time (peak {})",
            key,
            result.get("peak").unwrap().as_i64().unwrap()
        );
        assert_eq!(result.get("peak").unwrap().as_i64(), Some(4));
    }
    assert!(
        elapsed < Duration::from_millis(900),
        "batch appears sequential: took {:?}",
        elapsed
    );
    let (arrived, active, peak) = *state.0.lock().unwrap();
    assert_eq!(arrived, 4);
    assert_eq!(active, 0);
    assert_eq!(peak, 4);
}

#[test]
fn agent_respects_max_parallel_tools_bound() {
    for (max_parallel, expected_peak) in [(2usize, 2usize), (1, 1)] {
        let state = Arc::new((Mutex::new((0usize, 0usize, 0usize)), Condvar::new()));
        let mut reg = ToolRegistry::new();
        {
            let state = Arc::clone(&state);
            let rendezvous = expected_peak;
            register_permissive(&mut reg, "work", move |args, _| {
                let key = ToolArgs::new(args).str("key")?.to_string();
                let (lock, cv) = &*state;
                let mut g = lock.lock().unwrap();
                g.0 += 1; // total started in this wave
                g.1 += 1; // active
                if g.1 > g.2 {
                    g.2 = g.1;
                }
                cv.notify_all();
                let deadline = Instant::now() + Duration::from_millis(600);
                // Wait for a peer only when parallelism is allowed.
                let mut paired = rendezvous <= 1;
                if rendezvous > 1 {
                    while g.1 < rendezvous {
                        let now = Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let (ng, _) = cv.wait_timeout(g, deadline - now).unwrap();
                        g = ng;
                    }
                    paired = g.1 >= rendezvous;
                }
                drop(g);
                thread::sleep(Duration::from_millis(25));
                let mut g = lock.lock().unwrap();
                g.1 -= 1;
                cv.notify_all();
                drop(g);
                Ok(obj(&[
                    ("key", Json::str(key)),
                    ("paired", Json::Bool(paired)),
                ]))
            });
        }
        let reg = Arc::new(reg);
        let mock = Arc::new(MockProvider::new("mock"));
        let calls: Vec<ToolCall> = (0..6)
            .map(|i| {
                call(
                    &format!("c{}", i),
                    "work",
                    obj(&[("key", Json::str(format!("k{}", i)))]),
                )
            })
            .collect();
        mock.push_tool_calls(calls);
        mock.push_text("done");
        let mut agent = Agent::new(
            "bounded",
            Box::new(Arc::clone(&mock) as Arc<dyn nyx_agents::provider::Provider>),
        );
        agent.tools = Arc::clone(&reg);
        agent.limits = AgentLimits {
            max_parallel_tools: max_parallel,
            provider_retries: 0,
            ..AgentLimits::default()
        };
        let run = agent.run("go").unwrap();
        assert_eq!(run.tool_calls.len(), 6);
        let (total, active, peak) = *state.0.lock().unwrap();
        assert_eq!(total, 6);
        assert_eq!(active, 0);
        assert_eq!(peak, expected_peak, "max_parallel_tools={}", max_parallel);
        assert!(peak <= max_parallel);
        for (i, rec) in run.tool_calls.iter().enumerate() {
            let res = rec.result.as_ref().unwrap();
            assert_eq!(
                res.get("key").unwrap().as_str(),
                Some(format!("k{}", i).as_str())
            );
            assert_eq!(
                res.get("paired").unwrap().as_bool(),
                Some(true),
                "call {} did not overlap with a peer (max_parallel_tools={})",
                i,
                max_parallel
            );
        }
    }
}

#[test]
fn agent_parallel_results_events_and_audit_are_input_ordered() {
    fn register_sleepy(reg: &mut ToolRegistry, name: &str, invocations: Arc<AtomicUsize>) {
        register_permissive(reg, name, move |args, _| {
            invocations.fetch_add(1, Ordering::SeqCst);
            let a = ToolArgs::new(args);
            let label = a.str("label")?.to_string();
            let ms = a.u64("ms")?;
            if ms > 0 {
                thread::sleep(Duration::from_millis(ms));
            }
            Ok(obj(&[("label", Json::str(label))]))
        });
    }

    let mut reg = ToolRegistry::new();
    let invocations = Arc::new(AtomicUsize::new(0));
    for name in ["sleepy_a", "sleepy_b", "sleepy_c"] {
        register_sleepy(&mut reg, name, Arc::clone(&invocations));
    }
    let main_thread = thread::current().id();
    let sink_threads: Arc<Mutex<Vec<thread::ThreadId>>> = Arc::new(Mutex::new(Vec::new()));
    let sink_events: Arc<Mutex<Vec<ToolEvent>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let sink_threads = Arc::clone(&sink_threads);
        let sink_events = Arc::clone(&sink_events);
        reg.set_event_sink(Arc::new(move |ev| {
            sink_threads.lock().unwrap().push(thread::current().id());
            sink_events.lock().unwrap().push(ev.clone());
        }));
    }
    let reg = Arc::new(reg);
    let mock = Arc::new(MockProvider::new("mock"));
    mock.push_tool_calls(vec![
        call("c-a", "sleepy_a", j(r#"{"label":"a","ms":120}"#)),
        call("c-b", "sleepy_b", j(r#"{"label":"b","ms":50}"#)),
        call("c-c", "sleepy_c", j(r#"{"label":"c","ms":0}"#)),
    ]);
    mock.push_text("first done");
    let mut agent = Agent::new(
        "ordered",
        Box::new(Arc::clone(&mock) as Arc<dyn nyx_agents::provider::Provider>),
    );
    agent.tools = Arc::clone(&reg);
    agent.limits = AgentLimits {
        max_parallel_tools: 4,
        provider_retries: 0,
        ..AgentLimits::default()
    };
    let mut events: Vec<AgentEvent> = Vec::new();
    let run = agent
        .run_streaming("go", |e| events.push(e.clone()))
        .unwrap();
    assert_eq!(run.output, "first done");
    assert_eq!(run.tool_calls.len(), 3);
    let keys: Vec<&str> = run
        .tool_calls
        .iter()
        .map(|r| {
            r.result
                .as_ref()
                .unwrap()
                .get("label")
                .unwrap()
                .as_str()
                .unwrap()
        })
        .collect();
    assert_eq!(keys, vec!["a", "b", "c"], "records must be in input order");

    // Conversation tool results follow the same input order.
    let tool_msgs: Vec<&Message> = agent
        .conversation
        .iter()
        .filter(|m| m.role == nyx_agents::Role::Tool)
        .collect();
    assert_eq!(tool_msgs.len(), 3);
    assert_eq!(
        tool_msgs
            .iter()
            .map(|m| m.tool_call_id.as_deref().unwrap())
            .collect::<Vec<_>>(),
        vec!["c-a", "c-b", "c-c"]
    );
    for (m, k) in tool_msgs.iter().zip(["a", "b", "c"].iter()) {
        let payload = Json::parse(m.text()).unwrap();
        assert_eq!(payload.get("label").unwrap().as_str(), Some(*k));
    }

    // Agent events: all Started events come first, then Finished events, both
    // in input order.
    let started_ids: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ToolCallStarted { id, .. } => Some(id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(started_ids, vec!["c-a", "c-b", "c-c"]);
    let finished: Vec<(&str, bool)> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ToolCallFinished { id, ok, .. } => Some((id.as_str(), *ok)),
            _ => None,
        })
        .collect();
    assert_eq!(finished, vec![("c-a", true), ("c-b", true), ("c-c", true)]);
    let started_pos: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| matches!(e, AgentEvent::ToolCallStarted { .. }))
        .map(|(i, _)| i)
        .collect();
    let finished_pos: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| matches!(e, AgentEvent::ToolCallFinished { .. }))
        .map(|(i, _)| i)
        .collect();
    assert!(started_pos.iter().max().unwrap() < finished_pos.iter().min().unwrap());
    assert!(matches!(
        events.last().unwrap(),
        AgentEvent::Completed { tool_calls: 3, .. }
    ));

    // Registry event sink: called on the agent's thread (not worker threads)
    // and in input order, tagged with the run id.
    let threads = sink_threads.lock().unwrap().clone();
    assert_eq!(threads.len(), 3);
    assert!(
        threads.iter().all(|&t| t == main_thread),
        "sink called off-thread"
    );
    let sink_evs = sink_events.lock().unwrap().clone();
    assert_eq!(sink_evs.len(), 3);
    let sink_tools: Vec<&str> = sink_evs.iter().map(|e| e.tool.as_str()).collect();
    assert_eq!(sink_tools, vec!["sleepy_a", "sleepy_b", "sleepy_c"]);
    for ev in &sink_evs {
        assert_eq!(ev.run, 1);
        assert!(ev.ok);
        assert_eq!(ev.attempts, 1);
    }

    // Audit log: recorded from workers in completion order, but every entry
    // carries the correct run id and the full set of calls is present.
    let audit = reg.audit_entries();
    assert_eq!(audit.len(), 3);
    assert_eq!(invocations.load(Ordering::SeqCst), 3);
    assert!(audit
        .iter()
        .all(|a| a.run == 1 && a.outcome == AuditOutcome::Ok));
    let mut audited_keys: Vec<String> = audit
        .iter()
        .map(|a| {
            Json::parse(&a.arguments)
                .unwrap()
                .get("label")
                .unwrap()
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();
    audited_keys.sort();
    assert_eq!(audited_keys, vec!["a", "b", "c"]);

    // Second run: another batch, new run id, audit retained.
    mock.push_tool_calls(vec![
        call("c-d", "sleepy_a", j(r#"{"label":"d","ms":10}"#)),
        call("c-e", "sleepy_b", j(r#"{"label":"e","ms":0}"#)),
    ]);
    mock.push_text("second done");
    let run2 = agent.run("again").unwrap();
    assert_eq!(run2.tool_calls.len(), 2);
    assert_eq!(agent.runs, 2);
    let sink_evs = sink_events.lock().unwrap().clone();
    assert_eq!(sink_evs.len(), 5);
    assert_eq!(
        sink_evs.iter().map(|e| e.run).collect::<Vec<_>>(),
        vec![1, 1, 1, 2, 2]
    );
    let sink_tools: Vec<&str> = sink_evs.iter().map(|e| e.tool.as_str()).collect();
    assert_eq!(
        sink_tools,
        vec!["sleepy_a", "sleepy_b", "sleepy_c", "sleepy_a", "sleepy_b"]
    );
    let audit = reg.audit_entries();
    assert_eq!(audit.len(), 5);
    assert_eq!(audit.iter().filter(|a| a.run == 1).count(), 3);
    assert_eq!(audit.iter().filter(|a| a.run == 2).count(), 2);
    let all_threads = sink_threads.lock().unwrap().clone();
    assert_eq!(all_threads.len(), 5);
    assert!(all_threads.iter().all(|&t| t == main_thread));
}

#[test]
fn agent_parallel_batch_is_capped_by_remaining_tool_budget() {
    for (max_tool_calls, n_calls, expect_executed) in [(3usize, 5usize, 3usize), (2, 3, 2)] {
        let executed = Arc::new(AtomicUsize::new(0));
        let mut reg = ToolRegistry::new();
        {
            let executed = Arc::clone(&executed);
            register_permissive(&mut reg, "count", move |args, _| {
                executed.fetch_add(1, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(10));
                Ok(args.clone())
            });
        }
        let reg = Arc::new(reg);
        let mock = Arc::new(MockProvider::new("mock"));
        mock.push_tool_calls(
            (0..n_calls)
                .map(|i| {
                    call(
                        &format!("c{}", i),
                        "count",
                        obj(&[("i", Json::int(i as i64))]),
                    )
                })
                .collect(),
        );
        mock.push_text("never reached");
        let mut agent = Agent::new(
            "budgeted",
            Box::new(Arc::clone(&mock) as Arc<dyn nyx_agents::provider::Provider>),
        );
        agent.tools = Arc::clone(&reg);
        agent.limits = AgentLimits {
            max_parallel_tools: 4,
            max_tool_calls,
            provider_retries: 0,
            ..AgentLimits::default()
        };
        let mut events: Vec<AgentEvent> = Vec::new();
        let err = agent
            .run_streaming("go", |e| events.push(e.clone()))
            .unwrap_err();
        assert!(
            matches!(&err, AgentError::BudgetExceeded(m) if m.contains("max_tool_calls")),
            "{:?}",
            err
        );
        assert_eq!(executed.load(Ordering::SeqCst), expect_executed);
        // Conversation and run counter rolled back on failure.
        assert!(agent.conversation.is_empty());
        assert_eq!(agent.runs, 0);
        // Only the calls that actually executed were announced/finished.
        let started = events
            .iter()
            .filter(|e| matches!(e, AgentEvent::ToolCallStarted { .. }))
            .count();
        let finished = events
            .iter()
            .filter(|e| matches!(e, AgentEvent::ToolCallFinished { .. }))
            .count();
        assert_eq!(started, expect_executed);
        assert_eq!(finished, expect_executed);
        assert!(!events
            .iter()
            .any(|e| matches!(e, AgentEvent::Completed { .. })));
        assert_eq!(reg.audit_entries().len(), expect_executed);
    }
}

#[test]
fn agent_parallel_fatal_error_reported_after_batch() {
    let executed = Arc::new(AtomicUsize::new(0));
    let mut reg = ToolRegistry::new();
    {
        let executed = Arc::clone(&executed);
        register_permissive(&mut reg, "mixed", move |args, _| {
            executed.fetch_add(1, Ordering::SeqCst);
            let a = ToolArgs::new(args);
            let key = a.str("key")?.to_string();
            if key == "cancel" {
                return Err(AgentError::Cancelled("cancelled by tool".to_string()));
            }
            thread::sleep(Duration::from_millis(30));
            Ok(obj(&[("key", Json::str(key))]))
        });
    }
    let reg = Arc::new(reg);
    let mock = Arc::new(MockProvider::new("mock"));
    mock.push_tool_calls(vec![
        call("c1", "mixed", j(r#"{"key":"cancel"}"#)),
        call("c2", "mixed", j(r#"{"key":"ok1"}"#)),
        call("c3", "mixed", j(r#"{"key":"ok2"}"#)),
    ]);
    let mut agent = Agent::new(
        "fatal",
        Box::new(Arc::clone(&mock) as Arc<dyn nyx_agents::provider::Provider>),
    );
    agent.tools = Arc::clone(&reg);
    agent.limits = AgentLimits {
        max_parallel_tools: 3,
        provider_retries: 0,
        ..AgentLimits::default()
    };
    let mut events: Vec<AgentEvent> = Vec::new();
    let err = agent
        .run_streaming("go", |e| events.push(e.clone()))
        .unwrap_err();
    assert!(matches!(err, AgentError::Cancelled(_)), "{:?}", err);
    // The whole batch ran and every call was reported, in input order.
    assert_eq!(executed.load(Ordering::SeqCst), 3);
    let finished: Vec<(&str, bool)> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ToolCallFinished { id, ok, .. } => Some((id.as_str(), *ok)),
            _ => None,
        })
        .collect();
    assert_eq!(finished, vec![("c1", false), ("c2", true), ("c3", true)]);
    assert!(!events
        .iter()
        .any(|e| matches!(e, AgentEvent::Completed { .. })));
    assert!(agent.conversation.is_empty());
    assert_eq!(agent.runs, 0);

    let audit = reg.audit_entries();
    assert_eq!(audit.len(), 3);
    let cancelled = audit
        .iter()
        .filter(|a| a.outcome == AuditOutcome::Cancelled)
        .count();
    let ok = audit
        .iter()
        .filter(|a| a.outcome == AuditOutcome::Ok)
        .count();
    assert_eq!((cancelled, ok), (1, 2));

    // A subsequent run starts from a clean conversation and a new run id.
    mock.push_text("recovered");
    let run = agent.run("retry").unwrap();
    assert_eq!(run.output, "recovered");
    assert_eq!(agent.runs, 1);
    assert_eq!(reg.run_id(), 2);
    // The recovery run made no tool calls, so the previous audit entries
    // (all from run 1) remain untouched.
    assert_eq!(reg.audit_entries().len(), 3);
    assert!(reg.audit_entries().iter().all(|a| a.run == 1));
}

#[test]
fn agent_sequential_and_parallel_runs_are_equivalent() {
    fn run_with(
        parallel: usize,
    ) -> (
        Vec<(String, Option<Json>, Option<String>)>,
        String,
        Vec<(String, Option<String>)>,
    ) {
        let reg = Arc::new(ToolRegistry::with_compute_tools());
        let mock = Arc::new(MockProvider::new("mock"));
        let exprs = ["1+1", "2*3", "10-4", "8/2", "5+7", "9-3"];
        mock.push_tool_calls(
            exprs
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    call(
                        &format!("c{}", i),
                        "calculate",
                        obj(&[("expression", Json::str(*e))]),
                    )
                })
                .collect(),
        );
        mock.push_text("all done");
        let mut agent = Agent::new(
            format!("equiv-{}", parallel),
            Box::new(Arc::clone(&mock) as Arc<dyn nyx_agents::provider::Provider>),
        );
        agent.tools = Arc::clone(&reg);
        agent.limits = AgentLimits {
            max_parallel_tools: parallel,
            max_tool_calls: 10,
            provider_retries: 0,
            ..AgentLimits::default()
        };
        let mut events: Vec<AgentEvent> = Vec::new();
        let run = agent
            .run_streaming("compute", |e| events.push(e.clone()))
            .unwrap();
        let records = run
            .tool_calls
            .iter()
            .map(|r| (r.id.clone(), r.result.clone(), r.error.clone()))
            .collect();
        let conversation = agent
            .conversation
            .iter()
            .map(|m| m.to_json())
            .collect::<Vec<_>>();
        let conversation_json = Json::Array(conversation).stringify();
        // Parallel batches announce all Started events before finishing;
        // sequential runs interleave Started/Finished per call.  Compare the
        // two sequences independently (both must be in input order).
        let starts: Vec<String> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::ToolCallStarted { id, .. } => Some(id.clone()),
                _ => None,
            })
            .collect();
        let finishes: Vec<String> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::ToolCallFinished { id, ok, error, .. } => {
                    Some(format!("{}:{}:{:?}", id, ok, error))
                }
                _ => None,
            })
            .collect();
        let ev_summary = starts
            .into_iter()
            .map(|s| ("start".to_string(), Some(s)))
            .chain(
                finishes
                    .into_iter()
                    .map(|s| ("finish".to_string(), Some(s))),
            )
            .collect();
        (records, conversation_json, ev_summary)
    }
    let seq = run_with(1);
    let par = run_with(4);
    assert_eq!(seq.0.len(), 6);
    assert_eq!(seq.0, par.0);
    assert_eq!(seq.1, par.1);
    assert_eq!(seq.2, par.2);
    // Spot-check the computed values.
    let vals: Vec<f64> = seq
        .0
        .iter()
        .map(|(_, r, _)| r.as_ref().unwrap().get("value").unwrap().as_f64().unwrap())
        .collect();
    assert_eq!(vals, vec![2.0, 6.0, 6.0, 4.0, 12.0, 6.0]);
}
