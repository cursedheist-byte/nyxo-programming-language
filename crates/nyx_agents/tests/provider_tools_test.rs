mod common;

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::temp_dir;
use nyx_agents::message::{Message, Role, ToolCall};
use nyx_agents::provider::{
    openai_request_json, parse_http_response, parse_openai_response, split_chunks,
    CompletionRequest, EchoProvider, HttpTransport, MockProvider, MockTurn,
    OpenAiCompatibleProvider, Provider, TcpHttpTransport,
};
use nyx_agents::schema::{
    json_eq, object_schema, simple_schema, validate_arguments, validate_schema,
};
use nyx_agents::tools::{
    json_pointer, redact_json, AuditOutcome, CallContext, CancellationToken, Capability, FnTool,
    RetryPolicy, SandboxPolicy, ToolPolicy, ToolRegistry, ToolSpec,
};
use nyx_agents::{AgentError, Result};
use nyx_json::Json;

fn j(s: &str) -> Json {
    Json::parse(s).unwrap()
}

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

#[test]
fn message_openai_roundtrip() {
    let user = Message::user("hello");
    let wire = user.to_openai_json();
    assert_eq!(wire.get("role").unwrap().as_str(), Some("user"));
    assert_eq!(wire.get("content").unwrap().as_str(), Some("hello"));
    assert_eq!(Message::from_openai_json(&wire).unwrap(), user);

    let sys = Message::system("be nice");
    assert_eq!(
        Message::from_openai_json(&sys.to_openai_json()).unwrap(),
        sys
    );

    let tool = Message::tool_result("call_1", "calculate", "{\"value\":42}");
    let wire = tool.to_openai_json();
    assert_eq!(wire.get("role").unwrap().as_str(), Some("tool"));
    assert_eq!(wire.get("tool_call_id").unwrap().as_str(), Some("call_1"));
    let back = Message::from_openai_json(&wire).unwrap();
    assert_eq!(back.role, Role::Tool);
    assert_eq!(back.tool_call_id.as_deref(), Some("call_1"));
    assert_eq!(back.name.as_deref(), Some("calculate"));
    assert_eq!(back.text(), "{\"value\":42}");

    // Assistant message with tool calls where arguments arrive as a JSON string.
    let response = j(r#"{"role":"assistant","content":null,"tool_calls":[
            {"id":"call_9","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"units\":\"c\"}"}},
            {"id":"call_10","type":"function","function":{"name":"ping","arguments":""}}
        ]}"#);
    let msg = Message::from_openai_json(&response).unwrap();
    assert_eq!(msg.role, Role::Assistant);
    assert!(msg.content.is_none());
    assert_eq!(msg.tool_calls.len(), 2);
    assert_eq!(msg.tool_calls[0].name, "get_weather");
    assert_eq!(
        msg.tool_calls[0].arguments.get("city").unwrap().as_str(),
        Some("Paris")
    );
    assert_eq!(
        msg.tool_calls[0].arguments.get("units").unwrap().as_str(),
        Some("c")
    );
    assert_eq!(msg.tool_calls[1].arguments, Json::obj());

    // Roundtrip through portable JSON preserves structured arguments.
    let portable = msg.to_json();
    let back = Message::from_json(&portable).unwrap();
    assert_eq!(back.tool_calls, msg.tool_calls);
    assert_eq!(back.content, None);

    // OpenAI wire re-encoding encodes arguments back as a string.
    let wire = msg.to_openai_json();
    assert!(wire.get("content").unwrap().is_null());
    let calls = wire.get("tool_calls").unwrap().as_array().unwrap();
    assert!(calls[0]
        .get("function")
        .unwrap()
        .get("arguments")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("\"city\""));
}

#[test]
fn message_and_toolcall_errors() {
    assert_eq!(Role::parse("user").unwrap(), Role::User);
    assert_eq!(Role::parse("developer").unwrap(), Role::System);
    assert_eq!(Role::parse("function").unwrap(), Role::Tool);
    assert!(matches!(Role::parse("wizard"), Err(AgentError::Invalid(_))));

    assert!(matches!(
        Message::from_openai_json(&j(r#"{"content":"hi"}"#)),
        Err(AgentError::Provider(_))
    ));
    assert!(matches!(
        Message::from_openai_json(&j(r#"{"role":"alien","content":"hi"}"#)),
        Err(AgentError::Provider(_))
    ));

    // Content parts are concatenated.
    let parts = j(
        r#"{"role":"assistant","content":[{"type":"text","text":"a"},{"type":"image"},{"type":"text","text":"b"}]}"#,
    );
    assert_eq!(Message::from_openai_json(&parts).unwrap().text(), "ab");

    // Invalid arguments JSON string is rejected.
    let bad = j(r#"{"id":"c1","type":"function","function":{"name":"f","arguments":"{not json"}}"#);
    assert!(matches!(
        ToolCall::from_openai_json(&bad),
        Err(AgentError::Provider(_))
    ));
    let missing_id = j(r#"{"function":{"name":"f","arguments":"{}"}}"#);
    assert!(matches!(
        ToolCall::from_openai_json(&missing_id),
        Err(AgentError::Provider(_))
    ));
    let missing_name = j(r#"{"id":"c1","function":{"arguments":"{}"}}"#);
    assert!(matches!(
        ToolCall::from_openai_json(&missing_name),
        Err(AgentError::Provider(_))
    ));
    // A structured (non-string) arguments object is accepted too.
    let structured = j(r#"{"id":"c1","function":{"name":"f","arguments":{"x":1}}}"#);
    let tc = ToolCall::from_openai_json(&structured).unwrap();
    assert_eq!(tc.arguments.get("x").unwrap().as_i64(), Some(1));
}

#[test]
fn openai_request_shape() {
    let spec = ToolSpec::new(
        "calculate",
        "math",
        object_schema(
            vec![("expression", simple_schema("string"))],
            &["expression"],
        ),
        vec![Capability::Compute],
    );
    let req = CompletionRequest::new("m1", vec![Message::system("s"), Message::user("u")])
        .with_tools(vec![spec])
        .with_temperature(0.2)
        .with_max_tokens(64)
        .with_stop(vec!["END".to_string()]);
    let wire = openai_request_json(&req);
    assert_eq!(wire.get("model").unwrap().as_str(), Some("m1"));
    assert_eq!(wire.get("temperature").unwrap().as_f64(), Some(0.2));
    assert_eq!(wire.get("max_tokens").unwrap().as_i64(), Some(64));
    assert_eq!(wire.get("tool_choice").unwrap().as_str(), Some("auto"));
    let tools = wire.get("tools").unwrap().as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].get("type").unwrap().as_str(), Some("function"));
    let f = tools[0].get("function").unwrap();
    assert_eq!(f.get("name").unwrap().as_str(), Some("calculate"));
    assert_eq!(
        f.get("parameters")
            .unwrap()
            .get("required")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .as_str(),
        Some("expression")
    );
    assert_eq!(
        wire.get("stop").unwrap().as_array().unwrap()[0].as_str(),
        Some("END")
    );
    let msgs = wire.get("messages").unwrap().as_array().unwrap();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0].get("role").unwrap().as_str(), Some("system"));

    // Without tools / optional fields the payload stays minimal.
    let plain = openai_request_json(&CompletionRequest::new("m2", vec![Message::user("hi")]));
    assert!(plain.get("tools").is_none());
    assert!(plain.get("temperature").is_none());
    assert!(plain.get("max_tokens").is_none());
    assert!(plain.get("stop").is_none());
}

// ---------------------------------------------------------------------------
// JSON schema subset
// ---------------------------------------------------------------------------

#[test]
fn schema_validation_core() {
    let schema = j(r#"{
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 2, "maxLength": 5},
            "age": {"type": "integer", "minimum": 0, "maximum": 130},
            "score": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "multipleOf": 0.25},
            "role": {"enum": ["admin", "user"]},
            "kind": {"const": "person"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2, "uniqueItems": true},
            "pair": {"type": "array", "items": [{"type": "integer"}, {"type": "string"}], "additionalItems": false},
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "zip": {"type": ["string", "null"]}},
                "required": ["city"],
                "additionalProperties": false
            }
        },
        "required": ["name", "age"],
        "additionalProperties": false
    }"#);

    let good = j(r#"{
        "name": "Ada", "age": 36, "score": 0.75, "role": "admin", "kind": "person",
        "tags": ["a", "b"], "pair": [1, "x"], "address": {"city": "London", "zip": null}
    }"#);
    validate_arguments(&schema, &good).unwrap();

    // Integer accepts an integral float.
    let mut v = good.clone();
    v.set("age", Json::float(36.0));
    validate_arguments(&schema, &v).unwrap();
    v.set("age", Json::float(36.5));
    let e = validate_arguments(&schema, &v).unwrap_err();
    assert_eq!(e.kind(), "validation");
    assert!(e.to_string().contains("$.age"), "path missing in {}", e);

    // additionalProperties: false
    let mut v = good.clone();
    v.set("extra", Json::int(1));
    let e = validate_arguments(&schema, &v).unwrap_err();
    assert!(e.to_string().contains("extra"));

    // Nested error path
    let mut v = good.clone();
    v.set("address", j(r#"{"city": 5}"#));
    let e = validate_arguments(&schema, &v).unwrap_err();
    assert!(e.to_string().contains("$.address.city"), "{}", e);

    // Required
    let mut v = good.clone();
    let obj = v
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| k != "age")
        .cloned()
        .collect();
    v = Json::Object(obj);
    let e = validate_arguments(&schema, &v).unwrap_err();
    assert!(e.to_string().contains("required property 'age'"), "{}", e);

    // String bounds
    for bad in ["A", "TooLong"] {
        let mut v = good.clone();
        v.set("name", Json::str(bad));
        assert!(
            validate_arguments(&schema, &v).is_err(),
            "{} should fail",
            bad
        );
    }

    // Numeric bounds and multipleOf
    for (key, val) in [
        ("score", 0.0),
        ("score", 1.0),
        ("score", 0.3),
        ("age", -1.0),
        ("age", 131.0),
    ] {
        let mut v = good.clone();
        v.set(key, Json::float(val));
        assert!(
            validate_arguments(&schema, &v).is_err(),
            "{}={} should fail",
            key,
            val
        );
    }

    // Enum / const
    let mut v = good.clone();
    v.set("role", Json::str("root"));
    assert!(validate_arguments(&schema, &v).is_err());
    let mut v = good.clone();
    v.set("kind", Json::str("robot"));
    assert!(validate_arguments(&schema, &v).is_err());

    // Arrays
    let mut v = good.clone();
    v.set("tags", Json::arr(vec![]));
    assert!(validate_arguments(&schema, &v).is_err());
    let mut v = good.clone();
    v.set("tags", j(r#"["a","a"]"#));
    let e = validate_arguments(&schema, &v).unwrap_err();
    assert!(e.to_string().contains("duplicates"), "{}", e);
    let mut v = good.clone();
    v.set("tags", j(r#"["a","b","c"]"#));
    assert!(validate_arguments(&schema, &v).is_err());
    let mut v = good.clone();
    v.set("tags", j(r#"[1]"#));
    let e = validate_arguments(&schema, &v).unwrap_err();
    assert!(e.to_string().contains("$.tags[0]"), "{}", e);
    let mut v = good.clone();
    v.set("pair", j(r#"[1, "x", true]"#));
    assert!(validate_arguments(&schema, &v).is_err());

    // Root must be an object for tool arguments.
    let e = validate_arguments(&schema, &j(r#"[1,2]"#)).unwrap_err();
    assert!(e.to_string().contains("must be a JSON object"), "{}", e);
}

#[test]
fn schema_combinators_and_boolean_schemas() {
    let schema = j(r#"{
        "allOf": [{"type": "object"}, {"required": ["x"]}],
        "properties": {
            "x": {"anyOf": [{"type": "integer", "minimum": 10}, {"type": "string", "minLength": 3}]},
            "y": {"oneOf": [{"type": "number"}, {"type": "integer"}]},
            "z": {"not": {"type": "string"}},
            "w": true
        }
    }"#);
    validate_schema(&schema, &j(r#"{"x": 12, "y": 1.5, "z": 3, "w": [1]}"#), "$").unwrap();
    validate_schema(&schema, &j(r#"{"x": "abc", "y": 2.5, "z": null}"#), "$").unwrap();
    assert!(validate_schema(&schema, &j(r#"{"x": 5}"#), "$").is_err());
    assert!(validate_schema(&schema, &j(r#"{"x": "ab"}"#), "$").is_err());
    // y matches both number and integer -> oneOf fails.
    let e = validate_schema(&schema, &j(r#"{"x": 12, "y": 2}"#), "$").unwrap_err();
    assert!(e.to_string().contains("oneOf"), "{}", e);
    assert!(validate_schema(&schema, &j(r#"{"x": 12, "z": "s"}"#), "$").is_err());
    assert!(validate_schema(&schema, &j(r#"{"y": 1}"#), "$").is_err());
    assert!(validate_schema(&Json::Bool(false), &Json::Null, "$").is_err());
    assert!(validate_schema(&Json::Bool(true), &Json::Null, "$").is_ok());
    assert!(matches!(
        validate_schema(&Json::int(3), &Json::Null, "$"),
        Err(AgentError::Schema(_))
    ));
    // uniqueItems compares Int(1) and Float(1.0) as equal.
    let uniq = j(r#"{"type":"array","uniqueItems":true}"#);
    assert!(validate_schema(&uniq, &j(r#"[1, 1.0]"#), "$").is_err());
    assert!(json_eq(&j(r#"{"a":1}"#), &j(r#"{"a":1.0}"#)));
    assert!(!json_eq(&Json::int(1), &Json::str("1")));
}

// ---------------------------------------------------------------------------
// Built-in tools and registry policies
// ---------------------------------------------------------------------------

fn calc(reg: &ToolRegistry, expr: &str) -> Result<Json> {
    let mut args = Json::obj();
    args.set("expression", Json::str(expr));
    reg.execute("calculate", &args, &CallContext::new())
}

#[test]
fn calculator_tool() {
    let reg = ToolRegistry::with_compute_tools();
    let names: Vec<String> = reg.specs().into_iter().map(|s| s.name).collect();
    assert_eq!(names, vec!["calculate", "json_query"]);

    let cases: &[(&str, f64)] = &[
        ("2+3*4", 14.0),
        ("(2+3)*4", 20.0),
        ("10/4", 2.5),
        ("7%3", 1.0),
        ("2^3^2", 512.0),
        ("-3^2", -9.0),
        ("sqrt(16)+pow(2,3)", 12.0),
        ("min(3, 1, 2) + max(4, 9)", 10.0),
        ("1e3 / 2", 500.0),
        ("abs(-7) + round(2.6)", 10.0),
        ("floor(2.9) + ceil(0.1)", 3.0),
        ("ln(exp(1)) + log10(1000)", 4.0),
        ("sin(0) + cos(0)", 1.0),
        ("2.5 * 4", 10.0),
    ];
    for (expr, expected) in cases {
        let out = calc(&reg, expr).unwrap_or_else(|e| panic!("{} failed: {}", expr, e));
        let v = out.get("value").unwrap().as_f64().unwrap();
        assert!(
            (v - expected).abs() < 1e-9,
            "{} = {} expected {}",
            expr,
            v,
            expected
        );
    }

    for bad in [
        "",
        "1/0",
        "5%0",
        "1+",
        "(1+2",
        "foo(1)",
        "1e",
        "sqrt(1, 2)",
        "unknown_ident + 1",
        "1 2",
        "1.2.3",
    ] {
        let e = calc(&reg, bad).unwrap_err();
        assert_eq!(e.kind(), "validation", "expr '{}' gave {:?}", bad, e);
    }
    // Non-finite result is rejected.
    assert!(calc(&reg, "10^400").is_err());
    // Schema: length limit and extra properties.
    let mut args = Json::obj();
    args.set("expression", Json::str("1+1"));
    args.set("extra", Json::int(1));
    assert!(reg
        .execute("calculate", &args, &CallContext::new())
        .is_err());
    let mut args = Json::obj();
    args.set("expression", Json::str("1".repeat(257)));
    assert!(reg
        .execute("calculate", &args, &CallContext::new())
        .is_err());

    // Unknown tool + malformed arguments.
    assert!(matches!(
        reg.execute("nope", &Json::obj(), &CallContext::new()),
        Err(AgentError::ToolNotFound(_))
    ));
    let e = reg
        .execute("calculate", &Json::obj(), &CallContext::new())
        .unwrap_err();
    assert_eq!(e.kind(), "validation");
}

#[test]
fn json_query_tool_and_pointer() {
    let doc = j(r#"{"a": [{"b c": 1}, 2], "m/n": {"k~y": true}, "x": null}"#);
    assert_eq!(json_pointer(&doc, "").unwrap(), &doc);
    assert_eq!(json_pointer(&doc, "/a/0/b c").unwrap().as_i64(), Some(1));
    assert_eq!(
        json_pointer(&doc, "/m~1n/k~0y").unwrap().as_bool(),
        Some(true)
    );
    assert!(json_pointer(&doc, "/a/5")
        .unwrap_err()
        .to_string()
        .contains("out of range"));
    assert!(json_pointer(&doc, "/a/01").is_err());
    assert!(json_pointer(&doc, "/a/-").is_err());
    assert!(json_pointer(&doc, "/missing")
        .unwrap_err()
        .to_string()
        .contains("no key"));
    assert!(json_pointer(&doc, "a/b").is_err());
    assert!(json_pointer(&doc, "/a/0/b c/deeper")
        .unwrap_err()
        .to_string()
        .contains("scalar"));

    let reg = ToolRegistry::with_compute_tools();
    let args = j(r#"{"input": {"items": [10, 20, 30]}, "pointer": "/items/1"}"#);
    let out = reg
        .execute("json_query", &args, &CallContext::new())
        .unwrap();
    assert_eq!(out.get("value").unwrap().as_i64(), Some(20));
}

#[test]
fn registry_registration_rules() {
    let mut reg = ToolRegistry::new();
    let spec = || {
        ToolSpec::new(
            "echo",
            "echo args",
            simple_schema("object"),
            vec![Capability::Compute],
        )
    };
    let make = || FnTool::new(spec(), |args, _| Ok(args.clone()));
    reg.register(Box::new(make()), ToolPolicy::compute())
        .unwrap();
    // Duplicate name.
    let e = reg
        .register(Box::new(make()), ToolPolicy::compute())
        .unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)));

    // Bad names.
    for bad in ["", "has space", "semi;colon", &"x".repeat(65)] {
        let s = ToolSpec::new(bad, "bad", Json::obj(), vec![Capability::Compute]);
        let e = reg
            .register(
                Box::new(FnTool::new(s, |_, _| Ok(Json::Null))),
                ToolPolicy::compute(),
            )
            .unwrap_err();
        assert!(matches!(e, AgentError::Invalid(_)), "name '{}'", bad);
    }
    // Invalid schema type.
    let s = ToolSpec::new(
        "bad_schema",
        "bad",
        Json::str("nope"),
        vec![Capability::Compute],
    );
    assert!(reg
        .register(
            Box::new(FnTool::new(s, |_, _| Ok(Json::Null))),
            ToolPolicy::compute()
        )
        .is_err());

    // File capability without a sandbox in the policy is rejected.
    let s = ToolSpec::new("reader", "reads", Json::obj(), vec![Capability::ReadFiles]);
    let mut p = ToolPolicy::compute();
    p.allowed_capabilities.push(Capability::ReadFiles);
    assert!(reg
        .register(Box::new(FnTool::new(s, |_, _| Ok(Json::Null))), p)
        .is_err());

    // Zero retry attempts is rejected (the `attempts` helper clamps to 1, so
    // build the policy directly).
    let s = ToolSpec::new("retry0", "x", Json::obj(), vec![Capability::Compute]);
    let p = ToolPolicy::compute().with_retry(RetryPolicy {
        max_attempts: 0,
        backoff_ms: 0,
    });
    assert!(reg
        .register(Box::new(FnTool::new(s, |_, _| Ok(Json::Null))), p)
        .is_err());
    assert_eq!(RetryPolicy::attempts(0).max_attempts, 1);
    assert_eq!(RetryPolicy::attempts(4).max_attempts, 4);
    assert_eq!(RetryPolicy::attempts(2).with_backoff(7).backoff_ms, 7);

    assert!(reg.policy("echo").is_some());
    assert!(reg.policy("missing").is_none());
    assert!(reg.contains("echo"));
    assert!(matches!(
        reg.set_policy("missing", ToolPolicy::compute()),
        Err(AgentError::ToolNotFound(_))
    ));

    // Disabling via set_policy blocks execution.
    reg.set_policy("echo", ToolPolicy::compute().disabled())
        .unwrap();
    assert!(reg.specs().is_empty());
    let e = reg
        .execute("echo", &Json::obj(), &CallContext::new())
        .unwrap_err();
    assert!(matches!(e, AgentError::PermissionDenied(_)));
}

#[test]
fn capability_policy_enforced() {
    let dir = temp_dir("caps");
    let sandbox = SandboxPolicy::workspace(&dir).unwrap();

    let mut reg = ToolRegistry::new();
    let spec = || {
        ToolSpec::new(
            "needs_write",
            "writes",
            simple_schema("object"),
            vec![Capability::WriteFiles],
        )
    };
    // Registered under the default compute-only policy: execution must be denied.
    reg.register(
        Box::new(FnTool::new(spec(), |_, _| {
            let mut o = Json::obj();
            o.set("wrote", Json::Bool(true));
            Ok(o)
        })),
        ToolPolicy::compute(),
    )
    .unwrap();
    let e = reg
        .execute("needs_write", &Json::obj(), &CallContext::new())
        .unwrap_err();
    assert!(matches!(e, AgentError::PermissionDenied(_)), "{:?}", e);
    let audit = reg.audit_entries();
    assert_eq!(audit.len(), 1);
    assert_eq!(audit[0].outcome, AuditOutcome::Denied);

    // Granting the capability requires a sandbox.
    let mut p = ToolPolicy::compute();
    p.allowed_capabilities.push(Capability::WriteFiles);
    assert!(reg.set_policy("needs_write", p).is_err());
    reg.set_policy("needs_write", ToolPolicy::read_write_files(sandbox))
        .unwrap();
    let out = reg
        .execute("needs_write", &Json::obj(), &CallContext::new())
        .unwrap();
    assert_eq!(out.get("wrote").unwrap().as_bool(), Some(true));
    assert_eq!(reg.audit_entries()[1].outcome, AuditOutcome::Ok);

    // Unknown capability is never implicitly granted.
    let mut reg2 = ToolRegistry::new();
    let s = ToolSpec::new("net", "network", Json::obj(), vec![Capability::Network]);
    reg2.register(
        Box::new(FnTool::new(s, |_, _| Ok(Json::Null))),
        ToolPolicy::compute(),
    )
    .unwrap();
    let e = reg2
        .execute("net", &Json::obj(), &CallContext::new())
        .unwrap_err();
    assert!(matches!(e, AgentError::PermissionDenied(_)));
    assert!(e.to_string().contains("network"));
}

fn write_file(reg: &ToolRegistry, path: &str, content: &str, append: bool) -> Result<Json> {
    let mut args = Json::obj();
    args.set("path", Json::str(path));
    args.set("content", Json::str(content));
    args.set("append", Json::Bool(append));
    reg.execute("write_file", &args, &CallContext::new())
}

fn read_file(reg: &ToolRegistry, path: &str) -> Result<Json> {
    let mut args = Json::obj();
    args.set("path", Json::str(path));
    reg.execute("read_file", &args, &CallContext::new())
}

#[test]
fn sandbox_file_tools() {
    let dir = temp_dir("files");
    fs::create_dir_all(dir.join("notes")).unwrap();
    fs::write(dir.join("notes").join("a.txt"), "hello").unwrap();
    fs::write(dir.join("big.txt"), "x".repeat(64)).unwrap();
    fs::write(dir.join("binary.bin"), [0xff, 0xfe, 0x00, 0x01]).unwrap();
    let outside = temp_dir("files_outside");
    fs::write(outside.join("secret.txt"), "top secret").unwrap();

    let sandbox = SandboxPolicy::workspace(&dir).unwrap().with_max_bytes(32);
    let reg = ToolRegistry::with_file_tools(sandbox.clone());
    let names: Vec<String> = reg.specs().into_iter().map(|s| s.name).collect();
    assert_eq!(
        names,
        vec![
            "calculate",
            "json_query",
            "write_file",
            "read_file",
            "list_dir"
        ]
    );

    // Write, read, append.
    let out = write_file(&reg, "out/b.txt", "world", false).unwrap();
    assert_eq!(out.get("bytes").unwrap().as_i64(), Some(5));
    let out = read_file(&reg, "out/b.txt").unwrap();
    assert_eq!(out.get("content").unwrap().as_str(), Some("world"));
    write_file(&reg, "out/b.txt", "!", true).unwrap();
    assert_eq!(
        read_file(&reg, "out/b.txt")
            .unwrap()
            .get("content")
            .unwrap()
            .as_str(),
        Some("world!")
    );
    // Later write without append overwrites.
    write_file(&reg, "out/b.txt", "new", false).unwrap();
    assert_eq!(
        read_file(&reg, "out/b.txt")
            .unwrap()
            .get("content")
            .unwrap()
            .as_str(),
        Some("new")
    );

    // Sandbox escapes are denied.
    for bad in [
        "../secret.txt",
        "notes/../../secret.txt",
        "C:\\Windows\\win.ini",
        "/etc/passwd",
    ] {
        let e = read_file(&reg, bad).unwrap_err();
        assert!(
            matches!(e, AgentError::PermissionDenied(_)) || matches!(e, AgentError::Validation(_)),
            "path {} -> {:?}",
            bad,
            e
        );
        assert!(read_file(&reg, bad).unwrap_err().to_string().len() > 0);
    }
    let e = write_file(&reg, "../escape.txt", "x", false).unwrap_err();
    assert!(matches!(e, AgentError::PermissionDenied(_)));
    assert!(!outside.join("escape.txt").exists());

    // Missing files and directories.
    assert!(matches!(
        read_file(&reg, "nope.txt"),
        Err(AgentError::NotFound(_))
    ));
    assert!(matches!(
        read_file(&reg, "notes"),
        Err(AgentError::Validation(_))
    ));
    // Binary file is not valid UTF-8.
    assert!(matches!(
        read_file(&reg, "binary.bin"),
        Err(AgentError::Validation(_))
    ));
    // Byte limits.
    assert!(matches!(
        write_file(&reg, "out/big.txt", &"y".repeat(33), false),
        Err(AgentError::Validation(_))
    ));
    fs::write(dir.join("too_big.txt"), "z".repeat(64)).unwrap();
    let e = read_file(&reg, "too_big.txt").unwrap_err();
    assert_eq!(e.kind(), "validation");
    assert!(e.to_string().contains("exceeds the limit"), "{}", e);
    // max_bytes argument can tighten the limit.
    let mut args = Json::obj();
    args.set("path", Json::str("notes/a.txt"));
    args.set("max_bytes", Json::int(2));
    assert!(reg
        .execute("read_file", &args, &CallContext::new())
        .is_err());

    // list_dir is sorted and honours limit.
    write_file(&reg, "out/a.txt", "a", false).unwrap();
    let out = reg
        .execute("list_dir", &j(r#"{"path":"out"}"#), &CallContext::new())
        .unwrap();
    assert_eq!(out.get("total").unwrap().as_i64(), Some(2));
    assert_eq!(out.get("truncated").unwrap().as_bool(), Some(false));
    let entries = out.get("entries").unwrap().as_array().unwrap();
    assert_eq!(entries[0].get("name").unwrap().as_str(), Some("a.txt"));
    assert_eq!(entries[1].get("name").unwrap().as_str(), Some("b.txt"));
    assert_eq!(entries[1].get("size").unwrap().as_i64(), Some(3));
    let out = reg
        .execute(
            "list_dir",
            &j(r#"{"path":"out","limit":1}"#),
            &CallContext::new(),
        )
        .unwrap();
    assert_eq!(out.get("truncated").unwrap().as_bool(), Some(true));
    assert_eq!(out.get("entries").unwrap().as_array().unwrap().len(), 1);
    // Root listing via default ".".
    let out = reg
        .execute("list_dir", &Json::obj(), &CallContext::new())
        .unwrap();
    assert_eq!(out.get("total").unwrap().as_i64(), Some(5));

    // Read-only sandbox has no write tool and refuses writes directly.
    let ro = SandboxPolicy::new(&dir).unwrap();
    assert!(matches!(
        ro.resolve_write("new.txt"),
        Err(AgentError::PermissionDenied(_))
    ));
    let ro_reg = ToolRegistry::with_file_tools(ro);
    assert!(!ro_reg.contains("write_file"));
    assert!(matches!(
        ro_reg.execute(
            "write_file",
            &j(r#"{"path":"new.txt","content":"x"}"#),
            &CallContext::new()
        ),
        Err(AgentError::ToolNotFound(_))
    ));
    // Read-only still reads.
    assert_eq!(
        read_file(&ro_reg, "notes/a.txt")
            .unwrap()
            .get("content")
            .unwrap()
            .as_str(),
        Some("hello")
    );

    // SandboxPolicy builders.
    let extra = temp_dir("files_extra");
    fs::write(extra.join("extra.txt"), "extra").unwrap();
    let multi = SandboxPolicy::new(&dir)
        .unwrap()
        .with_read_root(&extra)
        .unwrap();
    assert_eq!(
        read_file(&ToolRegistry::with_file_tools(multi.clone()), "extra.txt")
            .unwrap()
            .get("content")
            .unwrap()
            .as_str(),
        Some("extra")
    );
    assert!(matches!(
        multi.resolve_write("x.txt"),
        Err(AgentError::PermissionDenied(_))
    ));
    assert!(SandboxPolicy::new(dir.join("does-not-exist")).is_err());
    assert!(SandboxPolicy::new(dir.join("notes").join("a.txt")).is_err());
}

// ---------------------------------------------------------------------------
// Approvals, retries, budgets, timeout, cancellation, audit
// ---------------------------------------------------------------------------

#[test]
fn approval_policy() {
    let mut reg = ToolRegistry::new();
    let spec = ToolSpec::new(
        "deploy",
        "Deploy to production",
        simple_schema("object"),
        vec![Capability::Compute],
    );
    reg.register(
        Box::new(FnTool::new(spec, |args, _| {
            let mut o = Json::obj();
            o.set(
                "deployed",
                args.get("target").cloned().unwrap_or(Json::Null),
            );
            Ok(o)
        })),
        ToolPolicy::compute().requires_approval(),
    )
    .unwrap();
    let args =
        j(r#"{"target":"prod","api_key":"sk-secret-value","nested":{"password":"hunter2"}}"#);

    // No handler -> denied.
    let e = reg
        .execute("deploy", &args, &CallContext::new())
        .unwrap_err();
    assert!(matches!(e, AgentError::ApprovalDenied(_)));
    assert_eq!(
        reg.audit_entries().last().unwrap().outcome,
        AuditOutcome::ApprovalDenied
    );

    // Handler rejects and sees redacted arguments.
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen2 = Arc::clone(&seen);
    reg.set_approval_handler(Arc::new(move |req| {
        seen2.lock().unwrap().push(req.arguments.stringify());
        assert_eq!(req.tool, "deploy");
        assert_eq!(req.description, "Deploy to production");
        false
    }));
    let e = reg
        .execute("deploy", &args, &CallContext::new())
        .unwrap_err();
    assert!(matches!(e, AgentError::ApprovalDenied(_)));
    let captured = seen.lock().unwrap().clone();
    assert_eq!(captured.len(), 1);
    assert!(captured[0].contains("[REDACTED]"));
    assert!(!captured[0].contains("sk-secret-value"));
    assert!(!captured[0].contains("hunter2"));
    assert!(captured[0].contains("prod"));

    // Handler approves.
    reg.set_approval_handler(Arc::new(|_| true));
    let out = reg.execute("deploy", &args, &CallContext::new()).unwrap();
    assert_eq!(out.get("deployed").unwrap().as_str(), Some("prod"));
    let outcomes: Vec<AuditOutcome> = reg.audit_entries().iter().map(|e| e.outcome).collect();
    assert_eq!(
        outcomes,
        vec![
            AuditOutcome::ApprovalDenied,
            AuditOutcome::ApprovalDenied,
            AuditOutcome::Ok
        ]
    );
}

#[test]
fn retries_and_budgets() {
    // Transient failures are retried, then succeed.
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = Arc::clone(&calls);
    let mut reg = ToolRegistry::new();
    let spec = ToolSpec::new(
        "flaky",
        "fails twice",
        simple_schema("object"),
        vec![Capability::Compute],
    );
    reg.register(
        Box::new(FnTool::new(spec, move |_, _| {
            let n = calls2.fetch_add(1, Ordering::SeqCst);
            if n < 2 {
                Err(AgentError::Transient(format!("boom {}", n)))
            } else {
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                Ok(o)
            }
        })),
        ToolPolicy::compute().with_retry(RetryPolicy::attempts(3)),
    )
    .unwrap();
    assert!(reg
        .execute("flaky", &Json::obj(), &CallContext::new())
        .is_ok());
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    let audit = reg.audit_entries();
    assert_eq!(audit.len(), 1);
    assert_eq!(audit[0].attempts, 3);
    assert_eq!(audit[0].outcome, AuditOutcome::Ok);

    // Exhausted retries.
    calls.store(0, Ordering::SeqCst);
    reg.set_policy(
        "flaky",
        ToolPolicy::compute().with_retry(RetryPolicy::attempts(2)),
    )
    .unwrap();
    let e = reg
        .execute("flaky", &Json::obj(), &CallContext::new())
        .unwrap_err();
    assert!(matches!(e, AgentError::Transient(_)));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(reg.audit_entries().last().unwrap().attempts, 2);

    // Non-transient errors are not retried.
    let mut reg = ToolRegistry::new();
    let count = Arc::new(AtomicUsize::new(0));
    let count2 = Arc::clone(&count);
    let spec = ToolSpec::new(
        "strict",
        "fails validation",
        simple_schema("object"),
        vec![Capability::Compute],
    );
    reg.register(
        Box::new(FnTool::new(spec, move |_, _| {
            count2.fetch_add(1, Ordering::SeqCst);
            Err(AgentError::Validation("bad input".to_string()))
        })),
        ToolPolicy::compute().with_retry(RetryPolicy::attempts(5)),
    )
    .unwrap();
    let e = reg
        .execute("strict", &Json::obj(), &CallContext::new())
        .unwrap_err();
    assert!(matches!(e, AgentError::Validation(_)));
    assert_eq!(count.load(Ordering::SeqCst), 1);

    // Per-tool call budget.
    let mut reg = ToolRegistry::new();
    reg.register(
        Box::new(FnTool::new(
            ToolSpec::new(
                "counted",
                "counts",
                simple_schema("object"),
                vec![Capability::Compute],
            ),
            |_, _| Ok(Json::int(1)),
        )),
        ToolPolicy::compute().with_max_calls(2),
    )
    .unwrap();
    let spec = ToolSpec::new(
        "other",
        "other",
        simple_schema("object"),
        vec![Capability::Compute],
    );
    reg.register(
        Box::new(FnTool::new(spec, |_, _| Ok(Json::int(2)))),
        ToolPolicy::compute(),
    )
    .unwrap();
    assert!(reg
        .execute("counted", &Json::obj(), &CallContext::new())
        .is_ok());
    assert!(reg
        .execute("counted", &Json::obj(), &CallContext::new())
        .is_ok());
    let e = reg
        .execute("counted", &Json::obj(), &CallContext::new())
        .unwrap_err();
    assert!(matches!(e, AgentError::BudgetExceeded(_)));
    assert_eq!(
        reg.audit_entries().last().unwrap().outcome,
        AuditOutcome::Denied
    );
    // Other tools unaffected; begin_run resets counters.
    assert!(reg
        .execute("other", &Json::obj(), &CallContext::new())
        .is_ok());
    reg.begin_run();
    assert!(reg
        .execute("counted", &Json::obj(), &CallContext::new())
        .is_ok());

    // Per-run total call limit.
    reg.set_run_call_limit(Some(3));
    reg.begin_run();
    assert!(reg
        .execute("counted", &Json::obj(), &CallContext::new())
        .is_ok());
    assert!(reg
        .execute("other", &Json::obj(), &CallContext::new())
        .is_ok());
    assert!(reg
        .execute("counted", &Json::obj(), &CallContext::new())
        .is_ok());
    let e = reg
        .execute("other", &Json::obj(), &CallContext::new())
        .unwrap_err();
    assert!(matches!(e, AgentError::BudgetExceeded(_)));
    reg.begin_run();
    assert!(reg
        .execute("other", &Json::obj(), &CallContext::new())
        .is_ok());
}

#[test]
fn cancellation_and_timeouts() {
    // Linked child tokens.
    let parent = CancellationToken::new();
    let child = parent.child();
    let grandchild = child.child();
    assert!(!parent.is_cancelled());
    assert!(!grandchild.is_cancelled());
    parent.cancel();
    assert!(child.is_cancelled());
    assert!(grandchild.is_cancelled());

    let parent2 = CancellationToken::new();
    let child2 = parent2.child();
    child2.cancel();
    assert!(child2.is_cancelled());
    assert!(!parent2.is_cancelled());

    // Pre-cancelled context never invokes the tool.
    let invoked = Arc::new(AtomicUsize::new(0));
    let invoked2 = Arc::clone(&invoked);
    let mut reg = ToolRegistry::new();
    let spec = ToolSpec::new(
        "spy",
        "spy",
        simple_schema("object"),
        vec![Capability::Compute],
    );
    reg.register(
        Box::new(FnTool::new(spec, move |_, _| {
            invoked2.fetch_add(1, Ordering::SeqCst);
            Ok(Json::Null)
        })),
        ToolPolicy::compute(),
    )
    .unwrap();
    let ctx = CallContext::with_cancel(parent2.child());
    child2.cancel(); // not cancelled via parent; use a token we cancel
    let tok = CancellationToken::new();
    let ctx2 = CallContext::with_cancel(tok.clone());
    tok.cancel();
    let e = reg.execute("spy", &Json::obj(), &ctx2).unwrap_err();
    assert!(matches!(e, AgentError::Cancelled(_)));
    assert_eq!(invoked.load(Ordering::SeqCst), 0);
    assert_eq!(
        reg.audit_entries().last().unwrap().outcome,
        AuditOutcome::Cancelled
    );
    let _ = ctx;

    // Past deadline.
    let ctx3 = CallContext {
        cancel: CancellationToken::new(),
        deadline: Some(std::time::Instant::now() - Duration::from_millis(1)),
    };
    let e = reg.execute("spy", &Json::obj(), &ctx3).unwrap_err();
    assert!(matches!(e, AgentError::Timeout(_)));
    assert_eq!(
        reg.audit_entries().last().unwrap().outcome,
        AuditOutcome::Timeout
    );

    // Cooperative tool notices the policy timeout.
    let mut reg = ToolRegistry::new();
    let spec = ToolSpec::new(
        "sleepy",
        "sleeps",
        simple_schema("object"),
        vec![Capability::Compute],
    );
    reg.register(
        Box::new(FnTool::new(spec, |_, ctx| {
            assert!(ctx.remaining().is_some());
            for _ in 0..200 {
                ctx.check()?;
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(Json::str("done"))
        })),
        ToolPolicy::compute().with_timeout_ms(25),
    )
    .unwrap();
    let started = std::time::Instant::now();
    let e = reg
        .execute("sleepy", &Json::obj(), &CallContext::new())
        .unwrap_err();
    assert!(matches!(e, AgentError::Timeout(_)), "{:?}", e);
    assert!(started.elapsed() < Duration::from_secs(1));
    assert_eq!(
        reg.audit_entries().last().unwrap().outcome,
        AuditOutcome::Timeout
    );

    // Tighter of caller deadline and policy timeout wins.
    let ctx4 = CallContext::with_timeout(Duration::from_millis(5));
    let e = reg.execute("sleepy", &Json::obj(), &ctx4).unwrap_err();
    assert!(matches!(e, AgentError::Timeout(_)));

    // CallContext nesting.
    let base = CallContext::with_timeout(Duration::from_secs(10));
    let nested = base.nest_timeout(Some(1));
    assert!(nested.remaining().unwrap() <= Duration::from_millis(1));
    let wider = base.nest_timeout(Some(60_000));
    assert!(wider.remaining().unwrap() > Duration::from_secs(5));
    assert!(!base.is_expired());
}

#[test]
fn audit_redaction_and_truncation() {
    let args = j(r#"{
        "query": "hello",
        "api_key": "sk-live-12345",
        "Authorization": "Bearer abc",
        "nested": {"password": "pw", "access_token": "tok", "ok": true, "list": [{"secret": "s"}, "plain"]},
        "long": "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"
    }"#);
    let red = redact_json(&args).stringify();
    for leaked in ["sk-live-12345", "Bearer abc", "\"pw\"", "\"tok\"", "\"s\""] {
        assert!(!red.contains(leaked), "leaked {} in {}", leaked, red);
    }
    assert!(red.contains("[REDACTED]"));
    assert!(red.contains("hello"));
    assert!(red.contains("...(truncated)"));
    // Non-sensitive short arguments are untouched.
    assert_eq!(
        redact_json(&j(r#"{"a":1,"b":"x"}"#)),
        j(r#"{"a":1,"b":"x"}"#)
    );

    let mut reg = ToolRegistry::new();
    let spec = ToolSpec::new(
        "login",
        "logs in",
        object_schema(
            vec![
                ("username", simple_schema("string")),
                ("password", simple_schema("string")),
            ],
            &["username", "password"],
        ),
        vec![Capability::Compute],
    );
    reg.register(
        Box::new(FnTool::new(spec, |_, _| Ok(Json::Bool(true)))),
        ToolPolicy::compute(),
    )
    .unwrap();
    let mut arg = Json::obj();
    arg.set("username", Json::str("ada"));
    arg.set("password", Json::str("s3cr3t-pass"));
    reg.execute("login", &arg, &CallContext::new()).unwrap();
    let entries = reg.audit_entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].seq, 1);
    assert_eq!(entries[0].tool, "login");
    assert!(entries[0].arguments.contains("[REDACTED]"));
    assert!(!entries[0].arguments.contains("s3cr3t-pass"));
    assert!(entries[0].arguments.contains("ada"));
    let json = reg.audit_json();
    let arr = json.as_array().unwrap();
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0].get("outcome").unwrap().as_str(), Some("ok"));
    assert_eq!(arr[0].get("tool").unwrap().as_str(), Some("login"));

    // Event sink receives tool events.
    let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let ev2 = Arc::clone(&events);
    reg.set_event_sink(Arc::new(move |e| {
        ev2.lock()
            .unwrap()
            .push(format!("{}:{}:{}", e.tool, e.outcome.as_str(), e.attempts));
    }));
    reg.execute("login", &arg, &CallContext::new()).unwrap();
    assert!(reg
        .execute("missing", &Json::obj(), &CallContext::new())
        .is_err());
    let ev = events.lock().unwrap().clone();
    assert_eq!(ev, vec!["login:ok:1", "missing:not_found:0"]);

    reg.clear_audit();
    assert!(reg.audit_entries().is_empty());
    // Failed calls are audited too with error text.
    let _ = reg.execute("login", &j(r#"{"bad":1}"#), &CallContext::new());
    let entries = reg.audit_entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].outcome, AuditOutcome::InvalidArgs);
    assert!(entries[0].error.is_some());
}

// ---------------------------------------------------------------------------
// Providers and HTTP transport
// ---------------------------------------------------------------------------

fn serve_once(
    status_line: &str,
    extra_headers: &str,
    body: &str,
) -> (String, Arc<Mutex<Option<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let captured = Arc::new(Mutex::new(None));
    let cap = Arc::clone(&captured);
    let response = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{}\r\n{}",
        status_line,
        body.len(),
        extra_headers,
        body
    );
    std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let header_end = loop {
                match stream.read(&mut tmp) {
                    Ok(0) | Err(_) => break None,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break Some(pos);
                        }
                    }
                }
            };
            if let Some(pos) = header_end {
                let head = String::from_utf8_lossy(&buf[..pos]).to_string();
                let content_len = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        if k.eq_ignore_ascii_case("content-length") {
                            v.trim().parse::<usize>().ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0);
                while buf.len() < pos + 4 + content_len {
                    match stream.read(&mut tmp) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => buf.extend_from_slice(&tmp[..n]),
                    }
                }
                *cap.lock().unwrap() = Some(String::from_utf8_lossy(&buf).to_string());
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            }
        }
    });
    (format!("http://{}", addr), captured)
}

#[test]
fn openai_provider_roundtrip_over_http() {
    let body = r#"{"id":"chatcmpl-1","model":"local-model","choices":[{"index":0,"message":{"role":"assistant","content":"Hello from mock"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}"#;
    let (base, captured) = serve_once("200 OK", "", body);
    std::env::set_var("NYXO_TEST_PROVIDER_KEY_A", "sk-test-secret-abc");

    let provider = OpenAiCompatibleProvider::new(format!("{}/v1", base), "local-model")
        .with_api_key_env("NYXO_TEST_PROVIDER_KEY_A")
        .with_header("X-Custom", "yes")
        .with_request_timeout(Duration::from_secs(5));
    assert_eq!(provider.endpoint(), format!("{}/v1/chat/completions", base));
    assert_eq!(provider.model(), "local-model");

    let req = CompletionRequest::new("", vec![Message::system("sys"), Message::user("ping")])
        .with_temperature(0.25)
        .with_max_tokens(32);
    let ctx = CallContext::new();
    let resp = provider.complete(&req, &ctx).unwrap();
    assert_eq!(resp.message.role, Role::Assistant);
    assert_eq!(resp.message.text(), "Hello from mock");
    assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
    assert_eq!(resp.model.as_deref(), Some("local-model"));
    assert_eq!(resp.usage.prompt_tokens, 10);
    assert_eq!(resp.usage.completion_tokens, 3);
    assert_eq!(resp.usage.total_tokens, 13);

    let raw = captured
        .lock()
        .unwrap()
        .clone()
        .expect("server captured request");
    assert!(
        raw.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"),
        "{}",
        raw
    );
    assert!(
        raw.contains("Authorization: Bearer sk-test-secret-abc"),
        "{}",
        raw
    );
    assert!(raw.contains("X-Custom: yes"), "{}", raw);
    assert!(raw.contains("Content-Type: application/json"));
    let body_text = raw.split("\r\n\r\n").nth(1).unwrap();
    let payload = Json::parse(body_text).unwrap();
    // Empty request model falls back to the provider model.
    assert_eq!(payload.get("model").unwrap().as_str(), Some("local-model"));
    assert_eq!(payload.get("temperature").unwrap().as_f64(), Some(0.25));
    assert_eq!(payload.get("max_tokens").unwrap().as_i64(), Some(32));
    let msgs = payload.get("messages").unwrap().as_array().unwrap();
    assert_eq!(msgs[0].get("content").unwrap().as_str(), Some("sys"));
    assert_eq!(msgs[1].get("content").unwrap().as_str(), Some("ping"));

    // Default payload builder applies provider defaults.
    let mut p2 = OpenAiCompatibleProvider::new(base.clone(), "m2");
    p2.default_temperature = Some(0.7);
    p2.default_max_tokens = Some(9);
    let payload = p2.build_payload(&CompletionRequest::new("", vec![Message::user("x")]));
    assert_eq!(payload.get("model").unwrap().as_str(), Some("m2"));
    assert_eq!(payload.get("temperature").unwrap().as_f64(), Some(0.7));
    assert_eq!(payload.get("max_tokens").unwrap().as_i64(), Some(9));

    // No Authorization header when no key env is configured.
    let (base2, captured2) = serve_once("200 OK", "", body);
    let p3 = OpenAiCompatibleProvider::new(base2, "m");
    p3.complete(&CompletionRequest::new("m", vec![Message::user("x")]), &ctx)
        .unwrap();
    let raw = captured2.lock().unwrap().clone().unwrap();
    assert!(!raw.to_ascii_lowercase().contains("authorization:"));

    // Missing API key environment variable.
    let p4 = OpenAiCompatibleProvider::new(base.clone(), "m")
        .with_api_key_env("NYXO_TEST_DEFINITELY_MISSING_KEY");
    let e = p4
        .complete(&CompletionRequest::new("m", vec![Message::user("x")]), &ctx)
        .unwrap_err();
    assert!(matches!(e, AgentError::Provider(_)));
    assert!(e.to_string().contains("NYXO_TEST_DEFINITELY_MISSING_KEY"));
}

#[test]
fn openai_provider_http_errors_and_tool_calls() {
    // 429 is transient and the error message is extracted.
    let (base, _) = serve_once(
        "429 Too Many Requests",
        "",
        r#"{"error":{"message":"rate limited, slow down"}}"#,
    );
    let provider =
        OpenAiCompatibleProvider::new(base, "m").with_request_timeout(Duration::from_secs(5));
    let ctx = CallContext::new();
    let e = provider
        .complete(&CompletionRequest::new("m", vec![Message::user("x")]), &ctx)
        .unwrap_err();
    match &e {
        AgentError::ProviderHttp { status, message } => {
            assert_eq!(*status, 429);
            assert!(message.contains("rate limited"));
        }
        other => panic!("unexpected error {:?}", other),
    }
    assert!(e.is_transient());

    // 400 is not transient.
    let (base, _) = serve_once(
        "400 Bad Request",
        "",
        r#"{"error":{"message":"bad model"}}"#,
    );
    let provider =
        OpenAiCompatibleProvider::new(base, "m").with_request_timeout(Duration::from_secs(5));
    let e = provider
        .complete(&CompletionRequest::new("m", vec![Message::user("x")]), &ctx)
        .unwrap_err();
    assert!(matches!(e, AgentError::ProviderHttp { status: 400, .. }));
    assert!(!e.is_transient());

    // Plain-text error body is preserved (truncated).
    let long = "e".repeat(500);
    let (base, _) = serve_once("500 Internal Server Error", "", &long);
    let provider =
        OpenAiCompatibleProvider::new(base, "m").with_request_timeout(Duration::from_secs(5));
    let e = provider
        .complete(&CompletionRequest::new("m", vec![Message::user("x")]), &ctx)
        .unwrap_err();
    match e {
        AgentError::ProviderHttp { status, message } => {
            assert_eq!(status, 500);
            assert_eq!(message.chars().count(), 300);
        }
        other => panic!("unexpected {:?}", other),
    }

    // 200 with malformed JSON / missing choices.
    let (base, _) = serve_once("200 OK", "", "not json");
    let provider =
        OpenAiCompatibleProvider::new(base, "m").with_request_timeout(Duration::from_secs(5));
    let e = provider
        .complete(&CompletionRequest::new("m", vec![Message::user("x")]), &ctx)
        .unwrap_err();
    assert!(matches!(e, AgentError::Provider(_)));

    // Response containing tool calls.
    let body = r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculate","arguments":"{\"expression\":\"1+1\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":7}}"#;
    let resp = parse_openai_response(body).unwrap();
    assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(resp.usage.total_tokens, 12);
    assert_eq!(resp.message.tool_calls.len(), 1);
    assert_eq!(resp.message.tool_calls[0].id, "call_1");
    assert_eq!(resp.message.tool_calls[0].name, "calculate");

    // API-level error object inside a 200 response.
    let e = parse_openai_response(r#"{"error":{"message":"quota exceeded"}}"#).unwrap_err();
    assert!(matches!(e, AgentError::Provider(_)));
    assert!(e.to_string().contains("quota exceeded"));
    assert!(parse_openai_response(r#"{"choices":[]}"#).is_err());
    assert!(parse_openai_response(r#"{"choices":[{"finish_reason":"stop"}]}"#).is_err());

    // HTTPS is rejected explicitly by the built-in transport.
    let transport = TcpHttpTransport::default();
    let e = transport
        .post_json(
            "https://api.openai.com/v1/chat/completions",
            &[],
            "{}",
            Some(Duration::from_secs(1)),
        )
        .unwrap_err();
    assert!(matches!(e, AgentError::Transport(_)));
    assert!(e.to_string().contains("TLS"), "{}", e);
    let e = transport
        .post_json("ftp://example.com/x", &[], "{}", None)
        .unwrap_err();
    assert!(matches!(e, AgentError::Transport(_)));
    let e = transport
        .post_json("http://user:pw@example.com/x", &[], "{}", None)
        .unwrap_err();
    assert!(matches!(e, AgentError::Transport(_)));

    // Connection refused turns into a transport error.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let free_addr = listener.local_addr().unwrap();
    drop(listener);
    let e = transport
        .post_json(
            &format!("http://{}/x", free_addr),
            &[],
            "{}",
            Some(Duration::from_millis(500)),
        )
        .unwrap_err();
    assert!(
        matches!(e, AgentError::Transport(_) | AgentError::Timeout(_)),
        "{:?}",
        e
    );
}

#[test]
fn http_response_parsing_variants() {
    let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nX-Test: 1\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
    let (status, headers, body) = parse_http_response(chunked).unwrap();
    assert_eq!(status, 200);
    assert_eq!(body, b"hello world");
    assert!(headers.iter().any(|(k, v)| k == "x-test" && v == "1"));

    let plain = b"HTTP/1.0 404 Not Found\r\nContent-Length: 2\r\n\r\nno";
    let (status, _, body) = parse_http_response(plain).unwrap();
    assert_eq!(status, 404);
    assert_eq!(body, b"no");

    assert!(parse_http_response(b"garbage").is_err());
    assert!(parse_http_response(b"HTTP/1.1 200 OK\r\n\r\n").is_ok());
    assert!(
        parse_http_response(b"HTTP/1.1 200\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n").is_err()
    );
    assert!(
        parse_http_response(b"HTTP/1.1 200\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab").is_err()
    );
}

#[test]
fn mock_and_echo_providers() {
    let mock = MockProvider::new("mock-1").with_delta_chars(4);
    mock.push_text("héllo wörld ✓");
    mock.push(MockTurn::ToolCalls {
        content: Some("thinking".to_string()),
        calls: vec![ToolCall::new(
            "c1",
            "calculate",
            j(r#"{"expression":"1+1"}"#),
        )],
    });
    mock.push_error(AgentError::Transient("try again".to_string()));
    assert_eq!(mock.pending_turns(), 3);

    let ctx = CallContext::new();
    let req = CompletionRequest::new("mock", vec![Message::user("hi")]);
    let mut deltas = Vec::new();
    let resp = mock
        .stream(&req, &ctx, &mut |d| deltas.push(d.to_string()))
        .unwrap();
    assert_eq!(resp.message.text(), "héllo wörld ✓");
    // Deltas are UTF-8 safe and reconstruct the full text.
    assert!(deltas.len() >= 2);
    assert_eq!(deltas.concat(), "héllo wörld ✓");
    assert!(deltas.iter().all(|d| !d.is_empty()));

    let resp = mock.complete(&req, &ctx).unwrap();
    assert_eq!(resp.message.text(), "thinking");
    assert_eq!(resp.message.tool_calls.len(), 1);
    assert_eq!(resp.message.tool_calls[0].name, "calculate");
    assert_eq!(mock.pending_turns(), 1);
    assert!(matches!(
        mock.complete(&req, &ctx),
        Err(AgentError::Transient(_))
    ));

    // Queue exhausted -> deterministic echo of the last user message.
    let resp = mock.complete(&req, &ctx).unwrap();
    assert_eq!(resp.message.text(), "echo: hi");
    assert_eq!(mock.requests().len(), 4);
    let reqs = mock.requests();
    assert_eq!(reqs[0].model, "mock");
    let last = reqs.last().unwrap();
    assert_eq!(last.messages[0].text(), "hi");
    // Stream on a tool-call turn emits no text deltas.
    mock.push_tool_calls(vec![ToolCall::new("c2", "x", Json::obj())]);
    let mut tool_deltas = Vec::new();
    let resp = mock
        .stream(&req, &ctx, &mut |d| tool_deltas.push(d.to_string()))
        .unwrap();
    assert!(tool_deltas.is_empty());
    assert_eq!(resp.message.tool_calls.len(), 1);
    mock.clear_requests();
    assert!(mock.requests().is_empty());

    // Pre-cancelled context fails before consuming a turn.
    mock.push_text("never");
    let tok = CancellationToken::new();
    tok.cancel();
    let e = mock
        .complete(&req, &CallContext::with_cancel(tok))
        .unwrap_err();
    assert!(matches!(e, AgentError::Cancelled(_)));
    assert_eq!(mock.pending_turns(), 1);

    // Echo provider streams in chunks.
    let echo = EchoProvider::new().with_prefix("> ");
    let mut chunks = Vec::new();
    let resp = echo
        .stream(
            &CompletionRequest::new("echo", vec![Message::user("abcdefghijklmnop")]),
            &ctx,
            &mut |d| chunks.push(d.to_string()),
        )
        .unwrap();
    assert_eq!(resp.message.text(), "> abcdefghijklmnop");
    assert_eq!(chunks.concat(), "> abcdefghijklmnop");
    assert!(chunks.len() >= 2);
    assert_eq!(echo.call_count(), 1);
    assert_eq!(echo.name(), "echo");
    assert_eq!(Provider::name(&mock), "mock-1");

    // split_chunks edge cases.
    assert!(split_chunks("", 3).is_empty());
    assert_eq!(split_chunks("abcd", 2), vec!["ab", "cd"]);
    let unicode = "αβγδε";
    assert_eq!(split_chunks(unicode, 2).concat(), unicode);
    assert!(split_chunks(unicode, 2)
        .iter()
        .all(|c| c.chars().count() <= 2));
}
