//! Provider-independent agent loop with tool calling, structured events,
//! history management, retrieval memory, retries, cancellation and state
//! checkpoints.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use nyx_json::Json;

use crate::memory::MemoryStore;
use crate::message::{Message, Role, ToolCall};
use crate::provider::{CompletionRequest, Provider, Usage};
use crate::tools::{CallContext, CancellationToken, ToolRegistry};
use crate::{AgentError, Result};

#[derive(Clone, Debug)]
pub struct AgentLimits {
    /// Maximum provider calls per run (default 8).
    pub max_steps: usize,
    /// Maximum tool calls executed per run (default 16).
    pub max_tool_calls: usize,
    /// Maximum number of conversation messages sent to the provider (default 50).
    pub max_history_messages: usize,
    /// Extra provider attempts for transient errors (0 = no retry).
    pub provider_retries: usize,
    pub provider_retry_backoff_ms: u64,
    /// Number of memories injected into the prompt when memory is enabled.
    pub memory_recall: usize,
    /// Maximum tool calls from one assistant message that may execute
    /// concurrently (default 1 = strictly sequential).  Batches never exceed
    /// the remaining `max_tool_calls` budget, so a batch cannot run a call
    /// that would have been rejected sequentially.
    pub max_parallel_tools: usize,
}

impl Default for AgentLimits {
    fn default() -> Self {
        AgentLimits {
            max_steps: 8,
            max_tool_calls: 16,
            max_history_messages: 50,
            provider_retries: 1,
            provider_retry_backoff_ms: 0,
            memory_recall: 3,
            max_parallel_tools: 1,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RunOptions {
    pub cancel: CancellationToken,
    pub deadline: Option<Instant>,
}

impl RunOptions {
    pub fn new() -> RunOptions {
        RunOptions::default()
    }
    pub fn with_cancel(mut self, cancel: CancellationToken) -> RunOptions {
        self.cancel = cancel;
        self
    }
    pub fn with_deadline(mut self, deadline: Option<Instant>) -> RunOptions {
        self.deadline = deadline;
        self
    }
    pub fn with_timeout(mut self, timeout: Duration) -> RunOptions {
        self.deadline = Some(Instant::now() + timeout);
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum AgentEvent {
    RunStarted {
        agent: String,
    },
    StepStarted {
        step: usize,
    },
    TextDelta(String),
    ToolCallStarted {
        id: String,
        name: String,
        arguments: Json,
    },
    ToolCallFinished {
        id: String,
        name: String,
        ok: bool,
        elapsed_ms: f64,
        error: Option<String>,
    },
    Completed {
        output: String,
        steps: usize,
        tool_calls: usize,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCallRecord {
    pub id: String,
    pub name: String,
    pub arguments: Json,
    pub result: Option<Json>,
    pub error: Option<String>,
    pub elapsed_ms: f64,
}

impl ToolCallRecord {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("id", Json::str(self.id.clone()));
        o.set("name", Json::str(self.name.clone()));
        o.set("arguments", self.arguments.clone());
        o.set("result", self.result.clone().unwrap_or(Json::Null));
        o.set(
            "error",
            self.error.clone().map(Json::str).unwrap_or(Json::Null),
        );
        o.set("elapsed_ms", Json::float(self.elapsed_ms));
        o
    }
}

#[derive(Clone, Debug)]
pub struct AgentRun {
    /// Final assistant text.
    pub output: String,
    /// Number of provider calls made in this run.
    pub steps: usize,
    pub tool_calls: Vec<ToolCallRecord>,
    pub usage: Usage,
    pub finish_reason: Option<String>,
}

pub struct Agent {
    pub name: String,
    pub system_prompt: Option<String>,
    pub provider: Box<dyn Provider>,
    pub tools: Arc<ToolRegistry>,
    pub memory: Option<MemoryStore>,
    pub limits: AgentLimits,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    /// Full conversation history (system prompt excluded).
    pub conversation: Vec<Message>,
    pub runs: u64,
}

impl Agent {
    pub fn new(name: impl Into<String>, provider: Box<dyn Provider>) -> Agent {
        Agent::new_with_tools(
            name,
            provider,
            Arc::new(ToolRegistry::with_compute_tools()),
        )
    }

    /// Construct an agent with an explicit shared tool registry, without
    /// constructing the default compute tools first.  Callers that register
    /// their own tools (or deliberately run without any) avoid the unused
    /// default registry setup.
    pub fn new_with_tools(
        name: impl Into<String>,
        provider: Box<dyn Provider>,
        tools: Arc<ToolRegistry>,
    ) -> Agent {
        Agent {
            name: name.into(),
            system_prompt: None,
            provider,
            tools,
            memory: None,
            limits: AgentLimits::default(),
            temperature: None,
            max_tokens: None,
            conversation: Vec::new(),
            runs: 0,
        }
    }

    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Agent {
        self.system_prompt = Some(prompt.into());
        self
    }
    pub fn with_tools(mut self, tools: ToolRegistry) -> Agent {
        self.tools = Arc::new(tools);
        self
    }
    pub fn with_shared_tools(mut self, tools: Arc<ToolRegistry>) -> Agent {
        self.tools = tools;
        self
    }
    pub fn with_memory(mut self, memory: MemoryStore) -> Agent {
        self.memory = Some(memory);
        self
    }
    pub fn with_limits(mut self, limits: AgentLimits) -> Agent {
        self.limits = limits;
        self
    }
    pub fn with_temperature(mut self, temperature: f64) -> Agent {
        self.temperature = Some(temperature);
        self
    }
    pub fn with_max_tokens(mut self, max_tokens: u64) -> Agent {
        self.max_tokens = Some(max_tokens);
        self
    }
    pub fn reset_conversation(&mut self) {
        self.conversation.clear();
    }

    /// Build the provider request: optional system prompt, recalled memories
    /// and a valid window of recent conversation messages.
    pub fn build_request(&self) -> CompletionRequest {
        let mut messages: Vec<Message> = Vec::new();
        if let Some(p) = &self.system_prompt {
            messages.push(Message::system(p.clone()));
        }
        if let Some(mem) = &self.memory {
            if let Some(last_user) = self
                .conversation
                .iter()
                .rev()
                .find(|m| m.role == Role::User)
                .map(|m| m.text().to_string())
            {
                if self.limits.memory_recall > 0 {
                    if let Ok(hits) = mem.recall(&last_user, self.limits.memory_recall) {
                        if !hits.is_empty() {
                            let mut text = String::from("Relevant memories:");
                            for h in &hits {
                                text.push_str("\n- ");
                                text.push_str(&h.entry.content);
                            }
                            messages.push(Message::system(text));
                        }
                    }
                }
            }
        }
        let len = self.conversation.len();
        let max = self.limits.max_history_messages.max(1);
        let mut start = len.saturating_sub(max);
        // A request must start with a user turn, never with a dangling tool
        // result or assistant message.  If the window contains a user turn,
        // start at the first one; otherwise walk back to the most recent user
        // turn (slightly exceeding the window) so the current request is never
        // dropped.
        match self.conversation[start..]
            .iter()
            .position(|m| m.role == Role::User)
        {
            Some(rel) => start += rel,
            None => match self.conversation[..start]
                .iter()
                .rposition(|m| m.role == Role::User)
            {
                Some(pos) => start = pos,
                None => {
                    while start < len && self.conversation[start].role != Role::User {
                        start += 1;
                    }
                }
            },
        }
        messages.extend(self.conversation[start..].iter().cloned());
        let mut req =
            CompletionRequest::new(self.provider.model(), messages).with_tools(self.tools.specs());
        req.temperature = self.temperature;
        req.max_tokens = self.max_tokens;
        req
    }

    pub fn run(&mut self, user_input: &str) -> Result<AgentRun> {
        let mut noop = |_: &AgentEvent| {};
        self.run_with_options(user_input, &RunOptions::default(), &mut noop)
    }

    pub fn run_streaming(
        &mut self,
        user_input: &str,
        mut on_event: impl FnMut(&AgentEvent),
    ) -> Result<AgentRun> {
        self.run_with_options(user_input, &RunOptions::default(), &mut on_event)
    }

    /// Run the agent with cancellation/deadline and an event callback.
    ///
    /// The conversation is transactional: if the run fails (provider error,
    /// cancellation, step/call budget exhausted) messages appended during the
    /// failed run are rolled back.  Tool side effects are not undone; they are
    /// recorded in the tool registry's audit log.
    pub fn run_with_options(
        &mut self,
        user_input: &str,
        options: &RunOptions,
        on_event: &mut dyn FnMut(&AgentEvent),
    ) -> Result<AgentRun> {
        if user_input.trim().is_empty() {
            return Err(AgentError::Invalid(
                "user input must not be empty".to_string(),
            ));
        }
        if self.limits.max_steps == 0 {
            return Err(AgentError::Invalid(
                "AgentLimits.max_steps must be at least 1".to_string(),
            ));
        }
        let ctx = CallContext::with_deadline(options.cancel.clone(), options.deadline);
        ctx.check()?;
        let rollback_len = self.conversation.len();
        let saved_runs = self.runs;
        self.tools.begin_run();
        self.conversation.push(Message::user(user_input));
        on_event(&AgentEvent::RunStarted {
            agent: self.name.clone(),
        });

        let mut usage = Usage::default();
        let mut records: Vec<ToolCallRecord> = Vec::new();
        let result = Self::run_loop(self, user_input, &ctx, on_event, &mut usage, &mut records);
        match result {
            Ok((output, steps, finish_reason)) => {
                self.runs = saved_runs + 1;
                if let Some(mem) = &mut self.memory {
                    let content = format!("User: {}\nAssistant: {}", user_input, output);
                    let mut meta = Json::obj();
                    meta.set("kind", Json::str("turn"));
                    mem.remember(&content, meta)?;
                }
                on_event(&AgentEvent::Completed {
                    output: output.clone(),
                    steps,
                    tool_calls: records.len(),
                });
                Ok(AgentRun {
                    output,
                    steps,
                    tool_calls: records,
                    usage,
                    finish_reason,
                })
            }
            Err(e) => {
                self.conversation.truncate(rollback_len);
                self.runs = saved_runs;
                Err(e)
            }
        }
    }

    fn run_loop(
        agent: &mut Agent,
        _user_input: &str,
        ctx: &CallContext,
        on_event: &mut dyn FnMut(&AgentEvent),
        usage: &mut Usage,
        records: &mut Vec<ToolCallRecord>,
    ) -> Result<(String, usize, Option<String>)> {
        let tools = Arc::clone(&agent.tools);
        let mut total_tool_calls = 0usize;
        for step in 0..agent.limits.max_steps {
            ctx.check()?;
            on_event(&AgentEvent::StepStarted { step });
            let request = agent.build_request();
            let max_attempts = agent.limits.provider_retries + 1;
            let mut attempt = 0usize;
            let response = loop {
                attempt += 1;
                ctx.check()?;
                let res = agent.provider.stream(&request, ctx, &mut |delta| {
                    on_event(&AgentEvent::TextDelta(delta.to_string()));
                });
                match res {
                    Ok(r) => break r,
                    Err(e) => {
                        let retryable = e.is_transient()
                            && attempt < max_attempts
                            && !ctx.cancel.is_cancelled()
                            && !ctx.is_expired();
                        if retryable {
                            if agent.limits.provider_retry_backoff_ms > 0 {
                                std::thread::sleep(Duration::from_millis(
                                    agent.limits.provider_retry_backoff_ms,
                                ));
                            }
                            continue;
                        }
                        return Err(e);
                    }
                }
            };
            usage.add(&response.usage);
            let message = response.message;
            if !message.tool_calls.is_empty() {
                let calls: Vec<ToolCall> = message.tool_calls.clone();
                let content = message.content.clone().filter(|c| !c.is_empty());
                agent
                    .conversation
                    .push(Message::assistant_tool_calls(content, calls.clone()));
                let max_parallel = agent.limits.max_parallel_tools.max(1);
                let mut index = 0usize;
                while index < calls.len() {
                    ctx.check()?;
                    let remaining_budget = agent
                        .limits
                        .max_tool_calls
                        .saturating_sub(total_tool_calls);
                    if remaining_budget == 0 {
                        return Err(AgentError::BudgetExceeded(format!(
                            "agent '{}' exceeded max_tool_calls ({})",
                            agent.name, agent.limits.max_tool_calls
                        )));
                    }
                    // Cap the batch at the remaining call budget so parallel
                    // execution can never run a call that sequential
                    // execution would have rejected before running it.
                    let batch_len = max_parallel
                        .min(remaining_budget)
                        .min(calls.len() - index);
                    let batch = &calls[index..index + batch_len];
                    index += batch_len;
                    total_tool_calls += batch_len;
                    for call in batch {
                        on_event(&AgentEvent::ToolCallStarted {
                            id: call.id.clone(),
                            name: call.name.clone(),
                            arguments: call.arguments.clone(),
                        });
                    }
                    type CallOutcome = (Result<Json>, f64, Option<crate::tools::ToolEvent>);
                    let outcomes: Vec<CallOutcome> = if batch_len == 1 {
                        let call = &batch[0];
                        let started = Instant::now();
                        let (result, event) =
                            tools.execute_deferred(&call.name, &call.arguments, ctx);
                        vec![(
                            result,
                            started.elapsed().as_secs_f64() * 1000.0,
                            event,
                        )]
                    } else {
                        // Bounded parallel batch: `max_parallel` threads at
                        // most (the batch size is already capped).  Results
                        // are collected in input order, so conversation
                        // messages, records and Finished events are
                        // deterministic regardless of completion order.
                        std::thread::scope(|scope| {
                            let handles: Vec<_> = batch
                                .iter()
                                .map(|call| {
                                    let tools = &tools;
                                    scope.spawn(move || {
                                        let started = Instant::now();
                                        let (result, event) = tools.execute_deferred(
                                            &call.name,
                                            &call.arguments,
                                            ctx,
                                        );
                                        (
                                            result,
                                            started.elapsed().as_secs_f64() * 1000.0,
                                            event,
                                        )
                                    })
                                })
                                .collect();
                            handles
                                .into_iter()
                                .map(|h| {
                                    h.join()
                                        .expect("tool worker thread panicked")
                                })
                                .collect()
                        })
                    };
                    // Registry telemetry events are delivered on this thread
                    // in input order (never from worker threads).
                    for (_, _, event) in &outcomes {
                        if let Some(ev) = event {
                            tools.emit_event(ev);
                        }
                    }
                    // Process every outcome of the batch so each started call
                    // receives exactly one Finished event and record in input
                    // order.  Fatal errors are surfaced after the batch has
                    // been fully reported; the conversation as a whole is
                    // rolled back by `run_with_options` in that case.
                    let mut fatal_error: Option<AgentError> = None;
                    for (call, (outcome, elapsed_ms, _)) in
                        batch.iter().zip(outcomes.into_iter())
                    {
                        match outcome {
                            Ok(value) => {
                                agent.conversation.push(Message::tool_result(
                                    call.id.clone(),
                                    call.name.clone(),
                                    value.stringify(),
                                ));
                                on_event(&AgentEvent::ToolCallFinished {
                                    id: call.id.clone(),
                                    name: call.name.clone(),
                                    ok: true,
                                    elapsed_ms,
                                    error: None,
                                });
                                records.push(ToolCallRecord {
                                    id: call.id.clone(),
                                    name: call.name.clone(),
                                    arguments: call.arguments.clone(),
                                    result: Some(value),
                                    error: None,
                                    elapsed_ms,
                                });
                            }
                            Err(e) => {
                                let fatal = matches!(
                                    e,
                                    AgentError::Cancelled(_) | AgentError::BudgetExceeded(_)
                                ) || ctx.is_expired();
                                let error_text = e.to_string();
                                if !fatal {
                                    let mut inner = Json::obj();
                                    inner.set("kind", Json::str(e.kind()));
                                    inner.set("message", Json::str(error_text.clone()));
                                    let mut payload = Json::obj();
                                    payload.set("error", inner);
                                    agent.conversation.push(Message::tool_result(
                                        call.id.clone(),
                                        call.name.clone(),
                                        payload.stringify(),
                                    ));
                                } else if fatal_error.is_none() {
                                    fatal_error = Some(e);
                                }
                                on_event(&AgentEvent::ToolCallFinished {
                                    id: call.id.clone(),
                                    name: call.name.clone(),
                                    ok: false,
                                    elapsed_ms,
                                    error: Some(error_text.clone()),
                                });
                                records.push(ToolCallRecord {
                                    id: call.id.clone(),
                                    name: call.name.clone(),
                                    arguments: call.arguments.clone(),
                                    result: None,
                                    error: Some(error_text),
                                    elapsed_ms,
                                });
                            }
                        }
                    }
                    if let Some(err) = fatal_error {
                        return Err(err);
                    }
                }
                continue;
            }
            let content = message.content.unwrap_or_default();
            if content.trim().is_empty() {
                return Err(AgentError::Provider(format!(
                    "provider '{}' returned neither content nor tool calls",
                    agent.provider.name()
                )));
            }
            agent.conversation.push(Message::assistant(content.clone()));
            return Ok((content, step + 1, response.finish_reason));
        }
        Err(AgentError::BudgetExceeded(format!(
            "agent '{}' exceeded max_steps ({}) without a final answer",
            agent.name, agent.limits.max_steps
        )))
    }

    /// Serializable conversation checkpoint.
    pub fn to_state_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("name", Json::str(self.name.clone()));
        o.set("runs", Json::int(self.runs as i64));
        o.set(
            "conversation",
            Json::Array(self.conversation.iter().map(|m| m.to_json()).collect()),
        );
        o
    }

    pub fn load_state_json(&mut self, state: &Json) -> Result<()> {
        let items = state
            .get("conversation")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                AgentError::Invalid("agent state missing 'conversation' array".to_string())
            })?;
        let mut conv = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            conv.push(
                Message::from_json(item)
                    .map_err(|e| AgentError::Invalid(format!("conversation[{}]: {}", i, e)))?,
            );
        }
        let runs = state
            .get("runs")
            .and_then(|v| v.as_i64())
            .unwrap_or(0)
            .max(0) as u64;
        self.conversation = conv;
        self.runs = runs;
        Ok(())
    }

    pub fn save_state(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path.as_ref(), self.to_state_json().stringify()).map_err(|e| {
            AgentError::Io(format!("cannot write '{}': {}", path.as_ref().display(), e))
        })
    }

    pub fn load_state(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let text = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            AgentError::Io(format!("cannot read '{}': {}", path.as_ref().display(), e))
        })?;
        let json = Json::parse(&text)?;
        self.load_state_json(&json)
    }
}
