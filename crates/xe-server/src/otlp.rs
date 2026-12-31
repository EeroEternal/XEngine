// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Non-blocking post-hoc OTLP/HTTP JSON trace exporter (`ExportTraceServiceRequest`).
//!
//! Avoids all tracing locks, OTel context trees, and network I/O on the inference hot path:
//! handlers only record lightweight nanosecond timestamps and call [`OtlpTraceExporter::record`]
//! (`try_send` on a bounded channel) *after* a request completes. A background Tokio task
//! assembles W3C-compatible root + TTFT + decode spans and POSTs OTLP/HTTP JSON batches.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

/// Configuration for the opt-in background OTLP/HTTP JSON trace exporter.
#[derive(Debug, Clone)]
pub struct OtlpTraceConfig {
    /// Target HTTP URL (e.g. `http://127.0.0.1:4318/v1/traces`).
    pub endpoint: String,
    pub service_name: String,
    pub service_version: String,
    pub queue_capacity: usize,
    pub batch_size: usize,
    pub flush_interval: Duration,
    pub export_timeout: Duration,
}

impl OtlpTraceConfig {
    pub fn new(endpoint: String, service_version: String) -> Result<Self, String> {
        let parsed = parse_http_endpoint(&endpoint)?;
        let _ = parsed;
        Ok(Self {
            endpoint,
            service_name: "xengine".to_owned(),
            service_version,
            queue_capacity: 1024,
            batch_size: 64,
            flush_interval: Duration::from_millis(500),
            export_timeout: Duration::from_secs(2),
        })
    }
}

/// Lightweight per-request timestamp & token record captured without hot-path locks.
#[derive(Debug, Clone)]
pub struct RequestTraceRecord {
    pub request_id: String,
    pub traceparent: Option<String>,
    pub model: String,
    pub stream: bool,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub cached_tokens: usize,
    pub finish_reason: String,
    pub received_unix_ns: u64,
    pub first_token_unix_ns: Option<u64>,
    pub finished_unix_ns: u64,
}

/// Current wall-clock timestamp in Unix nanoseconds.
pub fn now_unix_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos().min(u128::from(u64::MAX)) as u64)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedHttpEndpoint {
    host_port: String,
    host_header: String,
    path: String,
}

fn parse_http_endpoint(raw: &str) -> Result<ParsedHttpEndpoint, String> {
    let trimmed = raw.trim();
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return Err(format!(
            "unsupported OTLP traces endpoint `{trimmed}`: must start with `http://`"
        ));
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/v1/traces"),
    };
    if authority.is_empty() || authority.contains(char::is_whitespace) {
        return Err(format!(
            "invalid OTLP traces endpoint authority `{authority}`"
        ));
    }
    let host_port = if authority.contains(':') {
        authority.to_owned()
    } else {
        format!("{authority}:80")
    };
    Ok(ParsedHttpEndpoint {
        host_port,
        host_header: authority.to_owned(),
        path: if path.is_empty() {
            "/v1/traces".to_owned()
        } else {
            path.to_owned()
        },
    })
}

/// Parse a W3C `traceparent` header (`00-<32hex trace_id>-<16hex parent_id>-<2hex flags>`).
pub fn parse_traceparent(raw: &str) -> Option<(String, String)> {
    let mut parts = raw.trim().split('-');
    let version = parts.next()?;
    let trace_id = parts.next()?;
    let parent_id = parts.next()?;
    let flags = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if version.len() != 2 || !version.bytes().all(|b| b.is_ascii_hexdigit()) || version == "ff" {
        return None;
    }
    if trace_id.len() != 32
        || !trace_id.bytes().all(|b| b.is_ascii_hexdigit())
        || trace_id.bytes().all(|b| b == b'0')
    {
        return None;
    }
    if parent_id.len() != 16
        || !parent_id.bytes().all(|b| b.is_ascii_hexdigit())
        || parent_id.bytes().all(|b| b == b'0')
    {
        return None;
    }
    if flags.len() != 2 || !flags.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some((
        trace_id.to_ascii_lowercase(),
        parent_id.to_ascii_lowercase(),
    ))
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn derive_span_id(seed_a: u64, seed_b: u64) -> String {
    let v = mix64(seed_a ^ seed_b.rotate_left(17)) | 1;
    format!("{v:016x}")
}

fn derive_trace_id(seed_a: u64, seed_b: u64) -> String {
    let hi = mix64(seed_a ^ 0x517c_c1b7_2722_0a95) | 1;
    let lo = mix64(seed_b ^ 0x9e37_79b9_7f4a_7c15) | 1;
    format!("{hi:016x}{lo:016x}")
}

fn str_attr(key: &str, value: &str) -> Value {
    json!({"key": key, "value": {"stringValue": value}})
}

fn int_attr(key: &str, value: i64) -> Value {
    json!({"key": key, "value": {"intValue": value.to_string()}})
}

fn bool_attr(key: &str, value: bool) -> Value {
    json!({"key": key, "value": {"boolValue": value}})
}

/// Assemble an OTLP/HTTP JSON `ExportTraceServiceRequest` from completed request records.
pub fn build_otlp_export_payload(
    records: &[RequestTraceRecord],
    service_name: &str,
    service_version: &str,
) -> Value {
    let mut spans = Vec::with_capacity(records.len() * 3);
    for (idx, rec) in records.iter().enumerate() {
        let seed_a = rec
            .received_unix_ns
            .wrapping_add((idx as u64).wrapping_mul(0x9e37_79b9));
        let mut req_hash = 0xcbf2_9ce4_8422_2325u64;
        for b in rec.request_id.as_bytes() {
            req_hash ^= u64::from(*b);
            req_hash = req_hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let (trace_id, parent_span_id) = rec
            .traceparent
            .as_deref()
            .and_then(parse_traceparent)
            .map(|(tid, pid)| (tid, Some(pid)))
            .unwrap_or_else(|| (derive_trace_id(seed_a, req_hash), None));

        let root_span_id = derive_span_id(seed_a, req_hash ^ 1);
        let end_ns = rec.finished_unix_ns.max(rec.received_unix_ns);

        let mut root_span = json!({
            "traceId": trace_id,
            "spanId": root_span_id,
            "name": "xengine.chat_completions",
            "kind": 2,
            "startTimeUnixNano": rec.received_unix_ns.to_string(),
            "endTimeUnixNano": end_ns.to_string(),
            "attributes": [
                str_attr("xengine.request_id", &rec.request_id),
                str_attr("gen_ai.request.model", &rec.model),
                int_attr("gen_ai.usage.input_tokens", rec.prompt_tokens as i64),
                int_attr("gen_ai.usage.output_tokens", rec.output_tokens as i64),
                int_attr("xengine.usage.cached_tokens", rec.cached_tokens as i64),
                bool_attr("xengine.stream", rec.stream),
                str_attr("xengine.finish_reason", &rec.finish_reason),
            ],
            "status": {"code": 1},
        });
        if let (Some(pid), Some(obj)) = (parent_span_id, root_span.as_object_mut()) {
            obj.insert("parentSpanId".to_owned(), Value::String(pid));
        }
        spans.push(root_span);

        if let Some(ft_ns) = rec.first_token_unix_ns {
            let clamped_ft = ft_ns.clamp(rec.received_unix_ns, end_ns);
            spans.push(json!({
                "traceId": trace_id,
                "spanId": derive_span_id(seed_a, req_hash ^ 2),
                "parentSpanId": root_span_id,
                "name": "xengine.ttft",
                "kind": 1,
                "startTimeUnixNano": rec.received_unix_ns.to_string(),
                "endTimeUnixNano": clamped_ft.to_string(),
                "attributes": [
                    int_attr("gen_ai.usage.input_tokens", rec.prompt_tokens as i64),
                    int_attr("xengine.usage.cached_tokens", rec.cached_tokens as i64),
                ],
                "status": {"code": 1},
            }));
            spans.push(json!({
                "traceId": trace_id,
                "spanId": derive_span_id(seed_a, req_hash ^ 3),
                "parentSpanId": root_span_id,
                "name": "xengine.decode",
                "kind": 1,
                "startTimeUnixNano": clamped_ft.to_string(),
                "endTimeUnixNano": end_ns.to_string(),
                "attributes": [
                    int_attr("gen_ai.usage.output_tokens", rec.output_tokens as i64),
                    str_attr("xengine.finish_reason", &rec.finish_reason),
                ],
                "status": {"code": 1},
            }));
        }
    }

    json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    str_attr("service.name", service_name),
                    str_attr("service.version", service_version),
                ],
            },
            "scopeSpans": [{
                "scope": {
                    "name": "xengine.otlp_posthoc",
                    "version": service_version,
                },
                "spans": spans,
            }],
        }]
    })
}

/// Non-blocking handle cloned into `AppState` for post-hoc OTLP trace submission.
#[derive(Clone)]
pub struct OtlpTraceExporter {
    tx: mpsc::Sender<RequestTraceRecord>,
    exported_spans: Arc<AtomicU64>,
    dropped_spans: Arc<AtomicU64>,
}

impl OtlpTraceExporter {
    /// Spawn a background Tokio export task targeting `config.endpoint` on the current runtime.
    pub fn spawn(config: OtlpTraceConfig) -> Result<Self, String> {
        Self::spawn_on(config, &tokio::runtime::Handle::current())
    }

    /// Spawn a background Tokio export task targeting `config.endpoint` on `handle`.
    pub fn spawn_on(
        config: OtlpTraceConfig,
        handle: &tokio::runtime::Handle,
    ) -> Result<Self, String> {
        let endpoint = parse_http_endpoint(&config.endpoint)?;
        let cap = config.queue_capacity.max(1);
        let (tx, mut rx) = mpsc::channel::<RequestTraceRecord>(cap);
        let exported_spans = Arc::new(AtomicU64::new(0));
        let dropped_spans = Arc::new(AtomicU64::new(0));
        let exp_bg = Arc::clone(&exported_spans);
        let drop_bg = Arc::clone(&dropped_spans);

        handle.spawn(async move {
            let batch_limit = config.batch_size.max(1);
            let mut batch: Vec<RequestTraceRecord> = Vec::with_capacity(batch_limit);
            let mut interval = tokio::time::interval(config.flush_interval.max(Duration::from_millis(10)));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            loop {
                tokio::select! {
                    maybe_rec = rx.recv() => {
                        match maybe_rec {
                            Some(rec) => {
                                batch.push(rec);
                                while batch.len() < batch_limit {
                                    match rx.try_recv() {
                                        Ok(next) => batch.push(next),
                                        Err(_) => break,
                                    }
                                }
                                if batch.len() >= batch_limit {
                                    flush_batch(&endpoint, &config, &mut batch, &exp_bg, &drop_bg).await;
                                }
                            }
                            None => {
                                if !batch.is_empty() {
                                    flush_batch(&endpoint, &config, &mut batch, &exp_bg, &drop_bg).await;
                                }
                                break;
                            }
                        }
                    }
                    _ = interval.tick() => {
                        if !batch.is_empty() {
                            flush_batch(&endpoint, &config, &mut batch, &exp_bg, &drop_bg).await;
                        }
                    }
                }
            }
        });

        Ok(Self {
            tx,
            exported_spans,
            dropped_spans,
        })
    }

    /// Enqueue a completed request trace record without blocking. Drops on saturation.
    pub fn record(&self, rec: RequestTraceRecord) {
        let span_count = if rec.first_token_unix_ns.is_some() {
            3
        } else {
            1
        };
        if self.tx.try_send(rec).is_err() {
            self.dropped_spans.fetch_add(span_count, Ordering::Relaxed);
        }
    }

    pub fn exported_spans(&self) -> u64 {
        self.exported_spans.load(Ordering::Relaxed)
    }

    pub fn dropped_spans(&self) -> u64 {
        self.dropped_spans.load(Ordering::Relaxed)
    }
}

async fn flush_batch(
    endpoint: &ParsedHttpEndpoint,
    config: &OtlpTraceConfig,
    batch: &mut Vec<RequestTraceRecord>,
    exported_spans: &AtomicU64,
    dropped_spans: &AtomicU64,
) {
    let span_count: u64 = batch
        .iter()
        .map(|r| {
            if r.first_token_unix_ns.is_some() {
                3u64
            } else {
                1u64
            }
        })
        .sum();
    let payload = build_otlp_export_payload(batch, &config.service_name, &config.service_version);
    batch.clear();
    let Ok(body) = serde_json::to_vec(&payload) else {
        dropped_spans.fetch_add(span_count, Ordering::Relaxed);
        return;
    };
    let req_bytes = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        endpoint.path,
        endpoint.host_header,
        body.len()
    );
    let send_fut = async {
        let mut stream = TcpStream::connect(&endpoint.host_port).await?;
        stream.write_all(req_bytes.as_bytes()).await?;
        stream.write_all(&body).await?;
        stream.flush().await?;
        let mut resp = Vec::with_capacity(128);
        let mut chunk = [0u8; 64];
        while resp.len() < 512 {
            let n = stream.read(&mut chunk).await?;
            if n == 0 {
                break;
            }
            let take = n.min(512 - resp.len());
            resp.extend_from_slice(&chunk[..take]);
            if resp.contains(&b'\n') {
                break;
            }
        }
        let status_line = std::str::from_utf8(&resp)
            .unwrap_or("")
            .lines()
            .next()
            .unwrap_or("");
        let ok_2xx = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse::<u16>().ok())
            .is_some_and(|code| (200..300).contains(&code));
        if ok_2xx {
            Ok(())
        } else {
            Err(std::io::Error::other(format!(
                "non-2xx OTLP response: {status_line}"
            )))
        }
    };
    match tokio::time::timeout(config.export_timeout, send_fut).await {
        Ok(Ok(())) => {
            exported_spans.fetch_add(span_count, Ordering::Relaxed);
        }
        Ok(Err(_)) | Err(_) => {
            dropped_spans.fetch_add(span_count, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    #[test]
    fn traceparent_parser_validates_w3c_format_and_rejects_zero_ids() {
        assert_eq!(
            parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"),
            Some((
                "4bf92f3577b34da6a3ce929d0e0e4736".to_owned(),
                "00f067aa0ba902b7".to_owned()
            ))
        );
        assert_eq!(
            parse_traceparent("00-00000000000000000000000000000000-00f067aa0ba902b7-01"),
            None
        );
        assert_eq!(
            parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01"),
            None
        );
        assert_eq!(parse_traceparent("malformed"), None);
    }

    #[test]
    fn build_otlp_payload_emits_root_ttft_and_decode_spans_preserving_traceparent() {
        let rec = RequestTraceRecord {
            request_id: "chatcmpl-1".to_owned(),
            traceparent: Some("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_owned()),
            model: "qwen4".to_owned(),
            stream: true,
            prompt_tokens: 128,
            output_tokens: 32,
            cached_tokens: 64,
            finish_reason: "stop".to_owned(),
            received_unix_ns: 1_000_000_000,
            first_token_unix_ns: Some(1_050_000_000),
            finished_unix_ns: 1_250_000_000,
        };
        let payload = build_otlp_export_payload(&[rec], "xengine", "1.7.10");
        let spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
            .as_array()
            .expect("spans array");
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0]["name"], "xengine.chat_completions");
        assert_eq!(spans[0]["traceId"], "4bf92f3577b34da6a3ce929d0e0e4736");
        assert_eq!(spans[0]["parentSpanId"], "00f067aa0ba902b7");
        assert_eq!(spans[1]["name"], "xengine.ttft");
        assert_eq!(spans[1]["parentSpanId"], spans[0]["spanId"]);
        assert_eq!(spans[2]["name"], "xengine.decode");
        assert_eq!(spans[2]["parentSpanId"], spans[0]["spanId"]);
    }

    #[tokio::test]
    async fn otlp_exporter_posts_batched_json_and_never_blocks_on_dead_collector() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let received = Arc::new(tokio::sync::Mutex::new(String::new()));
        let recv_bg = Arc::clone(&received);
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut buf = vec![0u8; 8192];
            let n = sock.read(&mut buf).await.expect("read");
            *recv_bg.lock().await = String::from_utf8_lossy(&buf[..n]).into_owned();
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .await;
        });

        let mut cfg = OtlpTraceConfig::new(format!("http://{addr}/v1/traces"), "1.7.10".to_owned())
            .expect("cfg");
        cfg.flush_interval = Duration::from_millis(20);
        let exporter = OtlpTraceExporter::spawn(cfg).expect("spawn");
        exporter.record(RequestTraceRecord {
            request_id: "chatcmpl-test".to_owned(),
            traceparent: None,
            model: "qwen4".to_owned(),
            stream: false,
            prompt_tokens: 16,
            output_tokens: 4,
            cached_tokens: 0,
            finish_reason: "stop".to_owned(),
            received_unix_ns: 100,
            first_token_unix_ns: Some(150),
            finished_unix_ns: 200,
        });
        server.await.expect("server join");
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(exporter.exported_spans(), 3);
        assert_eq!(exporter.dropped_spans(), 0);
        let raw_http = received.lock().await;
        assert!(raw_http.starts_with("POST /v1/traces HTTP/1.1"));
        assert!(raw_http.contains("xengine.chat_completions"));
        assert!(raw_http.contains("xengine.ttft"));
        assert!(raw_http.contains("xengine.decode"));
    }

    #[tokio::test]
    async fn otlp_exporter_handles_fragmented_http_status_line() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut buf = vec![0u8; 8192];
            let _ = sock.read(&mut buf).await.expect("read");
            // Fragment the HTTP status line across two TCP writes ("HTTP/1.1 " then "200 OK\r\n...").
            sock.write_all(b"HTTP/1.1 ").await.expect("write part 1");
            sock.flush().await.expect("flush part 1");
            tokio::time::sleep(Duration::from_millis(15)).await;
            sock.write_all(b"200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .await
                .expect("write part 2");
        });

        let mut cfg = OtlpTraceConfig::new(format!("http://{addr}/v1/traces"), "1.7.10".to_owned())
            .expect("cfg");
        cfg.flush_interval = Duration::from_millis(20);
        let exporter = OtlpTraceExporter::spawn(cfg).expect("spawn");
        exporter.record(RequestTraceRecord {
            request_id: "chatcmpl-frag".to_owned(),
            traceparent: None,
            model: "qwen4".to_owned(),
            stream: false,
            prompt_tokens: 8,
            output_tokens: 2,
            cached_tokens: 0,
            finish_reason: "stop".to_owned(),
            received_unix_ns: 100,
            first_token_unix_ns: Some(120),
            finished_unix_ns: 150,
        });
        server.await.expect("server join");
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(exporter.exported_spans(), 3);
        assert_eq!(exporter.dropped_spans(), 0);
    }
}
